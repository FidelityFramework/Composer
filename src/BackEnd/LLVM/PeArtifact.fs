module BackEnd.LLVM.PeArtifact

open System
open System.IO
open System.Text
open System.Security.Cryptography

type Section = {
    Name: string; Rva: uint64; VirtualSize: uint64; Offset: int
    Bytes: byte list; Characteristics: uint64
}

type Image = {
    Sha256: string; Machine: uint64; ImageBase: uint64; ImageSize: uint64
    Entry: uint64; Sections: Section list; Imports: string list
    LoaderWrites: (uint64 * uint64) list
}

type private ResultBuilder() =
    member _.Return(x: 'T) : Result<'T, string> = Ok x
    member _.ReturnFrom(m: Result<'T, string>) : Result<'T, string> = m
    member _.Bind(m: Result<'T, string>, f: 'T -> Result<'U, string>) : Result<'U, string> = Result.bind f m
    member _.Zero() : Result<unit, string> = Ok ()
    member _.Delay(f: unit -> Result<'T, string>) : unit -> Result<'T, string> = f
    member _.Run(f: unit -> Result<'T, string>) : Result<'T, string> = f ()
    member this.Combine(m: Result<unit, string>, f: unit -> Result<'T, string>) : Result<'T, string> = this.Bind(m, f)
    member _.While(guard: unit -> bool, body: unit -> Result<unit, string>) : Result<unit, string> =
        let mutable state = Ok ()
        while Result.isOk state && guard () do
            state <- body ()
        state
    member this.For(xs: seq<'T>, body: 'T -> Result<unit, string>) : Result<unit, string> =
        use e = xs.GetEnumerator()
        this.While((fun () -> e.MoveNext()), (fun () -> body e.Current))

let private result = ResultBuilder()
let private require condition message : Result<unit, string> = if condition then Ok () else Error message
let private mapList (f: 'T -> Result<'U, string>) (xs: 'T list) : Result<'U list, string> =
    let rec loop acc = function
        | [] -> Ok (List.rev acc)
        | x :: rest ->
            match f x with
            | Ok y -> loop (y :: acc) rest
            | Error err -> Error err
    loop [] xs

let private ioOp (f: unit -> 'T) : Result<'T, string> =
    try Ok (f ())
    with :? IOException | :? UnauthorizedAccessException | :? ArgumentException | :? NotSupportedException as ex -> Error ex.Message

/// Bounded PE32+ extraction for the explicit CRT-free AMD64 console profile.
/// RVAs are image-relative; loader relocation and imported implementation remain assumptions.
let observeWithAllowedImports (allowedImports: Set<string>) (path: string) : Result<Image, string> =
    result {
        let! fileLen = ioOp (fun () -> FileInfo(path).Length)
        do! require (fileLen <= 16777216L) "PE exceeds the admitted sixteen-MiB image budget"
        let! bytes = ioOp (fun () -> File.ReadAllBytes path)
        let bounds at count = require (at >= 0 && count >= 0 && at <= bytes.Length - count) "Truncated PE artifact"
        let number at count =
            result {
                do! bounds at count
                let mutable value = 0UL
                for i in 0 .. count - 1 do value <- value ||| (uint64 bytes[at + i] <<< (8 * i))
                return value
            }
        let index value =
            result {
                do! require (value <= uint64 Int32.MaxValue) "PE exceeds bounded observer"
                return int value
            }
        do! bounds 0 64
        let! dosMagic = number 0 2
        do! require (dosMagic = 0x5a4dUL) "Missing PE DOS signature"
        let! peRaw = number 0x3c 4
        let! pe = index peRaw
        do! bounds pe 24
        let! peSig = number pe 4
        do! require (pe >= 64 && peSig = 0x4550UL) "Missing PE signature"
        let! machine = number (pe + 4) 2
        let! countRaw = number (pe + 6) 2
        let! count = index countRaw
        let! optionalSizeRaw = number (pe + 20) 2
        let! optionalSize = index optionalSizeRaw
        let! characteristics = number (pe + 22) 2
        do! require (machine = 0x8664UL && count > 0 && count <= 96) "PE proof requires AMD64 with a bounded section table"
        do! require (characteristics &&& 0x2002UL = 2UL) "PE proof requires an executable, not a DLL"
        let! symTabPtr = number (pe + 12) 4
        let! symCount = number (pe + 16) 4
        do! require (symTabPtr = 0UL && symCount = 0UL) "COFF debug symbols are outside this PE profile"
        let optional = pe + 24
        do! bounds optional optionalSize
        let! optMagic = number optional 2
        let! rvaCount = number (optional + 108) 4
        do! require (optionalSize = 240 && optMagic = 0x20bUL && rvaCount = 16UL) "PE proof requires the PE32+ optional header"
        let! subsystem = number (optional + 68) 2
        do! require (subsystem = 3UL) "PE proof requires the console subsystem"
        let! entry = number (optional + 16) 4
        let! imageBase = number (optional + 24) 8
        let! sectionAlignment = number (optional + 32) 4
        let! fileAlignment = number (optional + 36) 4
        do! require (sectionAlignment = 4096UL && fileAlignment = 512UL && imageBase % 65536UL = 0UL) "Unsupported PE image alignment"
        let! imageSize = number (optional + 56) 4
        let! headers = number (optional + 60) 4
        let table = optional + optionalSize
        do! bounds table (count * 40)
        do! require (headers >= uint64(table + count * 40) && headers % fileAlignment = 0UL && headers <= uint64 bytes.Length) "Invalid PE header extent"
        do! require (imageSize > headers && imageSize < 2147483648UL && imageSize % sectionAlignment = 0UL) "Invalid PE image extent"
        let! sections =
            [ 0 .. count - 1 ] |> mapList (fun ordinal ->
                result {
                    let at = table + ordinal * 40
                    let nameBytes = bytes[at .. at + 7] |> Array.takeWhile ((<>) 0uy)
                    do! require (nameBytes.Length > 0 && nameBytes |> Array.forall (fun b -> b >= 32uy && b < 127uy)) "Invalid PE section name"
                    let! size = number (at + 8) 4
                    let! rva = number (at + 12) 4
                    let! rawSizeRaw = number (at + 16) 4
                    let! rawSize = index rawSizeRaw
                    let! offsetRaw = number (at + 20) 4
                    let! offset = index offsetRaw
                    let! flags = number (at + 36) 4
                    do! require (size > 0UL && rawSize <= 1048576) "PE section exceeds the admitted one-MiB byte-accounting budget"
                    do! require (rva >= ((headers + sectionAlignment - 1UL) / sectionAlignment) * sectionAlignment && rva % sectionAlignment = 0UL && rva + max size (uint64 rawSize) <= imageSize) "Invalid PE virtual section extent"
                    do! require (flags &&& 0x40000000UL <> 0UL && flags &&& 0xa0000000UL <> 0xa0000000UL) "PE section is unreadable or writable executable"
                    let! relocPtr = number (at + 24) 4
                    let! linePtr = number (at + 28) 4
                    let! relocCounts = number (at + 32) 4
                    do! require (relocPtr = 0UL && linePtr = 0UL && relocCounts = 0UL) "PE image contains object-file relocation metadata"
                    do! require (rawSize > 0 && offset >= int headers && uint64 offset % fileAlignment = 0UL && uint64 rawSize % fileAlignment = 0UL) "PE profile requires aligned file-backed sections"
                    do! bounds offset rawSize
                    return { Name = Encoding.ASCII.GetString nameBytes; Rva = rva; VirtualSize = size; Offset = offset
                             Bytes = bytes[offset .. offset + rawSize - 1] |> Array.toList; Characteristics = flags }
                })
        do! require ((sections |> List.map _.Name |> List.distinct |> List.length) = count) "Duplicate PE section names"
        for ordinal, left in List.indexed sections do
            for right in List.skip (ordinal + 1) sections do
                do! require (left.Rva + max left.VirtualSize (uint64 left.Bytes.Length) <= right.Rva || right.Rva + max right.VirtualSize (uint64 right.Bytes.Length) <= left.Rva) "Overlapping PE virtual sections"
                do! require (left.Offset + left.Bytes.Length <= right.Offset || right.Offset + right.Bytes.Length <= left.Offset) "Overlapping PE file sections"
        let mapped rva size =
            let matches = sections |> List.filter (fun s -> rva >= s.Rva && rva + size >= rva && rva + size <= s.Rva + min s.VirtualSize (uint64 s.Bytes.Length))
            match matches with
            | [section] -> Ok(section, section.Offset + int(rva - section.Rva))
            | _ -> Error "PE RVA has no unique file-backed virtual correspondence"
        let! entrySection, _ = mapped entry 1UL
        do! require (entrySection.Characteristics &&& 0xa0000000UL = 0x20000000UL) "PE entry is not in non-writable executable storage"
        let directory ordinal =
            result {
                let! rva = number (optional + 112 + ordinal * 8) 4
                let! size = number (optional + 116 + ordinal * 8) 4
                return rva, size
            }
        let metadataExtents = ResizeArray<uint64 * uint64>()
        for ordinal in 0 .. 15 do
            let! rva, size = directory ordinal
            do! require ((rva = 0UL) = (size = 0UL)) "Incomplete PE directory extent"
            if size > 0UL then
                do! require (List.contains ordinal [1; 3; 5; 12]) "Unsupported PE loader directory (including TLS, delay imports or CLR)"
                let! _ = mapped rva size
                if ordinal <> 12 then metadataExtents.Add(rva,size)
        let! exceptionRva, exceptionSize = directory 3
        if exceptionSize > 0UL then
            do! require (exceptionRva % 4UL = 0UL && exceptionSize % 12UL = 0UL) "Invalid PE runtime-function table"
            let! _, table = mapped exceptionRva exceptionSize
            let mutable previousEnd = 0UL
            for ordinal in 0 .. int(exceptionSize / 12UL) - 1 do
                let record = table + ordinal * 12
                let! first = number record 4
                let! last = number (record + 4) 4
                let! unwind = number (record + 8) 4
                do! require (first >= previousEnd && last > first && unwind % 4UL = 0UL) "Invalid PE runtime-function range"
                let! code, _ = mapped first (last - first)
                do! require (code.Characteristics &&& 0xa0000000UL = 0x20000000UL) "PE unwind range is not executable"
                let! metadata, at = mapped unwind 4UL
                do! require (metadata.Characteristics &&& 0xa0000000UL = 0UL) "PE unwind metadata must be read-only data"
                let! unwindVer = number at 1
                let! frameByte = number (at + 3) 1
                let frameRegister, frameOffset = frameByte &&& 15UL, frameByte >>> 4
                let nonvolGprs = [3UL; 5UL; 6UL; 7UL; 12UL; 13UL; 14UL; 15UL]
                do! require (unwindVer = 1UL && (if frameRegister = 0UL then frameOffset = 0UL else List.contains frameRegister nonvolGprs))
                        "Unsupported PE unwind version, handler, chain or frame register"
                let! prolog = number (at + 1) 1
                let! count = number (at + 2) 1
                do! require (prolog <= last - first) "PE unwind prolog exceeds its function"
                let unwindSize = 4UL + ((count + 1UL) / 2UL) * 4UL
                let! _ = mapped unwind unwindSize
                metadataExtents.Add(unwind,unwindSize)
                let mutable previousOffset = prolog
                let mutable seenFrameSet = false
                let mutable slot = 0
                while slot < int count do
                    let! offset = number (at + 4 + slot * 2) 1
                    let! operation = number (at + 5 + slot * 2) 1
                    do! require (offset > 0UL && offset <= previousOffset) "Invalid PE unwind operation order"
                    let kind, info = operation &&& 15UL, operation >>> 4
                    let! extraSlots =
                        match kind with
                        | 0UL ->
                            result {
                                do! require (List.contains info nonvolGprs) "Unsupported PE unwind operation"
                                return 0
                            }
                        | 1UL ->
                            result {
                                do! require (info <= 1UL) "Unsupported PE unwind operation"
                                if info = 0UL then
                                    do! require (slot + 1 < int count) "Invalid PE unwind allocation operand"
                                    let! allocSlots = number (at + 4 + (slot + 1) * 2) 2
                                    do! require (allocSlots > 0UL) "Invalid PE unwind allocation operand"
                                    return 1
                                else
                                    do! require (slot + 2 < int count) "Invalid PE unwind allocation operand"
                                    let! allocBytes = number (at + 4 + (slot + 1) * 2) 4
                                    do! require (allocBytes > 0UL && allocBytes % 8UL = 0UL && allocBytes <= 16777216UL) "Invalid PE unwind allocation operand"
                                    return 2
                            }
                        | 2UL -> Ok 0
                        | 3UL ->
                            result {
                                do! require (frameRegister <> 0UL && info = 0UL && not seenFrameSet) "Unsupported PE unwind frame-pointer operation"
                                seenFrameSet <- true
                                return 0
                            }
                        | 4UL ->
                            result {
                                do! require (List.contains info nonvolGprs && slot + 1 < int count) "Unsupported PE unwind operation"
                                return 1
                            }
                        | 5UL ->
                            result {
                                do! require (List.contains info nonvolGprs && slot + 2 < int count) "Unsupported PE unwind operation"
                                let! saveBytes = number (at + 4 + (slot + 1) * 2) 4
                                do! require (saveBytes % 8UL = 0UL) "Unsupported PE unwind operation"
                                return 2
                            }
                        | 8UL ->
                            result {
                                do! require (info >= 6UL && info <= 15UL && slot + 1 < int count) "Unsupported PE unwind operation"
                                return 1
                            }
                        | 9UL ->
                            result {
                                do! require (info >= 6UL && info <= 15UL && slot + 2 < int count) "Unsupported PE unwind operation"
                                let! saveBytes = number (at + 4 + (slot + 1) * 2) 4
                                do! require (saveBytes % 16UL = 0UL) "Unsupported PE unwind operation"
                                return 2
                            }
                        | _ -> Error "Unsupported PE unwind operation"
                    previousOffset <- offset
                    slot <- slot + 1 + extraSlots
                do! require (frameRegister = 0UL || seenFrameSet) "PE unwind frame register lacks its set-frame operation"
                previousEnd <- last
        let ascii rva =
            result {
                let! section, offset = mapped rva 1UL
                let remaining = int(min section.VirtualSize (uint64 section.Bytes.Length) - (rva - section.Rva))
                let mutable length = 0
                while length < min remaining 256 && bytes[offset + length] <> 0uy do
                    do! require (bytes[offset + length] >= 32uy && bytes[offset + length] < 127uy) "Non-ASCII PE import name"
                    length <- length + 1
                do! require (length > 0 && length < min remaining 256) "Unterminated PE import name"
                metadataExtents.Add(rva,uint64 length+1UL)
                return Encoding.ASCII.GetString(bytes, offset, length)
            }
        let! importRva, importSize = directory 1
        do! require (importSize >= 40UL && importSize <= 4096UL && importSize % 20UL = 0UL) "Invalid PE import descriptor extent"
        let! _, importAt = mapped importRva importSize
        let imports = ResizeArray<string>()
        let loaderWrites = ResizeArray<uint64 * uint64>()
        let mutable ended = false
        for ordinal in 0 .. int(importSize / 20UL) - 1 do
            let at = importAt + ordinal * 20
            let! d0 = number at 8
            let! d1 = number (at + 8) 8
            let! d2 = number (at + 16) 4
            if d0 = 0UL && d1 = 0UL && d2 = 0UL then ended <- true
            else
                do! require (not ended && ordinal = 0) "PE profile requires exactly one import descriptor"
                let! timeStamp = number (at + 4) 4
                let! forwarder = number (at + 8) 4
                do! require (timeStamp = 0UL && forwarder = 0UL) "Bound or forwarded PE import descriptor"
                let! dllNameRva = number (at + 12) 4
                let! dllName = ascii dllNameRva
                do! require (dllName = "KERNEL32.dll") "PE profile requires explicit KERNEL32.dll imports"
                let! lookup = number at 4
                let! iat = number (at + 16) 4
                let! iatRva, iatSize = directory 12
                let maxIatSize = min 4096UL (uint64 (max 1 (allowedImports.Count + 1)) * 8UL)
                do! require (lookup <> 0UL && iat = iatRva && iatSize >= 16UL && iatSize <= maxIatSize && iatSize % 8UL = 0UL) "Invalid PE import address table"
                let! _, lookupAt = mapped lookup iatSize
                metadataExtents.Add(lookup,iatSize)
                let! iatSection, iatAt = mapped iat iatSize
                loaderWrites.Add(iat, iatSize)
                do! require (iatSection.Characteristics &&& 0x20000000UL = 0UL) "Executable PE import address table"
                for index in 0 .. int(iatSize / 8UL) - 1 do
                    let! value = number (lookupAt + index * 8) 8
                    let! iatVal = number (iatAt + index * 8) 8
                    do! require (iatVal = value) "PE IAT differs from its unbound lookup table"
                    if index = int(iatSize / 8UL) - 1 then do! require (value = 0UL) "Unterminated PE import table"
                    else
                        do! require (value > 0UL && value < 0x80000000UL) "PE ordinal or invalid import"
                        let! _ = mapped value 2UL
                        metadataExtents.Add(value,2UL)
                        let! name = ascii (value + 2UL)
                        do! require (allowedImports.Contains name) "Unsupported PE import"
                        imports.Add name
        do! require (ended && imports.Contains "ExitProcess" && (Seq.distinct imports |> Seq.length) = imports.Count) "Missing, duplicate or unterminated PE imports"
        let! relocRva, relocSize = directory 5
        if relocSize > 0UL then
            let! _, relocAt = mapped relocRva relocSize
            let mutable used = 0
            while used < int relocSize do
                do! require (int relocSize - used >= 8) "Truncated PE relocation block"
                let! page = number (relocAt + used) 4
                let! sizeRaw = number (relocAt + used + 4) 4
                let! size = index sizeRaw
                do! require (page % 4096UL = 0UL && size >= 8 && size % 4 = 0 && size <= int relocSize - used) "Invalid PE relocation block"
                for index in 0 .. (size - 8) / 2 - 1 do
                    let! item = number (relocAt + used + 8 + index * 2) 2
                    do! require (item = 0UL || item >>> 12 = 10UL) "Unsupported PE relocation kind"
                    if item <> 0UL then
                        let address = page + (item &&& 4095UL)
                        let! _ = mapped address 8UL
                        loaderWrites.Add(address, 8UL)
                used <- used + size
        for address, size in loaderWrites do
            do! require (metadataExtents |> Seq.forall (fun (start,length) -> address+size <= start || start+length <= address))
                    "PE loader write overlaps validated metadata"
        return { Sha256 = SHA256.HashData bytes |> Convert.ToHexString; Machine = machine; ImageBase = imageBase
                 ImageSize = imageSize; Entry = entry; Sections = sections; Imports = List.ofSeq imports; LoaderWrites = List.ofSeq loaderWrites }
    }
    |> Result.mapError (fun msg -> "Artifact PE extraction: " + msg)

let observe (path: string) : Result<Image, string> =
    observeWithAllowedImports (Set.ofList ["ExitProcess"; "GetStdHandle"; "WriteFile"]) path

let proof (image: Image) : Result<string * string list, string> =
    result {
        let text = StringBuilder()
        let names = ResizeArray<string>()
        let prove name proposition =
            names.Add name
            text.AppendLine(sprintf "Lemma %s : %s. Proof. vm_compute; intuition congruence. Qed." name proposition) |> ignore
        prove "pe_amd64" (sprintf "%d = 34404" image.Machine)
        prove "pe_entry_within_image" (sprintf "0 < %d /\\ %d < %d" image.Entry image.Entry image.ImageSize)
        let! entrySection =
            match image.Sections |> List.tryFind (fun section -> section.Rva <= image.Entry && image.Entry < section.Rva + section.VirtualSize) with
            | Some section -> Ok section
            | None -> Error "Artifact PE extraction: PE entry is not within a section"
        prove "pe_entry_executable"
            (sprintf "%d <= %d /\\ %d < %d + %d /\\ Z.land %d 2684354560 = 536870912" entrySection.Rva image.Entry image.Entry entrySection.Rva entrySection.VirtualSize entrySection.Characteristics)
        for ordinal, section in List.indexed image.Sections do
            prove (sprintf "pe_section_%d_permissions" ordinal)
                (sprintf "Z.land %d 1073741824 <> 0 /\\ Z.land %d 2684354560 <> 2684354560" section.Characteristics section.Characteristics)
            prove (sprintf "pe_section_%d_image_extent" ordinal)
                (sprintf "%d + %d <= %d" section.Rva (max section.VirtualSize (uint64 section.Bytes.Length)) image.ImageSize)
        for name in names do text.AppendLine("Print Assumptions " + name + ".") |> ignore
        return text.ToString(), List.ofSeq names
    }
