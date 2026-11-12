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

let private require condition message = if not condition then invalidOp message

/// Bounded PE32+ extraction for the explicit CRT-free AMD64 console profile.
/// RVAs are image-relative; loader relocation and imported implementation remain assumptions.
let observe (path: string) : Result<Image, string> =
    try
        require (FileInfo(path).Length <= 16777216L) "PE exceeds the admitted sixteen-MiB image budget"
        let bytes = File.ReadAllBytes path
        let bounds at count = require (at >= 0 && count >= 0 && at <= bytes.Length - count) "Truncated PE artifact"
        let number at count =
            bounds at count
            let mutable value = 0UL
            for i in 0 .. count - 1 do value <- value ||| (uint64 bytes[at + i] <<< (8 * i))
            value
        let index value = require (value <= uint64 Int32.MaxValue) "PE exceeds bounded observer"; int value
        bounds 0 64
        require (number 0 2 = 0x5a4dUL) "Missing PE DOS signature"
        let pe = number 0x3c 4 |> index
        bounds pe 24
        require (pe >= 64 && number pe 4 = 0x4550UL) "Missing PE signature"
        let machine = number (pe + 4) 2
        let count = number (pe + 6) 2 |> index
        let optionalSize = number (pe + 20) 2 |> index
        let characteristics = number (pe + 22) 2
        require (machine = 0x8664UL && count > 0 && count <= 96) "PE proof requires AMD64 with a bounded section table"
        require (characteristics &&& 0x2002UL = 2UL) "PE proof requires an executable, not a DLL"
        require (number (pe + 12) 4 = 0UL && number (pe + 16) 4 = 0UL) "COFF debug symbols are outside this PE profile"
        let optional = pe + 24
        bounds optional optionalSize
        require (optionalSize = 240 && number optional 2 = 0x20bUL && number (optional + 108) 4 = 16UL) "PE proof requires the PE32+ optional header"
        require (number (optional + 68) 2 = 3UL) "PE proof requires the console subsystem"
        let entry = number (optional + 16) 4
        let imageBase = number (optional + 24) 8
        let sectionAlignment, fileAlignment = number (optional + 32) 4, number (optional + 36) 4
        require (sectionAlignment = 4096UL && fileAlignment = 512UL && imageBase % 65536UL = 0UL) "Unsupported PE image alignment"
        let imageSize, headers = number (optional + 56) 4, number (optional + 60) 4
        let table = optional + optionalSize
        bounds table (count * 40)
        require (headers >= uint64(table + count * 40) && headers % fileAlignment = 0UL && headers <= uint64 bytes.Length) "Invalid PE header extent"
        require (imageSize > headers && imageSize < 2147483648UL && imageSize % sectionAlignment = 0UL) "Invalid PE image extent"
        let sections =
            [ for ordinal in 0 .. count - 1 do
                let at = table + ordinal * 40
                let nameBytes = bytes[at .. at + 7] |> Array.takeWhile ((<>) 0uy)
                require (nameBytes.Length > 0 && nameBytes |> Array.forall (fun b -> b >= 32uy && b < 127uy)) "Invalid PE section name"
                let size, rva = number (at + 8) 4, number (at + 12) 4
                let rawSize, offset = number (at + 16) 4 |> index, number (at + 20) 4 |> index
                let flags = number (at + 36) 4
                require (size > 0UL && rawSize <= 1048576) "PE section exceeds the admitted one-MiB byte-accounting budget"
                require (rva >= ((headers + sectionAlignment - 1UL) / sectionAlignment) * sectionAlignment && rva % sectionAlignment = 0UL && rva + max size (uint64 rawSize) <= imageSize) "Invalid PE virtual section extent"
                require (flags &&& 0x40000000UL <> 0UL && flags &&& 0xa0000000UL <> 0xa0000000UL) "PE section is unreadable or writable executable"
                require (number (at + 24) 4 = 0UL && number (at + 28) 4 = 0UL && number (at + 32) 4 = 0UL) "PE image contains object-file relocation metadata"
                require (rawSize > 0 && offset >= int headers && uint64 offset % fileAlignment = 0UL && uint64 rawSize % fileAlignment = 0UL) "PE profile requires aligned file-backed sections"
                bounds offset rawSize
                yield { Name = Encoding.ASCII.GetString nameBytes; Rva = rva; VirtualSize = size; Offset = offset
                        Bytes = bytes[offset .. offset + rawSize - 1] |> Array.toList; Characteristics = flags } ]
        require ((sections |> List.map _.Name |> List.distinct |> List.length) = count) "Duplicate PE section names"
        for ordinal, left in List.indexed sections do
            for right in List.skip (ordinal + 1) sections do
                require (left.Rva + max left.VirtualSize (uint64 left.Bytes.Length) <= right.Rva || right.Rva + max right.VirtualSize (uint64 right.Bytes.Length) <= left.Rva) "Overlapping PE virtual sections"
                require (left.Offset + left.Bytes.Length <= right.Offset || right.Offset + right.Bytes.Length <= left.Offset) "Overlapping PE file sections"
        let mapped rva size =
            let matches = sections |> List.filter (fun s -> rva >= s.Rva && rva + size >= rva && rva + size <= s.Rva + min s.VirtualSize (uint64 s.Bytes.Length))
            match matches with
            | [section] -> section, section.Offset + int(rva - section.Rva)
            | _ -> invalidOp "PE RVA has no unique file-backed virtual correspondence"
        let entrySection, _ = mapped entry 1UL
        require (entrySection.Characteristics &&& 0xa0000000UL = 0x20000000UL) "PE entry is not in non-writable executable storage"
        let directory ordinal = number (optional + 112 + ordinal * 8) 4, number (optional + 116 + ordinal * 8) 4
        let metadataExtents = ResizeArray<uint64 * uint64>()
        for ordinal in 0 .. 15 do
            let rva, size = directory ordinal
            require ((rva = 0UL) = (size = 0UL)) "Incomplete PE directory extent"
            if size > 0UL then
                require (List.contains ordinal [1; 3; 5; 12]) "Unsupported PE loader directory (including TLS, delay imports or CLR)"
                mapped rva size |> ignore
                if ordinal <> 12 then metadataExtents.Add(rva,size)
        let exceptionRva, exceptionSize = directory 3
        if exceptionSize > 0UL then
            require (exceptionRva % 4UL = 0UL && exceptionSize % 12UL = 0UL) "Invalid PE runtime-function table"
            let _, table = mapped exceptionRva exceptionSize
            let mutable previousEnd = 0UL
            for ordinal in 0 .. int(exceptionSize / 12UL) - 1 do
                let record = table + ordinal * 12
                let first, last, unwind = number record 4, number (record + 4) 4, number (record + 8) 4
                require (first >= previousEnd && last > first && unwind % 4UL = 0UL) "Invalid PE runtime-function range"
                let code, _ = mapped first (last - first)
                require (code.Characteristics &&& 0xa0000000UL = 0x20000000UL) "PE unwind range is not executable"
                let metadata, at = mapped unwind 4UL
                require (metadata.Characteristics &&& 0xa0000000UL = 0UL) "PE unwind metadata must be read-only data"
                require (number at 1 = 1UL && number (at + 3) 1 = 0UL) "Unsupported PE unwind version, handler, chain or frame register"
                let prolog, count = number (at + 1) 1, number (at + 2) 1
                require (prolog <= last - first) "PE unwind prolog exceeds its function"
                let unwindSize = 4UL + ((count + 1UL) / 2UL) * 4UL
                mapped unwind unwindSize |> ignore
                metadataExtents.Add(unwind,unwindSize)
                let mutable previousOffset = prolog + 1UL
                for slot in 0 .. int count - 1 do
                    let offset, operation = number (at + 4 + slot * 2) 1, number (at + 5 + slot * 2) 1
                    require (offset > 0UL && offset < previousOffset) "Invalid PE unwind operation order"
                    // The scalar profile admits only register pushes and small stack allocations.
                    let kind, info = operation &&& 15UL, operation >>> 4
                    require (kind = 2UL || (kind = 0UL && List.contains info [3UL; 5UL; 6UL; 7UL; 12UL; 13UL; 14UL; 15UL]))
                        "Unsupported PE unwind operation"
                    previousOffset <- offset
                previousEnd <- last
        let ascii rva =
            let section, offset = mapped rva 1UL
            let remaining = int(min section.VirtualSize (uint64 section.Bytes.Length) - (rva - section.Rva))
            let mutable length = 0
            while length < min remaining 256 && bytes[offset + length] <> 0uy do
                require (bytes[offset + length] >= 32uy && bytes[offset + length] < 127uy) "Non-ASCII PE import name"
                length <- length + 1
            require (length > 0 && length < min remaining 256) "Unterminated PE import name"
            metadataExtents.Add(rva,uint64 length+1UL)
            Encoding.ASCII.GetString(bytes, offset, length)
        let importRva, importSize = directory 1
        require (importSize >= 40UL && importSize <= 4096UL && importSize % 20UL = 0UL) "Invalid PE import descriptor extent"
        let _, importAt = mapped importRva importSize
        let imports = ResizeArray<string>()
        let loaderWrites = ResizeArray<uint64 * uint64>()
        let mutable ended = false
        for ordinal in 0 .. int(importSize / 20UL) - 1 do
            let at = importAt + ordinal * 20
            if number at 8 = 0UL && number (at + 8) 8 = 0UL && number (at + 16) 4 = 0UL then ended <- true
            else
                require (not ended && ordinal = 0) "PE profile requires exactly one import descriptor"
                require (number (at + 4) 4 = 0UL && number (at + 8) 4 = 0UL) "Bound or forwarded PE import descriptor"
                require (ascii (number (at + 12) 4) = "KERNEL32.dll") "PE profile requires explicit KERNEL32.dll imports"
                let lookup, iat = number at 4, number (at + 16) 4
                let iatRva, iatSize = directory 12
                require (lookup <> 0UL && iat = iatRva && iatSize >= 16UL && iatSize <= 32UL && iatSize % 8UL = 0UL) "Invalid PE import address table"
                let _, lookupAt = mapped lookup iatSize
                metadataExtents.Add(lookup,iatSize)
                let iatSection, iatAt = mapped iat iatSize
                loaderWrites.Add(iat, iatSize)
                require (iatSection.Characteristics &&& 0x20000000UL = 0UL) "Executable PE import address table"
                for index in 0 .. int(iatSize / 8UL) - 1 do
                    let value = number (lookupAt + index * 8) 8
                    require (number (iatAt + index * 8) 8 = value) "PE IAT differs from its unbound lookup table"
                    if index = int(iatSize / 8UL) - 1 then require (value = 0UL) "Unterminated PE import table"
                    else
                        require (value > 0UL && value < 0x80000000UL) "PE ordinal or invalid import"
                        mapped value 2UL |> ignore
                        metadataExtents.Add(value,2UL)
                        let name = ascii (value + 2UL)
                        require (List.contains name ["ExitProcess"; "GetStdHandle"; "WriteFile"]) "Unsupported PE import"
                        imports.Add name
        require (ended && imports.Contains "ExitProcess" && (Seq.distinct imports |> Seq.length) = imports.Count) "Missing, duplicate or unterminated PE imports"
        let relocRva, relocSize = directory 5
        if relocSize > 0UL then
            let _, relocAt = mapped relocRva relocSize
            let mutable used = 0
            while used < int relocSize do
                require (int relocSize - used >= 8) "Truncated PE relocation block"
                let page, size = number (relocAt + used) 4, number (relocAt + used + 4) 4 |> index
                require (page % 4096UL = 0UL && size >= 8 && size % 4 = 0 && size <= int relocSize - used) "Invalid PE relocation block"
                for index in 0 .. (size - 8) / 2 - 1 do
                    let item = number (relocAt + used + 8 + index * 2) 2
                    require (item = 0UL || item >>> 12 = 10UL) "Unsupported PE relocation kind"
                    if item <> 0UL then
                        let address = page + (item &&& 4095UL)
                        mapped address 8UL |> ignore
                        loaderWrites.Add(address, 8UL)
                used <- used + size
        for address, size in loaderWrites do
            require (metadataExtents |> Seq.forall (fun (start,length) -> address+size <= start || start+length <= address))
                "PE loader write overlaps validated metadata"
        Ok { Sha256 = SHA256.HashData bytes |> Convert.ToHexString; Machine = machine; ImageBase = imageBase
             ImageSize = imageSize; Entry = entry; Sections = sections; Imports = List.ofSeq imports; LoaderWrites = List.ofSeq loaderWrites }
    with error -> Error("Artifact PE extraction: " + error.Message)

let proof (image: Image) =
    let text = StringBuilder()
    let names = ResizeArray<string>()
    let prove name proposition =
        names.Add name
        text.AppendLine(sprintf "Lemma %s : %s. Proof. vm_compute; intuition congruence. Qed." name proposition) |> ignore
    prove "pe_amd64" (sprintf "%d = 34404" image.Machine)
    prove "pe_entry_within_image" (sprintf "0 < %d /\\ %d < %d" image.Entry image.Entry image.ImageSize)
    let entrySection = image.Sections |> List.find (fun section -> section.Rva <= image.Entry && image.Entry < section.Rva + section.VirtualSize)
    prove "pe_entry_executable"
        (sprintf "%d <= %d /\\ %d < %d + %d /\\ Z.land %d 2684354560 = 536870912" entrySection.Rva image.Entry image.Entry entrySection.Rva entrySection.VirtualSize entrySection.Characteristics)
    for ordinal, section in List.indexed image.Sections do
        prove (sprintf "pe_section_%d_permissions" ordinal)
            (sprintf "Z.land %d 1073741824 <> 0 /\\ Z.land %d 2684354560 <> 2684354560" section.Characteristics section.Characteristics)
        prove (sprintf "pe_section_%d_image_extent" ordinal)
            (sprintf "%d + %d <= %d" section.Rva (max section.VirtualSize (uint64 section.Bytes.Length)) image.ImageSize)
    for name in names do text.AppendLine("Print Assumptions " + name + ".") |> ignore
    text.ToString(), List.ofSeq names
