#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MLIR_PATH="${SCRIPT_DIR}/clef.mlir.gz"
OUT_EXE="${REPO_ROOT}/.artifacts/clef"
LLVM_DIR="${LLVM_DIR:-}"
MLIR_DIR="${MLIR_DIR:-}"
OPT_LEVEL=0
CPU=""
TRIPLE=""
SKIP_HASH_CHECK=0
DOGFOOD=0
INSTALL=0
KEEP_TEMPS=0

usage() {
    cat <<'EOF'
Usage: ./artifacts/compile-mlir.sh [options]

Compiles portable Clef compiler MLIR (clef.mlir.gz or .mlir) into a native Clef
executable using a user-provided LLVM/MLIR installation (zero Clang driver).

Options:
  --mlir <path>         Input .mlir or .mlir.gz (default: artifacts/clef.mlir.gz)
  -o, --out <path>      Output native executable (default: .artifacts/clef)
  --llvm-dir <dir>      Directory (or prefix) containing llc and ld.lld / ld64.lld
  --mlir-dir <dir>      Directory (or prefix) containing mlir-opt and mlir-translate
  -O <0|1|2|3>          LLVM codegen opt level (default: 0)
  --cpu <cpu>           Target CPU (default: x86-64-v3 on x86_64, generic on arm64)
  --triple <triple>     Override LLVM target triple
  --skip-hash-check     Skip clef.mlir.sha256 verification
  --dogfood             Verify & self-compile Composer.fidproj with the built binary
  --install             Install clef, clefx, clef-lsp + Clef.Core to ~/.local
  --keep-temps          Keep intermediate .mlir/.ll/.o files
  -h, --help            Show this help
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --mlir) shift; MLIR_PATH="$1" ;;
        -o|--out) shift; OUT_EXE="$1" ;;
        --llvm-dir) shift; LLVM_DIR="$1" ;;
        --mlir-dir) shift; MLIR_DIR="$1" ;;
        -O|--opt-level) shift; OPT_LEVEL="$1" ;;
        --cpu) shift; CPU="$1" ;;
        --triple) shift; TRIPLE="$1" ;;
        --skip-hash-check) SKIP_HASH_CHECK=1 ;;
        --dogfood) DOGFOOD=1 ;;
        --install) INSTALL=1 ;;
        --keep-temps) KEEP_TEMPS=1 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

if [ -z "$TRIPLE" ]; then
    case "${OS_NAME}:${ARCH_NAME}" in
        Linux:x86_64)         TRIPLE="x86_64-unknown-linux-gnu" ;;
        Linux:aarch64|Linux:arm64) TRIPLE="aarch64-unknown-linux-gnu" ;;
        Darwin:arm64|Darwin:aarch64) TRIPLE="arm64-apple-darwin" ;;
        Darwin:x86_64)        TRIPLE="x86_64-apple-darwin" ;;
        *) echo "Unsupported host ${OS_NAME}/${ARCH_NAME}; pass --triple explicitly." >&2; exit 1 ;;
    esac
fi

if [ -z "$CPU" ]; then
    case "$ARCH_NAME" in
        x86_64|amd64) CPU="x86-64-v3" ;;
        *) CPU="generic" ;;
    esac
fi

find_tool() {
    local tool="$1"
    local pref1="$2"
    local pref2="$3"
    local d cand
    for d in "$pref1" "$pref2"; do
        [ -n "$d" ] || continue
        for cand in "${d}/${tool}" "${d}/bin/${tool}"; do
            if [ -x "$cand" ]; then echo "$cand"; return 0; fi
        done
    done
    if command -v "$tool" >/dev/null 2>&1; then
        command -v "$tool"
        return 0
    fi
    # Check standard system LLVM locations (highest version first)
    for d in /usr/lib/llvm-*/bin /opt/homebrew/opt/llvm/bin /usr/local/opt/llvm/bin; do
        [ -d "$d" ] || continue
        echo "$d"
    done | sort -Vr | while read -r bindir; do
        if [ -x "${bindir}/${tool}" ]; then
            echo "${bindir}/${tool}"
            exit 0
        fi
    done | head -n 1
}

find_tool_checked() {
    local res
    res="$(find_tool "$1" "$2" "$3" || true)"
    if [ -n "$res" ] && [ -x "$res" ]; then
        echo "$res"
        return 0
    fi
    # Fallback to version-suffixed binaries on PATH (e.g., mlir-opt-22, llc-21)
    local v
    for v in 24 23 22 21 20 19 18; do
        if command -v "${1}-${v}" >/dev/null 2>&1; then
            command -v "${1}-${v}"
            return 0
        fi
    done
    return 1
}

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

verify_mlir_hash() {
    local in_file="$1"
    local raw_file="$2"
    local sha_file
    sha_file="$(dirname "$in_file")/clef.mlir.sha256"
    [ -f "$sha_file" ] || return 0
    local leaf
    leaf="$(basename "$in_file")"
    local exp_gz exp_raw
    exp_gz="$(awk -v f="$leaf" '$2 == f {print tolower($1)}' "$sha_file" | head -n 1)"
    exp_raw="$(awk '$2 == "clef.mlir" {print tolower($1)}' "$sha_file" | head -n 1)"
    if [ -n "$exp_gz" ]; then
        local act_gz
        act_gz="$(sha256_file "$in_file" | tr '[:upper:]' '[:lower:]')"
        if [ "$act_gz" != "$exp_gz" ]; then
            echo "SHA-256 mismatch for ${leaf}! expected=${exp_gz} actual=${act_gz}" >&2
            exit 1
        fi
    fi
    if [ -n "$exp_raw" ]; then
        local act_raw
        act_raw="$(sha256_file "$raw_file" | tr '[:upper:]' '[:lower:]')"
        if [ "$act_raw" != "$exp_raw" ]; then
            echo "SHA-256 mismatch for decompressed clef.mlir! expected=${exp_raw} actual=${act_raw}" >&2
            exit 1
        fi
        echo "Verified MLIR SHA-256: ${act_raw:0:16}..."
    fi
}

patch_llvm_ir_posix() {
    local in_ll="$1"
    local out_ll="$2"
    local triple="$3"
    local is_arm64=0
    case "$ARCH_NAME" in
        aarch64|arm64) is_arm64=1 ;;
    esac
    local has_write=0
    if grep -q '^declare i64 @write(i32, i64, i64)$' "$in_ll"; then
        has_write=1
    fi

    # VM arena host constants: Linux matches LlvmLowering.clef isWin = false
    # (MAP_PRIVATE|MAP_ANONYMOUS = 34, MADV_DONTNEED = 4); macOS uses
    # MAP_PRIVATE|MAP_ANON = 4098 and MADV_FREE = 5.
    local vm_map_flags=34
    local vm_madv=4
    if [ "$OS_NAME" = "Darwin" ]; then
        vm_map_flags=4098
        vm_madv=5
    fi

    awk -v triple="$triple" -v is_arm64="$is_arm64" -v has_write="$has_write" -v vm_map_flags="$vm_map_flags" -v vm_madv="$vm_madv" '
    function vm_decl_once(k) {
        if (!(k in vm_seen)) { print vm_decl_line[k]; vm_seen[k] = 1 }
    }
    function vm_empty_once() {
        if (!(6 in vm_seen)) { print "@__clef_vm_empty = internal global i64 0, align 8"; vm_seen[6] = 1 }
    }
    function vm_range_guard() {
        print "entry:"
        print "  %offNeg = icmp slt i64 %elemOff, 0"
        print "  %cntNonPos = icmp sle i64 %elemCnt, 0"
        print "  %room = sub i64 %sz, %elemOff"
        print "  %tooLong = icmp sgt i64 %elemCnt, %room"
        print "  %nullBase = icmp eq ptr %aligned, null"
        print "  %bad0 = or i1 %offNeg, %cntNonPos"
        print "  %bad1 = or i1 %bad0, %tooLong"
        print "  %bad = or i1 %bad1, %nullBase"
        print "  br i1 %bad, label %reject, label %go"
        print "reject:"
        print "  ret i32 0"
        print "go:"
        print "  %idx = add i64 %off, %elemOff"
        print "  %p = getelementptr i64, ptr %aligned, i64 %idx"
        print "  %bytes = mul i64 %elemCnt, 8"
    }
    BEGIN {
        print "target triple = \"" triple "\""
        if (has_write == 0) {
            print "declare i64 @write(i32, i64, i64)"
        }
        vm_decl_line[0] = "declare ptr @VirtualAlloc(ptr, i64, i32, i32)"
        vm_decl_line[1] = "declare i32 @VirtualFree(ptr, i64, i32)"
        vm_decl_line[2] = "declare ptr @mmap(ptr, i64, i32, i32, i32, i64)"
        vm_decl_line[3] = "declare i32 @mprotect(ptr, i64, i32)"
        vm_decl_line[4] = "declare i32 @madvise(ptr, i64, i32)"
        vm_decl_line[5] = "declare i32 @munmap(ptr, i64)"
        for (k = 0; k < 6; k++) vm_decl_kind[vm_decl_line[k]] = k
    }
    # The parallel proof worklist uses strided<[1], offset: ?> atomic cells.
    /^(declare | +[^"@;]*call )/ { sub(/@__composer_posix_/, "@") }
    $0 == "declare i64 @__clef_atomic_xchg_acqrel_at_i64(ptr, ptr, i64, i64, i64, i64, i64)" {
        print "define internal i64 @__clef_atomic_xchg_acqrel_at_i64(ptr %a, ptr %p, i64 %off, i64 %sz, i64 %st, i64 %idx, i64 %v) alwaysinline {"
        print "  %eff = add i64 %off, %idx"
        print "  %ep = getelementptr i64, ptr %p, i64 %eff"
        print "  %old = atomicrmw xchg ptr %ep, i64 %v acq_rel, align 8"
        print "  ret i64 %old"
        print "}"
        next
    }
    $0 == "declare void @__clef_atomic_store_release_at_i64(ptr, ptr, i64, i64, i64, i64, i64)" {
        print "define internal void @__clef_atomic_store_release_at_i64(ptr %a, ptr %p, i64 %off, i64 %sz, i64 %st, i64 %idx, i64 %v) alwaysinline {"
        print "  %eff = add i64 %off, %idx"
        print "  %ep = getelementptr i64, ptr %p, i64 %eff"
        print "  store atomic i64 %v, ptr %ep release, align 8"
        print "  ret void"
        print "}"
        next
    }
    $0 == "declare { ptr, ptr, i64, [1 x i64], [1 x i64] } @__clef_vm_reserve_i64(i64)" {
        vm_empty_once()
        vm_decl_once(2)
        print "define { ptr, ptr, i64, [1 x i64], [1 x i64] } @__clef_vm_reserve_i64(i64 %elemLen) {"
        print "entry:"
        print "  %bytes = mul i64 %elemLen, 8"
        print "  %nonPos = icmp sle i64 %elemLen, 0"
        print "  br i1 %nonPos, label %empty, label %doReserve"
        print "doReserve:"
        print "  %p = call ptr @mmap(ptr null, i64 %bytes, i32 0, i32 " vm_map_flags ", i32 -1, i64 0)"
        print "  %a = ptrtoint ptr %p to i64"
        print "  %isMapFailed = icmp eq i64 %a, -1"
        print "  %isNull = icmp eq i64 %a, 0"
        print "  %failed = or i1 %isMapFailed, %isNull"
        print "  br i1 %failed, label %empty, label %ok"
        print "ok:"
        print "  %v0 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } poison, ptr %p, 0"
        print "  %v1 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %v0, ptr %p, 1"
        print "  %v2 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %v1, i64 0, 2"
        print "  %v3 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %v2, i64 %elemLen, 3, 0"
        print "  %v4 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %v3, i64 1, 4, 0"
        print "  ret { ptr, ptr, i64, [1 x i64], [1 x i64] } %v4"
        print "empty:"
        print "  ret { ptr, ptr, i64, [1 x i64], [1 x i64] } { ptr @__clef_vm_empty, ptr @__clef_vm_empty, i64 0, [1 x i64] [i64 0], [1 x i64] [i64 1] }"
        print "}"
        next
    }
    $0 == "declare i32 @__clef_vm_commit_i64(ptr, ptr, i64, i64, i64, i64, i64)" {
        vm_empty_once()
        vm_decl_once(3)
        print "define i32 @__clef_vm_commit_i64(ptr %alloc, ptr %aligned, i64 %off, i64 %sz, i64 %stride, i64 %elemOff, i64 %elemCnt) {"
        vm_range_guard()
        print "  %rc = call i32 @mprotect(ptr %p, i64 %bytes, i32 3)"
        print "  %ok = icmp eq i32 %rc, 0"
        print "  %r = zext i1 %ok to i32"
        print "  ret i32 %r"
        print "}"
        next
    }
    $0 == "declare i32 @__clef_vm_decommit_i64(ptr, ptr, i64, i64, i64, i64, i64)" {
        vm_empty_once()
        vm_decl_once(4)
        vm_decl_once(3)
        print "define i32 @__clef_vm_decommit_i64(ptr %alloc, ptr %aligned, i64 %off, i64 %sz, i64 %stride, i64 %elemOff, i64 %elemCnt) {"
        vm_range_guard()
        print "  %rcA = call i32 @madvise(ptr %p, i64 %bytes, i32 " vm_madv ")"
        print "  %rcP = call i32 @mprotect(ptr %p, i64 %bytes, i32 0)"
        print "  %okA = icmp eq i32 %rcA, 0"
        print "  %okP = icmp eq i32 %rcP, 0"
        print "  %ok = and i1 %okA, %okP"
        print "  %r = zext i1 %ok to i32"
        print "  ret i32 %r"
        print "}"
        next
    }
    $0 == "declare i32 @__clef_vm_release_i64(ptr, ptr, i64, i64, i64)" {
        vm_empty_once()
        vm_decl_once(5)
        print "define i32 @__clef_vm_release_i64(ptr %alloc, ptr %aligned, i64 %off, i64 %sz, i64 %stride) {"
        print "entry:"
        print "  %szNonPos = icmp sle i64 %sz, 0"
        print "  %allocNull = icmp eq ptr %alloc, null"
        print "  %isEmpty = icmp eq ptr %alloc, @__clef_vm_empty"
        print "  %skip0 = or i1 %szNonPos, %allocNull"
        print "  %skip = or i1 %skip0, %isEmpty"
        print "  br i1 %skip, label %noop, label %doRelease"
        print "noop:"
        print "  ret i32 1"
        print "doRelease:"
        print "  %bytes = mul i64 %sz, 8"
        print "  %rc = call i32 @munmap(ptr %alloc, i64 %bytes)"
        print "  %ok = icmp eq i32 %rc, 0"
        print "  %r = zext i1 %ok to i32"
        print "  ret i32 %r"
        print "}"
        next
    }
    ($0 in vm_decl_kind) {
        vm_decl_once(vm_decl_kind[$0])
        next
    }
    $0 == "declare i32 @__phg_write_stdout(ptr, ptr, i64, i64, i64, i64)" {
        print "define i32 @__phg_write_stdout(ptr %alloc, ptr %aligned, i64 %off, i64 %sz, i64 %stride, i64 %len) {"
        print "  %p = getelementptr i8, ptr %aligned, i64 %off"
        print "  %pi = ptrtoint ptr %p to i64"
        print "  %ret = call i64 @write(i32 1, i64 %pi, i64 %len)"
        print "  %r32 = trunc i64 %ret to i32"
        print "  ret i32 %r32"
        print "}"
        next
    }
    $0 == "declare i32 @__phg_write_stderr(ptr, ptr, i64, i64, i64, i64)" {
        print "define i32 @__phg_write_stderr(ptr %alloc, ptr %aligned, i64 %off, i64 %sz, i64 %stride, i64 %len) {"
        print "  %p = getelementptr i8, ptr %aligned, i64 %off"
        print "  %pi = ptrtoint ptr %p to i64"
        print "  %ret = call i64 @write(i32 2, i64 %pi, i64 %len)"
        print "  %r32 = trunc i64 %ret to i32"
        print "  ret i32 %r32"
        print "}"
        next
    }
    $0 == "declare { ptr, ptr, i64, [1 x i64], [1 x i64] } @__phg_c_argv_at(i64, i64)" {
        print "define { ptr, ptr, i64, [1 x i64], [1 x i64] } @__phg_c_argv_at(i64 %argvAddr, i64 %idx) {"
        print "entry:"
        print "  %argvPtr = inttoptr i64 %argvAddr to ptr"
        print "  %slot = getelementptr ptr, ptr %argvPtr, i64 %idx"
        print "  %cstr = load ptr, ptr %slot, align 8"
        print "  %isNull = icmp eq ptr %cstr, null"
        print "  br i1 %isNull, label %empty, label %scan"
        print "empty:"
        print "  %e0 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } poison, ptr null, 0"
        print "  %e1 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %e0, ptr null, 1"
        print "  %e2 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %e1, i64 0, 2"
        print "  %e3 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %e2, i64 0, 3, 0"
        print "  %e4 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %e3, i64 1, 4, 0"
        print "  ret { ptr, ptr, i64, [1 x i64], [1 x i64] } %e4"
        print "scan:"
        print "  %len = phi i64 [ 0, %entry ], [ %lenNext, %scanCont ]"
        print "  %cp = getelementptr i8, ptr %cstr, i64 %len"
        print "  %ch = load i8, ptr %cp, align 1"
        print "  %done = icmp eq i8 %ch, 0"
        print "  br i1 %done, label %retBlk, label %scanCont"
        print "scanCont:"
        print "  %lenNext = add i64 %len, 1"
        print "  br label %scan"
        print "retBlk:"
        print "  %s0 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } poison, ptr %cstr, 0"
        print "  %s1 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %s0, ptr %cstr, 1"
        print "  %s2 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %s1, i64 0, 2"
        print "  %s3 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %s2, i64 %len, 3, 0"
        print "  %s4 = insertvalue { ptr, ptr, i64, [1 x i64], [1 x i64] } %s3, i64 1, 4, 0"
        print "  ret { ptr, ptr, i64, [1 x i64], [1 x i64] } %s4"
        print "}"
        next
    }
    $0 == "declare i64 @__phg_cstr_try_zero_copy(ptr, ptr, i64, i64, i64)" {
        print "define i64 @__phg_cstr_try_zero_copy(ptr %alloc, ptr %aligned, i64 %off, i64 %len, i64 %stride) {"
        print "entry:"
        print "  ret i64 0"
        print "}"
        next
    }
    $0 == "declare void @__phg_explicit_bzero_bytes(ptr, ptr, i64, i64, i64, i64)" {
        print "define internal void @__phg_explicit_bzero_bytes(ptr %alloc, ptr %aligned, i64 %off, i64 %sz, i64 %stride, i64 %len) noinline nounwind {"
        print "entry:"
        print "  %empty = icmp sle i64 %len, 0"
        print "  br i1 %empty, label %done, label %prep"
        print "prep:"
        print "  %base = getelementptr i8, ptr %aligned, i64 %off"
        print "  %has8 = icmp sge i64 %len, 8"
        print "  br i1 %has8, label %wloop, label %bchk"
        print "wloop:"
        print "  %wi = phi i64 [ 0, %prep ], [ %wi_n, %wloop ]"
        print "  %wp = getelementptr i8, ptr %base, i64 %wi"
        print "  store volatile i64 0, ptr %wp, align 1"
        print "  %wi_n = add i64 %wi, 8"
        print "  %wrem = sub i64 %len, %wi_n"
        print "  %wmore = icmp sge i64 %wrem, 8"
        print "  br i1 %wmore, label %wloop, label %bchk"
        print "bchk:"
        print "  %bi0 = phi i64 [ 0, %prep ], [ %wi_n, %wloop ]"
        print "  %bmore0 = icmp slt i64 %bi0, %len"
        print "  br i1 %bmore0, label %bloop, label %done"
        print "bloop:"
        print "  %bi = phi i64 [ %bi0, %bchk ], [ %bi_n, %bloop ]"
        print "  %bp = getelementptr i8, ptr %base, i64 %bi"
        print "  store volatile i8 0, ptr %bp, align 1"
        print "  %bi_n = add i64 %bi, 1"
        print "  %bmore = icmp slt i64 %bi_n, %len"
        print "  br i1 %bmore, label %bloop, label %done"
        print "done:"
        print "  ret void"
        print "}"
        next
    }
    $0 == "declare void @__phg_c_free(i64)" {
        if (!seen_free) { print "declare void @free(ptr)"; seen_free = 1 }
        print "define internal void @__phg_c_free(i64 %p) nounwind {"
        print "  %ptr = inttoptr i64 %p to ptr"
        print "  call void @free(ptr %ptr)"
        print "  ret void"
        print "}"
        next
    }
    $0 == "declare i64 @__phg_c_free_u(i64)" {
        if (!seen_free) { print "declare void @free(ptr)"; seen_free = 1 }
        print "define internal i64 @__phg_c_free_u(i64 %p) nounwind {"
        print "  %ptr = inttoptr i64 %p to ptr"
        print "  call void @free(ptr %ptr)"
        print "  ret i64 0"
        print "}"
        next
    }
    $0 == "declare i64 @__phg_c_malloc(i64)" {
        if (!seen_malloc) { print "declare ptr @malloc(i64)"; seen_malloc = 1 }
        print "define internal i64 @__phg_c_malloc(i64 %n) nounwind {"
        print "  %ptr = call ptr @malloc(i64 %n)"
        print "  %r = ptrtoint ptr %ptr to i64"
        print "  ret i64 %r"
        print "}"
        next
    }
    $0 == "declare void @free(ptr)" {
        if (!seen_free) { print "declare void @free(ptr)"; seen_free = 1 }
        next
    }
    $0 == "declare ptr @malloc(i64)" {
        if (!seen_malloc) { print "declare ptr @malloc(i64)"; seen_malloc = 1 }
        next
    }
    $0 == "declare i32 @__clef_llvm_emit_obj(i64, i64, i64, i64, i64, i32)" {
        print "@__clef_llvmc_h = internal global ptr null, align 8"
        print "@__clef_llvmc_x86 = internal global i32 0, align 4"
        print "@__clef_llvmc_arm = internal global i32 0, align 4"
        print "@__lc_empty = private unnamed_addr constant [1 x i8] c\"\\00\""
        if (is_arm64 == 1) {
            print "@__lc_x0 = private unnamed_addr constant [32 x i8] c\"LLVMInitializeAArch64TargetInfo\\00\""
            print "@__lc_x1 = private unnamed_addr constant [28 x i8] c\"LLVMInitializeAArch64Target\\00\""
            print "@__lc_x2 = private unnamed_addr constant [30 x i8] c\"LLVMInitializeAArch64TargetMC\\00\""
            print "@__lc_x3 = private unnamed_addr constant [32 x i8] c\"LLVMInitializeAArch64AsmPrinter\\00\""
            print "@__lc_x4 = private unnamed_addr constant [31 x i8] c\"LLVMInitializeAArch64AsmParser\\00\""
        } else {
            print "@__lc_x0 = private unnamed_addr constant [28 x i8] c\"LLVMInitializeX86TargetInfo\\00\""
            print "@__lc_x1 = private unnamed_addr constant [24 x i8] c\"LLVMInitializeX86Target\\00\""
            print "@__lc_x2 = private unnamed_addr constant [26 x i8] c\"LLVMInitializeX86TargetMC\\00\""
            print "@__lc_x3 = private unnamed_addr constant [28 x i8] c\"LLVMInitializeX86AsmPrinter\\00\""
            print "@__lc_x4 = private unnamed_addr constant [27 x i8] c\"LLVMInitializeX86AsmParser\\00\""
        }
        print "@__lc_a0 = private unnamed_addr constant [28 x i8] c\"LLVMInitializeARMTargetInfo\\00\""
        print "@__lc_a1 = private unnamed_addr constant [24 x i8] c\"LLVMInitializeARMTarget\\00\""
        print "@__lc_a2 = private unnamed_addr constant [26 x i8] c\"LLVMInitializeARMTargetMC\\00\""
        print "@__lc_a3 = private unnamed_addr constant [28 x i8] c\"LLVMInitializeARMAsmPrinter\\00\""
        print "@__lc_ctx = private unnamed_addr constant [18 x i8] c\"LLVMContextCreate\\00\""
        print "@__lc_buf = private unnamed_addr constant [41 x i8] c\"LLVMCreateMemoryBufferWithContentsOfFile\\00\""
        print "@__lc_prs = private unnamed_addr constant [21 x i8] c\"LLVMParseIRInContext\\00\""
        print "@__lc_set = private unnamed_addr constant [14 x i8] c\"LLVMSetTarget\\00\""
        print "@__lc_tgt = private unnamed_addr constant [24 x i8] c\"LLVMGetTargetFromTriple\\00\""
        print "@__lc_tm  = private unnamed_addr constant [24 x i8] c\"LLVMCreateTargetMachine\\00\""
        print "@__lc_emt = private unnamed_addr constant [28 x i8] c\"LLVMTargetMachineEmitToFile\\00\""
        print "@__lc_dtm = private unnamed_addr constant [25 x i8] c\"LLVMDisposeTargetMachine\\00\""
        print "@__lc_dmd = private unnamed_addr constant [18 x i8] c\"LLVMDisposeModule\\00\""
        print "@__lc_dct = private unnamed_addr constant [19 x i8] c\"LLVMContextDispose\\00\""
        print "declare ptr @dlopen(ptr, i32)"
        print "declare ptr @dlsym(ptr, ptr)"
        print "define internal ptr @__lc_sym(ptr %h, ptr %n) {"
        print "  %p = call ptr @dlsym(ptr %h, ptr %n)"
        print "  ret ptr %p"
        print "}"
        print "define i32 @__clef_llvm_emit_obj(i64 %dllI, i64 %llI, i64 %triI, i64 %cpuI, i64 %objI, i32 %isArm) {"
        print "entry:"
        print "  %dllP = inttoptr i64 %dllI to ptr"
        print "  %llP = inttoptr i64 %llI to ptr"
        print "  %triP = inttoptr i64 %triI to ptr"
        print "  %cpuP = inttoptr i64 %cpuI to ptr"
        print "  %objP = inttoptr i64 %objI to ptr"
        print "  %h0 = load ptr, ptr @__clef_llvmc_h, align 8"
        print "  %needLoad = icmp eq ptr %h0, null"
        print "  br i1 %needLoad, label %doLoad, label %haveH"
        print "doLoad:"
        print "  %hNew = call ptr @dlopen(ptr %dllP, i32 1)"
        print "  store ptr %hNew, ptr @__clef_llvmc_h, align 8"
        print "  br label %haveH"
        print "haveH:"
        print "  %h = phi ptr [ %h0, %entry ], [ %hNew, %doLoad ]"
        print "  %hNull = icmp eq ptr %h, null"
        print "  br i1 %hNull, label %failLoad, label %probeChk"
        print "probeChk:"
        print "  %probe = icmp eq i32 %isArm, 4"
        print "  br i1 %probe, label %probeLibrary, label %initChk"
        print "probeLibrary:"
        print "  %emit = call ptr @__lc_sym(ptr %h, ptr @__lc_emt)"
        print "  %missing = icmp eq ptr %emit, null"
        print "  br i1 %missing, label %failLoad, label %probeOk"
        print "probeOk:"
        print "  ret i32 0"
        print "failLoad:"
        print "  ret i32 10"
        print "initChk:"
        print "  %wantArm = icmp ne i32 %isArm, 0"
        print "  br i1 %wantArm, label %chkArm, label %chkX86"
        print "chkX86:"
        print "  %ix = load i32, ptr @__clef_llvmc_x86, align 4"
        print "  %needX = icmp eq i32 %ix, 0"
        print "  br i1 %needX, label %doX86, label %runEmit"
        print "doX86:"
        print "  %fx0 = call ptr @__lc_sym(ptr %h, ptr @__lc_x0)"
        print "  call void %fx0()"
        print "  %fx1 = call ptr @__lc_sym(ptr %h, ptr @__lc_x1)"
        print "  call void %fx1()"
        print "  %fx2 = call ptr @__lc_sym(ptr %h, ptr @__lc_x2)"
        print "  call void %fx2()"
        print "  %fx3 = call ptr @__lc_sym(ptr %h, ptr @__lc_x3)"
        print "  call void %fx3()"
        print "  %fx4 = call ptr @__lc_sym(ptr %h, ptr @__lc_x4)"
        print "  call void %fx4()"
        print "  store i32 1, ptr @__clef_llvmc_x86, align 4"
        print "  br label %runEmit"
        print "chkArm:"
        print "  %ia = load i32, ptr @__clef_llvmc_arm, align 4"
        print "  %needA = icmp eq i32 %ia, 0"
        print "  br i1 %needA, label %doArm, label %runEmit"
        print "doArm:"
        print "  %fa0 = call ptr @__lc_sym(ptr %h, ptr @__lc_a0)"
        print "  call void %fa0()"
        print "  %fa1 = call ptr @__lc_sym(ptr %h, ptr @__lc_a1)"
        print "  call void %fa1()"
        print "  %fa2 = call ptr @__lc_sym(ptr %h, ptr @__lc_a2)"
        print "  call void %fa2()"
        print "  %fa3 = call ptr @__lc_sym(ptr %h, ptr @__lc_a3)"
        print "  call void %fa3()"
        print "  store i32 1, ptr @__clef_llvmc_arm, align 4"
        print "  br label %runEmit"
        print "runEmit:"
        print "  %fCtx = call ptr @__lc_sym(ptr %h, ptr @__lc_ctx)"
        print "  %fBuf = call ptr @__lc_sym(ptr %h, ptr @__lc_buf)"
        print "  %fPrs = call ptr @__lc_sym(ptr %h, ptr @__lc_prs)"
        print "  %fSet = call ptr @__lc_sym(ptr %h, ptr @__lc_set)"
        print "  %fTgt = call ptr @__lc_sym(ptr %h, ptr @__lc_tgt)"
        print "  %fTm  = call ptr @__lc_sym(ptr %h, ptr @__lc_tm)"
        print "  %fEmt = call ptr @__lc_sym(ptr %h, ptr @__lc_emt)"
        print "  %fDtm = call ptr @__lc_sym(ptr %h, ptr @__lc_dtm)"
        print "  %fDmd = call ptr @__lc_sym(ptr %h, ptr @__lc_dmd)"
        print "  %fDct = call ptr @__lc_sym(ptr %h, ptr @__lc_dct)"
        print "  %ctx = call ptr %fCtx()"
        print "  %pBuf = alloca ptr, align 8"
        print "  %pMod = alloca ptr, align 8"
        print "  %pTgt = alloca ptr, align 8"
        print "  %pErr = alloca ptr, align 8"
        print "  store ptr null, ptr %pErr, align 8"
        print "  %rc1 = call i32 %fBuf(ptr %llP, ptr %pBuf, ptr %pErr)"
        print "  %ok1 = icmp eq i32 %rc1, 0"
        print "  br i1 %ok1, label %s2, label %fail1"
        print "fail1:"
        print "  call void %fDct(ptr %ctx)"
        print "  ret i32 11"
        print "s2:"
        print "  %mb = load ptr, ptr %pBuf, align 8"
        print "  %rc2 = call i32 %fPrs(ptr %ctx, ptr %mb, ptr %pMod, ptr %pErr)"
        print "  %ok2 = icmp eq i32 %rc2, 0"
        print "  br i1 %ok2, label %s3, label %fail2"
        print "fail2:"
        print "  call void %fDct(ptr %ctx)"
        print "  ret i32 12"
        print "s3:"
        print "  %mod = load ptr, ptr %pMod, align 8"
        print "  call void %fSet(ptr %mod, ptr %triP)"
        print "  %rc3 = call i32 %fTgt(ptr %triP, ptr %pTgt, ptr %pErr)"
        print "  %ok3 = icmp eq i32 %rc3, 0"
        print "  br i1 %ok3, label %s4, label %fail3"
        print "fail3:"
        print "  call void %fDmd(ptr %mod)"
        print "  call void %fDct(ptr %ctx)"
        print "  ret i32 13"
        print "s4:"
        print "  %tgt = load ptr, ptr %pTgt, align 8"
        print "  %tm = call ptr %fTm(ptr %tgt, ptr %triP, ptr %cpuP, ptr @__lc_empty, i32 0, i32 0, i32 0)"
        print "  %tmNull = icmp eq ptr %tm, null"
        print "  br i1 %tmNull, label %fail4, label %s5"
        print "fail4:"
        print "  call void %fDmd(ptr %mod)"
        print "  call void %fDct(ptr %ctx)"
        print "  ret i32 14"
        print "s5:"
        print "  %rc5 = call i32 %fEmt(ptr %tm, ptr %mod, ptr %objP, i32 1, ptr %pErr)"
        print "  call void %fDtm(ptr %tm)"
        print "  call void %fDmd(ptr %mod)"
        print "  call void %fDct(ptr %ctx)"
        print "  ret i32 %rc5"
        print "}"
        next
    }
    $0 == "declare i32 @__composer_win_CreateProcessA(i64, i64, i64, i64, i32, i32, i64, i64, i64, i64)" { print "define i32 @__composer_win_CreateProcessA(i64 %a, i64 %b, i64 %c, i64 %d, i32 %e, i32 %f, i64 %g, i64 %h, i64 %i, i64 %j) { ret i32 0 }"; next }
    $0 == "declare i32 @__composer_win_WaitForSingleObject(i64, i32)" { print "define i32 @__composer_win_WaitForSingleObject(i64 %a, i32 %b) { ret i32 -1 }"; next }
    $0 == "declare i32 @__composer_win_GetExitCodeProcess(i64, i64)" { print "define i32 @__composer_win_GetExitCodeProcess(i64 %a, i64 %b) { ret i32 0 }"; next }
    $0 == "declare i32 @__composer_win_CloseHandle(i64)" { print "define i32 @__composer_win_CloseHandle(i64 %a) { ret i32 0 }"; next }
    $0 == "declare i64 @__composer_win_CreateFileA(i64, i32, i32, i64, i32, i32, i64)" { print "define i64 @__composer_win_CreateFileA(i64 %a, i32 %b, i32 %c, i64 %d, i32 %e, i32 %f, i64 %g) { ret i64 -1 }"; next }
    $0 == "declare i64 @__composer_win_GetStdHandle(i32)" { print "define i64 @__composer_win_GetStdHandle(i32 %a) { ret i64 -1 }"; next }
    $0 == "declare i32 @__composer_win_GetModuleFileNameA(i64, i64, i32)" { print "define i32 @__composer_win_GetModuleFileNameA(i64 %a, i64 %b, i32 %c) { ret i32 0 }"; next }
    $0 == "declare i32 @__composer_win_GetEnvironmentVariableA(i64, i64, i32)" { print "define i32 @__composer_win_GetEnvironmentVariableA(i64 %a, i64 %b, i32 %c) { ret i32 0 }"; next }
    $0 == "declare i32 @__composer_win_GetTempPathA(i32, i64)" { print "define i32 @__composer_win_GetTempPathA(i32 %a, i64 %b) { ret i32 0 }"; next }
    $0 == "declare i32 @__composer_win_GetCurrentProcessId()" { print "declare i32 @getpid()\ndefine i32 @__composer_win_GetCurrentProcessId() {\n  %pid = call i32 @getpid()\n  ret i32 %pid\n}"; next }
    $0 == "declare i32 @__composer_win_CopyFileA(i64, i64, i32)" { print "define i32 @__composer_win_CopyFileA(i64 %a, i64 %b, i32 %c) { ret i32 0 }"; next }
    $0 == "declare i32 @__composer_win_MoveFileExA(i64, i64, i32)" { print "define i32 @__composer_win_MoveFileExA(i64 %a, i64 %b, i32 %c) { ret i32 0 }"; next }
    $0 == "declare i32 @__composer_win_GetFileAttributesA(i64)" { print "define i32 @__composer_win_GetFileAttributesA(i64 %a) { ret i32 -1 }"; next }
    $0 == "declare i64 @__composer_win_FindFirstFileA(i64, i64)" { print "define i64 @__composer_win_FindFirstFileA(i64 %a, i64 %b) { ret i64 -1 }"; next }
    $0 == "declare i32 @__composer_win_FindNextFileA(i64, i64)" { print "define i32 @__composer_win_FindNextFileA(i64 %a, i64 %b) { ret i32 0 }"; next }
    $0 == "declare i32 @__composer_win_FindClose(i64)" { print "define i32 @__composer_win_FindClose(i64 %a) { ret i32 0 }"; next }
    $0 == "declare i32 @__composer_win_PeekNamedPipe(i64, i64, i32, i64, i64, i64)" { print "define i32 @__composer_win_PeekNamedPipe(i64 %a, i64 %b, i32 %c, i64 %d, i64 %e, i64 %f) { ret i32 0 }"; next }
    $0 == "declare i32 @__composer_win_CreateDirectoryA(i64, i64)" { print "define i32 @__composer_win_CreateDirectoryA(i64 %a, i64 %b) { ret i32 0 }"; next }
    $0 == "declare i64 @__composer_win_GetTickCount64()" { print "define i64 @__composer_win_GetTickCount64() { ret i64 0 }"; next }
    $0 == "declare void @__composer_win_Sleep(i32)" { print "define void @__composer_win_Sleep(i32 %a) { ret void }"; next }
    { print }
    ' "$in_ll" > "$out_ll"
}

if [ ! -f "$MLIR_PATH" ]; then
    echo "Input MLIR not found: ${MLIR_PATH}" >&2
    exit 1
fi

MLIR_OPT="$(find_tool_checked mlir-opt "$MLIR_DIR" "$LLVM_DIR" || true)"
MLIR_TRANS="$(find_tool_checked mlir-translate "$MLIR_DIR" "$LLVM_DIR" || true)"
LLC="$(find_tool_checked llc "$LLVM_DIR" "$MLIR_DIR" || true)"
if [ "$OS_NAME" = "Darwin" ]; then
    LINKER="$(find_tool_checked ld64.lld "$LLVM_DIR" "$MLIR_DIR" || command -v ld || true)"
else
    LINKER="$(find_tool_checked ld.lld "$LLVM_DIR" "$MLIR_DIR" || true)"
fi

MISSING=()
[ -n "$MLIR_OPT" ]   || MISSING+=("mlir-opt")
[ -n "$MLIR_TRANS" ] || MISSING+=("mlir-translate")
[ -n "$LLC" ]        || MISSING+=("llc")
[ -n "$LINKER" ]     || MISSING+=("ld.lld / ld64.lld")
if [ "${#MISSING[@]}" -gt 0 ]; then
    echo "Missing required LLVM/MLIR tools: ${MISSING[*]}" >&2
    echo "Pass --llvm-dir <dir> (and --mlir-dir <dir> if separate) or ensure tools are on PATH." >&2
    exit 1
fi

echo "Using mlir-opt:       ${MLIR_OPT}"
echo "Using mlir-translate: ${MLIR_TRANS}"
echo "Using llc:            ${LLC}"
echo "Using linker:         ${LINKER}"

mkdir -p "$(dirname "$OUT_EXE")"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/clef_mlir_bootstrap.XXXXXX")"
cleanup() {
    if [ "$KEEP_TEMPS" -eq 1 ]; then
        echo "Kept temporary build artifacts in: ${WORK_DIR}"
    else
        rm -rf "$WORK_DIR"
    fi
}
trap cleanup EXIT

RAW_MLIR="$MLIR_PATH"
case "$MLIR_PATH" in
    *.gz)
        RAW_MLIR="${WORK_DIR}/clef.mlir"
        gzip -dc "$MLIR_PATH" > "$RAW_MLIR"
        ;;
esac

if [ "$SKIP_HASH_CHECK" -eq 0 ]; then
    verify_mlir_hash "$MLIR_PATH" "$RAW_MLIR"
fi

OPT_BC="${WORK_DIR}/clef.opt.bc.mlir"
RAW_LL="${WORK_DIR}/clef.raw.ll"
PATCHED_LL="${WORK_DIR}/clef.ll"
OBJ_PATH="${WORK_DIR}/clef.o"

PIPELINE='builtin.module(expand-strided-metadata,lower-affine,convert-vector-to-llvm,convert-scf-to-cf,convert-cf-to-llvm{index-bitwidth=64},finalize-memref-to-llvm{index-bitwidth=64},convert-math-to-llvm,convert-index-to-llvm{index-bitwidth=64},convert-arith-to-llvm{index-bitwidth=64},convert-func-to-llvm{index-bitwidth=64},reconcile-unrealized-casts)'

echo "[1/5] mlir-opt (lowering MLIR dialects -> LLVM dialect bytecode)..."
"$MLIR_OPT" --mlir-disable-threading --verify-each=false "--pass-pipeline=${PIPELINE}" --emit-bytecode "$RAW_MLIR" -o "$OPT_BC"

echo "[2/5] mlir-translate (--mlir-to-llvmir)..."
"$MLIR_TRANS" --mlir-to-llvmir "$OPT_BC" -o "$RAW_LL"

echo "[3/5] Patching POSIX runtime stubs into LLVM IR (${TRIPLE})..."
patch_llvm_ir_posix "$RAW_LL" "$PATCHED_LL" "$TRIPLE"

echo "[4/5] Emitting native object (${TRIPLE} / ${CPU} / -O${OPT_LEVEL})..."
"$LLC" -filetype=obj "-O${OPT_LEVEL}" "-mtriple=${TRIPLE}" "-mcpu=${CPU}" "$PATCHED_LL" -o "$OBJ_PATH"

echo "[5/5] Direct linking with ${LINKER} (zero Clang driver)..."
if [ "$OS_NAME" = "Darwin" ]; then
    SDK_PATH="$(xcrun --show-sdk-path)"
    MAC_ARCH="$ARCH_NAME"
    [ "$MAC_ARCH" = "aarch64" ] && MAC_ARCH="arm64"
    MAC_VER="$(sw_vers -productVersion 2>/dev/null | cut -d. -f1-2 || echo '13.0')"
    "$LINKER" -arch "$MAC_ARCH" -platform_version macos "$MAC_VER" "$MAC_VER" -syslibroot "$SDK_PATH" -o "$OUT_EXE" "$OBJ_PATH" -lSystem
else
    CRT_DIR=""
    for d in "/usr/lib/${ARCH_NAME}-linux-gnu" /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu /usr/lib64 /usr/lib; do
        if [ -f "${d}/crt1.o" ]; then
            CRT_DIR="$d"
            break
        fi
    done
    if [ -z "$CRT_DIR" ]; then
        echo "Could not locate crt1.o (install libc6-dev / glibc-devel)." >&2
        exit 1
    fi
    DYN_LINKER=""
    for dl in /lib64/ld-linux-x86-64.so.2 /lib/ld-linux-aarch64.so.1 /lib/x86_64-linux-gnu/ld-linux-x86-64.so.2 /lib/aarch64-linux-gnu/ld-linux-aarch64.so.1 /lib/ld-musl-x86_64.so.1 /lib/ld-musl-aarch64.so.1; do
        if [ -e "$dl" ]; then
            DYN_LINKER="$dl"
            break
        fi
    done
    EXTRA_L=()
    [ -d "/lib/${ARCH_NAME}-linux-gnu" ] && EXTRA_L+=("-L/lib/${ARCH_NAME}-linux-gnu")
    DL_LIB=()
    if [ -e "${CRT_DIR}/libdl.so" ] || [ -e "${CRT_DIR}/libdl.a" ]; then
        DL_LIB+=("-ldl")
    fi
    "$LINKER" \
        --build-id=none \
        "--dynamic-linker=${DYN_LINKER}" \
        "${EXTRA_L[@]}" \
        "-L${CRT_DIR}" \
        "${CRT_DIR}/crt1.o" \
        "${CRT_DIR}/crti.o" \
        "$OBJ_PATH" \
        -lc "${DL_LIB[@]}" \
        "${CRT_DIR}/crtn.o" \
        -o "$OUT_EXE" \
        --no-rosegment
fi
chmod +x "$OUT_EXE"

OUT_SIZE="$(wc -c < "$OUT_EXE" | tr -d ' ')"
OUT_SHA="$(sha256_file "$OUT_EXE")"
echo "Bootstrapped Clef compiler: ${OUT_EXE} (${OUT_SIZE} bytes, SHA-256=${OUT_SHA})"

if [ "$DOGFOOD" -eq 1 ]; then
    FIDPROJ="${REPO_ROOT}/src/Composer.fidproj"
    if [ ! -f "$FIDPROJ" ]; then
        echo "Cannot dogfood: ${FIDPROJ} not found" >&2
        exit 1
    fi
    # Ensure freshly built clef can find mlir-opt, mlir-translate, ld.lld on PATH
    export PATH="$(dirname "$MLIR_OPT"):$(dirname "$LINKER"):${PATH}"
    echo "[Dogfood 1/2] Checking Composer.fidproj with freshly bootstrapped compiler..."
    CHK_OUT="$("$OUT_EXE" compile "$FIDPROJ" --check-only --analysis --no-cache 2>&1)"
    echo "$CHK_OUT"
    if ! echo "$CHK_OUT" | grep -qE 'sat:[[:space:]]*0\b'; then
        echo "Dogfood check did not report sat: 0!" >&2
        exit 1
    fi

    echo "[Dogfood 2/2] Self-compiling Composer.fidproj to Stage-2 native binary..."
    STAGE2="${WORK_DIR}/clef-dogfood-stage2"
    "$OUT_EXE" compile "$FIDPROJ" --no-cache -o "$STAGE2"
    S2_SIZE="$(wc -c < "$STAGE2" | tr -d ' ')"
    S2_SHA="$(sha256_file "$STAGE2")"
    echo "Dogfood Stage-2 verified: ${S2_SIZE} bytes, SHA-256=${S2_SHA}"
fi

if [ "$INSTALL" -eq 1 ]; then
    BIN_DIR="${CLEF_BIN_DIR:-${HOME}/.local/bin}"
    mkdir -p "$BIN_DIR"
    for name in clef clefx clef-lsp; do
        cp -f "$OUT_EXE" "${BIN_DIR}/${name}"
        chmod +x "${BIN_DIR}/${name}"
    done
    echo "Installed pure-Clef binaries to ${BIN_DIR} (clef, clefx, clef-lsp)"
    CORE_SRC="$(dirname "$REPO_ROOT")/clef/src/Clef.Core"
    if [ -f "${CORE_SRC}/Clef.Core.fidproj" ]; then
        CORE_DST="${CLEF_CORE_DIR:-${HOME}/.local/share/clef/core}"
        mkdir -p "$CORE_DST"
        rm -f "${CORE_DST}"/*.clef
        cp -f "${CORE_SRC}/Clef.Core.fidproj" "$CORE_DST/"
        cp -f "${CORE_SRC}"/*.clef "$CORE_DST/"
        echo "Installed Clef.Core prelude to ${CORE_DST}"
    fi
fi
