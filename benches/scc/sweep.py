"""Windows SCC sweep. Run on an isolated benchmark executable built by Cargo."""
import argparse
import ctypes
from pathlib import Path
import statistics
import struct
import subprocess
import tempfile

OVERFLOW = 0xC00000FD
MIB = 1 << 20
CASES = [(kind, 1_000_000, 1) for kind in ("path", "cycle", "tree")]
CASES += [("rmat", 1 << 20, 8)]
CASES += [("random", n, d) for n in (100_000, 1_000_000, 10_000_000) for d in (4, 16)]


def run(exe, *args, overflow_ok=False):
    proc = subprocess.run([exe, *map(str, args)], capture_output=True, text=True)
    status = proc.returncode & 0xffffffff
    overflow = status == OVERFLOW or (proc.returncode and "has overflowed its stack" in proc.stderr)
    if proc.returncode and not (overflow and overflow_ok):
        raise RuntimeError(f"{args}: exit {proc.returncode}\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout.splitlines(), status


def probe(exe, mode):
    def attempt(first, last):
        return run(exe, "probe", mode, first, last, overflow_ok=True)

    hi = 1_000_000
    _, million_status = attempt(hi, hi)
    assert million_status, "million-vertex path unexpectedly succeeded"
    print(f"million,{mode},0x{million_status:08x}", flush=True)
    lo = 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if attempt(mid, mid)[1]:
            hi = mid
        else:
            lo = mid
    # Stack headroom can differ between process launches. Observe the adjacent
    # pass and failure during ONE invocation with an unchanged calling context.
    radius = 64
    while True:
        lines, failed = attempt(max(1, lo - radius), hi + radius)
        if failed and len(lines) >= 3:
            last = int(lines[-1].split(",")[1])
            assert lines[-2:] == [f"pass,{last-1}", f"try,{last}"]
            print(f"threshold,{mode},{last-1},{last},0x{failed:08x}", flush=True)
            return
        radius *= 2


def sweep(exe, small, args):
    for kind, n, degree in CASES:
        if args.family and kind != args.family:
            continue
        if args.vertices and n != args.vertices:
            continue
        for method in args.methods.split(","):
            binary = small if method == "1m" else exe
            print(f"start,{kind},{n},{degree},{method}", flush=True)
            lines, failed = run(binary, method, kind, n, degree,
                                overflow_ok=method in ("main", "1m", "8m"))
            if failed:
                print(f"overflow,{kind},{n},{degree},{method}", flush=True)
                continue
            groups = {}
            for line in lines:
                tag, label, rep, m, ns, peak = line.split(",")
                assert tag == "sample"
                groups.setdefault(label, []).append((int(ns) / int(m), int(peak)))
                print(f"raw,{kind},{n},{degree},{label},{rep},{m},{ns},{peak}")
            for label, samples in groups.items():
                assert len(samples) == 3
                times, peaks = zip(*samples)
                print(f"median,{kind},{n},{degree},{label},{statistics.median(times):.4f},"
                      f"{statistics.median(peaks)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("--cpu", type=int, default=12)
    parser.add_argument("--family", choices=("random", "rmat", "path", "cycle", "tree"))
    parser.add_argument("--vertices", type=int)
    parser.add_argument("--methods", default="csr,pet,other,main,1m,8m,big,struct")
    parser.add_argument("--probes", choices=("only", "skip", "include"), default="include")
    args = parser.parse_args()
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    # Child processes inherit the driver's affinity and error mode.
    if not kernel.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(1 << args.cpu)):
        raise ctypes.WinError(ctypes.get_last_error())
    kernel.SetErrorMode(0x0001 | 0x0002)
    exe = args.exe.resolve()
    data = bytearray(exe.read_bytes())
    pe = struct.unpack_from("<I", data, 60)[0]
    optional = pe + 24
    assert data[pe:pe+4] == b"PE\0\0" and struct.unpack_from("<H", data, optional)[0] == 0x20b
    reserve_offset = optional + 72
    reserve, commit = struct.unpack_from("<QQ", data, reserve_offset)
    print(f"setup,cpu={args.cpu},PE_stack_reserve={reserve},PE_stack_commit={commit}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        # Change only SizeOfStackReserve in a disposable PE32+ copy.
        small = Path(tmp) / "scc-1m.exe"
        struct.pack_into("<Q", data, reserve_offset, MIB)
        small.write_bytes(data)
        if args.probes != "skip":
            for binary, mode in [(small, "1m"), (exe, "main"), (exe, "8m")]:
                probe(binary, mode)
        if args.probes != "only":
            sweep(exe, small, args)


if __name__ == "__main__":
    main()
