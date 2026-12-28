#!/usr/bin/env python3
"""疎 upres (sparseUpres) の A/B 計測を 1 コマンドで再現する。

ビルド済みの pyro_sparse_bench を密 / 疎で実行し、ms/step・確保 B/cell・
brick 統計・checksum を比較して合格基準で判定する。

例 (実 GPU):
    cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j --target pyro_sparse_bench
    python tools/pyro_sparse_bench.py --exe build/pyro_sparse_bench
例 (lavapipe, Linux):
    python tools/pyro_sparse_bench.py --exe build/pyro_sparse_bench --lavapipe --grid 64 --steps 5
Windows では --exe build/Release/pyro_sparse_bench.exe のように渡す。
"""
import argparse
import json
import os
import subprocess
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="build/pyro_sparse_bench")
    ap.add_argument("--grid", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--capacity", type=float, default=0.35)
    ap.add_argument("--lavapipe", action="store_true", help="VK_ICD_FILENAMES で lavapipe を強制 (Linux)")
    args = ap.parse_args()

    env = dict(os.environ)
    if args.lavapipe:
        for icd in ("/usr/share/vulkan/icd.d/lvp_icd.json",
                    "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"):
            if os.path.exists(icd):
                env["VK_ICD_FILENAMES"] = icd
                break
        else:
            print("lavapipe ICD not found", file=sys.stderr)
            return 2

    cmd = [args.exe, "--grid", str(args.grid), "--warmup", str(args.warmup),
           "--steps", str(args.steps), "--reps", str(args.reps),
           "--capacity", str(args.capacity), "--mode", "both"]
    print("+", " ".join(cmd), flush=True)
    out = subprocess.run(cmd, env=env, capture_output=True, text=True)
    sys.stdout.write(out.stdout)
    sys.stderr.write(out.stderr)
    if out.returncode != 0:
        return out.returncode
    rows = {}
    for line in out.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            row = json.loads(line)
            rows[row["mode"]] = row
    if "dense" not in rows or "sparse" not in rows:
        print("bench output missing dense/sparse rows", file=sys.stderr)
        return 2
    d, s = rows["dense"], rows["sparse"]
    mem_ratio = s["hi_bytes_per_cell"] / d["hi_bytes_per_cell"]
    speed_ratio = s["ms_per_step"] / d["ms_per_step"]
    print(f"hi memory: {d['hi_bytes_per_cell']:.1f} -> {s['hi_bytes_per_cell']:.1f} B/cell "
          f"({mem_ratio:.3f}x, capacity {args.capacity})")
    print(f"speed: {d['ms_per_step']:.3f} -> {s['ms_per_step']:.3f} ms/step ({speed_ratio:.3f}x)")
    print(f"bricks: needed {s['bricks_needed']} / active {s['bricks_active']} / "
          f"overflow {s['bricks_overflow']} / total {s['bricks_total']}")
    ok = True
    if s["bricks_overflow"] == 0:
        same = d["checksum"] == s["checksum"]
        print(f"checksum dense={d['checksum']} sparse={s['checksum']} match={same}")
        ok &= same
    else:
        print("overflow > 0: checksum comparison skipped (raise --capacity)")
    # 合格基準: メモリは容量どおり (192*capacity + メタデータ数 B/cell 以内)、
    # 速度低下 10% 以内 (占有率が低いシナリオでは高速化するはず)。
    mem_ok = s["hi_bytes_per_cell"] <= 192.0 * args.capacity + 4.0
    speed_ok = speed_ratio <= 1.10
    print(f"criteria: memory {'OK' if mem_ok else 'NG'}, speed {'OK' if speed_ok else 'NG'}, "
          f"checksum {'OK' if ok else 'NG'}")
    return 0 if (ok and mem_ok and speed_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
