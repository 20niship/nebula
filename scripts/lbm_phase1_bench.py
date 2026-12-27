#!/usr/bin/env python3
"""Phase 1 原因切り分けベンチを 1 コマンドで実行する。

ビルド -> 全構成実行 (256^3, D3Q19 BGK) -> CSV 集計 -> 要約表示まで行う。
Linux / Windows 両対応 (cmake が PATH にあること)。

使い方:
  python scripts/lbm_phase1_bench.py                # 既定: periodic_box 256^3 steps=30 reps=5
  python scripts/lbm_phase1_bench.py --wall         # 壁・固体ケース一式 (代表 variant)
  python scripts/lbm_phase1_bench.py --wall-full    # 壁・固体ケース × 適用 variant 全て
  python scripts/lbm_phase1_bench.py --cases cavity_lid,channel --variants base,wall_lean,wg64
  python scripts/lbm_phase1_bench.py --quick        # スモーク (64^3)
  python scripts/lbm_phase1_bench.py --only AA_FP16 # 構成を絞る
  python scripts/lbm_phase1_bench.py --skip-build   # ビルド済みバイナリを使う

結果 CSV (既定 lbm_phase1_bench.csv) と要約表をそのまま共有してください。
解釈方法は docs/LBM_phase1_bench_ja.md を参照。
"""
import argparse
import csv
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(cmd, **kw):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT, **kw)


def find_exe(build_dir):
    for cand in (
        os.path.join(build_dir, "lbm_phase1_bench"),
        os.path.join(build_dir, "lbm_phase1_bench.exe"),
        os.path.join(build_dir, "Release", "lbm_phase1_bench.exe"),
    ):
        if os.path.isfile(cand):
            return cand
    raise SystemExit(f"lbm_phase1_bench executable not found under {build_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-dir", default=os.path.join(ROOT, "build"))
    ap.add_argument("--out", default=os.path.join(ROOT, "lbm_phase1_bench.csv"))
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--only", default="")
    ap.add_argument("--cases", default="", help="comma list or wall/all (default periodic_box)")
    ap.add_argument("--variants", default="", help="comma list of exact variant names")
    ap.add_argument("--wall", action="store_true",
                    help="wall/solid cases with base,wall_lean,flags_read_all_fast,wg64")
    ap.add_argument("--wall-full", action="store_true",
                    help="wall/solid cases with all applicable variants")
    ap.add_argument("--peak-gbs", type=float, default=360.0, help="GPU peak bandwidth [GB/s]")
    ap.add_argument("--quick", action="store_true", help="smoke run (64^3)")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()

    if not args.skip_build:
        run(["cmake", "-S", ROOT, "-B", args.build_dir, "-DCMAKE_BUILD_TYPE=Release"])
        run(["cmake", "--build", args.build_dir, "-j", str(args.jobs),
             "--target", "lbm_phase1_bench"])

    exe = find_exe(args.build_dir)
    cmd = [exe, "--out", args.out, "--peak-gbs", str(args.peak_gbs)]
    if args.quick:
        cmd.append("--quick")
    else:
        cmd += ["--n", str(args.n), "--steps", str(args.steps),
                "--reps", str(args.reps), "--warmup", str(args.warmup)]
    if args.only:
        cmd += ["--only", args.only]
    cases = args.cases
    variants = args.variants
    if args.wall_full:
        cases = cases or "wall"
    elif args.wall:
        cases = cases or "wall"
        variants = variants or "base,wall_lean,flags_read_all_fast,wg64"
    if cases:
        cmd += ["--cases", cases]
    if variants:
        cmd += ["--variants", variants]
    run(cmd)

    # ── 集計: base 比の要約表 ──────────────────────────────────────────
    rows = list(csv.DictReader(open(args.out, encoding="utf-8")))
    # base 比は同一ケース・同一 streaming/storage の base と比べる
    # (旧 CSV に case 列が無い場合は periodic_box とみなす)
    base = {(r.get("case") or "periodic_box", r["streaming"], r["storage"]):
            float(r["mlups_median"])
            for r in rows if r["variant"] == "base"}
    print("\n=== 要約 (MLUPS 中央値、同一ケース base 比) ===")
    print(f"{'config':<42} {'MLUPS':>10} {'base比':>8} {'帯域効率':>9} {'ref比':>8} {'slow%':>7}")
    for r in rows:
        b = base.get((r.get("case") or "periodic_box", r["streaming"], r["storage"]))
        ratio = float(r["mlups_median"]) / b if b else float("nan")
        slow = float(r["slow_ratio"]) * 100.0 if r.get("slow_ratio") else 0.0
        print(f"{r['config']:<42} {float(r['mlups_median']):>10.2f} {ratio:>7.2f}x "
              f"{float(r['bandwidth_efficiency_pct']):>8.1f}% "
              f"{float(r['ref_ratio_pct']):>7.1f}% {slow:>6.2f}%")
    print(f"\nCSV: {args.out}")
    print("この CSV と要約を共有してください。解釈は docs/LBM_phase1_bench_ja.md 参照。")


if __name__ == "__main__":
    sys.exit(main())
