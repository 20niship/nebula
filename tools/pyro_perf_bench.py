#!/usr/bin/env python3
"""PyroEngine の 1 step 時間・pass 別内訳・チェックサムを 1 コマンドで測る。

実 GPU (RTX 3060 など) での再現:
    python tools/pyro_perf_bench.py --build --demos
lavapipe (CPU) での縮小計測:
    python3 tools/pyro_perf_bench.py --build --lavapipe --quick --demos

- pyro_bench (examples/pyro_bench.cpp) の代表シナリオを測り、pass 別内訳
  (NEBULA_GPU_PROFILING の timestamp query) と場のチェックサムを出す。
- --demos で demo_pyro の全 shot と pyro_basic / pyro_cow_blast /
  pyro_explosion / demo_car_wind の 1 step 時間も測る (格子は縮小可)。
- --compare <前回の --out JSON> でチェックサム一致と速度比を出す。
"""
import argparse
import json
import os
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHOTS = [
    "ground_explosion_refloop", "moab-dust-ring", "castle-bravo-mushroom",
    "bam-castor-bleve", "slowmo-petrol-fireball", "arff-fuel-fire-iwakuni",
    "ul-fsri-room-flashover", "usfs-prescribed-burn-line",
    "hna-building-implosion-dust", "phoenix-haboob-duststorm",
    "rugeley-cooling-towers-dust", "swordfish-underwater-eruption",
    "building-blast-debris",
]


def exe(build: Path, name: str) -> Path:
    for cand in (build / name, build / "Release" / name,
                 build / "examples" / "demo" / name,
                 build / "examples" / "demo" / "Release" / name):
        for p in (cand, cand.with_suffix(".exe")):
            if p.exists():
                return p
    return build / name


def run(cmd, env, timeout=3600):
    t0 = time.perf_counter()
    r = subprocess.run([str(c) for c in cmd], env=env, cwd=ROOT,
                       capture_output=True, text=True, timeout=timeout)
    return r, time.perf_counter() - t0


def build_all(build: Path, jobs: int):
    cfg = ["cmake", "-S", str(ROOT), "-B", str(build),
           "-DCMAKE_BUILD_TYPE=Release", "-DNEBULA_GPU_PROFILING=ON",
           "-DNEBULA_BUILD_DEMOS=ON"]
    # Linux の shaderc_combined 静的ライブラリは SPIRV-Tools を別途要求して
    # リンクに失敗することがある。共有ライブラリがあればそちらを使う。
    shared = Path("/usr/lib/x86_64-linux-gnu/libshaderc.so")
    if sys.platform.startswith("linux") and shared.exists():
        cfg.append(f"-DSHADERC_LIB={shared}")
    subprocess.run(cfg, check=True)
    subprocess.run(["cmake", "--build", str(build), "-j", str(jobs), "--target",
                    "pyro_bench", "demo_pyro", "demo_car_wind",
                    "pyro_basic", "pyro_cow_blast", "pyro_explosion"], check=True)


def bench_scenarios(build: Path, env, scale: float, warmup: int, steps: int,
                    reps: int, scenario: str):
    """reps 回プロセスを起動し、シナリオごとに中央値を取る (競合対策)。"""
    per = {}
    device = ""
    for _ in range(reps):
        r, _ = run([exe(build, "pyro_bench"), "--scenario", scenario,
                    "--scale", scale, "--warmup", warmup, "--steps", steps], env)
        for line in r.stderr.splitlines():
            if "device=" in line:
                device = line.strip()
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-2000:], file=sys.stderr)
            raise SystemExit(f"pyro_bench failed rc={r.returncode}")
        for line in r.stdout.splitlines():
            if line.startswith("{"):
                d = json.loads(line)
                per.setdefault(d["scenario"], []).append(d)
    out = []
    for name, runs in per.items():
        med = statistics.median(d["ms_per_step_median"] for d in runs)
        passes = {}
        for label in runs[0]["passes"]:
            passes[label] = {
                "ms": statistics.median(d["passes"][label]["ms"] for d in runs
                                         if label in d["passes"]),
                "count": runs[0]["passes"][label]["count"],
            }
        out.append({
            "scenario": name, "grid": runs[0]["grid"], "cells": runs[0]["cells"],
            "scale": scale, "warmup": warmup, "steps": steps, "reps": reps,
            "ms_per_step_median": med,
            "ms_per_step_runs": [d["ms_per_step_median"] for d in runs],
            "pass_total_ms": statistics.median(d["pass_total_ms"] for d in runs),
            "passes": passes, "checksum": runs[0]["checksum"],
            "checksums": [d["checksum"] for d in runs],
            "fields": runs[0]["fields"],
        })
    return device, out


def demo_pyro_shots(build: Path, env, res_scale: float, frames: int, reps: int):
    out = []
    with tempfile.TemporaryDirectory(prefix="pyro_demo_") as td:
        for shot in SHOTS:
            meds = []
            grid = None
            for _ in range(reps):
                r, _ = run([exe(build, "demo_pyro"), "--shot", shot,
                            "--res-scale", res_scale, "--frames", frames,
                            "--no-output", "--no-particles", "--no-parcels",
                            "--no-bodies", "--out", str(Path(td) / shot)], env)
                stats = None
                lines = r.stdout.splitlines()
                for i, line in enumerate(lines):
                    if line.startswith('{"shot"'):
                        text = line
                        while not text.rstrip().endswith("}") and i + 1 < len(lines):
                            i += 1
                            text += lines[i]
                        stats = json.loads(text)
                if r.returncode != 0 or stats is None:
                    out.append({"demo": f"demo_pyro/{shot}", "error": r.stderr[-500:]})
                    meds = None
                    break
                meds.append(stats["ms_per_step_median"])
                grid = stats["grid"]
                substeps = stats["substeps"]
            if meds:
                out.append({"demo": f"demo_pyro/{shot}", "grid": grid,
                            "res_scale": res_scale, "frames": frames,
                            "substeps": substeps,
                            "ms_per_step_median": statistics.median(meds),
                            "ms_per_step_runs": meds})
    return out


def slope_ms(build: Path, env, name: str, make_args, frames: int, reps: int = 2):
    """初期化時間を消すため frames と 2*frames の壁時計の差から 1 step を出す。
    競合の影響を避けるため各条件の最小値を取る。"""
    run([exe(build, name)] + make_args(2), env)  # shader cache 温め
    t1 = min(run([exe(build, name)] + make_args(frames), env)[1] for _ in range(reps))
    t2 = min(run([exe(build, name)] + make_args(2 * frames), env)[1] for _ in range(reps))
    return max(t2 - t1, 0.0) * 1000.0 / frames, t1, t2


def make_car_sdf(path: Path):
    nx, ny, nz, cell = 49, 25, 17, 0.05
    mn = [-(nx - 1) * cell / 2, -(ny - 1) * cell / 2, 0.0]
    bh = [(nx - 1) * cell * 0.42, (ny - 1) * cell * 0.38, (nz - 1) * cell * 0.8]
    data = []
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                p = [mn[0] + x * cell, mn[1] + y * cell, mn[2] + z * cell]
                q = [abs(p[i] - (bh[2] if i == 2 else 0.0)) - bh[i] for i in range(3)]
                outside = sum(max(v, 0.0) ** 2 for v in q) ** 0.5
                data.append(outside + min(max(q), 0.0))
    with open(path, "wb") as f:
        f.write(struct.pack("<3i", nx, ny, nz))
        f.write(struct.pack("<f", cell))
        f.write(struct.pack("<3f", *mn))
        f.write(struct.pack(f"<{len(data)}f", *data))


def example_demos(build: Path, env, quick: bool):
    out = []
    with tempfile.TemporaryDirectory(prefix="pyro_ex_") as td:
        td = Path(td)
        # pyro_basic: 既定 32^3。quick でも既定格子 (小さい)。
        ms, t1, t2 = slope_ms(build, env, "pyro_basic",
                              lambda f: ["--n-frames", f, "--dump-every", 0,
                                         "--out", td / "basic"], 30)
        out.append({"demo": "pyro_basic", "grid": [32, 32, 32],
                    "ms_per_step_slope": ms, "note": "壁時計差分 (障害物SDF再構築込み)"})
        # pyro_cow_blast: 既定 64^3。quick は cell 2 倍で 32^3。
        cell = 10.0 / 32 if quick else 10.0 / 64
        ms, _, _ = slope_ms(build, env, "pyro_cow_blast",
                            lambda f: ["--n-frames", f, "--dump-every", 0,
                                       "--cell-size", cell, "--out", td / "cow"], 20)
        g = 32 if quick else 64
        out.append({"demo": "pyro_cow_blast", "grid": [g, g, g],
                    "ms_per_step_slope": ms, "note": "壁時計差分"})
        # pyro_explosion: 既定 46x46x64。quick は cell 2 倍。
        cell = 14.0 / 32 if quick else 14.0 / 64
        ms, _, _ = slope_ms(build, env, "pyro_explosion",
                            lambda f: ["--n-frames", f, "--dump-every", 0,
                                       "--cell-size", cell, "--out", td / "exp"], 20)
        out.append({"demo": "pyro_explosion",
                    "grid": [23, 23, 32] if quick else [46, 46, 64],
                    "ms_per_step_slope": ms, "note": "壁時計差分"})
        # demo_car_wind: 既定 1024x512x256。合成 SDF で縮小実行 (readback 込み)。
        sdf = td / "car.sdf"
        make_car_sdf(sdf)
        nx, ny, nz, cell = (256, 128, 64, 0.0117 * 4) if quick else (512, 256, 128, 0.0117 * 2)
        ms, _, _ = slope_ms(build, env, "demo_car_wind",
                            lambda f: ["--nx", nx, "--ny", ny, "--nz", nz,
                                       "--cell-size", cell, "--frames", f,
                                       "--warmup", 100000, "--tracers", 0,
                                       "--q-every", 0, "--sdf", sdf,
                                       "--out", td / "car"], 8)
        out.append({"demo": "demo_car_wind", "grid": [nx, ny, nz],
                    "ms_per_step_slope": ms,
                    "note": "壁時計差分。合成箱SDF、速度readback込み、tracer 0"})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true", help="configure+build してから測る")
    ap.add_argument("--build-dir", default=str(ROOT / "build"))
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--lavapipe", action="store_true", help="VK_ICD_FILENAMES で lavapipe を強制")
    ap.add_argument("--quick", action="store_true",
                    help="lavapipe 向け縮小 (bench scale 0.5、demo res-scale 0.25)")
    ap.add_argument("--scale", type=float, default=None, help="pyro_bench の格子係数")
    ap.add_argument("--scenario", default="all")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=7)
    ap.add_argument("--reps", type=int, default=3, help="プロセス起動の繰り返し (中央値)")
    ap.add_argument("--demos", action="store_true", help="demo/example の 1 step も測る")
    ap.add_argument("--demos-only", action="store_true", help="シナリオを測らず demo/example だけ測る")
    ap.add_argument("--demo-res-scale", type=float, default=None)
    ap.add_argument("--demo-frames", type=int, default=6)
    ap.add_argument("--demo-reps", type=int, default=1)
    ap.add_argument("--out", default="", help="結果 JSON の保存先")
    ap.add_argument("--compare", default="", help="前回の結果 JSON と比較")
    args = ap.parse_args()

    build = Path(args.build_dir)
    if args.build:
        build_all(build, args.jobs)
    env = dict(os.environ)
    if args.lavapipe:
        for cand in ("/usr/share/vulkan/icd.d/lvp_icd.json",
                     "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"):
            if Path(cand).exists():
                env["VK_ICD_FILENAMES"] = cand
                break
        else:
            print("warning: lvp_icd.json が見つからない", file=sys.stderr)
    scale = args.scale if args.scale is not None else (0.5 if args.quick else 1.0)
    res_scale = args.demo_res_scale if args.demo_res_scale is not None else (0.25 if args.quick else 0.5)

    if args.demos_only:
        device, scenarios = "", []
    else:
        device, scenarios = bench_scenarios(build, env, scale, args.warmup,
                                            args.steps, args.reps, args.scenario)
    print(device)
    print(f"{'scenario':22s} {'grid':16s} {'ms/step':>10s} {'pass合計':>10s}  checksum")
    for s in scenarios:
        print(f"{s['scenario']:22s} {'x'.join(map(str, s['grid'])):16s} "
              f"{s['ms_per_step_median']:10.3f} {s['pass_total_ms']:10.3f}  {s['checksum']}")
        for label, p in sorted(s["passes"].items(), key=lambda kv: -kv[1]["ms"]):
            share = 100.0 * p["ms"] / s["pass_total_ms"] if s["pass_total_ms"] else 0
            print(f"    {label:22s} {p['ms']:10.3f} ms ({share:5.1f}%, x{p['count']})")

    demos = []
    if args.demos or args.demos_only:
        demos += demo_pyro_shots(build, env, res_scale, args.demo_frames, args.demo_reps)
        demos += example_demos(build, env, args.quick)
        print(f"\n{'demo':44s} {'grid':16s} {'ms/step':>10s}")
        for d in demos:
            if "error" in d:
                print(f"{d['demo']:44s} ERROR {d['error'][-200:]}")
                continue
            ms = d.get("ms_per_step_median", d.get("ms_per_step_slope", 0))
            print(f"{d['demo']:44s} {'x'.join(map(str, d['grid'])):16s} {ms:10.3f}")

    result = {"device": device, "scale": scale, "scenarios": scenarios, "demos": demos}
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False))
        print(f"\n-> {args.out}")
    if args.compare:
        prev = {s["scenario"]: s for s in json.loads(Path(args.compare).read_text())["scenarios"]}
        print("\n比較 (前回 -> 今回):")
        for s in scenarios:
            p = prev.get(s["scenario"])
            if not p:
                continue
            same = "一致" if p["checksum"] == s["checksum"] else "不一致!"
            ratio = p["ms_per_step_median"] / s["ms_per_step_median"]
            print(f"  {s['scenario']:22s} {p['ms_per_step_median']:.3f} -> "
                  f"{s['ms_per_step_median']:.3f} ms ({ratio:.3f}x) checksum {same}")


if __name__ == "__main__":
    main()
