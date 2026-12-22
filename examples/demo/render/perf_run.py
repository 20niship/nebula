"""クッキーラテのデモ (計算 5 ショット + Blender 描画) の性能を計測して記録する。

usage:
  python3 perf_run.py run <ラベル> [--build <build dir>] [--stages crush,milk,froth,choco,whip,render_crush,render_latte]
  python3 perf_run.py table <ラベル> [<ラベル> ...]   (ラベルごとの結果を 1 つの markdown 表にして標準出力へ)

run はデモを子プロセスとして順に実行し、ショットごとに次を <build>/exp/perf/<ラベル>.json へ書く。
 - 壁時間、フレーム数、サブステップ数 (フレームあたり・総数)、サブステップ/秒、フレーム/秒
 - 粒子数 (最大・平均; 砕きは DEM の接触球の数)
 - ピーク VRAM: nvidia-smi を 0.5 s 間隔で取り、対象プロセス自身の使用量 (--query-compute-apps) があればそれ、
   無ければデバイス全体の使用量から開始前の値を引いた差分 (vram_source に何を使ったか書く)
 - ピーク RSS と CPU 使用率 (wait4 の rusage: (ユーザ + システム時間) / 壁時間。100% = 1 コア)、GPU 使用率の平均 (デバイス全体)
 - マシン (GPU 名・ドライバ・CPU・メモリ) と git の版
GPU の内訳 (P2G / grid / G2P など) は、MPM のステップにタイムスタンプクエリが無いので取らない。
出力 (シミュレーションの結果と画像) は <build>/exp/perf_<ラベル>/ に置く。リポジトリには何も作らない。
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SIM_STAGES = ["crush", "milk", "froth", "choco", "whip"]
ALL_STAGES = SIM_STAGES + ["render_crush", "render_latte"]
# 描画する画像 (比較タイルの 1:00 から 1:30 に対応するフレーム)
CRUSH_FRAMES = ["0", "48", "106", "144", "192"]
# 動画用: 全フレームを描画する (--stages video_crush,video_latte で明示したときだけ。既定の段階には含めない)。カメラは既定 (whip だけ専用)
SHOT_FRAMES = {"milk": 73, "froth": 140, "choco": 61, "whip": 111}  # 出力ファイルの数 (0 から)
CRUSH_ALL = [str(i) for i in range(217)]
LATTE_ALL = [f"{k}:{i}" + (":whip" if k == "whip" else "") for k, n in SHOT_FRAMES.items() for i in range(n)]
LATTE_TARGETS = ["milk:0", "milk:30", "froth:18", "froth:30", "froth:42:near", "froth:54:far", "froth:139", "choco:30", "choco:60", "whip:36:whip", "whip:80:whip"]


def query(args):
    try:
        return subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def machine():
    gpu = query(["--query-gpu=name,driver_version,memory.total"]).split("\n")[0].split(", ")
    cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    mem_kb = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemTotal"))
    rev = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip())
    return {
        "gpu": gpu[0] if gpu else "?",
        "driver": gpu[1] if len(gpu) > 1 else "?",
        "vram_total_mib": int(gpu[2]) if len(gpu) > 2 and gpu[2].isdigit() else None,
        "cpu": cpu,
        "cpu_threads": os.cpu_count(),
        "ram_gib": round(mem_kb / 1048576, 1),
        "git": rev + ("+modified" if dirty else ""),
    }


class Sampler(threading.Thread):
    """0.5 s ごとに nvidia-smi で VRAM と GPU 使用率を読む。"""

    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid, self.stop_flag = pid, threading.Event()
        self.base = self.device_used()
        self.peak_pid = self.peak_dev = 0
        self.util = []

    @staticmethod
    def device_used():
        row = query(["--query-gpu=memory.used,utilization.gpu"]).split("\n")[0].split(", ")
        try:
            return int(row[0]), int(row[1])
        except (ValueError, IndexError):
            return 0, 0

    def run(self):
        while not self.stop_flag.is_set():
            used, util = self.device_used()
            self.peak_dev = max(self.peak_dev, used)
            self.util.append(util)
            for line in query(["--query-compute-apps=pid,used_memory"]).split("\n"):
                f = line.split(", ")
                if len(f) == 2 and f[0].strip() == str(self.pid) and f[1].strip().isdigit():
                    self.peak_pid = max(self.peak_pid, int(f[1]))
            self.stop_flag.wait(0.5)


def run_process(cmd, log, cwd, env=None):
    """cmd を実行し、壁時間・rusage・VRAM を返す。"""
    e = dict(os.environ, **(env or {}))
    with open(log, "w") as lf:
        t0 = time.monotonic()
        p = subprocess.Popen(cmd, cwd=cwd, stdout=lf, stderr=subprocess.STDOUT, env=e)
        sampler = Sampler(p.pid)
        sampler.start()
        _, status, ru = os.wait4(p.pid, 0)
        wall = time.monotonic() - t0
        sampler.stop_flag.set()
        sampler.join()
    cpu = ru.ru_utime + ru.ru_stime
    delta = max(0, sampler.peak_dev - sampler.base[0])
    return {
        "exit": os.waitstatus_to_exitcode(status),
        "wall_s": round(wall, 2),
        "cpu_percent": round(100.0 * cpu / wall, 1),
        "peak_rss_mib": round(ru.ru_maxrss / 1024, 1),
        "peak_vram_mib": sampler.peak_pid if sampler.peak_pid else delta,
        "vram_source": "process (nvidia-smi compute-apps)" if sampler.peak_pid else "device delta (nvidia-smi memory.used minus the value before start)",
        "gpu_util_mean_percent": round(sum(sampler.util) / max(len(sampler.util), 1), 1),
    }


def parse_latte(log):
    text = Path(log).read_text()
    m = re.search(r"(\d+) frames, (\d+) blocks x (\d+) substeps(?:, (\d+) settle frames)?", text)
    ns = [int(x) for x in re.findall(r"^frame \d+/\d+\s+n (\d+)", text, re.M)]
    if not m or not ns:
        return {}
    frames, blocks, sub, settle = int(m[1]), int(m[2]), int(m[3]), int(m[4] or 0)
    return {"frames": frames, "settle_frames": settle, "substeps_per_frame": blocks * sub, "total_substeps": (frames + settle) * blocks * sub, "particles_max": max(ns), "particles_mean": round(sum(ns) / len(ns))}


def parse_crush(log):
    text = Path(log).read_text()
    m = re.search(r"rigid steps: (\d+) substeps per frame, (\d+) contact spheres", text)
    f = re.findall(r"^frame (\d+)/(\d+)", text, re.M)
    if m and f:
        frames = int(f[-1][1])
        return {"frames": frames, "substeps_per_frame": int(m[1]), "total_substeps": frames * int(m[1]), "particles_max": int(m[2]), "particles_mean": int(m[2]), "note": "DEM の接触球 (剛体の欠片のソルバ)"}
    m = re.search(r"(\d+) blocks x (\d+) substeps per frame", text)  # --solver mpm
    if m and f:
        frames = int(f[-1][1])
        return {"frames": frames, "substeps_per_frame": int(m[1]) * int(m[2]), "total_substeps": frames * int(m[1]) * int(m[2])}
    return {}


def run(label, build, stages):
    out = build / "exp" / f"perf_{label}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    perf = build / "exp" / "perf"
    perf.mkdir(parents=True, exist_ok=True)
    result = {"label": label, "machine": machine(), "spacing_m": 0.001, "stages": {}}
    if (perf / f"{label}.json").exists():  # 一部の段階だけやり直したときは前の記録を残す
        result["stages"] = json.loads((perf / f"{label}.json").read_text()).get("stages", {})
    blender = os.path.expanduser(os.environ.get("BLENDER", "~/.local/opt/blender-4.5.18-linux-x64/blender"))
    render_dir = ROOT / "examples" / "demo" / "render"
    for st in stages:
        log = out / "logs" / f"{st}.log"
        if st == "crush":
            cmd = [str(build / "examples/demo/demo_cookie_crush"), "--out", str(out / "crush")]
            r = run_process(cmd, log, build, {"OMP_WAIT_POLICY": "passive"})
            r.update(parse_crush(log))
        elif st in SIM_STAGES:
            cmd = [str(build / "examples/demo/demo_cookie_latte"), "--shot", st, "--spacing", "0.001", "--out", str(out), "--crumbs", str(out / "crush")]
            r = run_process(cmd, log, build)
            r.update(parse_latte(log))
        elif st == "video_crush":
            cmd = [blender, "-b", "-P", str(render_dir / "render_cookie_crush.py"), "--", str(out / "crush"), str(out / "video" / "crush"), *CRUSH_ALL]
            r = run_process(cmd, log, build)
            r.update({"images": len(CRUSH_ALL)})
        elif st == "video_latte":
            cmd = [blender, "-b", "-P", str(render_dir / "render_cookie_latte.py"), "--", str(out), str(out / "video" / "latte"), "0.001", *LATTE_ALL]
            r = run_process(cmd, log, build)
            r.update({"images": len(LATTE_ALL)})
        elif st == "render_crush":
            cmd = [blender, "-b", "-P", str(render_dir / "render_cookie_crush.py"), "--", str(out / "crush"), str(out / "png"), *CRUSH_FRAMES]
            r = run_process(cmd, log, build)
            r.update({"images": len(CRUSH_FRAMES)})
        else:
            cmd = [blender, "-b", "-P", str(render_dir / "render_cookie_latte.py"), "--", str(out), str(out / "png"), "0.001", *LATTE_TARGETS]
            r = run_process(cmd, log, build)
            r.update({"images": len(LATTE_TARGETS)})
        wall = r["wall_s"]
        if "total_substeps" in r:
            r["substeps_per_s"] = round(r["total_substeps"] / wall, 1)
            r["frames_per_s"] = round((r["frames"] + r.get("settle_frames", 0)) / wall, 3)
        if "images" in r:
            r["s_per_image"] = round(wall / r["images"], 1)
        result["stages"][st] = r
        print(st, json.dumps(r, ensure_ascii=False), flush=True)
        (perf / f"{label}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
        if r["exit"] != 0:
            print("failed:", st, "see", log, flush=True)
            break
    return result


def table(build, labels):
    data = [json.loads((build / "exp" / "perf" / f"{l}.json").read_text()) for l in labels]
    m = data[0]["machine"]
    print(f"{m['gpu']} (driver {m['driver']}, {m['vram_total_mib']} MiB) / {m['cpu']} ({m['cpu_threads']} threads) / RAM {m['ram_gib']} GiB / 粒子間隔 1 mm\n")
    print("| ラベル (git) | ステージ | 壁時間 [s] | フレーム | サブステップ/フレーム | 総サブステップ | サブステップ/s | フレーム/s | 粒子数 最大 / 平均 | ピーク VRAM [MiB] | ピーク RSS [MiB] | CPU [%] | GPU 使用率 [%] |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for d in data:
        for st, r in d["stages"].items():
            if "images" in r:
                cells = [r["wall_s"], f"{r['images']} 枚", "-", "-", "-", f"{r['s_per_image']} s/枚", "-"]
            else:
                p = f"{r.get('particles_max', '-')} / {r.get('particles_mean', '-')}"
                cells = [r["wall_s"], r.get("frames", "-"), r.get("substeps_per_frame", "-"), r.get("total_substeps", "-"), r.get("substeps_per_s", "-"), r.get("frames_per_s", "-"), p]
            cells += [r["peak_vram_mib"], r["peak_rss_mib"], r["cpu_percent"], r["gpu_util_mean_percent"]]
            print(f"| {d['label']} ({d['machine']['git']}) | {st} | " + " | ".join(str(c) for c in cells) + " |")
    srcs = {r["vram_source"] for d in data for r in d["stages"].values()}
    print("\nVRAM の取り方: " + " / ".join(sorted(srcs)))
    print("粒子数: 砕きは DEM の接触球、ミルク以降は MPM の粒子。サブステップ/s は MPM または DEM の 1 ステップ/秒。")


if __name__ == "__main__":
    args = sys.argv[1:]
    build = ROOT / "build"
    if "--build" in args:
        i = args.index("--build")
        build = Path(args[i + 1]).resolve()
        del args[i : i + 2]
    stages = ALL_STAGES
    if "--stages" in args:
        i = args.index("--stages")
        stages = args[i + 1].split(",")
        del args[i : i + 2]
    if len(args) >= 2 and args[0] == "run":
        run(args[1], build, stages)
    elif len(args) >= 2 and args[0] == "table":
        table(build, args[1:])
    else:
        print(__doc__)
        sys.exit(1)
