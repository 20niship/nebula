#!/usr/bin/env python3
"""玄武岩チャネルの岩アセットを手続き生成する。

元映像のフレーム上でなぞった水際の輪郭をカメラで水面へ逆投影し、そこから立ち上がる岩盤に
Voronoi 破断面 (virtual-tokyo PR #10 の考え方) を重ねる。
同一形状から
  assets/scene.sdf    : nebula demo_channel 用 SDF (int res, float cell, float[res^3])
  assets/terrain.npz  : Blender 用岩メッシュ (verts/faces) とハイトフィールド
  assets/scene.json   : ドメイン・水位・カメラ
を書き出す。座標は Z-up、x: 沖->岸、y: 幅、z: 高さ。
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree

DOMAIN = np.array([3.8, 2.6, 0.95])
WATER = 0.42

# ── カメラ (投稿文: 高さ 0.78 m、俯角 28°、垂直画角 25°) ────────────────
CAM_XY = np.array([0.70, 2.35])
CAM_HEIGHT = 0.78          # 水面からの高さ
PITCH = np.radians(28.0)
HEADING = np.radians(-30.0)  # +x (波の進行) が画面の左上へ向くように右へ振る
VFOV = 25.0
CAM_POS = np.array([*CAM_XY, WATER + CAM_HEIGHT])
FWD_H = np.array([np.cos(HEADING), np.sin(HEADING), 0.0])
RIGHT = np.array([np.sin(HEADING), -np.cos(HEADING), 0.0])
FWD = np.cos(PITCH) * FWD_H - np.sin(PITCH) * np.array([0, 0, 1.0])
UP = np.sin(PITCH) * FWD_H + np.cos(PITCH) * np.array([0, 0, 1.0])

# 元映像フレーム (960x540) 上でなぞった水際の輪郭。(多角形, 水面上の岩の高さ, 立ち上がり幅)
ROCKS = [
    # 左手前の岩盤
    ([(-300, 700), (190, 570), (215, 540), (262, 480), (340, 425), (428, 328), (388, 285),
      (376, 240), (362, 190), (320, 150), (-300, 120)], 0.17, 0.22),
    # 上中央の張り出し (鼻)
    ([(-300, 140), (320, 150), (362, 188), (470, 192), (525, 222), (563, 278), (596, 240),
      (628, 178), (645, 110), (640, 40), (560, -70), (-300, -70)], 0.24, 0.12),
    # 右奥の岩
    ([(716, 172), (800, 188), (870, 178), (960, 196), (1250, 205), (1250, -70), (690, -70),
      (684, 60), (698, 130)], 0.17, 0.12),
]


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def unproject(uv):
    """画面座標 (960x540) を静水面上の (x, y) へ。"""
    f = 270.0 / np.tan(np.radians(VFOV / 2))
    uv = np.asarray(uv, float)
    ray = FWD + RIGHT * ((uv[:, 0:1] - 480) / f) - UP * ((uv[:, 1:2] - 270) / f)
    t = CAM_HEIGHT / -ray[:, 2:3]
    return (CAM_POS + t * ray)[:, :2]


def inside(poly, X, Y):
    res = np.zeros(X.shape, bool)
    for (x0, y0), (x1, y1) in zip(poly, np.roll(poly, -1, axis=0)):
        cross = (y0 > Y) != (y1 > Y)
        with np.errstate(divide="ignore", invalid="ignore"):
            res ^= cross & (X < (x1 - x0) * (Y - y0) / (y1 - y0) + x0)
    return res


def noise3(X, Y, rng, wavelength):
    """波長を m で指定する値ノイズ (概ね -1..1)。"""
    g = rng.normal(size=(int(DOMAIN[1] / wavelength) + 4, int(DOMAIN[0] / wavelength) + 4))
    return map_coordinates(g, [Y / wavelength, X / wavelength], order=3) * 0.8


def voronoi(X, Y, rng, size):
    """(最近傍セル番号, F1, F2-F1)"""
    n = int((DOMAIN[0] + 0.4) * (DOMAIN[1] + 0.4) / size**2)
    seeds = rng.uniform((-0.2, -0.2), (DOMAIN[0] + 0.2, DOMAIN[1] + 0.2), (n, 2))
    d, i = cKDTree(seeds).query(np.stack([X.ravel(), Y.ravel()], 1), k=2)
    return (rng.uniform(-1, 1, n)[i[:, 0]].reshape(X.shape),
            d[:, 0].reshape(X.shape), (d[:, 1] - d[:, 0]).reshape(X.shape))


def channel_height(X, Y, rng, step):
    # 輪郭をゆがめて直線的な水際を崩す
    Xw = X + 0.022 * noise3(X, Y, rng, 0.11) + 0.008 * noise3(X, Y, rng, 0.035)
    Yw = Y + 0.022 * noise3(X, Y, rng, 0.11) + 0.008 * noise3(X, Y, rng, 0.035)
    # 水底: 沖で深く、岸へ浅くなる
    h = 0.13 + 0.14 * smoothstep(0.6, 3.4, X) + 0.025 * noise3(X, Y, rng, 0.18)
    for uv, top, ramp in ROCKS:
        m = inside(unproject(uv), Xw, Yw)
        d = (distance_transform_edt(m) - distance_transform_edt(~m)) * step  # 内側が正
        edge = WATER + 0.02 + (top - 0.02) * smoothstep(0.0, ramp, d) + 0.10 * smoothstep(ramp, ramp + 0.7, d)
        under = WATER + 0.02 + 1.6 * d  # 水面下へ急に落ちる
        h = np.maximum(h, np.where(d > 0, edge, under))

    # 岩の起伏: 大きな塊 → 破断面 → 細かいざらつき
    mask = smoothstep(WATER - 0.12, WATER + 0.02, h)
    h += mask * (0.025 * noise3(X, Y, rng, 0.30) + 0.010 * noise3(X, Y, rng, 0.10))
    for size, amp in ((0.21, 0.015), (0.075, 0.008), (0.028, 0.005)):
        cell, f1, border = voronoi(Xw, Yw, rng, size)
        h += mask * amp * (cell - 1.2 * np.exp(-((border / (0.10 * size)) ** 2)) - 0.8 * (f1 / size) ** 2)
    h += mask * (0.006 * noise3(X, Y, rng, 0.022) + 0.003 * noise3(X, Y, rng, 0.012))
    # 斜めに走る層理の段差
    h += mask * 0.008 * np.sin(55 * (0.8 * Xw - 0.6 * Yw) + 40 * h + 2 * noise3(X, Y, rng, 0.2))
    # 造波パドル (x = 0.85 ± 振幅) の可動域には岩を置かない。岩との間に水が挟まると圧力が発散する
    h = np.where(X < 1.15, np.minimum(h, 0.14 + (h - 0.14) * smoothstep(1.02, 1.15, X)), h)
    return np.clip(h, 0.02, 0.92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sdf-cell", type=float, default=0.015)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[3] / "out" / "channel" / "assets"))
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    step = 0.006
    xs = np.arange(0, DOMAIN[0] + step, step)
    ys = np.arange(0, DOMAIN[1] + step, step)
    X, Y = np.meshgrid(xs, ys)  # [y, x]
    h = channel_height(X, Y, rng, step)
    print(f"heightfield {h.shape} h range {h.min():.3f}..{h.max():.3f} water {WATER}")

    # Blender 用メッシュ (2 段に間引いても破断面が残る解像度)
    s = 1
    hs = h[::s, ::s]
    ny, nx = hs.shape
    gx, gy = np.meshgrid(xs[::s], ys[::s])
    verts = np.stack([gx, gy, hs], -1).reshape(-1, 3).astype(np.float32)
    idx = np.arange(nx * ny).reshape(ny, nx)
    q = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
    faces = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]).astype(np.int32)
    np.savez(out / "terrain.npz", h=h.astype(np.float32), step=step,
             verts=verts, faces=faces)

    # SDF: 立方体 res^3 (demo_seashore / demo_channel 形式)
    cell = a.sdf_cell
    res = int(np.ceil(DOMAIN.max() / cell))
    c = (np.arange(res) + 0.5) * cell
    # ハイトフィールドを SDF 格子の xy にリサンプル
    hx = map_coordinates(h, [np.clip(c / step, 0, len(ys) - 1)[:, None] * np.ones((1, res)),
                             np.ones((res, 1)) * np.clip(c / step, 0, len(xs) - 1)[None, :]],
                         order=1)  # [y, x]
    occ = c[None, None, :] < hx.T[:, :, None]  # [x, y, z] 岩の内部
    sdf = (distance_transform_edt(~occ) - distance_transform_edt(occ)) * cell - 0.5 * cell
    with open(out / "scene.sdf", "wb") as f:
        f.write(np.array([res], np.int32).tobytes() + np.array([cell], np.float32).tobytes())
        f.write(np.ascontiguousarray(sdf.transpose(2, 1, 0), np.float32).tobytes())
    print(f"sdf {res}^3 cell {cell} -> {out / 'scene.sdf'}")

    json.dump(dict(domain=DOMAIN.tolist(), water=WATER,
                   camera=dict(pos=CAM_POS.tolist(), target=(CAM_POS + 1.66 * FWD).tolist(),
                               vfov_deg=VFOV, fstop=11.0)),
              open(out / "scene.json", "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
