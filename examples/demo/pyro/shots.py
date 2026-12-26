#!/usr/bin/env python3
"""demo_pyro の全 shot (計算条件と見た目) をこの 1 ファイルで定義する。

    python3 examples/demo/pyro/shots.py --list
    python3 examples/demo/pyro/shots.py moab-dust-ring --render           # 計算して描画
    python3 examples/demo/pyro/shots.py moab-dust-ring --res 128          # 残りの引数は demo_pyro へ渡す

発生源・障害物・背景の物体はすべて下の形状クラス (Box / Sphere / Ellipsoid / Cylinder / Ring / Plane) で表す。
座標は右手系 Z-up [m] (x: 右、y: カメラから奥、z: 高さ)。
size は sources では半寸法 (Sphere は x が半径、Cylinder は (半径, 半径, 半高)、Ring は (大半径, 管の半径, 半高))、
obstacles では全寸法、scenery では Sphere が半径、Ellipsoid が各半径、他は全寸法。
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path


# ── 形状 ───────────────────────────────────────────────────
class Shape:
    """kind, center, size と、用途ごとの値 (sources は燃料や温度、scenery は色や表示時間) を持つ。"""

    kind = ""

    def __init__(self, center=None, size=None, **props):
        self.center, self.size, self.props = center, size, props

    def sim(self, role):
        d = dict(self.props)
        if self.center is not None:
            d["center"] = list(self.center)
        if self.size is not None:
            d["size"] = list(self.size)
        if role == "sources" or (role == "obstacles" and self.kind != "box"):
            d["shape"] = self.kind
        return d


class Box(Shape):
    kind = "box"


class Sphere(Shape):
    kind = "sphere"


class Ellipsoid(Shape):
    kind = "ellipsoid"


class Ring(Shape):
    kind = "ring"


class Plane(Shape):
    """水平な板。size = (幅, 奥行)。"""

    kind = "plane"


class Cylinder(Shape):
    """size = (直径 x, 直径 y, 高さ)。scenery では p0, p1, r で任意の向きの棒にもできる。"""

    kind = "cylinder"


class Tower(Shape):
    """冷却塔の固体 (流体側だけで使う形)。size = (直径, 直径, 高さ)。"""

    kind = "tower"


def Rod(p0, p1, r, **props):
    return Cylinder(p0=p0, p1=p1, r=r, **props)


def rows(n, xr, yr, seed):
    """範囲内の疑似乱数の (x, y, 0..1) を n 個。"""
    rng = random.Random(seed)
    return [(rng.uniform(*xr), rng.uniform(*yr), rng.random()) for _ in range(n)]


def trees(n, xr, yr, height, color=(0.03, 0.06, 0.02), seed=3):
    """木立: 球を並べる。"""
    return [Sphere((x, y, height * (0.35 + 0.2 * u)), height * (0.3 + 0.2 * u), color=color) for x, y, u in rows(n, xr, yr, seed)]


def keys(track, t):
    """(時刻, 値...) の列の線形補間。値はスカラーかタプル。"""
    if t <= track[0][0]:
        return track[0][1:]
    for a, b in zip(track, track[1:]):
        if t <= b[0]:
            u = (t - a[0]) / (b[0] - a[0])
            return tuple(tuple(i + (j - i) * u for i, j in zip(x, y)) if isinstance(x, tuple) else x + (y - x) * u for x, y in zip(a[1:], b[1:]))
    return track[-1][1:]


SHOTS = {}
SIM_KEYS = ("sources", "obstacles")


def shot(name, look, sky, suns, scenery=lambda s: [], anim=None, **sim):
    SHOTS[name] = dict(name=name, look=look, sky=sky, suns=suns, scenery=scenery, anim=anim or {}, sim=sim)


def sim_config(name):
    """demo_pyro に渡す JSON。"""
    return {k: [o.sim(k) for o in v] if k in SIM_KEYS else v for k, v in SHOTS[name]["sim"].items()}


# ── 見た目の共通値 (キーの意味は render_pyro.py の LOOK) ──
FIREBALL = dict(view="Standard", density_scale=14, albedo=(0.2, 0.18, 0.17), emission=14, flame_emission=1.6,
                temp_scale=1.25, temp_bias=550, emission_start=250, emission_power=2.0, glare=0.12)
FIRE = dict(view="Standard", density_scale=6, albedo=(0.12, 0.11, 0.1), emission=12, flame_emission=4.0,
            temp_scale=1.1, temp_bias=500, emission_start=220, emission_power=1.6, glare=0.15)
DUST = dict(emission=0.0, flame_emission=0.0, glare=0.0, anisotropy=0.2, bounces=3)

# 物体の色
CONCRETE = (0.3, 0.28, 0.25)
DARK = (0.012, 0.011, 0.01)
STEEL = (0.05, 0.045, 0.04)
WOOD = (0.05, 0.022, 0.01)


# ══ A: 火球・キノコ雲 ═══════════════════════════════════════
shot("ground_explosion_refloop",
    category='A',
    domain=[12, 12.375, 13.5],
    res=192,
    fps=30,
    duration=4.5,
    substeps=3,
    time_scale=1.0,
    camera=dict(position=[6, -6.625, 3.8], target=[6, 6.375, 3], vfov=50, resolution=[1020, 628]),
    physics=dict(burn_rate=3.5, ignition_k=250, heat_k=1900, max_temp_k=2000, soot_yield=1.0, expansion=0.3, cooling=0.9, temp_diss=0.15, dens_diss=1.0,
        dens_diss_core=1.0, soot_weight=0.3, turbulence=7, turb_scale=0.6, vorticity=10, buoyancy=0.0024, upres=2, upres_turb=1.0, upres_shell=1.2, rad_opacity=22.0,
        rad_length=0.35),
    sources=[
        Sphere([6, 6.375, 1.3], [1.0, 1.0, 1.0], set=1, t0=0.0, t1=0.01, fuel=1.6, temperature=1500, density=0.3, radial=3.0, velocity=[0, 0, 4], noise=0.35,
            breakup=0.8, noise_scale=0.6, seed=11),
        Sphere([6, 6.375, 1], [0.8, 0.8, 0.8], t0=0, t1=0.6, fuel=3.5, temperature=1400, expansion=1.2, velocity=[0, 0, 6], noise=0.5, breakup=0.9, noise_scale=0.45,
            churn=6, seed=12),
        Cylinder([6, 6.375, 0.25], [0.25, 0.25, 0.3], t0=0.3, t1=0.9, fade_out=0.5, fuel=0.45, temperature=1000, density=0.8, velocity=[0, 0, 3], noise=0.5, breakup=0.8,
            noise_scale=0.4, churn=5),
    ],
    obstacles=[],
    particles=[],
    # 見た目
    look=dict(FIREBALL, hot_clear=0.65, density_scale=45, bounces=2, albedo=(0.8, 0.66, 0.52), glare=0.1, emission=30, temp_bias=1400, emission_start=300, emission_power=2.2, emission_tint=(1.0, 0.9, 0.8)),
    sky=dict(zenith=(0.10, 0.19, 0.36), horizon=(0.22, 0.32, 0.45), clouds=0.75, cloud_color=(0.62, 0.66, 0.72), cloud_scale=2.6),
    suns=[dict(direction=(0.45, -0.55, 0.75), strength=3.2), dict(direction=(-0.5, -0.2, 0.8), strength=0.8, shadow=False)],
    scenery=lambda s: [Plane((6, 112, 0), (600, 300), checker=((0.07, 0.055, 0.035), (0.10, 0.08, 0.055), 0.6)),
                       Plane((6, 912, -0.05), (3000, 1300), color=(0.06, 0.12, 0.22), rough=0.6)],
)

_moab_scenery = lambda s: [
    Plane((0, 340, 0), (3000, 1400), color=(0.11, 0.068, 0.012), noise=0.6, noise_scale=7.0),
    *trees(150, (-220, 260), (282, 318), 11),
    *[Box((-2 + k * 1.7, k * 2, 0.25), (0.5, 0.5, 0.5), color=(0.7, 0.7, 0.68)) for k in range(5)],
    # 起爆の閃光 (流体計算には含まれない)
    Sphere((20, 17, 2.5), 6.0, haze=0.025, color=(1.0, 0.9, 0.75), glow=11.0, show=(0, 0.14)),
]

shot("moab-dust-ring",
    category='A',
    domain=[40, 40, 32],
    res=192,
    fps=30,
    duration=8.4,
    substeps=2,
    time_scale=1.0,
    camera=dict(position=[20, -33, 4.5], target=[20, 20, 12], vfov=40, resolution=[872, 640]),
    physics=dict(burn_rate=3.0, ignition_k=250, heat_k=1800, max_temp_k=2000, soot_yield=1.3, expansion=0.15, cooling=0.5, temp_diss=0.08, dens_diss=0.18,
        dens_diss_core=1.8, soot_weight=0.05, turbulence=1.1, turb_scale=2.8, vorticity=4.5, buoyancy=0.0018, strat_lapse=35, strat_height=9, upres=2, upres_turb=0.8),
    sources=[
        Ellipsoid([20, 20, 1.2], [6.0, 4.6, 1.7], set=1, t0=0, t1=0.01, fuel=0.9, temperature=2000, density=0.8, radial=6.2, velocity=[0, 0, 4], noise=0.5, breakup=0.6,
            noise_scale=1.6, seed=41),
        Ellipsoid([20, 20, 1.4], [4.8, 3.6, 1.7], t0=0, t1=0.5, fuel=0.9, temperature=1700, expansion=0.2, radial=1.4, velocity=[0, 0, 4.5], noise=0.6, breakup=0.7,
            noise_scale=1.3, churn=3, seed=42),
        Cylinder([20, 20, 0.8], [1.3, 1.3, 1.0], t0=0.6, t1=4.0, fade_out=2.5, density=0.9, temperature=350, velocity=[0, 0, 2.5], vel_rate=2.0, noise=0.5, breakup=0.7,
            noise_scale=1.0, churn=2, seed=43),
        Ring([20, 20, 0.25], [5, 0.8, 0.25], t0=0.1, t1=2.0, fade_out=1.2, density=0.18, radial=1.8, grow=4.0, grow_decay=1.4, noise=0.7, breakup=0.95, noise_scale=0.9,
            seed=44),
    ],
    obstacles=[],
    particles=[],
    # 見た目
    look=dict(FIREBALL, density_scale=4.6, anisotropy=0.15, step_scale=1.2, albedo_ramps=[(2, 0.8, 3.5, (0.72, 0.55, 0.36))], bounces=4, albedo=(0.85, 0.83, 0.79), emission=6, flame_emission=0.8, temp_bias=1500, emission_start=420, glare=0.3),
    sky=dict(zenith=(0.18, 0.31, 0.56), horizon=(0.42, 0.46, 0.48), strength=1.1, clouds=0.15),
    suns=[dict(direction=(-0.8, -0.35, 0.45), strength=5.6, color=(1.0, 0.9, 0.76)), dict(direction=(0.75, -0.6, 0.3), strength=0.45, color=(0.36, 0.45, 0.85), shadow=False)],
    scenery=_moab_scenery,
    # sky は序盤のフィルムの色かぶり
    anim=dict(sky=[(1.2, (0.48, 0.47, 0.28), (0.21, 0.32, 0.32), 1.1), (2.6, (0.42, 0.46, 0.48), (0.18, 0.31, 0.56), 1.1)],
              exposure=[(0.0, 0.55), (0.15, -0.35), (1.2, -0.45), (2.2, 0.0)],
              lights=[dict(position=(20, 20, 3), color=(1.0, 0.85, 0.6), radius=3.0, energy=[(0.0, 3.1e4), (0.14, 5.3e3), (1.2, 0.0)])]),
)

shot("castle-bravo-mushroom",
    category='A',
    domain=[48, 48, 48],
    res=192,
    fps=30,
    duration=6.4,
    substeps=3,
    time_scale=2.5,
    camera=dict(position=[24, -56, 6], target=[24, 24, 18], vfov=34, resolution=[800, 600]),
    physics=dict(burn_rate=1.0, heat_k=1700, max_temp_k=2000, soot_yield=0.5, expansion=0.3, cooling=0.006, temp_diss=0.01, dens_diss=0.004, soot_weight=0.02,
        turbulence=0.3, turb_scale=5.0, vorticity=1.6, buoyancy=0.003, strat_lapse=90, strat_height=17, sponge_rate=1.0, upres=2, upres_turb=1.0),
    sources=[
        Sphere([24, 24, 10], [9.5, 9.5, 9.5], set=1, t0=0, t1=0.01, temperature=2000, density=1.2, noise=0.3, breakup=0.5, noise_scale=2.5, seed=51),
        Sphere([24, 24, 8], [5, 5, 5], t0=0, t1=0.8, density=1.0, temperature=1900, expansion=0.25, velocity=[0, 0, 3], vel_rate=2, noise=0.4, breakup=0.6,
            noise_scale=2.0, churn=0.6, seed=52),
        Cylinder([24, 24, 1.5], [1.3, 1.3, 1.5], t0=0.5, t1=7, fade_out=3, density=0.45, temperature=300, velocity=[0, 0, 1.5], vel_rate=2, noise=0.5, breakup=0.7,
            noise_scale=1.2, churn=0.6, seed=53),
    ],
    obstacles=[],
    particles=[],
    features=dict(upres=0),
    # 見た目
    look=dict(FIREBALL, density_scale=2.0, bounces=4, albedo=(0.98, 0.95, 0.74), emission_mask=0.15, emission=0.7, flame_emission=0.3, temp_scale=0.9, temp_bias=2100, emission_start=60, emission_power=1.5, emission_tint=(1.0, 0.95, 0.55), glare=0.5),
    sky=dict(zenith=(0.85, 0.42, 0.05), horizon=(1.0, 0.72, 0.18), strength=0.9, clouds=0.25, cloud_color=(1.0, 0.8, 0.3)),
    suns=[dict(direction=(-0.55, -0.7, 0.45), strength=5.5, color=(1.0, 0.92, 0.58))],
    scenery=lambda s: [
        Plane((24, 648, 0), (3000, 2000), color=(0.16, 0.075, 0.012), rough=0.45, noise=0.4, noise_scale=3.0),
        # ウィルソン雲の円盤 (衝撃波後の凝結)
        Ellipsoid((24, 24, 25), (26, 16, 1.1), haze=0.05, color=(1.0, 0.95, 0.5), glow=1.3, show=(1.2, 99)),
        Ellipsoid((20, 18, 21), (20, 12, 0.7), haze=0.055, color=(1.0, 0.92, 0.45), glow=1.2, show=(1.6, 9)),
        Ellipsoid((28, 28, 17.5), (24, 14, 0.6), haze=0.035, color=(1.0, 0.86, 0.34), glow=1.1, show=(2.0, 12)),
    ],
    # sky は (時刻, 地平線, 天頂, 明るさ): フィルムの露出と色の推移
    anim=dict(sky=[(0.0, (1.0, 0.16, 0.05), (0.55, 0.02, 0.02), 0.9), (1.0, (1.0, 0.55, 0.12), (0.8, 0.25, 0.04), 1.1), (2.6, (0.95, 0.85, 0.2), (0.75, 0.55, 0.06), 1.1),
                   (6.0, (1.0, 0.72, 0.18), (0.8, 0.4, 0.05), 0.95), (10.0, (0.55, 0.16, 0.03), (0.06, 0.02, 0.01), 0.75), (13.0, (0.07, 0.025, 0.012), (0.004, 0.002, 0.003), 0.7),
                   (15.5, (0.012, 0.006, 0.005), (0.0008, 0.0008, 0.0015), 0.7)],
              sun=[(0, 1.0), (2.6, 7.0), (10.0, 7.0), (15.5, 2.6)],
              lights=[dict(position=(24, 22, 26), color=(1.0, 0.72, 0.45), radius=8.0, energy=[(0, 0.0), (8, 0.0), (11.5, 3.5e4), (15, 1.9e5)])]),
)

shot("bam-castor-bleve",
    category='A',
    domain=[36, 36, 28],
    res=192,
    fps=30,
    duration=7.2,
    substeps=2,
    time_scale=1.0,
    camera=dict(position=[18, -11, 4.5], target=[18, 18, 8], vfov=46, resolution=[800, 600]),
    physics=dict(burn_rate=1.6, ignition_k=250, heat_k=1700, max_temp_k=1750, soot_yield=2.0, expansion=0.45, cooling=0.18, temp_diss=0.15, dens_diss=0.12,
        dens_diss_core=3.0, soot_weight=0.2, turbulence=14, turb_scale=2.0, vorticity=12, buoyancy=0.012, upres=2, upres_turb=1.2, upres_shell=0.4, rad_opacity=1.5,
        rad_length=1.5),
    sources=[
        Sphere([18, 18, 3], [3.5, 3.5, 3.5], set=1, t0=0.0, t1=0.01, fuel=2.5, temperature=1700, density=0.4, radial=13, velocity=[0, 0, 4], noise=0.5, breakup=0.5,
            noise_scale=2.0, seed=61),
        Sphere([18, 18, 3], [3.5, 3.5, 3.0], t0=0, t1=1.6, fade_out=0.8, fuel=4.0, temperature=1500, expansion=1.5, radial=8, velocity=[0, 0, 5], vel_rate=3, noise=0.7,
            breakup=0.8, noise_scale=1.2, churn=3, seed=62),
        Box([18, 18, 0.4], [4, 2.5, 0.4], t0=0, t1=8, fuel=1.0, temperature=900, density=0.6, velocity=[0, 0, 3], noise=0.3, breakup=0.8, noise_scale=0.8, churn=4,
            seed=63),
        Ellipsoid([18, 13, 2.5], [6, 4, 2.5], t0=0.4, t1=2.4, fade_out=1.5, fuel=1.3, temperature=1300, expansion=0.6, velocity=[0, -6, 2], vel_rate=2, noise=0.7,
            breakup=0.8, noise_scale=1.5, churn=3, seed=64),
        Box([18, 16, 0.8], [6, 3, 0.8], t0=1.5, t1=7.2, density=0.25, temperature=500, velocity=[0, -1, 2.5], vel_rate=1, noise=0.6, breakup=0.8, noise_scale=1.8,
            churn=2, seed=65),
        Sphere([15, 6, 3], [1.89, 1.89, 1.89], t0=2.6, t1=3.0500000000000003, density=40.0, temperature=150, velocity=[-1.5, -7, 4], vel_rate=8, noise=0.7, breakup=0.8,
            noise_scale=0.8, churn=2, seed=80),
        Sphere([21.5, 7, 2.5], [1.62, 1.62, 1.62], t0=3.0, t1=3.45, density=40.0, temperature=150, velocity=[1, -8, 5], vel_rate=8, noise=0.7, breakup=0.8,
            noise_scale=0.8, churn=2, seed=81),
        Sphere([17, 5, 2], [2.0250000000000004, 2.0250000000000004, 2.0250000000000004], t0=3.9, t1=4.35, density=40.0, temperature=150, velocity=[-0.5, -5, 3],
            vel_rate=8, noise=0.7, breakup=0.8, noise_scale=0.8, churn=2, seed=82),
        Sphere([22, 6, 2], [1.7550000000000001, 1.7550000000000001, 1.7550000000000001], t0=4.4, t1=4.8500000000000005, density=40.0, temperature=150,
            velocity=[1.5, -4, 4], vel_rate=8, noise=0.7, breakup=0.8, noise_scale=0.8, churn=2, seed=83),
        Sphere([14, 5, 2], [2.16, 2.16, 2.16], t0=4.8, t1=5.25, density=40.0, temperature=150, velocity=[0, -4, 3], vel_rate=8, noise=0.7, breakup=0.8, noise_scale=0.8,
            churn=2, seed=84),
    ],
    obstacles=[
        Box([10, 16, 1], [6, 3, 2], look='none', solid=1, shape='box'),
        Box([27, 16, 1], [6, 3, 2], look='none', solid=1, shape='box'),
    ],
    particles=[
        dict(type='debris', count=250, t=0.03, center=[18, 18, 2], radius=2, speed_min=6, speed_max=26, up=0.4, size_min=0.08, size_max=0.5, life_min=1, life_max=4,
            trails=10, trail_density=2, trail_temp=500, trail_fuel=1, trail_radius=0.6, trail_time=1.0),
        dict(type='debris', count=60, t=0.05, center=[18, 12, 2], radius=2, speed_min=5, speed_max=16, up=0.6, size_min=0.25, size_max=0.8, life_min=3, life_max=7,
            dir=[0, -1, 0.5], spread=0.8, drag=0.3),
    ],
    features=dict(upres=0),
    # 見た目
    look=dict(FIREBALL, hot_clear=0.5, step_scale=1.85, dense_albedo=((0.14, 0.065, 0.028), 0.8, 3.0), density_scale=3.0, bounces=1, albedo=(0.72, 0.42, 0.22), emission=2.1, flame_emission=0.45, temp_bias=800, temp_scale=1.0, emission_start=180, emission_power=1.6, emission_tint=(1.0, 0.6, 0.36), glare=0.05),
    sky=dict(zenith=(0.22, 0.20, 0.20), horizon=(0.50, 0.33, 0.24), clouds=0.3, cloud_color=(0.4, 0.3, 0.25)),
    suns=[dict(direction=(0.5, -0.6, 0.55), strength=2.2, color=(1.0, 0.85, 0.7))],
    scenery=lambda s: [
        Plane((0, 36, 0), (4000, 4000), color=(0.17, 0.11, 0.065), noise=0.4, noise_scale=3.0),
        *trees(80, (-90, 130), (73, 89), 9, color=(0.02, 0.035, 0.012)),
        Rod((14.5, 16.5, 1.6), (21.5, 16.5, 1.6), 1.3, color=(0.45, 0.43, 0.40), metal=0.5),  # タンク
        *[Box((x, 16.5, 0.25), (0.5, 2.8, 0.5), color=(0.1, 0.08, 0.06)) for x in (15.5, 18, 20.5)],
        *[Ellipsoid((x, y, -r * 0.45), (r * 1.4, r, r * 0.9), color=(0.33, 0.20, 0.09)) for x, y, r in ((5, 14, 6), (10, 10, 4), (31, 13, 5.5), (36, 18, 6), (-2, 18, 7))],
        *[Rod((x, y, 0), (x + lean, y, h), r, color=DARK) for x, y, h, lean, r in ((14.6, -2.5, 5.2, 0.35, 0.18), (16.0, -1.5, 3.4, -0.3, 0.13), (20.8, -2.0, 4.4, -0.55, 0.17), (22.4, -3.0, 2.6, 0.7, 0.12))],
    ],
    anim=dict(sun=[(0.0, 2.2), (3.0, 3.5), (7.2, 9.0)],
              exposure=[(0.0, 1.3), (0.3, 0.0), (1.6, 0.0), (3.1, 0.45), (5.1, 1.45), (7.2, 2.3)],
              lights=[dict(position=(18, 9, 6), color=(1.0, 0.45, 0.15), radius=3.0, energy=[(0.0, 4.0e4), (0.25, 5.0e3), (3.0, 8.0e3), (5.1, 7.0e4), (7.2, 6.0e4)])]),
)

shot("slowmo-petrol-fireball",
    category='A',
    domain=[9, 9, 7.5],
    res=192,
    fps=30,
    duration=4.0,
    substeps=2,
    time_scale=0.3,
    camera=dict(position=[4.5, 0.8, 3.3], target=[4.5, 4.5, 1], vfov=44, resolution=[960, 540]),
    physics=dict(burn_rate=6, ignition_k=250, heat_k=1900, max_temp_k=2000, soot_yield=0.8, expansion=0.3, cooling=2.2, temp_diss=0.6, dens_diss=0.08,
        dens_diss_core=3.0, soot_weight=0.5, turbulence=10, turb_scale=0.5, vorticity=10, buoyancy=0.012, upres=2, upres_turb=1.0, upres_shell=0.8, rad_opacity=14.0,
        rad_length=0.3),
    sources=[
        Sphere([4.5, 4.5, 0.7], [0.8, 0.8, 0.8], set=1, t0=0, t1=0.01, fuel=0.6, temperature=2000, density=0.3, radial=7.0, velocity=[0, 0, 3], noise=0.6, breakup=0.6,
            noise_scale=0.25, seed=71),
        Ellipsoid([4.2, 4.2, 0.5], [1.7, 1.4, 0.9], t0=0, t1=0.85, fade_out=0.35, density=11, radial=4.5, velocity=[-0.6, -0.8, 1], vel_rate=6, noise=0.7, breakup=0.8,
            noise_scale=0.3, seed=72, churn=3),
        Ellipsoid([4.9, 5.1, 2], [1.5, 1.1, 0.9], t0=0.22, t1=0.45, fuel=2.4, velocity=[0, 0, 1], vel_rate=2, noise=0.6, breakup=0.7, noise_scale=0.4, churn=3, seed=73),
        Sphere([5.2, 5.2, 2.4], [0.4, 0.4, 0.4], t0=0.34, t1=0.5, temperature=1800, fuel=1.0, expansion=2.0, radial=2.0, noise=0.5, noise_scale=0.3, seed=74),
        Ellipsoid([4.4, 4.4, 1], [2.0, 1.6, 1.1], t0=0.45, t1=0.75, fade_out=0.2, fuel=7.0, temperature=1100, expansion=1.2, radial=1.5, velocity=[0, -1, 1.5],
            vel_rate=2, noise=0.7, breakup=0.8, noise_scale=0.35, churn=4, seed=75),
        Ring([4.5, 4.2, 0.25], [1.8, 0.7, 0.25], t0=0.05, t1=0.9, fade_out=0.4, density=9, temperature=0, velocity=[-0.5, -0.8, 0.5], radial=2.5, vel_rate=4, noise=0.7,
            breakup=0.85, noise_scale=0.35, churn=3, seed=79),
    ],
    obstacles=[
        Box([3.25, 2.9, 0.85], [1.1, 0.6, 0.75], look='concrete', color=[0.14, 0.13, 0.11], shape='box'),
        Box([3.05, 2.75, 0.25], [1.6, 0.8, 0.5], look='concrete', color=[0.1, 0.09, 0.075], shape='box'),
    ],
    particles=[
        dict(type='debris', count=350, t=0.0, center=[4.5, 4.5, 0.5], radius=0.3, speed_min=3, speed_max=14, up=0.45, size_min=0.01, size_max=0.07, life_min=0.6,
            life_max=2),
        dict(type='spark', count=150, t=0.3, center=[4.7, 4.7, 1], radius=0.8, speed_min=2, speed_max=7, size_min=0.008, size_max=0.02, life_min=0.3, life_max=1),
    ],
    # 見た目
    look=dict(FIREBALL, hot_clear=0.55, density_scale=30, albedo=(0.86, 0.86, 0.88), hot_albedo=(0.3, 0.27, 0.24), bounces=2, emission=40, flame_emission=2.0, temp_bias=950, emission_start=420, debris_color=(0.03, 0.025, 0.02)),
    sky=dict(zenith=(0.10, 0.09, 0.07), horizon=(0.17, 0.14, 0.10)),
    suns=[dict(direction=(-0.6, -0.5, 0.6), strength=2.5, color=(1.0, 0.9, 0.75))],
    scenery=lambda s: [
        Plane((0, 9, 0), (4000, 4000), color=(0.17, 0.11, 0.065), noise=0.4, noise_scale=3.0),
        *[Box(o.center, o.size, color=(0.14, 0.11, 0.08)) for o in s["sim"]["obstacles"]],
        *[Sphere((x, y, 0), 0.01 + 0.035 * u, color=(0.16, 0.13, 0.09)) for x, y, u in rows(200, (-1, 10), (1, 10), 4)],
        Cylinder((4.5, 4.5, 0.19), (0.3, 0.3, 0.38), color=(0.75, 0.73, 0.68), rough=0.3),
        Box((4.5, 4.67, 0.6), (0.4, 0.16, 0.42), color=(0.75, 0.73, 0.68), rough=0.3),
    ],
    anim=dict(exposure=[(0.0, 0.0), (0.06, -0.8), (0.3, -0.7), (0.45, 0.0), (0.6, 0.45), (0.8, 0.45), (1.05, -2.3)]),
)

# ══ B: 火災 ═══════════════════════════════════════════════
_arff_ellipsoid = dict(temperature=1100, vel_rate=3, noise=0.5, breakup=0.95, churn=4)
shot("arff-fuel-fire-iwakuni",
    category='B',
    domain=[18, 12, 9],
    res=192,
    fps=30,
    duration=9.5,
    substeps=2,
    time_scale=1.0,
    camera=dict(position=[8, -13, 1.3], target=[8, 4, 1.93], vfov=30, resolution=[960, 540]),
    physics=dict(burn_rate=3.0, ignition_k=250, heat_k=1900, max_temp_k=2000, soot_yield=0.11, expansion=0.3, cooling=1.0, temp_diss=0.15, dens_diss=0.8,
        dens_diss_core=3.0, soot_weight=0.5, turbulence=22, turb_scale=1.1, vorticity=20, buoyancy=0.011, wind=[0.5, 0, 0], mixing=0.95, flame_decay=9, flame_gain=10,
        sponge_cells=6, turb_evolve=2, upres=2, upres_turb=1.6, upres_rate=5, maccormack=0),
    sources=[
        Ellipsoid([13.5, 8, 0.2], [1.04, 0.96, 0.3], t0=1.4, fade_in=1.0, fuel=2.1, velocity=[0, 0, 0.6], noise_scale=0.8, seed=81, flicker=0.4, **_arff_ellipsoid),
        Ellipsoid([14.8, 7, 0.2], [1.16, 0.98, 0.3], t0=1.2, fade_in=1.0, fuel=2.49, velocity=[0, 0, 0.6], noise_scale=0.8, seed=82, flicker=0.4, **_arff_ellipsoid),
        Ellipsoid([12.6, 8.5, 0.2], [1.35, 1.02, 0.3], t0=1.7, fade_in=1.0, fuel=2.17, velocity=[0, 0, 0.6], noise_scale=0.8, seed=83, flicker=0.4, **_arff_ellipsoid),
        Ellipsoid([12, 6.5, 0.2], [1.05, 1.12, 0.3], t0=2.3, fade_in=1.0, fuel=2.37, velocity=[0, 0, 0.6], noise_scale=0.8, seed=84, flicker=0.4, **_arff_ellipsoid),
        Ellipsoid([13.8, 6.5, 0.2], [1.16, 1.2, 0.3], t0=2.1, fade_in=1.0, fuel=2.59, velocity=[0, 0, 0.6], noise_scale=0.8, seed=85, flicker=0.4, **_arff_ellipsoid),
        Ellipsoid([11, 8, 0.2], [1.47, 0.95, 0.3], t0=2.4, fade_in=1.0, fuel=2.77, velocity=[0, 0, 0.6], noise_scale=0.8, seed=86, flicker=0.4, **_arff_ellipsoid),
        Ellipsoid([15.8, 8.5, 0.2], [1.12, 1.02, 0.3], t0=1.2, fade_in=1.0, fuel=3.01, velocity=[0, 0, 0.6], noise_scale=0.8, seed=87, flicker=0.4, **_arff_ellipsoid),
        Ellipsoid([10.9, 6.5, 0.2], [1.31, 1.08, 0.3], t0=2.6, fade_in=1.0, fuel=2.8, velocity=[0, 0, 0.6], noise_scale=0.8, seed=88, flicker=0.4, **_arff_ellipsoid),
        Ellipsoid([14.5, 9.5, 0.2], [1.07, 1.08, 0.3], t0=2.0, fade_in=1.0, fuel=2.72, velocity=[0, 0, 0.6], noise_scale=0.8, seed=89, flicker=0.4, **_arff_ellipsoid),
        Ellipsoid([4.9, 6.5, 0.2], [0.91, 0.84, 0.3], t0=1.9, fade_in=1.0, fuel=2.94, velocity=[0, 0, 0.6], noise_scale=0.8, seed=95, flicker=0.4, **_arff_ellipsoid),
        Ellipsoid([4.7, 6, 0.2], [0.91, 0.84, 0.3], t0=2.4, fade_in=1.0, fuel=2.66, velocity=[0, 0, 0.6], noise_scale=0.8, seed=96, flicker=0.4, **_arff_ellipsoid),
        Ellipsoid([4.3, 9, 0.2], [0.91, 0.84, 0.3], t0=2.8, fade_in=1.0, fuel=3.54, velocity=[0, 0, 0.6], noise_scale=0.8, seed=97, flicker=0.4, **_arff_ellipsoid),
        Ellipsoid([10.6, 6.5, 0.2], [0.91, 0.84, 0.3], t0=2.8, fade_in=1.0, fuel=2.08, velocity=[0, 0, 0.6], noise_scale=0.8, seed=98, flicker=0.4, **_arff_ellipsoid),
        Ellipsoid([8, 11.2, 0.2], [0.91, 0.84, 0.3], t0=3.0, fade_in=1.0, fuel=3.38, velocity=[0, 0, 0.6], noise_scale=0.8, seed=99, flicker=0.4, **_arff_ellipsoid),
        Ellipsoid([10.8, 10.3, 0.2], [0.91, 0.84, 0.3], t0=2.4, fade_in=1.0, fuel=2.37, velocity=[0, 0, 0.6], noise_scale=0.8, seed=100, flicker=0.4, **_arff_ellipsoid),
        Ellipsoid([5.5, 6.2, 0.25], [0.8, 0.8, 0.4], t0=2.3, fade_in=1.0, fuel=4.5, velocity=[0, 0, 2], noise_scale=0.7, seed=120, flicker=0.6, **_arff_ellipsoid),
        Ellipsoid([10.6, 6, 0.25], [0.8, 0.8, 0.4], t0=1.8, fade_in=1.0, fuel=4.5, velocity=[0, 0, 2], noise_scale=0.7, seed=121, flicker=0.6, **_arff_ellipsoid),
        Ellipsoid([11.8, 5.8, 0.25], [0.8, 0.8, 0.4], t0=1.6, fade_in=1.0, fuel=4.0, velocity=[0, 0, 2], noise_scale=0.7, seed=122, flicker=0.6, **_arff_ellipsoid),
        Ellipsoid([4.4, 7, 0.25], [0.8, 0.8, 0.4], t0=2.7, fade_in=1.0, fuel=3.5, velocity=[0, 0, 2], noise_scale=0.7, seed=123, flicker=0.6, **_arff_ellipsoid),
        Ellipsoid([5.8, 5.2, 0.35], [0.55, 0.8, 0.45], t0=1.5, fade_in=1.0, fuel=2.4, velocity=[0, 0, 1.6], noise_scale=0.8, seed=201, flicker=0.4, **_arff_ellipsoid),
        Ellipsoid([10.3, 5.3, 0.35], [0.65, 0.8, 0.45], t0=1.6, fade_in=1.0, fuel=2.6, velocity=[0, 0, 1.6], noise_scale=0.8, seed=202, flicker=0.4, **_arff_ellipsoid),
        Ellipsoid([10.9, 6, 0.35], [0.9, 0.8, 0.45], t0=1.5, fade_in=1.0, fuel=2.6, velocity=[0, 0, 1.6], noise_scale=0.8, seed=203, flicker=0.4, **_arff_ellipsoid),
        Ellipsoid([5.3, 6.2, 0.35], [0.8, 0.8, 0.45], t0=1.9, fade_in=1.0, fuel=2.2, velocity=[0, 0, 1.6], noise_scale=0.8, seed=204, flicker=0.4, **_arff_ellipsoid),
        Ellipsoid([5.95, 3.4, 1], [0.5, 0.45, 1.0], t0=2.6, fade_in=1.0, fuel=3.2, velocity=[0, 0, 2], noise_scale=0.8, seed=211, flicker=0.4, **_arff_ellipsoid),
        Ellipsoid([10.05, 3.4, 1], [0.5, 0.45, 1.0], t0=2.3, fade_in=1.0, fuel=3.2, velocity=[0, 0, 2], noise_scale=0.8, seed=212, flicker=0.4, **_arff_ellipsoid),
        Ellipsoid([15.9, 9, 0.2], [0.45, 0.45, 0.25], t0=0.2, fade_in=0.6, fuel=1.6, velocity=[0, 0, 0.6], noise_scale=0.8, seed=870, flicker=0.4, **_arff_ellipsoid),
    ],
    obstacles=[
        Box([8, 9.5, 2.5], [3.8, 11.5, 3.6], look='none', shape='box'),
    ],
    particles=[],
    # 見た目
    look=dict(FIRE, density_scale=3.0, albedo=(0.2, 0.18, 0.17), hot_clear=0.85, flame_sigma=2.5, flame_power=2.0, flame_radiance=2.4, emission_power=2.5, emission_start=100,
              temp_bias=350, emission_tint=(1.0, 0.72, 0.55), glare=0.08, view="AgX", exposure=-0.25),
    sky=dict(zenith=(0.32, 0.50, 0.90), horizon=(0.75, 0.88, 1.08)),
    suns=[dict(direction=(-0.55, -0.6, 0.55), strength=2.6)],
    scenery=lambda s: [
        Plane((0, 0, 0), (4000, 4000), color=(0.09, 0.09, 0.1), rough=0.35, noise=0.5, noise_scale=4.0),
        # 焼けた輸送機の模型: 胴体・尾部の塔・主翼・エンジン
        Rod((8, 4.6, 2.0), (8, 14, 2.0), 2.0, color=(0.022, 0.018, 0.016), metal=0.55),
        Sphere((8, 4.6, 2.0), 2.0, color=(0.022, 0.018, 0.016), metal=0.55),
        Box((11.7, 6, 5.7), (4.2, 1.4, 0.5), color=STEEL, metal=0.7),
        *[Rod((x, 6, 2.0), (x, 6, 5.6), r, color=STEEL, metal=0.7) for x, r in ((10.6, 0.2), (11.1, 0.12))],
        Box((3.5, 5.6, 3.2), (8.0, 1.6, 0.35), color=(0.022, 0.018, 0.016), metal=0.55),
        *[Rod((x, y, z), (x, y + 1.6, z), r, color=DARK, metal=0.5) for x, y, z, r in ((2.0, 3.4, 1.5, 1.0), (5.2, 5.0, 2.2, 0.8), (10.3, 5.6, 4.9, 0.42))],
        *[Rod((x, 3.6, 0), (x, 3.6, 1.3), 0.14, color=STEEL) for x in (1.0, 2.4, 5.6)],
        Rod((11.5, 2.6, 0.45), (18, 2.6, 0.3), 0.13, color=STEEL),  # 燃料配管
        Rod((-4, -2, 0.06), (20, -2, 0.06), 0.055, color=(0.35, 0.36, 0.37), metal=0.6),  # 縁石
        # 遠景: 草地・車両・山
        Plane((8, 190, 0.02), (900, 260), color=(0.13, 0.15, 0.06), noise=0.5, noise_scale=8),
        *[Box((8 + x, y, 1.2), (6 + 8 * u, 5, 2.5), color=(0.4, 0.42, 0.45)) for x, y, u in rows(12, (-150, 150), (160, 220), 7)],
        *[Ellipsoid((x, 912, 0), (180, 40, 25 + 20 * u), color=(0.20, 0.29, 0.43)) for x, _, u in rows(14, (-900, 900), (0, 1), 5)],
    ],
)

_ul_ellipsoid = dict(temperature=1100, velocity=[0, 0, 0.8], vel_rate=2, noise=0.5, breakup=0.9, churn=4, flicker=0.3)
shot("ul-fsri-room-flashover",
    category='B',
    domain=[6, 5, 3.6],
    res=144,
    fps=30,
    duration=8.5,
    substeps=2,
    time_scale=1.0,
    camera=dict(position=[3, -8, 1.25], target=[3, 1, 1.74], vfov=26, resolution=[760, 560]),
    physics=dict(burn_rate=3.0, ignition_k=250, heat_k=1900, max_temp_k=2000, soot_yield=0.45, expansion=0.15, cooling=0.5, temp_diss=0.15, dens_diss=0.06,
        dens_diss_core=3.0, soot_weight=0.5, turbulence=4, turb_scale=0.45, vorticity=8, buoyancy=0.014, sponge_cells=3, mixing=0.7, flame_decay=12, flame_gain=8,
        maccormack=0, upres=2, upres_turb=1.6, upres_rate=5),
    sources=[
        Box([3, 2.8, 2.75], [2.2, 1.6, 0.28], set=1, t0=0, t1=0.04, density=0.9, temperature=180, noise=0.5, breakup=0.7, noise_scale=0.6, seed=7),
        Ellipsoid([4.65, 3.15, 0.65], [0.42, 0.4, 0.35], t0=0, fade_in=0.0, fuel=5.0, noise_scale=0.25, seed=91, **_ul_ellipsoid),
        Ellipsoid([4.95, 3.4, 0.9], [0.25, 0.3, 0.55], t0=0, fade_in=0.0, fuel=3.5, noise_scale=0.25, seed=92, **_ul_ellipsoid),
        Ellipsoid([4.45, 2.55, 0.12], [0.45, 0.4, 0.1], t0=0.8, fade_in=0.8, fuel=2.5, noise_scale=0.25, seed=93, **_ul_ellipsoid),
        Ellipsoid([3, 4, 0.6], [0.3, 0.35, 0.25], t0=3.0, fade_in=2.0, fuel=3.0, noise_scale=0.25, seed=94, **_ul_ellipsoid),
        Box([3.2, 2.8, 2.75], [1.9, 1.5, 0.22], t0=3.0, t1=6.5, fade_in=1.0, fuel=1.5, temperature=150, noise=0.5, breakup=0.9, noise_scale=0.45, churn=2, seed=95),
        Ellipsoid([1.9, 4, 0.75], [1.2, 0.45, 0.3], t0=5.6, fade_in=0.8, fuel=3.4, noise_scale=0.3, seed=96, **_ul_ellipsoid),
        Ellipsoid([3.2, 2.4, 0.12], [1.5, 1.1, 0.12], t0=6.0, fade_in=0.8, fuel=3.4, noise_scale=0.35, seed=97, **_ul_ellipsoid),
        Ellipsoid([1.3, 1.5, 0.65], [0.45, 0.4, 0.3], t0=6.6, fade_in=0.8, fuel=3.4, noise_scale=0.25, seed=98, **_ul_ellipsoid),
        Ellipsoid([3.27, 1.65, 0.65], [0.45, 0.25, 0.1], t0=6.8, fade_in=0.8, fuel=3.4, noise_scale=0.25, seed=99, **_ul_ellipsoid),
    ],
    obstacles=[
        Box([3, 4.625, 1.5], [5.0, 0.25, 3.0], look='none', shape='box'),
        Box([0.625, 2.75, 1.5], [0.25, 3.5, 3.0], look='none', shape='box'),
        Box([5.375, 2.75, 1.5], [0.25, 3.5, 3.0], look='none', shape='box'),
        Box([3, 2.75, 3.125], [5.0, 3.5, 0.25], look='none', shape='box'),
        Box([3, 0.95, 2.93], [4.5, 0.12, 0.3], look='none', shape='box'),
        Box([1.95, 3.95, 0.25], [2.4, 0.9, 0.42], look='none', shape='box'),
        Box([1.95, 4.32, 0.75], [2.4, 0.25, 0.65], look='none', shape='box'),
        Box([4.7, 3.25, 0.25], [0.85, 0.8, 0.4], look='none', shape='box'),
        Box([1.22, 1.45, 0.3], [0.85, 0.8, 0.5], look='none', shape='box'),
        Box([3.27, 1.65, 0.57], [1.0, 0.55, 0.07], look='none', shape='box'),
    ],
    particles=[],
    output_every=2,
    warmup=1.5,
    # 見た目
    look=dict(FIRE, density_scale=4.0, albedo=(0.22, 0.09, 0.065), hot_clear=0.55, flame_sigma=5.0, flame_power=2.0, flame_radiance=4.0, emission_power=3.0, emission_start=150,
              temp_bias=700, emission=0.2, emission_tint=(1.0, 0.93, 0.96), glare=0.45, glare_threshold=1.2, view="AgX", exposure=0.3, bounces=1, step_scale=3.0,
              albedo_ramps=[(2, 2.7, 1.7, (0.07, 0.035, 0.028))]),
    sky=dict(zenith=(0.012, 0.012, 0.013), horizon=(0.03, 0.03, 0.032)),
    suns=[],
    scenery=lambda s: [
        Plane((3, 2, 0), (40, 40), color=(0.12, 0.09, 0.06), rough=0.7, noise=0.3, noise_scale=0.6),
        # 部屋: 奥壁・左右の壁・天井 (開口 y=1)
        Box((3.0, 4.625, 1.5), (5.0, 0.25, 3.0), color=(0.55, 0.45, 0.33)),
        *[Box((x, 2.75, 1.5), (0.25, 3.5, 3.0), color=(0.55, 0.45, 0.33)) for x in (0.625, 5.375)],
        Box((3.0, 2.75, 3.125), (5.0, 3.5, 0.25), color=(0.35, 0.28, 0.2)),
        *[Box((x, 0.92, 2.0), (1.6, 0.12, 4.2), color=(0.06, 0.065, 0.068)) for x in (-0.05, 6.05)],
        Box((3.0, 0.92, 3.6), (4.5, 0.12, 1.2), color=(0.06, 0.065, 0.068)),
        # 開口の赤い枠
        *[Rod(a, b, 0.012, color=(0.35, 0.008, 0.006)) for a, b in (((0.93, 0.7, 3.02), (5.07, 0.7, 3.02)), ((0.93, 0.7, 0), (0.93, 0.7, 3.02)), ((5.07, 0.7, 0), (5.07, 0.7, 3.02)))],
        # ソファ・燃える一人掛け・手前の白い椅子・テーブル
        Box((1.95, 3.95, 0.22), (2.4, 0.95, 0.34), color=(0.33, 0.14, 0.055), rough=1.0),
        Box((1.95, 4.32, 0.72), (2.4, 0.28, 0.72), color=(0.33, 0.14, 0.055), rough=1.0),
        *[Box((x, 3.9, 0.45), (0.24, 0.95, 0.58), color=(0.33, 0.14, 0.055), rough=1.0) for x in (0.86, 3.05)],
        Box((4.7, 3.25, 0.28), (0.9, 0.85, 0.42), color=(0.66, 0.60, 0.52), yaw=-0.35),
        Box((4.82, 3.55, 0.75), (0.85, 0.24, 0.75), color=(0.66, 0.60, 0.52), yaw=-0.35),
        Box((1.22, 1.45, 0.28), (0.9, 0.85, 0.48), color=(0.66, 0.60, 0.52), yaw=0.25),
        Box((0.92, 1.5, 0.72), (0.25, 0.85, 0.75), color=(0.66, 0.60, 0.52), yaw=0.25),
        Box((3.27, 1.65, 0.57), (1.0, 0.55, 0.06), color=WOOD, rough=0.35),
        *[Box((x, y, 0.28), (0.07, 0.07, 0.56), color=WOOD) for x in (2.82, 3.72) for y in (1.87, 1.43)],
        Cylinder((3.22, 1.65, 0.65), (0.34, 0.34, 0.11), color=(0.12, 0.07, 0.03)),
        Cylinder((1.55, 0.98, 0.15), (0.4, 0.4, 0.3), color=(0.32, 0.18, 0.06)),
    ],
    anim=dict(lights=[dict(position=(2.2, -2.5, 2.3), color=(0.9, 0.93, 1.0), area=2.5, target=(3, 3, 0.8), energy=[(0, 260)]),
                      dict(position=(4.75, 3.1, 0.9), color=(1.0, 0.5, 0.18), radius=0.25, energy=[(0, 25)])]),
)


def _usfs_scenery(s):
    """枯れ草の斜面・火線の燃え跡・ドリップトーチを持つ隊員・ナラの疎林。"""
    line = s["sim"]["fireline"]
    out = [Plane((5, 0, 0), (4000, 4000), color=(0.20, 0.16, 0.07), noise=0.55, noise_scale=1.0)]
    for x, y, u in rows(1400, (-9, 19), (0, 9), 12):  # 枯れ草 (細い棒)
        if min(math.hypot(x - a, y - b) for a, b in line) > 0.5:
            out.append(Rod((x, y, 0), (x + u - 0.5, y, 0.15 + 0.4 * u), 0.008, color=(0.52, 0.42, 0.30) if u < 0.6 else (0.17, 0.12, 0.065)))
    for i, ((x0, y0), (x1, y1)) in enumerate(zip(line, line[1:])):  # 着火の順に広がる燃え跡
        for k in range(12):
            u = (i + k / 12) / (len(line) - 1)
            out.append(Ellipsoid((x0 + (x1 - x0) * k / 12, y0 + (y1 - y0) * k / 12, 0.0), (0.1, 0.1, 0.01), color=(0.03, 0.007, 0.006), show=((u * 45 - 20) * 0.2, 1e9)))
    # 隊員
    out += [Rod((6.0 + d, 3.6, 0), (6.0, 3.6, 0.85), 0.08, color=(0.02, 0.022, 0.028)) for d in (-0.2, 0.2)]
    out += [Rod((6.0, 3.6, 0.85), (5.85, 3.5, 1.45), 0.19, color=(0.33, 0.24, 0.08)), Sphere((5.8, 3.45, 1.66), 0.11, color=(0.35, 0.18, 0.11)),
            Sphere((5.8, 3.46, 1.74), 0.14, color=(0.55, 0.02, 0.01), rough=0.3), Rod((5.75, 3.3, 1.0), (5.3, 3.0, 0.4), 0.015, color=(0.55, 0.02, 0.01))]
    for x, y, u in rows(90, (-16, 26), (7, 34), 21):  # 幹と樹冠
        out += [Rod((x, y, 0), (x + u - 0.5, y, 2.5 + 2 * u), 0.04 + 0.06 * u, color=(0.035, 0.028, 0.022)),
                Sphere((x, y, 3.2 + 2 * u), 0.7 + 0.8 * u, color=(0.17, 0.19, 0.11))]
    return out + trees(70, (-60, 70), (50, 80), 7, color=(0.20, 0.22, 0.14))


_usfs_ellipsoid = dict(temperature=900, density=0.0, velocity=[0.2, 0.04, 0.25], vel_rate=2, noise=0.6, breakup=0.95, noise_scale=0.09, churn=6)
shot("usfs-prescribed-burn-line",
    category='B',
    domain=[10, 8.333333, 4],
    res=192,
    fps=30,
    duration=7.5,
    substeps=2,
    time_scale=1.0,
    camera=dict(position=[5, -1.666667, 1.7], target=[5, 3.333333, 0.886], vfov=40, resolution=[960, 540]),
    physics=dict(burn_rate=6.0, ignition_k=250, heat_k=1900, max_temp_k=2000, soot_yield=0.4, expansion=0.0, cooling=5.0, temp_diss=0.15, dens_diss=0.35,
        dens_diss_core=3.0, soot_weight=0.5, turbulence=10, turb_scale=0.2, vorticity=10, buoyancy=0.004, wind=[0.55, 0.15, 0], wind_shear=1.5, mixing=0.7,
        flame_decay=16, flame_gain=10, turb_evolve=2, wind_rate=0.8, sponge_cells=4, upres=2, upres_turb=1.6, upres_rate=5),
    sources=[
        Ellipsoid([3.041, 2.050333, 0.07], [0.073, 0.059, 0.06], t0=0.0, fade_in=0.0, fuel=1.83, seed=100, flicker=0.75, **_usfs_ellipsoid),
        Ellipsoid([3.129, 2.251333, 0.07], [0.057, 0.046, 0.06], t0=0.0, fade_in=0.0, fuel=0.16, seed=101, flicker=0.95, **_usfs_ellipsoid),
        Ellipsoid([3.159, 2.260333, 0.07], [0.05, 0.04, 0.06], t0=0.0, fade_in=0.0, fuel=0.15, seed=102, flicker=0.8, **_usfs_ellipsoid),
        Ellipsoid([3.134, 2.314333, 0.07], [0.095, 0.076, 0.06], t0=0.0, fade_in=0.0, fuel=2.62, seed=103, flicker=0.63, **_usfs_ellipsoid),
        Ellipsoid([3.203, 2.309333, 0.07], [0.078, 0.062, 0.06], t0=0.0, fade_in=0.0, fuel=0.52, seed=104, flicker=0.85, **_usfs_ellipsoid),
        Ellipsoid([3.122, 2.377333, 0.07], [0.052, 0.042, 0.06], t0=0.0, fade_in=0.0, fuel=0.15, seed=105, flicker=0.75, **_usfs_ellipsoid),
        Ellipsoid([3.317, 2.200333, 0.07], [0.085, 0.068, 0.06], t0=0.0, fade_in=0.0, fuel=2.27, seed=106, flicker=0.78, **_usfs_ellipsoid),
        Ellipsoid([3.314, 2.394333, 0.07], [0.086, 0.069, 0.06], t0=0.0, fade_in=0.0, fuel=0.99, seed=107, flicker=0.66, **_usfs_ellipsoid),
        Ellipsoid([3.405, 2.406333, 0.07], [0.062, 0.05, 0.06], t0=0.0, fade_in=0.0, fuel=0.18, seed=108, flicker=0.64, **_usfs_ellipsoid),
        Ellipsoid([3.307, 2.440333, 0.07], [0.075, 0.06, 0.06], t0=0.0, fade_in=0.0, fuel=1.91, seed=109, flicker=0.97, **_usfs_ellipsoid),
        Ellipsoid([3.408, 2.473333, 0.07], [0.08, 0.064, 0.06], t0=0.0, fade_in=0.0, fuel=0.6, seed=110, flicker=0.91, **_usfs_ellipsoid),
        Ellipsoid([3.486, 2.413333, 0.07], [0.069, 0.055, 0.06], t0=0.0, fade_in=0.0, fuel=0.27, seed=111, flicker=0.9, **_usfs_ellipsoid),
        Ellipsoid([3.559, 2.436333, 0.07], [0.055, 0.044, 0.06], t0=0.0, fade_in=0.0, fuel=1.18, seed=112, flicker=0.72, **_usfs_ellipsoid),
        Ellipsoid([3.545, 2.702333, 0.07], [0.084, 0.067, 0.06], t0=0.0, fade_in=0.0, fuel=0.82, seed=113, flicker=0.89, **_usfs_ellipsoid),
        Ellipsoid([3.492, 2.588333, 0.07], [0.071, 0.057, 0.06], t0=0.0, fade_in=0.0, fuel=0.32, seed=114, flicker=0.64, **_usfs_ellipsoid),
        Ellipsoid([3.536, 2.709333, 0.07], [0.063, 0.051, 0.06], t0=0.0, fade_in=0.0, fuel=1.48, seed=115, flicker=0.68, **_usfs_ellipsoid),
        Ellipsoid([3.632, 2.694333, 0.07], [0.064, 0.051, 0.06], t0=0.0, fade_in=0.0, fuel=0.2, seed=116, flicker=0.92, **_usfs_ellipsoid),
        Ellipsoid([3.567, 2.818333, 0.07], [0.06, 0.048, 0.06], t0=0.0, fade_in=0.0, fuel=0.17, seed=117, flicker=0.95, **_usfs_ellipsoid),
        Ellipsoid([3.631, 2.953333, 0.07], [0.094, 0.075, 0.06], t0=0.0, fade_in=0.0, fuel=2.58, seed=118, flicker=0.62, **_usfs_ellipsoid),
        Ellipsoid([3.587, 2.926333, 0.07], [0.069, 0.055, 0.06], t0=0.0, fade_in=0.0, fuel=0.27, seed=119, flicker=0.8, **_usfs_ellipsoid),
        Ellipsoid([3.764, 3.027333, 0.07], [0.051, 0.041, 0.06], t0=0.0, fade_in=0.0, fuel=0.15, seed=120, flicker=0.77, **_usfs_ellipsoid),
        Ellipsoid([3.762, 3.109333, 0.07], [0.095, 0.076, 0.06], t0=0.2, fade_in=0.35, fuel=2.63, seed=121, flicker=0.64, **_usfs_ellipsoid),
        Ellipsoid([3.647, 3.163333, 0.07], [0.08, 0.064, 0.06], t0=0.4, fade_in=0.42, fuel=0.62, seed=122, flicker=0.65, **_usfs_ellipsoid),
        Ellipsoid([3.849, 3.183333, 0.07], [0.079, 0.063, 0.06], t0=0.6, fade_in=0.4, fuel=0.58, seed=123, flicker=0.96, **_usfs_ellipsoid),
        Ellipsoid([3.751, 3.174333, 0.07], [0.06, 0.048, 0.06], t0=0.8, fade_in=0.71, fuel=1.37, seed=124, flicker=0.6, **_usfs_ellipsoid),
        Ellipsoid([3.925, 3.185333, 0.07], [0.054, 0.043, 0.06], t0=1.0, fade_in=0.74, fuel=0.15, seed=125, flicker=0.82, **_usfs_ellipsoid),
        Ellipsoid([3.904, 3.392333, 0.07], [0.051, 0.041, 0.06], t0=1.2, fade_in=0.43, fuel=0.15, seed=126, flicker=0.63, **_usfs_ellipsoid),
        Ellipsoid([4.043, 3.274333, 0.07], [0.075, 0.06, 0.06], t0=1.4, fade_in=0.75, fuel=1.89, seed=127, flicker=0.97, **_usfs_ellipsoid),
        Ellipsoid([3.928, 3.482333, 0.07], [0.071, 0.057, 0.06], t0=1.6, fade_in=1.08, fuel=0.31, seed=128, flicker=0.76, **_usfs_ellipsoid),
        Ellipsoid([4.089, 3.422333, 0.07], [0.082, 0.066, 0.06], t0=1.8, fade_in=0.9, fuel=0.72, seed=129, flicker=0.64, **_usfs_ellipsoid),
        Ellipsoid([4.047, 3.503333, 0.07], [0.079, 0.063, 0.06], t0=2.0, fade_in=0.74, fuel=2.04, seed=130, flicker=0.67, **_usfs_ellipsoid),
        Ellipsoid([4.14, 3.665333, 0.07], [0.08, 0.064, 0.06], t0=2.2, fade_in=0.88, fuel=0.65, seed=131, flicker=0.98, **_usfs_ellipsoid),
        Ellipsoid([4.051, 3.668333, 0.07], [0.053, 0.042, 0.06], t0=2.4, fade_in=0.9, fuel=0.15, seed=132, flicker=0.82, **_usfs_ellipsoid),
        Ellipsoid([4.23, 3.707333, 0.07], [0.08, 0.064, 0.06], t0=2.6, fade_in=0.61, fuel=2.09, seed=133, flicker=0.66, **_usfs_ellipsoid),
        Ellipsoid([4.261, 3.716333, 0.07], [0.063, 0.051, 0.06], t0=2.8, fade_in=1.06, fuel=0.19, seed=134, flicker=1.0, **_usfs_ellipsoid),
        Ellipsoid([4.327, 3.697333, 0.07], [0.1, 0.08, 0.06], t0=3.0, fade_in=0.77, fuel=2.34, seed=135, flicker=0.65, **_usfs_ellipsoid),
        Ellipsoid([4.308, 3.748333, 0.07], [0.085, 0.068, 0.06], t0=3.2, fade_in=0.73, fuel=2.27, seed=136, flicker=0.98, **_usfs_ellipsoid),
        Ellipsoid([4.483, 3.791333, 0.07], [0.062, 0.049, 0.06], t0=3.4, fade_in=1.0, fuel=0.18, seed=137, flicker=0.84, **_usfs_ellipsoid),
        Ellipsoid([4.548, 3.882333, 0.07], [0.052, 0.042, 0.06], t0=3.6, fade_in=1.0, fuel=0.15, seed=138, flicker=0.75, **_usfs_ellipsoid),
        Ellipsoid([4.633, 3.994333, 0.07], [0.084, 0.067, 0.06], t0=3.8, fade_in=0.7, fuel=2.21, seed=139, flicker=0.84, **_usfs_ellipsoid),
        Ellipsoid([4.603, 3.865333, 0.07], [0.089, 0.071, 0.06], t0=4.0, fade_in=0.34, fuel=1.17, seed=140, flicker=0.63, **_usfs_ellipsoid),
        Ellipsoid([4.656, 4.053333, 0.07], [0.067, 0.054, 0.06], t0=4.2, fade_in=0.59, fuel=0.24, seed=141, flicker=0.95, **_usfs_ellipsoid),
        Ellipsoid([4.701, 4.093333, 0.07], [0.079, 0.063, 0.06], t0=4.4, fade_in=0.64, fuel=2.05, seed=142, flicker=0.78, **_usfs_ellipsoid),
        Ellipsoid([4.824, 4.081333, 0.07], [0.07, 0.056, 0.06], t0=4.6, fade_in=0.3, fuel=0.29, seed=143, flicker=0.99, **_usfs_ellipsoid),
        Ellipsoid([4.819, 4.076333, 0.07], [0.079, 0.063, 0.06], t0=4.8, fade_in=1.05, fuel=0.57, seed=144, flicker=0.61, **_usfs_ellipsoid),
        Ellipsoid([4.826, 4.064333, 0.07], [0.09, 0.072, 0.06], t0=5.0, fade_in=0.79, fuel=2.44, seed=145, flicker=0.73, **_usfs_ellipsoid),
    ],
    obstacles=[],
    particles=[],
    fireline=[[3.019, 2.108333], [3.21, 2.276333], [3.502, 2.470333], [3.593, 2.837333], [3.744, 3.193333], [4.007, 3.433333], [4.199, 3.790333], [4.622, 3.887333], [4.91, 4.091333]],
    warmup=1.0,
    # 見た目
    look=dict(FIRE, density_scale=0.55, albedo=(0.5, 0.5, 0.52), hot_clear=0.9, emission=0.1, emission_start=150, flame_sigma=9.0, flame_power=1.6, flame_radiance=9.0,
              emission_power=2.0, temp_bias=900, emission_tint=(1.0, 0.92, 0.85), glare=0.15, view="Standard", exposure=0.0),
    sky=dict(zenith=(0.45, 0.58, 0.75), horizon=(0.75, 0.78, 0.74), strength=1.1),
    suns=[dict(direction=(0.55, -0.45, 0.7), strength=4.2, color=(1.0, 0.93, 0.8))],
    scenery=_usfs_scenery,
    anim=dict(pan_x=0.07),
)


# ══ C: 粉塵 ═══════════════════════════════════════════════
def _hna_scenery(s):
    """更地と中層住宅。解体される棟は obstacles[0] の値で沈んで傾く。"""
    rng = random.Random(8)
    target = s["sim"]["obstacles"][0]
    o = target.props
    fall = dict(start=o["collapse_start"], duration=o["collapse_duration"], sink=o["sink"], tilt=o.get("tilt", 0.0))
    cx, cy = target.center[0], target.center[1]
    w, d, h = target.size
    white, cream, grey, pink = (0.50, 0.52, 0.45), (0.50, 0.46, 0.34), (0.27, 0.30, 0.29), (0.42, 0.33, 0.28)
    out = [Plane((0, 40, 0), (900, 900), color=(0.14, 0.065, 0.038), noise=0.45, noise_scale=2.5),
           Box((cx, cy, h / 2), (w, d, h), color=(0.56, 0.55, 0.44), collapse=fall)]
    out += [Box((cx, cy - d / 2 - 0.05, z * 2.4 + 1.2), (w * 0.9, 0.1, 0.9), color=DARK, collapse=fall) for z in range(int(h / 2.4))]
    for x, y, bw, bd, bh, c in ((-8, 38, 8, 5, 12, white), (1, 32, 7, 4, 8, white), (7, 46, 6, 5, 14, cream), (13, 37, 6.5, 4.5, 9, cream), (-3, 52, 9, 5, 17, grey),
                                (19, 54, 7, 5, 13, white), (38, 44, 7, 5, 10, grey), (41, 30, 6, 5, 7, white), (-14, 24, 7, 6, 9, pink), (34, 52, 5.5, 5, 33, white),
                                (2.5, 13, 5, 10, 4.2, grey), (-3, 8, 6, 7, 5.0, grey), (6.5, 2, 6, 5, 3.4, grey), (0, -2, 7, 6, 4.5, grey)):
        out.append(Box((x, y, bh / 2), (bw, bd, bh), color=c))
        out += [Box((x, y - bd / 2 - 0.03, z + 0.9), (bw * 0.85, 0.05, 0.6), color=(0.1, 0.12, 0.12)) for z in range(0, int(bh) - 1, 2)]
    for row, y in enumerate((70, 90, 120)):
        out += [Box((-110 + i * 11 + rng.uniform(-4, 4), y, 7), (6, 5, 14 + rng.uniform(-6, 10 + row * 6)), color=rng.choice([white, cream, grey, pink])) for i in range(22)]
    out += [Box((x, y, 0.1), (0.2 + u, 0.3 + u * 0.5, 0.2 + u * 0.3), color=(0.22, 0.14, 0.09), yaw=u * 3) for x, y, u in rows(350, (6, 40), (-4, 32), 9)]
    out += trees(60, (-25, 4), (8, 44), 2.5, color=(0.055, 0.105, 0.035))
    out += [Ellipsoid((20, 165, 0), (200, 90, 60), haze=0.008, color=(0.86, 0.90, 0.85))]
    return out


shot("hna-building-implosion-dust",
    category='C',
    domain=[40, 40, 32],
    res=192,
    fps=30,
    duration=7.5,
    substeps=2,
    time_scale=1.0,
    camera=dict(position=[12, -20, 17], target=[13.5, 22, 10.4], vfov=36, resolution=[864, 576]),
    physics=dict(burn_rate=0.0, cooling=0.0, temp_diss=0.3, dens_diss=0.24, dens_diss_core=2.0, soot_weight=1.25, turbulence=5.5, turb_scale=1.2, vorticity=12.0,
        buoyancy=0.033, wind=[-2.4, -0.7, 0], wind_rate=0.18),
    sources=[
        Box([22, 24, 1.5], [5.5, 5.5, 1.4], t0=0.05, t1=0.5, density=3.0, temperature=10, expansion=1.6, radial=9, velocity=[-1.5, -2, 0.5], noise=0.7, breakup=0.8,
            noise_scale=1.8, churn=2, seed=141),
        Box([18.5, 21.5, 13], [2.5, 2.5, 0.8], t0=0.45, t1=1.1, density=2.2, temperature=8, velocity=[-7, -3, 0], vel_rate=6, noise=0.7, breakup=0.85, noise_scale=1.2,
            churn=2, seed=143),
        Box([16.5, 21, 13.5], [2.2, 2.0, 1.0], t0=0.15, t1=0.6, density=6.0, temperature=6, expansion=0.8, velocity=[-6, -2, 0.5], vel_rate=8, noise=0.7, breakup=0.8,
            noise_scale=1.0, churn=2.5, seed=145),
        Cylinder([20.5, 24, 2.2], [4.8, 5.5, 2.2], t0=0.6, t1=2.6, fade_in=0.4, fade_out=0.8, density=2.8, temperature=5, expansion=0.25, radial=2.2,
            velocity=[-2.5, -2.5, 1], noise=0.7, breakup=0.85, noise_scale=2.0, churn=1.2, seed=142),
        Box([19.5, 21, 21], [4.0, 3.0, 1.2], t0=1.5, t1=3.1, fade_in=0.3, fade_out=0.5, density=3.5, temperature=6, expansion=0.5, velocity=[-3, -2.5, -3], vel_rate=5,
            move=[-0.8, -0.3, -9], noise=0.7, breakup=0.85, noise_scale=1.1, churn=2.5, seed=146),
        Sphere([17.5, 19.5, 20], [0.9, 0.9, 1.4], t0=1.9, t1=3.0, fade_out=0.4, density=8.0, temperature=0, velocity=[-2, -1, -9], vel_rate=8, move=[-1.2, -0.3, -8],
            noise=0.6, breakup=0.7, noise_scale=0.7, churn=2.0, seed=210),
        Sphere([21.5, 19.5, 20], [0.9, 0.9, 1.4], t0=2.2, t1=3.3000000000000003, fade_out=0.4, density=8.0, temperature=0, velocity=[-0.5, -1, -9], vel_rate=8,
            move=[-0.3, -0.3, -8], noise=0.6, breakup=0.7, noise_scale=0.7, churn=2.0, seed=211),
        Sphere([24.5, 19.5, 20], [0.9, 0.9, 1.4], t0=2.5, t1=3.6, fade_out=0.4, density=8.0, temperature=0, velocity=[0.5, -1, -9], vel_rate=8, move=[0.3, -0.3, -8],
            noise=0.6, breakup=0.7, noise_scale=0.7, churn=2.0, seed=212),
        Sphere([19, 19.5, 20], [0.9, 0.9, 1.4], t0=2.8, t1=3.9, fade_out=0.4, density=8.0, temperature=0, velocity=[-3, -1, -9], vel_rate=8, move=[-1.8, -0.3, -8],
            noise=0.6, breakup=0.7, noise_scale=0.7, churn=2.0, seed=213),
        Ring([22, 24, 5.5], [5.2, 1.6, 2.0], t0=0.9, t1=2.7, fade_out=0.8, density=2.2, temperature=10, velocity=[-1.5, -0.8, 3.2], vel_rate=3, noise=0.7, breakup=0.85,
            noise_scale=1.6, churn=1.5, seed=144),
        Sphere([16.5, 22, 3], [1.1, 1.1, 1.1], t0=0.9, t1=1.35, density=7.0, temperature=6, velocity=[-11, -2, 3], vel_rate=14, noise=0.5, breakup=0.6, noise_scale=0.8,
            churn=3, seed=160),
        Sphere([20, 18.5, 2], [1.1, 1.1, 1.1], t0=1.2, t1=1.65, density=7.0, temperature=6, velocity=[-3, -12, 2], vel_rate=14, noise=0.5, breakup=0.6, noise_scale=0.8,
            churn=3, seed=161),
        Sphere([26, 19, 2.5], [1.1, 1.1, 1.1], t0=1.6, t1=2.0500000000000003, density=7.0, temperature=6, velocity=[1.5, -10, 4], vel_rate=14, noise=0.5, breakup=0.6,
            noise_scale=0.8, churn=3, seed=162),
        Sphere([16.5, 26, 6], [1.1, 1.1, 1.1], t0=1.9, t1=2.35, density=7.0, temperature=6, velocity=[-10, 1, 6], vel_rate=14, noise=0.5, breakup=0.6, noise_scale=0.8,
            churn=3, seed=163),
        Sphere([27.5, 23, 4], [1.1, 1.1, 1.1], t0=2.1, t1=2.5500000000000003, density=7.0, temperature=6, velocity=[3.5, -3, 6], vel_rate=14, noise=0.5, breakup=0.6,
            noise_scale=0.8, churn=3, seed=164),
        Sphere([22, 19.5, 9], [1.1, 1.1, 1.1], t0=2.4, t1=2.85, density=7.0, temperature=6, velocity=[-2, -6, 8], vel_rate=14, noise=0.5, breakup=0.6, noise_scale=0.8,
            churn=3, seed=165),
        Sphere([18, 20, 5], [1.1, 1.1, 1.1], t0=2.8, t1=3.25, density=7.0, temperature=6, velocity=[-7, -7, 7], vel_rate=14, noise=0.5, breakup=0.6, noise_scale=0.8,
            churn=3, seed=166),
    ],
    obstacles=[
        Box([22, 24, 15], [11, 9, 30], look='none', color=[0.62, 0.45, 0.16], collapse_start=0.5, collapse_duration=3.2, sink=0.92, tilt=7, shape='box'),
        Box([5, 34, 4.5], [9, 5, 9], look='none', color=[0.55, 0.55, 0.52], shape='box'),
        Box([14, 38, 5.5], [7, 5, 11], look='none', color=[0.55, 0.55, 0.52], shape='box'),
        Box([3, 16, 1.5], [4, 14, 3.0], look='none', color=[0.55, 0.55, 0.52], shape='box'),
    ],
    particles=[
        dict(type='debris', count=350, t=0.7, center=[22, 24, 3], radius=4, speed_min=2, speed_max=11, up=0.3, size_min=0.08, size_max=0.45, life_min=2, life_max=6,
            trails=24, trail_density=5, trail_radius=0.4, trail_time=1.0),
        dict(type='debris', count=250, t=2.0, center=[22, 24, 8], radius=4, speed_min=1, speed_max=8, up=0.2, size_min=0.1, size_max=0.55, life_min=2, life_max=6,
            trails=16, trail_density=4, trail_radius=0.35, trail_time=0.8),
    ],
    # 見た目
    look=dict(DUST, look="AgX - Base Contrast", density_scale=3.2, albedo=(0.96, 0.85, 0.71), density_cut=0.12, bounces=2, anisotropy=0.25, debris_color=(0.16, 0.13, 0.10)),
    sky=dict(zenith=(0.72, 0.78, 0.78), horizon=(0.93, 0.95, 0.92), strength=1.6, clouds=0.35, cloud_color=(0.94, 0.95, 0.95)),
    suns=[dict(direction=(-0.7, -0.35, 0.6), strength=1.8, angle=30)],
    scenery=_hna_scenery,
)


def _haboob_scenery(s):
    """夕日の住宅地・低い岩山・ヤシ。"""
    rng = random.Random(5)
    walls = ((0.012, 0.006, 0.004), (0.022, 0.012, 0.008), (0.006, 0.005, 0.005), (0.032, 0.022, 0.016))
    out = [Plane((42, 66.5, 0), (3000, 3000), color=(0.022, 0.013, 0.009), noise=0.4, noise_scale=4.0)]
    for x, y, u in rows(450, (-30, 114), (-6, 96), 5):
        w, h, d = 1.8 + 2.7 * u, 0.8 + 1.4 * rng.random(), 1.6 + 1.9 * rng.random()
        out.append(Box((x, y, h / 2), (w, d, h), color=walls[rng.randrange(4)]))
    out += trees(400, (-30, 114), (-10, 96), 2.6, color=(0.012, 0.014, 0.006))
    # 遠景の霞
    out += [Box((-133, 146.5, 35), (254, 240, 70), haze=0.012, color=(0.80, 0.50, 0.30)), Box((50, 386.5, 13), (1300, 560, 26), haze=0.004, color=(0.90, 0.68, 0.48))]
    out += [Ellipsoid((52, 36.5, 0), (7, 2, 7.5), color=walls[2])]
    for x, y, h in ((34.5, -3.5, 6.6), (47.5, 0.5, 5.8), (49.0, -0.5, 4.8), (31.0, 6.5, 5.2), (56.5, -1.5, 5.4), (38.5, -7.5, 7.9), (40.6, -6.5, 7.2)):
        out += [Rod((x, y, 0), (x, y, h), 0.1, color=(0.03, 0.018, 0.01)), Ellipsoid((x, y, h), (1.4, 1.4, 0.45), color=(0.012, 0.016, 0.006))]
    # 前線より先に漂う砂塵 (流体計算には含まれない描画上の演出)。時間とともに濃くする
    out.append(Box((20, 34.5, 24), (110, 10, 48), haze=[(1.5, 0.004), (7.5, 0.03)], color=(0.6, 0.38, 0.22)))
    return out


shot("phoenix-haboob-duststorm",
    category='C',
    domain=[84, 66.5, 44],
    res=192,
    fps=30,
    duration=7.5,
    substeps=1,
    time_scale=1.0,
    camera=dict(position=[42, -29.5, 9], target=[42, 34.5, 17], vfov=36, resolution=[960, 540]),
    physics=dict(burn_rate=0.0, cooling=0.0, temp_diss=0.3, dens_diss=0.012, dens_diss_core=3.0, soot_weight=0.02, turbulence=1.0, turb_scale=7.0, vorticity=1.2,
        buoyancy=0.03, wind=[0, -2.8, 0], wind_rate=0.25, sponge_cells=3),
    sources=[
        Ellipsoid([6, 60.7, 13.2], [14.0, 7.199999999999999, 24], set=1, t0=0, t1=0.01, density=0.65, velocity=[0, -3.22, 0.3], noise=0.15, breakup=0.08,
            noise_scale=9.0, seed=151),
        Ellipsoid([6, 62.5, 10.8], [14.0, 4.0, 16.799999999999997], t0=0, density=1.45, temperature=0, velocity=[0, -3.91, 0.3], vel_rate=3, noise=0.18, breakup=0.12,
            noise_scale=10.0, churn=0.2, flicker=0.08, seed=171),
        Ellipsoid([17, 59.65, 14.3], [14.0, 4.8, 26], set=1, t0=0, t1=0.01, density=0.65, velocity=[0, -3.64, 0.3], noise=0.15, breakup=0.08, noise_scale=9.0, seed=152),
        Ellipsoid([17, 62.5, 11.7], [14.0, 4.0, 18.2], t0=0, density=1.45, temperature=0, velocity=[0, -4.42, 0.3], vel_rate=3, noise=0.18, breakup=0.12,
            noise_scale=10.0, churn=0.2, flicker=0.08, seed=172),
        Ellipsoid([27, 60.7, 13.475], [14.0, 6.6, 24.5], set=1, t0=0, t1=0.01, density=0.65, velocity=[0, -3.08, 0.3], noise=0.15, breakup=0.08, noise_scale=9.0, seed=153),
        Ellipsoid([27, 62.5, 11.025], [14.0, 4.0, 17.15], t0=0, density=1.45, temperature=0, velocity=[0, -3.74, 0.3], vel_rate=3, noise=0.18, breakup=0.12,
            noise_scale=10.0, churn=0.2, flicker=0.08, seed=173),
        Ellipsoid([37, 60, 12.65], [14.0, 5.3999999999999995, 23], set=1, t0=0, t1=0.01, density=0.65, velocity=[0, -3.5, 0.3], noise=0.15, breakup=0.08,
            noise_scale=9.0, seed=154),
        Ellipsoid([37, 62.5, 10.35], [14.0, 4.0, 16.099999999999998], t0=0, density=1.45, temperature=0, velocity=[0, -4.25, 0.3], vel_rate=3, noise=0.18, breakup=0.12,
            noise_scale=10.0, churn=0.2, flicker=0.08, seed=174),
        Ellipsoid([48, 61.05, 11.55], [14.0, 7.199999999999999, 21], set=1, t0=0, t1=0.01, density=0.65, velocity=[0, -2.94, 0.3], noise=0.15, breakup=0.08,
            noise_scale=9.0, seed=155),
        Ellipsoid([48, 62.5, 9.45], [14.0, 4.0, 14.7], t0=0, density=1.0, temperature=0, velocity=[0, -3.57, 0.3], vel_rate=3, noise=0.18, breakup=0.12,
            noise_scale=10.0, churn=0.2, flicker=0.08, seed=175),
        Ellipsoid([58, 60.35, 10.45], [14.0, 4.8, 19], set=1, t0=0, t1=0.01, density=0.65, velocity=[0, -3.36, 0.3], noise=0.15, breakup=0.08, noise_scale=9.0, seed=156),
        Ellipsoid([58, 62.5, 8.55], [14.0, 4.0, 13.299999999999999], t0=0, density=1.0, temperature=0, velocity=[0, -4.08, 0.3], vel_rate=3, noise=0.18, breakup=0.12,
            noise_scale=10.0, churn=0.2, flicker=0.08, seed=176),
        Ellipsoid([68, 61.4, 9.075], [14.0, 6.0, 16.5], set=1, t0=0, t1=0.01, density=0.65, velocity=[0, -3.01, 0.3], noise=0.15, breakup=0.08, noise_scale=9.0, seed=157),
        Ellipsoid([68, 62.5, 7.425], [14.0, 4.0, 11.549999999999999], t0=0, density=1.0, temperature=0, velocity=[0, -3.655, 0.3], vel_rate=3, noise=0.18, breakup=0.12,
            noise_scale=10.0, churn=0.2, flicker=0.08, seed=177),
        Ellipsoid([78, 60.7, 8.25], [14.0, 5.3999999999999995, 15], set=1, t0=0, t1=0.01, density=0.65, velocity=[0, -3.36, 0.3], noise=0.15, breakup=0.08,
            noise_scale=9.0, seed=158),
        Ellipsoid([78, 62.5, 6.75], [14.0, 4.0, 10.5], t0=0, density=1.0, temperature=0, velocity=[0, -4.08, 0.3], vel_rate=3, noise=0.18, breakup=0.12,
            noise_scale=10.0, churn=0.2, flicker=0.08, seed=178),
        Ellipsoid([54, 53.5, 3.5], [10.4, 6.4, 8.0], set=1, t0=0, t1=0.01, density=1.2, velocity=[0, -3, 0.5], noise=0.25, breakup=0.2, noise_scale=4.0, seed=195),
        Ellipsoid([54, 55.5, 2.1], [8.0, 3.0, 5.6], t0=0, t1=5.0, fade_out=1.0, density=1.4, temperature=4, velocity=[0, -3.4, 1.6], vel_rate=3, move=[0, -2.4, 0],
            noise=0.4, breakup=0.4, noise_scale=3.5, churn=0.8, seed=198),
        Ellipsoid([62, 51.5, 2.5], [7.800000000000001, 4.800000000000001, 6.0], set=1, t0=0, t1=0.01, density=1.2, velocity=[0, -3, 0.5], noise=0.25, breakup=0.2,
            noise_scale=4.0, seed=196),
        Ellipsoid([62, 53.5, 1.5], [6.0, 3.0, 4.199999999999999], t0=0, t1=5.0, fade_out=1.0, density=1.4, temperature=4, velocity=[0, -3.4, 1.6], vel_rate=3,
            move=[0, -2.4, 0], noise=0.4, breakup=0.4, noise_scale=3.5, churn=0.8, seed=199),
        Ellipsoid([73, 54.5, 2], [6.5, 4.0, 5.0], set=1, t0=0, t1=0.01, density=1.2, velocity=[0, -3, 0.5], noise=0.25, breakup=0.2, noise_scale=4.0, seed=197),
        Ellipsoid([73, 56.5, 1.2], [5.0, 3.0, 3.5], t0=0, t1=5.0, fade_out=1.0, density=1.4, temperature=4, velocity=[0, -3.4, 1.6], vel_rate=3, move=[0, -2.4, 0],
            noise=0.4, breakup=0.4, noise_scale=3.5, churn=0.8, seed=200),
    ],
    obstacles=[],
    particles=[],
    # 見た目
    look=dict(DUST, albedo_ramps=[(2, 3.0, 17.0, (0.82, 0.55, 0.38))], density_scale=0.085, albedo=(0.96, 0.80, 0.68), anisotropy=0.1, step_scale=2.0, look="AgX - High Contrast", exposure=-0.05),
    sky=dict(kind="altocumulus"),
    suns=[dict(direction=(0.72, -0.62, 0.30), strength=6.5, color=(1.0, 0.70, 0.48), angle=2.0)],
    scenery=_haboob_scenery,
)


def _rugeley_scenery(s):
    """雨の草地・道路・群衆・樹林と、obstacles の値で沈んで傾く冷却塔。"""
    out = [Plane((0, 60, 0), (900, 900), color=(0.022, 0.038, 0.014), rough=0.85, noise=0.55, noise_scale=1.4),
           Box((41.0, -20, 0.02), (21, 56, 0.04), color=(0.09, 0.095, 0.11), rough=0.08)]
    for o in s["sim"]["obstacles"]:
        p = o.props
        fall = dict(start=p["collapse_start"], duration=p["collapse_duration"], sink=p["sink"], tilt=p.get("tilt", 0.0))
        w, _, h = o.size
        out.append(Cylinder((o.center[0], o.center[1], h / 2), (w, w, h), color=(0.23, 0.165, 0.14), top=0.62, collapse=fall))
    colors = ((0.008, 0.015, 0.05), (0.006, 0.006, 0.008), (0.06, 0.008, 0.012), (0.01, 0.035, 0.14), (0.012, 0.07, 0.08), (0.22, 0.08, 0.11), (0.16, 0.17, 0.2))
    for i, (x, y, u) in enumerate(rows(45, (20, 34), (-32, -24), 2)):  # 群衆
        h = 1.55 + 0.3 * u
        out += [Cylinder((x, y, h * 0.25), (0.28, 0.28, h * 0.5), color=DARK), Cylinder((x, y, h * 0.66), (0.44, 0.3, h * 0.34), color=colors[i % len(colors)]),
                Sphere((x, y, h * 0.92), 0.12, color=(0.33, 0.18, 0.12))]
    for x, y, u in rows(260, (33, 62), (-12, 14), 6):  # 右手の樹林
        h = (x - 30) * 0.35 * (0.6 + 0.5 * u)
        out.append(Ellipsoid((x, y, h * 0.55), (1.3, 1.3, h * 0.55), color=(0.055, 0.10, 0.038) if u < 0.5 else (0.034, 0.066, 0.034)))
    out += trees(120, (-70, 28), (62, 90), 6, color=(0.055, 0.10, 0.038))
    out += [Rod((15.6, 0, 0), (15.6, 0, 9), 0.09, color=(0.16, 0.17, 0.18), metal=0.8), Box((15.9, 0, 9.0), (0.75, 0.25, 0.16), color=(0.16, 0.17, 0.18))]
    return out


_rugeley_ring = dict(fade_out=1.0, density=3.6, temperature=2, expansion=0.8, radial=9, velocity=[0.4, -0.2, 0.5], noise=0.6, breakup=0.8, noise_scale=2.2, churn=0.8)
_rugeley_box = dict(fade_in=0.3, fade_out=0.8, density=2.6, temperature=1, expansion=0.4, vel_rate=3, noise=0.7, breakup=0.85, noise_scale=1.8, churn=1.2)
_rugeley_tower_solid = dict(look='none', collapse_duration=3.0, sink=0.85)
shot("rugeley-cooling-towers-dust",
    category='C',
    domain=[60, 60, 45],
    res=192,
    fps=30,
    duration=7.5,
    substeps=2,
    time_scale=1.0,
    camera=dict(position=[30, -40, 1.75], target=[30, 30, 10.3], vfov=34, resolution=[960, 540]),
    physics=dict(burn_rate=0.0, cooling=0.0, temp_diss=0.25, dens_diss=0.07, dens_diss_core=3.0, soot_weight=0.45, turbulence=4.5, turb_scale=3.0, vorticity=9.0,
        buoyancy=0.033, wind=[3, -0.3, 0], wind_rate=0.25),
    sources=[
        Ring([18.7, 40, 1.3], [4.8, 1.6, 1.4], t0=0.8999999999999999, t1=4.1, seed=120, **_rugeley_ring),
        Cylinder([16.9, 39.7, 19.6], [1.7, 1.7, 1.6], t0=0.85, t1=2.5999999999999996, fade_in=0.2, fade_out=0.6, density=4.2, temperature=16, velocity=[4.5, -0.4, 11],
            vel_rate=6, move=[0.6, 0, -6], noise=0.7, breakup=0.85, noise_scale=1.4, churn=2.0, seed=130),
        Cylinder([20.4, 40.5, 19.6], [1.7, 1.7, 1.6], t0=1.1, t1=2.7249999999999996, fade_in=0.2, fade_out=0.6, density=4.2, temperature=16, velocity=[3, -0.4, 8.5],
            vel_rate=6, move=[0.6, 0, -6], noise=0.7, breakup=0.85, noise_scale=1.4, churn=2.0, seed=140),
        Cylinder([18.9, 38.7, 19.6], [1.7, 1.7, 1.6], t0=1.35, t1=2.8499999999999996, fade_in=0.2, fade_out=0.6, density=4.2, temperature=16, velocity=[1.5, -0.4, 6],
            vel_rate=6, move=[0.6, 0, -6], noise=0.7, breakup=0.85, noise_scale=1.4, churn=2.0, seed=150),
        Cylinder([18.7, 40, 10.45], [3.4, 3.4, 2.5], t0=2.0999999999999996, t1=3.7, fade_out=0.8, density=2.8, temperature=8, velocity=[3, -1.5, 2.5], vel_rate=4,
            noise=0.7, breakup=0.85, noise_scale=1.5, churn=1.6, seed=170),
        Cylinder([18.7, 40, 5], [3.2, 3.2, 2.5], t0=3.0999999999999996, t1=4.9, fade_out=1.0, density=1.7, temperature=16, velocity=[2, -0.2, 5], vel_rate=3, noise=0.7,
            breakup=0.85, noise_scale=1.8, churn=1.2, seed=140),
        Box([18.7, 35.5, 0.9], [5.5, 2.5, 0.9], t0=1.7, t1=3.5, velocity=[-3, -4.5, 0.6], seed=180, **_rugeley_box),
        Cylinder([18.7, 40, 19.5], [3.0, 3.0, 0.9], t0=0.05, t1=0.8999999999999999, fade_out=0.3, density=1.1, temperature=8, velocity=[1, 0, 2.2], vel_rate=3,
            noise=0.7, breakup=0.85, noise_scale=1.2, churn=1.5, seed=185),
        Cylinder([20.2, 38, 5], [1.6, 1.6, 1.6], t0=3.5999999999999996, t1=4.4, fade_in=0.1, fade_out=0.3, density=13.0, temperature=20, velocity=[7, -0.5, 30],
            vel_rate=12, noise=0.6, breakup=0.8, noise_scale=0.9, churn=2.5, seed=200),
        Cylinder([17.2, 38, 5], [1.6, 1.6, 1.6], t0=3.8999999999999995, t1=4.7, fade_in=0.1, fade_out=0.3, density=13.0, temperature=20, velocity=[4, -0.5, 25],
            vel_rate=12, noise=0.6, breakup=0.8, noise_scale=0.9, churn=2.5, seed=210),
        Ring([9, 50, 1.3], [4.8, 1.6, 1.4], t0=1.5, t1=4.7, seed=121, **_rugeley_ring),
        Cylinder([7.2, 49.7, 19.6], [1.7, 1.7, 1.6], t0=1.45, t1=3.2, fade_in=0.2, fade_out=0.6, density=4.2, temperature=16, velocity=[4.5, -0.4, 11], vel_rate=6,
            move=[0.6, 0, -6], noise=0.7, breakup=0.85, noise_scale=1.4, churn=2.0, seed=131),
        Cylinder([10.7, 50.5, 19.6], [1.7, 1.7, 1.6], t0=1.7, t1=3.325, fade_in=0.2, fade_out=0.6, density=4.2, temperature=16, velocity=[3, -0.4, 8.5], vel_rate=6,
            move=[0.6, 0, -6], noise=0.7, breakup=0.85, noise_scale=1.4, churn=2.0, seed=141),
        Cylinder([9.2, 48.7, 19.6], [1.7, 1.7, 1.6], t0=1.95, t1=3.45, fade_in=0.2, fade_out=0.6, density=4.2, temperature=16, velocity=[1.5, -0.4, 6], vel_rate=6,
            move=[0.6, 0, -6], noise=0.7, breakup=0.85, noise_scale=1.4, churn=2.0, seed=151),
        Cylinder([9, 50, 10.45], [3.4, 3.4, 2.5], t0=2.7, t1=4.3, fade_out=0.8, density=2.8, temperature=8, velocity=[3, -1.5, 2.5], vel_rate=4, noise=0.7, breakup=0.85,
            noise_scale=1.5, churn=1.6, seed=171),
        Cylinder([9, 50, 5], [3.2, 3.2, 2.5], t0=3.7, t1=5.5, fade_out=1.0, density=1.7, temperature=16, velocity=[2, -0.2, 5], vel_rate=3, noise=0.7, breakup=0.85,
            noise_scale=1.8, churn=1.2, seed=141),
        Box([9, 45.5, 0.9], [5.5, 2.5, 0.9], t0=2.3, t1=4.1, velocity=[-2, -4.5, 0.6], seed=181, **_rugeley_box),
        Cylinder([9, 50, 19.5], [3.0, 3.0, 0.9], t0=0.15000000000000002, t1=1.5, fade_out=0.3, density=1.1, temperature=8, velocity=[1, 0, 2.2], vel_rate=3, noise=0.7,
            breakup=0.85, noise_scale=1.2, churn=1.5, seed=186),
        Cylinder([10.5, 48, 5], [1.6, 1.6, 1.6], t0=4.2, t1=5.0, fade_in=0.1, fade_out=0.3, density=13.0, temperature=20, velocity=[7, -0.5, 30], vel_rate=12, noise=0.6,
            breakup=0.8, noise_scale=0.9, churn=2.5, seed=201),
        Cylinder([7.5, 48, 5], [1.6, 1.6, 1.6], t0=4.5, t1=5.3, fade_in=0.1, fade_out=0.3, density=13.0, temperature=20, velocity=[4, -0.5, 25], vel_rate=12, noise=0.6,
            breakup=0.8, noise_scale=0.9, churn=2.5, seed=211),
        Ring([32, 50, 1.3], [4.8, 1.6, 1.4], t0=2.0, t1=5.2, seed=122, **_rugeley_ring),
        Cylinder([30.2, 49.7, 18.6], [1.7, 1.7, 1.6], t0=1.95, t1=3.7, fade_in=0.2, fade_out=0.6, density=4.2, temperature=16, velocity=[4.5, -0.4, 11], vel_rate=6,
            move=[0.6, 0, -6], noise=0.7, breakup=0.85, noise_scale=1.4, churn=2.0, seed=132),
        Cylinder([33.7, 50.5, 18.6], [1.7, 1.7, 1.6], t0=2.2, t1=3.825, fade_in=0.2, fade_out=0.6, density=4.2, temperature=16, velocity=[3, -0.4, 8.5], vel_rate=6,
            move=[0.6, 0, -6], noise=0.7, breakup=0.85, noise_scale=1.4, churn=2.0, seed=142),
        Cylinder([32.2, 48.7, 18.6], [1.7, 1.7, 1.6], t0=2.45, t1=3.95, fade_in=0.2, fade_out=0.6, density=4.2, temperature=16, velocity=[1.5, -0.4, 6], vel_rate=6,
            move=[0.6, 0, -6], noise=0.7, breakup=0.85, noise_scale=1.4, churn=2.0, seed=152),
        Cylinder([32, 50, 9.9], [3.4, 3.4, 2.5], t0=3.2, t1=4.8, fade_out=0.8, density=2.8, temperature=8, velocity=[3, -1.5, 2.5], vel_rate=4, noise=0.7, breakup=0.85,
            noise_scale=1.5, churn=1.6, seed=172),
        Cylinder([32, 50, 5], [3.2, 3.2, 2.5], t0=4.2, t1=6.0, fade_out=1.0, density=1.7, temperature=16, velocity=[2, -0.2, 5], vel_rate=3, noise=0.7, breakup=0.85,
            noise_scale=1.8, churn=1.2, seed=142),
        Box([32, 45.5, 0.9], [5.5, 2.5, 0.9], t0=2.8, t1=4.6, velocity=[1, -4.5, 0.6], seed=182, **_rugeley_box),
        Cylinder([32, 50, 18.5], [3.0, 3.0, 0.9], t0=0.25, t1=2.0, fade_out=0.3, density=1.1, temperature=8, velocity=[1, 0, 2.2], vel_rate=3, noise=0.7, breakup=0.85,
            noise_scale=1.2, churn=1.5, seed=187),
        Cylinder([33.5, 48, 5], [1.6, 1.6, 1.6], t0=4.7, t1=5.5, fade_in=0.1, fade_out=0.3, density=13.0, temperature=20, velocity=[7, -0.5, 30], vel_rate=12, noise=0.6,
            breakup=0.8, noise_scale=0.9, churn=2.5, seed=202),
        Cylinder([30.5, 48, 5], [1.6, 1.6, 1.6], t0=5.0, t1=5.8, fade_in=0.1, fade_out=0.3, density=13.0, temperature=20, velocity=[4, -0.5, 25], vel_rate=12, noise=0.6,
            breakup=0.8, noise_scale=0.9, churn=2.5, seed=212),
        Ring([41.5, 30, 1.3], [4.8, 1.6, 1.4], t0=2.4000000000000004, t1=5.6, seed=123, **_rugeley_ring),
        Cylinder([39.7, 29.7, 21.6], [1.7, 1.7, 1.6], t0=2.35, t1=4.1, fade_in=0.2, fade_out=0.6, density=4.2, temperature=16, velocity=[4.5, -0.4, 11], vel_rate=6,
            move=[0.6, 0, -6], noise=0.7, breakup=0.85, noise_scale=1.4, churn=2.0, seed=133),
        Cylinder([43.2, 30.5, 21.6], [1.7, 1.7, 1.6], t0=2.6, t1=4.225, fade_in=0.2, fade_out=0.6, density=4.2, temperature=16, velocity=[3, -0.4, 8.5], vel_rate=6,
            move=[0.6, 0, -6], noise=0.7, breakup=0.85, noise_scale=1.4, churn=2.0, seed=143),
        Cylinder([41.7, 28.7, 21.6], [1.7, 1.7, 1.6], t0=2.85, t1=4.35, fade_in=0.2, fade_out=0.6, density=4.2, temperature=16, velocity=[1.5, -0.4, 6], vel_rate=6,
            move=[0.6, 0, -6], noise=0.7, breakup=0.85, noise_scale=1.4, churn=2.0, seed=153),
        Cylinder([41.5, 30, 11.55], [3.4, 3.4, 2.5], t0=3.6, t1=5.2, fade_out=0.8, density=2.8, temperature=8, velocity=[3, -1.5, 2.5], vel_rate=4, noise=0.7,
            breakup=0.85, noise_scale=1.5, churn=1.6, seed=173),
        Cylinder([41.5, 30, 5], [3.2, 3.2, 2.5], t0=4.6, t1=6.4, fade_out=1.0, density=1.7, temperature=16, velocity=[2, -0.2, 5], vel_rate=3, noise=0.7, breakup=0.85,
            noise_scale=1.8, churn=1.2, seed=143),
        Box([41.5, 25.5, 0.9], [5.5, 2.5, 0.9], t0=3.2, t1=5.0, velocity=[3, -4.5, 0.6], seed=183, **_rugeley_box),
        Cylinder([41.5, 30, 21.5], [3.0, 3.0, 0.9], t0=0.35000000000000003, t1=2.4000000000000004, fade_out=0.3, density=1.1, temperature=8, velocity=[1, 0, 2.2],
            vel_rate=3, noise=0.7, breakup=0.85, noise_scale=1.2, churn=1.5, seed=188),
        Cylinder([43, 28, 5], [1.6, 1.6, 1.6], t0=5.1, t1=5.9, fade_in=0.1, fade_out=0.3, density=13.0, temperature=20, velocity=[7, -0.5, 30], vel_rate=12, noise=0.6,
            breakup=0.8, noise_scale=0.9, churn=2.5, seed=203),
        Cylinder([40, 28, 5], [1.6, 1.6, 1.6], t0=5.3999999999999995, t1=6.2, fade_in=0.1, fade_out=0.3, density=13.0, temperature=20, velocity=[4, -0.5, 25],
            vel_rate=12, noise=0.6, breakup=0.8, noise_scale=0.9, churn=2.5, seed=213),
    ],
    obstacles=[
        Tower([18.7, 40, 9.5], [12, 12, 19], collapse_start=0.7, tilt=-5, **_rugeley_tower_solid),
        Tower([9, 50, 9.5], [12, 12, 19], collapse_start=1.3, tilt=6, **_rugeley_tower_solid),
        Tower([32, 50, 9], [12, 12, 18], collapse_start=1.8, tilt=-5, **_rugeley_tower_solid),
        Tower([41.5, 30, 10.5], [12, 12, 21], collapse_start=2.2, tilt=6, **_rugeley_tower_solid),
    ],
    particles=[
        dict(type='debris', count=140, t=1.2, center=[18.7, 40, 6], radius=3.5, speed_min=1, speed_max=7, up=0.2, size_min=0.12, size_max=0.6, life_min=1.0, life_max=3.0),
        dict(type='debris', count=60, t=1.2999999999999998, center=[18.7, 40, 14.25], radius=3, speed_min=3, speed_max=11, up=0.7, size_min=0.08, size_max=0.3,
            life_min=1.5, life_max=3.5, trails=8, trail_density=3.5, trail_radius=0.45, trail_time=1.2),
        dict(type='debris', count=140, t=1.8, center=[9, 50, 6], radius=3.5, speed_min=1, speed_max=7, up=0.2, size_min=0.12, size_max=0.6, life_min=1.0, life_max=3.0),
        dict(type='debris', count=60, t=1.9, center=[9, 50, 14.25], radius=3, speed_min=3, speed_max=11, up=0.7, size_min=0.08, size_max=0.3, life_min=1.5, life_max=3.5,
            trails=8, trail_density=3.5, trail_radius=0.45, trail_time=1.2),
        dict(type='debris', count=140, t=2.3, center=[32, 50, 6], radius=3.5, speed_min=1, speed_max=7, up=0.2, size_min=0.12, size_max=0.6, life_min=1.0, life_max=3.0),
        dict(type='debris', count=60, t=2.4, center=[32, 50, 13.5], radius=3, speed_min=3, speed_max=11, up=0.7, size_min=0.08, size_max=0.3, life_min=1.5, life_max=3.5,
            trails=8, trail_density=3.5, trail_radius=0.45, trail_time=1.2),
        dict(type='debris', count=140, t=2.7, center=[41.5, 30, 6], radius=3.5, speed_min=1, speed_max=7, up=0.2, size_min=0.12, size_max=0.6, life_min=1.0, life_max=3.0),
        dict(type='debris', count=60, t=2.8000000000000003, center=[41.5, 30, 15.75], radius=3, speed_min=3, speed_max=11, up=0.7, size_min=0.08, size_max=0.3,
            life_min=1.5, life_max=3.5, trails=8, trail_density=3.5, trail_radius=0.45, trail_time=1.2),
    ],
    # 見た目
    look=dict(DUST, albedo_ramps=[(2, 4.0, 13.0, (0.72, 0.68, 0.66))], density_scale=1.15, albedo=(0.95, 0.87, 0.83), density_cut=0.06, bounces=4, debris_color=(0.18, 0.15, 0.13)),
    sky=dict(zenith=(0.78, 0.82, 0.90), horizon=(0.98, 0.99, 1.0), strength=1.5, clouds=0.7, cloud_color=(0.74, 0.77, 0.83), cloud_scale=1.8),
    suns=[dict(direction=(0.3, -0.5, 0.8), strength=1.0, angle=40)],
    scenery=_rugeley_scenery,
)

# ══ D: 爆発試験 ═══════════════════════════════════════════
shot("swordfish-underwater-eruption",
    category='D',
    domain=[1300, 728, 560],
    res=400,
    fps=30,
    duration=8.0,
    parcel_substeps=1,
    substeps=4,
    time_scale=1.0,
    camera=dict(position=[650, -1172, 14], target=[650, 428, 116], vfov=26.5, resolution=[800, 600]),
    parcels=[
        dict(turbulence=32, turb_scale=55, fade=0.25,
            emitters=[dict(type='dome', t=0.0, duration=0.25, count=3200000, jets=22000, origin=[650, 368, 0], origin_size=[480, 0, 0], radial_pow=0.68, falloff=2.0, profile_pow=1.7, speed=[16, 154], lump=0.34, lump_size=60, radial_speed=26, jitter=0.14, thickness=0.085, along=0.92, along_pow=1.0, blob=7.0, drag=0.0056, life=[12, 18], weight=1.0), dict(type='jet', t=0.25, duration=0.6, count=40000, jets=60, origin=[650, 368, 40], origin_size=[35, 35, 10], dir=[0, 0, 1], spread=0.12, speed=[118, 148], jitter=0.08, thickness=0.02, along=0.8, along_pow=1.0, blob=2.0, drag=0.0058, life=[9, 14], weight=0.7), dict(type='ring', t=0.6, duration=3.0, count=500000, jets=700, origin=[650, 368, 1], origin_size=[200, 200, 20], speed=[30, 120], up=0.14, thickness=0.06, along=0.9, blob=8, drag=0.012, life=[10, 14], weight=0.8)]),
    ],
    # 見た目
    look=dict(bounces=6, volume_bounces=6, step_scale=1.8, view="Standard", glare=0.1, exposure=0.0),
    sky=dict(zenith=(0.14, 0.23, 0.40), horizon=(0.36, 0.50, 0.62), clouds=0.65, cloud_color=(0.30, 0.37, 0.48), cloud_scale=2.2),
    suns=[dict(direction=(-0.25, -0.8, 0.55), strength=4.6, color=(0.95, 0.98, 1.0))],
    scenery=lambda s: [
        Plane((0, 728, 0), (60000, 60000), sea=True),
        # 艦 2 隻 (水柱の手前)
        *[Box((x, y, l * 0.03), (l, l * 0.11, l * 0.06), color=(0.015, 0.02, 0.03)) for x, y, l in ((575, -132, 95), (735, -112, 50))],
        *[Box((x - l * 0.05, y, l * 0.095), (l * 0.3, l * 0.07, l * 0.07), color=(0.015, 0.02, 0.03)) for x, y, l in ((575, -132, 95), (735, -112, 50))],
        *[Ellipsoid((x, y, 0), (1 + 4 * u, 0.6, 0.2 + 0.3 * u), color=(0.45, 0.52, 0.6)) for x, y, u in rows(70, (590, 710), (-1030, -900), 6)],  # 手前の白波
    ],
    anim=dict(parcels=[dict(density_scale=0.2, albedo=(0.965, 0.997, 1.0), anisotropy=0.0, bounces=10, density_cut=0.03)]),
)

shot("building-blast-debris",
    category='D',
    domain=[22, 22, 17],
    res=192,
    fps=30,
    duration=5.0,
    body_collisions=1,
    body_break=6.0,
    parcel_substeps=2,
    substeps=2,
    time_scale=0.4,
    camera=dict(position=[11, -5, 3.2], target=[11, 12, 4.6], vfov=36, resolution=[960, 540]),
    physics=dict(burn_rate=4.0, ignition_k=250, heat_k=1900, max_temp_k=2000, soot_yield=1.1, expansion=0.4, cooling=0.55, temp_diss=0.15, dens_diss=0.14,
        dens_diss_core=3.0, soot_weight=0.5, turbulence=11, turb_scale=1.4, vorticity=8, buoyancy=0.012),
    sources=[
        Box([7, 13, 1.6], [1.1, 0.5, 1.3], t0=0.0, t1=0.14, fuel=2.0, temperature=1500, velocity=[0, -6, 0.5], vel_rate=10, noise=0.3, seed=191),
        Box([15.2, 12.7, 1.8], [1.2, 0.4, 1.5], t0=0.2, t1=0.42, fuel=0.9, temperature=1600, velocity=[2, -9, 0.5], vel_rate=10, noise=0.4, breakup=0.6, noise_scale=0.6,
            churn=5, seed=193),
        Box([9, 12, 0.9], [3.5, 0.7, 0.9], t0=0.85, t1=1.3, fuel=1.2, temperature=1500, velocity=[-1, -4, 1], vel_rate=6, noise=0.6, breakup=0.8, noise_scale=0.8,
            churn=4, seed=196),
        Ellipsoid([11, 11.5, 2.5], [4.8, 1.8, 2.4], t0=1.05, t1=1.5, fuel=3.6, temperature=1800, expansion=3.2, radial=8, velocity=[0, -6, 3], vel_rate=5, noise=0.6,
            breakup=0.6, noise_scale=1.2, churn=4, seed=194),
        Box([11, 11, 0.3], [6, 1.5, 0.3], t0=1.4, fuel=1.2, temperature=900, density=0.3, velocity=[0, 0, 2], noise=0.4, breakup=0.9, noise_scale=0.6, churn=4, seed=195),
        Box([2.6, 9.4, 0.2], [0.5, 0.45, 0.2], t0=1.5, fuel=0.9, temperature=1300, density=0.0, noise=0.5, breakup=0.9, noise_scale=0.45, churn=5, seed=197),
        Box([5.4, 8.4, 0.2], [0.65, 0.45, 0.2], t0=1.54, fuel=0.9, temperature=1300, density=0.0, noise=0.5, breakup=0.9, noise_scale=0.45, churn=5, seed=198),
        Box([8.2, 9.8, 0.2], [0.8, 0.45, 0.2], t0=1.58, fuel=0.9, temperature=1300, density=0.0, noise=0.5, breakup=0.9, noise_scale=0.45, churn=5, seed=199),
        Box([12.6, 8.6, 0.2], [0.5, 0.45, 0.2], t0=1.62, fuel=0.9, temperature=1300, density=0.0, noise=0.5, breakup=0.9, noise_scale=0.45, churn=5, seed=200),
        Box([15.6, 9.6, 0.2], [0.65, 0.45, 0.2], t0=1.66, fuel=0.9, temperature=1300, density=0.0, noise=0.5, breakup=0.9, noise_scale=0.45, churn=5, seed=201),
        Box([18.4, 8.8, 0.2], [0.8, 0.45, 0.2], t0=1.7, fuel=0.9, temperature=1300, density=0.0, noise=0.5, breakup=0.9, noise_scale=0.45, churn=5, seed=202),
    ],
    obstacles=[
        Box([11, 16.5, 5], [13, 6, 10], look='none', color=[0.2, 0.19, 0.15], shape='box'),
        Box([11, 17, 11.5], [8, 4, 3], look='none', color=[0.18, 0.17, 0.14], shape='box'),
        Box([5.5, 12.7, 2], [0.5, 1.8, 4.0], look='none', color=[0.25, 0.23, 0.18], shape='box'),
        Box([8.5, 12.7, 2], [0.5, 1.8, 4.0], look='none', color=[0.25, 0.23, 0.18], shape='box'),
        Box([13.5, 12.7, 2], [0.5, 1.8, 4.0], look='none', color=[0.25, 0.23, 0.18], shape='box'),
        Box([16.8, 12.7, 2], [0.5, 1.8, 4.0], look='none', color=[0.25, 0.23, 0.18], shape='box'),
    ],
    particles=[
        dict(type='debris', count=250, t=0.33, center=[11, 12, 1.8], radius=1.8, speed_min=4, speed_max=20, dir=[0, -1, 0.35], spread=0.8, size_min=0.03, size_max=0.12,
            life_min=1, life_max=3),
        dict(type='spark', count=700, t=2.3, center=[8, 10, 0.6], radius=5.0, speed_min=0.5, speed_max=5, up=0.5, drag=1.2, size_min=0.025, size_max=0.07, life_min=1.0,
            life_max=2.7),
        dict(type='spark', count=900, t=1.15, center=[11, 11.5, 2], radius=2.5, speed_min=5, speed_max=22, up=0.4, size_min=0.02, size_max=0.05, life_min=0.4,
            life_max=1.6),
    ],
    parcel_res=176,
    parcels=[
        dict(turbulence=1.2, turb_scale=0.7, fade=0.5, gravity=6.0,
            emitters=[dict(type='jet', t=0.3, duration=0.45, count=200000, jets=35, origin=[6.6, 12.4, 2.2], origin_size=[0.6, 0.3, 0.6], dir=[-0.75, -0.35, 0.8], spread=0.22, speed=[12, 36], jitter=0.2, thickness=0.07, along=0.9, along_pow=1.0, blob=0.35, drag=0.16, life=[1.6, 3.0], weight=1.2), dict(type='jet', t=0.36, duration=0.45, count=200000, jets=40, origin=[11.6, 12.3, 2.6], origin_size=[0.6, 0.3, 0.6], dir=[0.65, -0.45, 0.85], spread=0.2, speed=[12, 36], jitter=0.2, thickness=0.07, along=0.9, along_pow=1.0, blob=0.35, drag=0.16, life=[1.6, 3.0], weight=1.2), dict(type='jet', t=0.45, duration=0.6, count=50000, jets=60, origin=[7.5, 12.2, 1], origin_size=[0.6, 0.3, 0.6], dir=[-0.2, -1, 0.2], spread=0.6, speed=[5, 16], jitter=0.2, thickness=0.05, along=0.9, along_pow=1.0, blob=0.25, drag=0.16, life=[1.6, 3.0], weight=0.8), dict(type='jet', t=0.5, duration=0.6, count=40000, jets=60, origin=[13, 12.2, 1], origin_size=[0.6, 0.3, 0.6], dir=[0.15, -1, 0.25], spread=0.6, speed=[5, 16], jitter=0.2, thickness=0.05, along=0.9, along_pow=1.0, blob=0.25, drag=0.16, life=[1.6, 3.0], weight=0.8)]),
        dict(turbulence=2.2, turb_scale=0.45, fade=0.5, gravity=-0.6,
            emitters=[dict(type='jet', t=0.45, duration=0.7, count=300000, jets=110, origin=[16.3, 11, 0.8], origin_size=[0.9, 0.4, 0.5], dir=[-0.06, -0.22, 1], spread=0.2, speed=[2, 26], jitter=0.3, thickness=0.13, along=0.1, along_pow=1.0, blob=0.55, drag=0.3, life=[2.0, 3.5], weight=2.4), dict(type='jet', t=0.4, duration=0.6, count=30000, jets=40, origin=[6, 12.2, 1.2], origin_size=[0.6, 0.3, 0.6], dir=[-0.3, -0.8, 0.5], spread=0.5, speed=[3, 10], jitter=0.2, thickness=0.05, along=0.9, along_pow=1.0, blob=0.25, drag=0.4, life=[1.6, 3.0], weight=0.6)]),
    ],
    bodies=[
        dict(center=[6, 11.928572, 1.72], size=[0.14, 0.08, 3.4], rotation=[0, 22, 0], rho=550, release=0.2479886193040248, velocity=[2.545264, -6.047048, 2.39695],
            spread=0.3, spin=5, kind=0, split=[1, 1, 1]),
        dict(center=[7.3, 12.089204, 1.62], size=[0.14, 0.08, 3.2], rotation=[0, -8, 0], rho=550, release=0.24559543195209027, velocity=[0.779296, -3.564741, 3.378931],
            spread=0.3, spin=5, kind=0, split=[1, 1, 2]),
        dict(center=[9.4, 12.145598, 1.82], size=[0.14, 0.08, 3.6], rotation=[0, -17, 0], rho=550, release=0.26048222671835886, velocity=[1.160631, -8.893161, 1.125641],
            spread=0.3, spin=5, kind=0, split=[1, 1, 1]),
        dict(center=[12.6, 11.807646, 1.67], size=[0.14, 0.08, 3.3], rotation=[0, 19, 0], rho=550, release=0.25077813522892856,
            velocity=[-2.055035, -6.170288, 1.045002], spread=0.3, spin=5, kind=0, split=[1, 1, 2]),
        dict(center=[14.9, 12.085875, 1.52], size=[0.14, 0.08, 3.0], rotation=[0, -10, 0], rho=550, release=0.23209715068326073,
            velocity=[-2.819504, -5.643187, 2.391803], spread=0.3, spin=5, kind=0, split=[1, 1, 1]),
        dict(center=[16, 11.888526, 1.42], size=[0.14, 0.08, 2.8], rotation=[0, 7, 0], rho=550, release=0.25201458539595883, velocity=[-0.001361, -5.743979, 2.987349],
            spread=0.3, spin=5, kind=0, split=[1, 1, 2]),
        dict(center=[5.2, 11.601406, 1.52], size=[0.14, 0.08, 3.0], rotation=[0, -4, 0], rho=550, release=0.26978458208281, velocity=[2.041293, -4.891663, 3.123429],
            spread=0.3, spin=5, kind=0, split=[1, 1, 2]),
        dict(center=[10.3, 12.026576, 1.57], size=[0.14, 0.08, 3.1], rotation=[0, 6, 0], rho=550, release=0.2235111749779963, velocity=[1.597727, -8.079502, 2.201199],
            spread=0.3, spin=5, kind=0, split=[1, 1, 2]),
        dict(center=[13.9, 11.625175, 1.62], size=[0.14, 0.08, 3.2], rotation=[0, -3, 0], rho=550, release=0.2623654886651402, velocity=[-2.99673, -8.461632, 1.629152],
            spread=0.3, spin=5, kind=0, split=[1, 1, 2]),
        dict(center=[9.4, 12.65, 1.6], size=[1.2, 0.1, 3.1], rho=250, release=0.3, velocity=[-2, -6, 1.5], spread=0.05, spin=0.6, kind=1),
        dict(center=[12.2, 12.65, 1.6], size=[1.2, 0.1, 3.1], rho=250, release=0.34, velocity=[0.5, -3.2, 0.5], spread=0.05, spin=0.6, kind=1),
        dict(center=[14.4, 12.65, 1.6], size=[1.2, 0.1, 3.1], rho=250, release=0.42, velocity=[1.5, -4, 1], spread=0.05, spin=0.6, kind=1),
        dict(center=[7, 12.4, 1.8], region=[2.4, 0.4, 2.6], count=70, size=[0.1, 0.05, 0.8], size_max=[0.18, 0.09, 2.6], rho=500, release=0.26, release_spread=0.3,
            velocity=[-4, -9, 5], spread=0.45, spin=9, kind=0, random_rotation=1, hidden=1),
        dict(center=[11.4, 12.4, 2], region=[2.8, 0.4, 2.8], count=80, size=[0.1, 0.05, 0.6], size_max=[0.18, 0.09, 2.4], rho=500, release=0.34, release_spread=0.3,
            velocity=[2, -9, 7], spread=0.45, spin=9, kind=0, random_rotation=1, hidden=1),
        dict(center=[11, 11.8, 1.6], region=[9, 0.8, 2.5], count=90, size=[0.08, 0.06, 0.5], size_max=[0.14, 0.1, 2.0], rho=500, release=1.12, release_spread=0.25,
            blast_center=[11, 14, 0.8], blast=2600, velocity=[0, -6, 4], spread=0.45, spin=10, kind=2, random_rotation=1, hidden=1),
        dict(center=[11, 12.4, 2.2], region=[9, 0.3, 3.5], count=260, size=[0.05, 0.04, 0.05], size_max=[0.28, 0.16, 0.22], rho=2200, release=0.3, release_spread=0.2,
            velocity=[0, -10, 5], spread=0.55, spin=10, kind=3, random_rotation=1, hidden=1),
    ],
    # 見た目
    look=dict(density_scale=4.0, albedo=(0.33, 0.31, 0.28), emission=14, flame_emission=2.2, temp_bias=850, bounces=2, step_scale=1.8, view="Standard", glare=0.3),
    sky=dict(zenith=(0.24, 0.27, 0.27), horizon=(0.50, 0.52, 0.50), clouds=0.55, cloud_color=(0.30, 0.32, 0.33), cloud_scale=1.6),
    suns=[dict(direction=(0.45, -0.65, 0.6), strength=1.8, color=(0.95, 0.96, 1.0), angle=20.0)],
    scenery=lambda s: [
        Plane((0, 0, 0), (4000, 4000), color=(0.17, 0.11, 0.065), noise=0.4, noise_scale=3.0),
        # 建物: 本体・下屋・柱
        Box((11, 16.2, 8.25), (12.8, 5.6, 8.7), color=(0.145, 0.14, 0.10)),
        Box((11, 17.0, 2.0), (12.8, 4.4, 4.0), color=DARK),
        Box((11, 13.0, 4.2), (12.6, 1.7, 0.55), color=(0.145, 0.14, 0.10)),
        *[Box((x, y, z / 2), (w, d, z), color=(0.145, 0.14, 0.10)) for x, y, w, d, z in ((3.0, 15, 3.4, 3.6, 5.8), (0.3, 14, 2.2, 2.0, 3.2), (18.5, 14, 2.0, 2.6, 4.4))],
        *[Box((x, 12.7, 2.0), (0.5, 1.8, 4.0), color=(0.145, 0.14, 0.10)) for x in (5.5, 8.5, 13.5, 16.8)],
        *[Box((x, 13.38, z), (0.55, 0.02, 0.8), color=(0.22, 0.23, 0.2)) for x in (13.6, 14.4) for z in (6.2, 7.4, 8.6)],
        Rod((5.2, 15.5, 12.6), (3.6, 15.5, 17.0), 0.09, color=DARK),
        Cylinder((20.3, 9, 0.85), (0.4, 0.4, 1.7), color=(0.55, 0.57, 0.55)),
        *[Sphere((x, y, 0), 0.03 + 0.11 * u, color=(0.16, 0.14, 0.11)) for x, y, u in rows(150, (1, 21), (4, 12), 2)],
        *trees(70, (-45, 75), (44, 60), 4.5, color=(0.028, 0.05, 0.016)),
    ],
    anim=dict(shake=[(0.1, 0.006, 5.0, 40.0), (1.2, 0.01, 3.0, 23.0)],
              exposure_add=[(1.12, 0.0), (1.32, 1.3), (1.47, 1.3), (2.0, 0.0)],
              lights=[dict(position=(7.0, 13.4, 1.6), color=(1.0, 0.5, 0.15), radius=0.4, energy=[(0, 900), (0.3, 0)]),
                      dict(position=(11, 10, 3.0), color=(1.0, 0.42, 0.1), radius=2.0, energy=[(1.05, 0), (1.25, 9000), (1.5, 9000), (3.5, 800)])],
              body_colors=[(0.17, 0.105, 0.052), (0.035, 0.13, 0.13), (0.05, 0.028, 0.015), (0.13, 0.12, 0.095)],
              parcels=[dict(density_scale=2.6, albedo=(0.30, 0.29, 0.255), anisotropy=0.25, bounces=2, density_cut=0.02),
                       dict(density_scale=3.0, albedo=(0.85, 0.85, 0.83), anisotropy=0.2, bounces=4, density_cut=0.02)]),
)


# ── 実行 ───────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description="shot を計算 (demo_pyro) し、--render で描画 (Blender) する。未知の引数は demo_pyro へ渡す。")
    p.add_argument("shot", nargs="?")
    p.add_argument("--list", action="store_true")
    p.add_argument("--out", help="出力ディレクトリ (既定 out/pyro/<shot>)")
    p.add_argument("--render", action="store_true")
    p.add_argument("--quality", default="preview", choices=("preview", "final"))
    p.add_argument("--bin", help="demo_pyro の場所 (既定 build*/examples/demo/demo_pyro)")
    p.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    a, extra = p.parse_known_args()
    if a.list or not a.shot:
        print("\n".join(SHOTS))
        return
    if a.shot not in SHOTS:
        p.error("未知の shot: " + a.shot)
    here = Path(__file__).resolve().parent
    exe = a.bin or next((str(q) for b in ("build", "build/rel") if (q := here.parents[2] / b / "examples/demo/demo_pyro").exists()), None)
    if not exe:
        p.error("demo_pyro が見つからない (--bin で指定)")
    out = Path(a.out or "out/pyro/" + a.shot)
    (out / "input").mkdir(parents=True, exist_ok=True)
    path = out / "input" / (a.shot + ".json")
    path.write_text(json.dumps(sim_config(a.shot)))
    subprocess.run([exe, "--shot", str(path), "--out", str(out), *extra], check=True)
    if a.render:
        subprocess.run([a.blender, "-b", "-P", str(here.parent / "render/render_pyro.py"), "--", str(out), "--quality", a.quality], check=True)


if __name__ == "__main__":
    main()
