"""カテゴリ C (粉塵) の背景と見た目。粉塵は発光しない散乱体。"""
import random

from scene_common import *  # noqa: F401,F403

LOOK = dict(emission=0.0, flame_emission=0.0, glare=0.0, anisotropy=0.2, bounces=3)


def rugeley(shot):
    world((0.58, 0.61, 0.66), (0.75, 0.77, 0.78), clouds=0.6, cloud_color=(0.9, 0.9, 0.92))
    sun((0.3, 0.8, 0.5), 1.4, angle=20)
    ground("grass")
    rng = random.Random(2)
    for i in range(30):  # 右手前の樹林帯 (手前ほど高く見える)
        u = i / 29
        tree((42 + rng.uniform(-2, 3) + 6 * u, 0, 30 + 34 * u + rng.uniform(-2, 2)), rng.uniform(8, 12), seed=i, color=(0.05, 0.11, 0.025))
    treeline(-20, -60, 130, 8, 150, depth=8)
    treeline(38, -10, 22, 3.0, 40, depth=3)
    for i in range(34):
        x, z = 17 + rng.uniform(0, 26), 60 + rng.uniform(-2.5, 2.5)
        person((x, 0, z), height=rng.uniform(1.4, 1.85), seed=i, color=rng.choice([(0.02, 0.05, 0.16), (0.03, 0.03, 0.035), (0.12, 0.02, 0.02), (0.05, 0.08, 0.1), (0.1, 0.1, 0.11)]))
    cylinder((17, 0, 46), (17, 9, 46), 0.09, mat((0.3, 0.3, 0.3), 0.4, metal=0.8))


def hna(shot):
    world((0.45, 0.50, 0.50), (0.62, 0.65, 0.63), clouds=0.3)
    sun((0.4, 0.75, 0.5), 2.0, angle=10)
    ground("dirt")
    rng = random.Random(8)
    for row, z in enumerate((-18, -34, -55, -80)):
        for i in range(16):
            h = rng.uniform(8, 20 + row * 8)
            c = rng.choice([(0.55, 0.56, 0.55), (0.45, 0.47, 0.5), (0.6, 0.55, 0.45), (0.35, 0.38, 0.4)])
            building((-50 + i * 9 + rng.uniform(-2, 2), h / 2, z + rng.uniform(-4, 4)), (rng.uniform(4, 8), h, rng.uniform(4, 7)), color=c, seed=row * 100 + i)
    for i in range(90):  # 手前の低層家屋
        x, z = rng.uniform(-8, 48), rng.uniform(26, 46)
        h = rng.uniform(1.2, 3.2)
        building((x, h / 2, z), (rng.uniform(2, 4.5), h, rng.uniform(2, 4)), color=(rng.uniform(0.3, 0.6),) * 3, floors=1, seed=i)
    for i in range(30):
        tree((rng.uniform(-5, 45), 0, rng.uniform(28, 44)), rng.uniform(2, 4), seed=i)


def haboob(shot):
    world((0.10, 0.11, 0.17), (0.60, 0.27, 0.09), strength=0.9, clouds=0.55, cloud_color=(0.45, 0.33, 0.28), cloud_scale=4.0)
    sun((0.75, 0.22, 0.6), 4.0, color=(1.0, 0.55, 0.22))
    ground("sand")
    rng = random.Random(5)
    for i in range(260):
        x, z = rng.uniform(-10, 94), rng.uniform(44, 80)
        h = rng.uniform(1.2, 3.2)
        c = rng.uniform(0.05, 0.16)
        box((x, h / 2, z), (rng.uniform(2, 5), h, rng.uniform(2, 4)), mat((c * 1.6, c, c * 0.7), 0.9, noise=0.2))
    for i in range(220):
        tree((rng.uniform(-10, 94), 0, rng.uniform(46, 82)), rng.uniform(2.5, 5.0), color=(0.025, 0.03, 0.012), seed=i, trunk=False)
    cylinder((24, 0, 58), (24, 15, 58), 0.15, mat((0.05, 0.04, 0.03), 0.6))


SHOTS = {
    "rugeley-cooling-towers-dust": {"scene": rugeley, "look": dict(density_scale=0.7, albedo=(0.90, 0.82, 0.74))},
    "hna-building-implosion-dust": {"scene": hna, "look": dict(density_scale=1.3, albedo=(0.80, 0.74, 0.64))},
    "phoenix-haboob-duststorm": {"scene": haboob, "look": dict(density_scale=0.45, albedo=(0.85, 0.55, 0.32), anisotropy=0.4)},
}
