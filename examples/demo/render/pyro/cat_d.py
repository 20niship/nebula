"""カテゴリ D (爆発試験) の背景と見た目。"""
import random

from scene_common import *  # noqa: F401,F403


def bakerrisk(shot):
    world((0.35, 0.48, 0.66), (0.70, 0.74, 0.76), clouds=0.3)
    sun((0.4, 0.8, 0.5), 3.5)
    ground("concrete")
    ridge(-70, 17, mat((0.045, 0.085, 0.025), 1.0, noise=0.6, noise_scale=2.5, bump=1.0), x0=-150, x1=180, seed=3, step=3.0, depth=25)
    treeline(-52, -60, 90, 4.5, 160, depth=8)
    steel = mat((0.1, 0.075, 0.055), 0.6, metal=0.7, noise=0.4, noise_scale=0.3)
    for y in (1.5, 3.0):
        for z in (7.5, 9.0, 10.5):
            cylinder((8.5, y, z), (17.25, y, z), 0.07, steel, seg=8)
    for i in range(33):
        x = -6 + i * 1.2
        cylinder((x, 0, -4), (x, 2.6, -4), 0.05, steel, seg=6)
    cylinder((-6, 2.5, -4), (32.4, 2.5, -4), 0.04, steel, seg=6)
    box((13.4, 1.0, 17), (2.6, 1.3, 0.08), mat((0.8, 0.8, 0.78), 0.5, noise=0.05))
    for k in range(5):
        box((13.4, 1.45 - k * 0.22, 17.06), (2.0 - 0.3 * (k % 2), 0.07, 0.01), mat((0.02, 0.02, 0.02), 0.8, noise=0))
    for x in (12.4, 14.4):
        cylinder((x, 0, 17), (x, 0.4, 17), 0.05, steel, seg=8)


def woodworks(shot):
    world((0.08, 0.17, 0.45), (0.45, 0.56, 0.72), clouds=0.35)
    sun((0.55, 0.65, 0.5), 3.8)
    ground("asphalt")
    box((18, 0.01, 42), (120, 0.02, 18), mat((0.12, 0.09, 0.05), 0.95, noise=0.4, noise_scale=1.5))
    treeline(-40, -70, 110, 10, 260, color=(0.025, 0.05, 0.015), depth=8)
    rib = mat((0.3, 0.12, 0.04), 0.6, metal=0.5)
    for x, z in ((24.5, 16), (28, 19)):
        for k in range(9):
            box((x - 1.35 + k * 0.34, 1.3, z + 3.03), (0.1, 2.5, 0.08), rib)


def swordfish(shot):
    world((0.22, 0.31, 0.45), (0.45, 0.54, 0.62), clouds=0.45, cloud_color=(0.62, 0.66, 0.72))
    sun((-0.4, 0.7, 0.6), 3.0)
    ground("water", size=8000)
    hull = mat((0.07, 0.08, 0.09), 0.6, metal=0.4)
    for x, z, k in ((3, -40, 1.0), (36, -55, 0.8)):
        box((x, 0.5, z), (9 * k, 1.0, 1.6), hull, bevel=0.3)
        box((x - k, 1.5 * k, z), (2.5 * k, 1.4 * k, 1.2), hull)
        cylinder((x, 1, z), (x, 3.6 * k, z), 0.09, hull)
    foam = mat((0.75, 0.8, 0.85), 0.8, noise=0.4, noise_scale=0.5)
    rng = random.Random(6)
    for _ in range(500):
        x, z = rng.uniform(-60, 100), rng.uniform(25, 60)
        sphere((x, -0.03, z), rng.uniform(0.15, 0.5), foam, scale=(3.0, 0.12, 0.6), rough=0.3, seed=rng.randint(0, 9), sub=1)


def blast(shot):
    world((0.20, 0.22, 0.20), (0.40, 0.40, 0.36), clouds=0.5, cloud_color=(0.45, 0.45, 0.43))
    sun((0.5, 0.6, 0.65), 2.4)
    ground("dirt")
    tufts(11, 15, 40, 12, 900, 0.4, color=(0.09, 0.11, 0.035))
    treeline(-30, -40, 70, 3.5, 90, depth=6)
    conc = mat((0.17, 0.16, 0.12), 0.95, noise=0.45, noise_scale=1.2, bump=0.6)
    box((11, 4.25, 9.0), (12.5, 0.5, 1.6), conc)
    box((11, 9.6, 8.0), (13.6, 0.8, 1.6), conc)
    for x in (4.9, 17.1):
        box((x, 5.0, 8.4), (0.9, 10, 1.2), conc)
    door = mat((0.05, 0.16, 0.16), 0.6, metal=0.3, noise=0.4, noise_scale=0.5)
    for x in (9.4, 12.2, 14.4):
        box((x, 1.6, 8.6), (1.2, 3.2, 0.12), door)
    wood = mat((0.32, 0.2, 0.09), 0.8, noise=0.4, noise_scale=0.2)
    for x0, x1 in ((6.0, 7.6), (12.6, 11.2), (15.2, 16.0)):
        cylinder((x0, 0, 10.6), (x1, 3.3, 9.4), 0.07, wood, seg=6)


SHOTS = {
    "bakerrisk-natural-gas-vce": {"scene": bakerrisk, "look": dict(density_scale=1.6, albedo=(0.8, 0.8, 0.8), emission=2.5, flame_emission=0.6, temp_bias=600, view="Standard", exposure=-0.15, debris_color=(0.8, 0.8, 0.82), glare=0.15)},
    "woodworks-clt-blast-wall": {"scene": woodworks, "look": dict(density_scale=3.0, bounces=3, albedo=(0.92, 0.90, 0.88), emission=7, flame_emission=1.2, temp_bias=800, view="Standard", exposure=-0.1, glare=0.25)},
    "swordfish-underwater-eruption": {"scene": swordfish, "look": dict(bounces=4, density_scale=2.0, albedo=(0.97, 0.98, 0.99), emission=0, flame_emission=0, anisotropy=0.1, view="Standard", glare=0.0)},
    "building-blast-debris": {"scene": blast, "look": dict(density_scale=4.0, albedo=(0.33, 0.31, 0.28), emission=10, flame_emission=1.8, temp_bias=600, view="Standard", glare=0.3)},
}
