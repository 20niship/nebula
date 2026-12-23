"""カテゴリ B (火災) の背景と見た目。"""
from scene_common import *  # noqa: F401,F403

FIRE = dict(view="Standard", density_scale=6, albedo=(0.12, 0.11, 0.1), emission=12, flame_emission=4.0,
            temp_scale=1.1, temp_bias=500, emission_start=220, emission_power=1.6, glare=0.15)


def arff(shot):
    world((0.33, 0.45, 0.62), (0.66, 0.70, 0.74), clouds=0.35)
    sun((-0.4, 0.75, 0.55), 3.0)
    ground("concrete")
    box((12, 0.005, 8), (16, 0.01, 8), mat((0.05, 0.05, 0.055), 0.2, noise=0.4, noise_scale=2.0))
    hull = mat((0.015, 0.015, 0.017), 0.55, metal=0.6, noise=0.4, noise_scale=0.6)
    cylinder((10.5, 3.2, 13.5), (10.5, 3.2, 3.0), 2.1, hull, seg=48)
    sphere((10.5, 3.2, 13.5), 2.1, hull, scale=(1, 1, 0.7))
    glass = mat((0.08, 0.12, 0.18), 0.05, metal=0.8, noise=0)
    for dx, dy in ((-0.95, 0.75), (-0.33, 0.95), (0.33, 0.95), (0.95, 0.75)):
        box((10.5 + dx, 3.2 + dy, 14.75), (0.5, 0.36, 0.12), glass, bevel=0.06)
    for x in (9.3, 11.7):
        cylinder((x, 1.5, 12.0), (x + (x - 10.5) * 0.4, 0.5, 12.0), 0.18, hull)
    for x in (8.4, 9.2, 11.8, 12.6):
        cylinder((x - 0.3, 0.6, 12.0), (x + 0.3, 0.6, 12.0), 0.6, mat((0.008, 0.008, 0.008), 0.85))
    for x0, x1 in ((2.5, 8.6), (12.4, 18.5)):
        box(((x0 + x1) / 2, 2.6, 9.0), (x1 - x0, 0.35, 2.0), hull, bevel=0.15)
    for x in (4.0, 17.0):
        cylinder((x, 2.1, 7.8), (x, 2.1, 10.8), 0.8, hull)
    box((10.5, 6.8, 4.0), (0.25, 4.0, 2.4), hull)
    box((10.5, 8.8, 4.0), (6.0, 0.18, 1.2), hull)
    white = mat((0.7, 0.72, 0.75), 0.4, metal=0.2)
    cylinder((22, 2.2, -14), (36, 2.2, -14), 1.4, white)
    box((34, 4.6, -14), (1.6, 3.4, 0.2), white)
    treeline(-90, -80, 100, 4, 160, depth=6)


def room(shot):
    world((0.02, 0.02, 0.02), (0.05, 0.05, 0.05))
    ground("floor")
    area_light((4, 3.6, 9.0), 180, 3.0, (1.0, 0.95, 0.9), target=(4, 1.2, 2))
    point_light((6.3, 1.2, 3.6), 60, (1.0, 0.45, 0.12), 0.2)
    frame = mat((0.12, 0.12, 0.12), 0.8)
    for x in (0.4, 7.6):
        box((x, 2.0, 6.05), (0.55, 4.2, 0.15), frame)
    box((4, 4.2, 6.05), (7.6, 0.5, 0.15), frame)
    wood = mat((0.14, 0.07, 0.03), 0.5, noise=0.4, noise_scale=0.3)
    for x in (3.9, 4.9):
        for z in (3.3, 3.9):
            cylinder((x, 0, z), (x, 0.42, z), 0.04, wood, seg=8)
    box((1.3, 1.0, 1.2), (0.7, 2.0, 0.5), wood)
    cylinder((6.9, 0, 1.6), (6.9, 1.6, 1.6), 0.04, frame)
    sphere((6.9, 1.7, 1.6), 0.22, mat((0.5, 0.4, 0.25), 0.9), scale=(1, 0.8, 1))


def usfs(shot):
    world((0.30, 0.42, 0.62), (0.62, 0.66, 0.70), clouds=0.4)
    sun((-0.45, 0.65, 0.6), 3.8)
    ground("drygrass")
    tufts(8, 6, 26, 18, 2600, 0.55)
    tufts(8, 12.5, 16, 4, 500, 0.45, color=(0.22, 0.22, 0.08), seed=9)
    for i, (x, z, h) in enumerate([(1, -2, 7), (3.5, 1, 6), (6, -5, 8), (10, -3, 7), (12.5, 0, 6.5), (15, -2, 7.5), (0, 3, 5.5), (17, 4, 6), (8, -9, 8), (13, -8, 9), (-3, -6, 8)]):
        tree((x, 0, z), h, width=h * 0.55, color=(0.10, 0.13, 0.04), seed=i + 11)
    treeline(-24, -30, 46, 7, 90, color=(0.06, 0.085, 0.03))
    person((9.3, 0, 6.2), color=(0.20, 0.17, 0.05), helmet=(0.5, 0.03, 0.02))
    cylinder((9.0, 0.95, 6.3), (8.5, 0.3, 6.9), 0.03, mat((0.3, 0.02, 0.01), 0.4, metal=0.5))


def whirl(shot):
    world((0.14, 0.24, 0.48), (0.50, 0.58, 0.70), clouds=0.8, cloud_color=(0.8, 0.8, 0.82), cloud_scale=3.0)
    sun((0.5, 0.7, 0.55), 3.2)
    ground("concrete")
    brace = mat((0.35, 0.36, 0.37), 0.35, metal=0.9)
    for sx in (-1, 1):
        cylinder((5 + sx * 4.6, 0, 7.2), (5 + sx * 1.75, 4.6, 6.7), 0.07, brace)
        cylinder((5 + sx * 3.6, 0, 2.8), (5 + sx * 1.75, 3.6, 3.3), 0.07, brace)
    rib = mat((0.10, 0.095, 0.09), 0.6, metal=0.5)
    for k in range(9):
        x = 3.35 + k * 0.41
        if abs(x - 5) > 0.55:
            box((x, 2.45, 6.83), (0.07, 4.9, 0.08), rib)
    box((5, 0.12, 5), (1.7, 0.24, 1.7), mat((0.05, 0.05, 0.05), 0.5, metal=0.6))
    treeline(-28, -50, 60, 8, 90, color=(0.04, 0.09, 0.02))
    for i, x in enumerate((-9, -6, 14, 17)):
        tree((x, 0, -6 - i), 5.5, seed=i)
    box((-2.0, 0.6, -4), (4, 1.2, 2), mat((0.7, 0.7, 0.72), 0.3, metal=0.4), bevel=0.2)


SHOTS = {
    "arff-fuel-fire-iwakuni": {"scene": arff, "look": dict(FIRE, temp_bias=800, density_scale=3.5, albedo=(0.3, 0.27, 0.25), emission=9, flame_emission=3.0)},
    "ul-fsri-room-flashover": {"scene": room, "look": dict(FIRE, density_scale=2.0, albedo=(0.2, 0.17, 0.15), emission=2.0, flame_emission=0.8, exposure=-0.3)},
    "usfs-prescribed-burn-line": {"scene": usfs, "look": dict(FIRE, density_scale=3, albedo=(0.55, 0.52, 0.5), emission=6, flame_emission=2.0, temp_bias=600)},
    "fire-whirl-texas-am": {"scene": whirl, "look": dict(FIRE, density_scale=9, albedo=(0.07, 0.065, 0.06), emission=8, flame_emission=3.0, temp_bias=850)},
}
