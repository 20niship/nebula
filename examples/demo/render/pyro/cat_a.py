"""カテゴリ A (火球・キノコ雲) の背景と見た目。"""
from scene_common import *  # noqa: F401,F403

# 火球の共通設定。AgX は鮮やかな橙が白っぽくなるので Standard を使う
FIREBALL = dict(view="Standard", density_scale=14, albedo=(0.2, 0.18, 0.17), emission=14, flame_emission=1.6,
                temp_scale=1.25, temp_bias=550, emission_start=250, emission_power=2.0, glare=0.12)


def embergen(shot):
    world((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    sun((0.45, 0.8, 0.45), 3.0)
    box((6, -0.15, 6), (16, 0.3, 16), checker_mat((0.3, 0.3, 0.3), (0.42, 0.42, 0.42), 0.6))


def refloop(shot):
    world((0.10, 0.19, 0.36), (0.22, 0.32, 0.45), clouds=0.75, cloud_color=(0.62, 0.66, 0.72), cloud_scale=2.6)
    sun((0.45, 0.75, 0.55), 3.2)
    ground("none")
    box((6, -0.15, -100), (600, 0.3, 300), checker_mat((0.07, 0.055, 0.035), (0.10, 0.08, 0.055), 0.6))
    box((6, -0.2, -900), (3000, 0.3, 1300), mat((0.06, 0.12, 0.22), 0.6, noise=0))


def houdini(shot):
    world((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    sun((0.3, 0.8, 0.6), 2.0)


def moab_site(shot):
    world((0.16, 0.27, 0.50), (0.42, 0.45, 0.43), clouds=0.15)
    sun((-0.55, 0.6, 0.55), 6.0)
    box((0, -0.15, -300), (3000, 0.3, 1400), mat((0.17, 0.11, 0.04), 0.97, noise=0.45, noise_scale=9.0, bump=0))
    treeline(-260, -220, 260, 11, 420, depth=18)
    for k in range(5):
        box((-2 + k * 1.7, 0.25, 40 - k * 2), (0.5, 0.5, 0.5), mat((0.7, 0.7, 0.68), 0.7))


def castle(shot):
    world((0.85, 0.42, 0.05), (1.0, 0.72, 0.18), strength=0.9, clouds=0.25, cloud_color=(1.0, 0.8, 0.3))
    sun((-0.3, 0.4, 0.8), 2.0, color=(1.0, 0.85, 0.55))
    box((24, -0.2, -600), (3000, 0.4, 2000), mat((0.16, 0.075, 0.012), 0.45, noise=0.4, noise_scale=3.0))


def bleve(shot):
    world((0.22, 0.20, 0.20), (0.50, 0.33, 0.24), clouds=0.3, cloud_color=(0.4, 0.3, 0.25))
    sun((0.5, 0.55, 0.6), 2.2, color=(1.0, 0.85, 0.7))
    ground("dirt")
    treeline(-45, -90, 130, 9, 240, color=(0.02, 0.035, 0.012), depth=8)
    m = mat((0.45, 0.43, 0.40), 0.45, metal=0.5, noise=0.3, noise_scale=0.8)
    cylinder((14.5, 1.6, 19.5), (21.5, 1.6, 19.5), 1.3, m)
    for x in (14.5, 21.5):
        sphere((x, 1.6, 19.5), 1.3, m, scale=(0.6, 1, 1))
    for x in (15.5, 18, 20.5):
        box((x, 0.25, 19.5), (0.5, 0.5, 2.8), mat((0.1, 0.08, 0.06), 0.9))
    sand = mat((0.33, 0.20, 0.09), 0.97, noise=0.35, noise_scale=1.2, bump=1.0)
    for x, z, r in ((5, 22, 6), (10, 26, 4), (31, 23, 5.5), (36, 18, 6), (-2, 18, 7)):
        sphere((x, -r * 0.45, z), r, sand, scale=(1.4, 0.9, 1.0), rough=0.07, seed=int(x))


def petrol(shot):
    world((0.10, 0.09, 0.07), (0.17, 0.14, 0.10))
    sun((-0.6, 0.6, 0.5), 2.5, color=(1.0, 0.9, 0.75))
    ground("dirt")
    import random

    rng = random.Random(4)
    stone = mat((0.16, 0.13, 0.09), 0.95, noise=0.5, noise_scale=0.08)
    for _ in range(900):
        x, z = rng.uniform(-1, 10), rng.uniform(-1, 8)
        sphere((x, 0.0, z), rng.uniform(0.01, 0.045), stone, rough=0.3, seed=rng.randint(0, 9), sub=1)
    white = mat((0.75, 0.73, 0.68), 0.3, noise=0.1)
    cylinder((4.5, 0, 4.5), (4.5, 0.38, 4.5), 0.13, white, r1=0.17)
    box((4.5, 0.6, 4.33), (0.4, 0.42, 0.16), white, bevel=0.03)


SHOTS = {
    "embergen-gasoline-explosion": {"scene": embergen, "look": dict(FIREBALL)},
    "ground_explosion_refloop": {"scene": refloop, "look": dict(FIREBALL, density_scale=10, bounces=3, albedo=(0.86, 0.74, 0.60), glare=0.1, emission=12)},
    "houdini-pyro-fireball": {"scene": houdini, "look": dict(FIREBALL, albedo=(0.22, 0.21, 0.2), emission=14, temp_bias=1300)},
    "moab-ground-fireball": {"scene": moab_site, "look": dict(FIREBALL, density_scale=2.2, bounces=4, albedo=(0.93, 0.92, 0.90), emission=5, flame_emission=0.8, temp_bias=900, glare=0.35, glare_threshold=1.2)},
    "moab-dust-ring": {"scene": moab_site, "look": dict(FIREBALL, density_scale=2.0, bounces=4, albedo=(0.93, 0.90, 0.84), emission=5, flame_emission=0.8, temp_bias=900, glare=0.3)},
    "castle-bravo-mushroom": {"scene": castle, "look": dict(FIREBALL, density_scale=1.2, albedo=(0.95, 0.85, 0.55), emission=1.2, flame_emission=0.3, temp_bias=1400, glare=0.5)},
    "bam-castor-bleve": {"scene": bleve, "look": dict(FIREBALL, density_scale=2.6, albedo=(0.2, 0.13, 0.09), emission=9, flame_emission=1.2, temp_bias=600, temp_scale=1.15, emission_start=150, emission_power=1.6)},
    "slowmo-petrol-fireball": {"scene": petrol, "look": dict(FIREBALL, density_scale=14, albedo=(0.45, 0.42, 0.38), emission=14, flame_emission=2.0, temp_bias=500, debris_color=(0.03, 0.025, 0.02))},
}
