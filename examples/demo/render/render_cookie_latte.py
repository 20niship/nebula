"""demo_cookie_latte の出力を Blender (Eevee) で軽くマット描画する。物理の確認用。

usage: blender -b -P render_cookie_latte.py -- <latte の出力 root> <out dir> <spacing> <shot>:<frame>...
"""
import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import common as C  # noqa: E402
import cookie_matte as M  # noqa: E402

src, out, spacing, *targets = sys.argv[sys.argv.index("--") + 1 :]

# demo_cookie_latte.cpp と同じ寸法 [m]
CX = CZ = 0.064
FLOOR, R, RIM, WALL = 0.012, 0.038, 0.097, 0.006

sc = M.init_scene()
C.camera(C.sim_to_blender((CX, 0.17, CZ + 0.58)), C.sim_to_blender((CX, 0.062, CZ)), lens=80)
C.box("table", (CX, -0.001, CZ), (2, 0.005, 2), M.matte("table", (0.02, 0.02, 0.022)))
glass = M.matte("mug", (0.6, 0.75, 0.85), 0.1)
M.revolve("mug", [(0, FLOOR), (R, FLOOR), (R, RIM), (R + WALL, RIM), (R + WALL, FLOOR - 0.008)], glass, origin=(CX, 0, CZ))

colors = {"milk": (0.8, 0.76, 0.66), "crumb": (0.3, 0.13, 0.035), "choco": (0.12, 0.045, 0.015), "cream": (0.92, 0.9, 0.86), "filling": (0.07, 0.03, 0.015)}
surfaces = {k: M.particle_surface(k, M.matte(k, c), float(spacing)) for k, c in colors.items() if k not in ("milk", "cream")}
surfaces["cream"] = M.particle_surface("cream", M.matte("cream", colors["cream"]), float(spacing), fine=True)  # 角を残す
# ミルクの色は粒子の濃度 (欠片から溶け出した細かい粉) で白から薄茶色へ変える
milk_mat = M.ramp_material("milk", "conc", [(0.0, colors["milk"]), (0.25, (0.52, 0.36, 0.23)), (0.7, (0.25, 0.12, 0.05))])
surfaces["milk"] = M.particle_surface("milk", milk_mat, float(spacing), attr="conc")

steel = M.matte("tool", (0.3, 0.33, 0.38))
frother = bpy.data.objects.new("frother", None)
sc.collection.objects.link(frother)
for k in range(4):  # demo_cookie_latte.cpp の 4 枚の傾けた羽根と同じ形
    a = math.pi / 2 * k
    blade = C.box("blade", (0, 0, 0), (0.0065, 0.0045, 0.0013), steel)
    blade.parent = frother
    blade.location = (0.0075 * math.cos(a), 0.0075 * math.sin(a), 0)
    blade.rotation_euler = (0.7, 0, a)
M.revolve("shaft", [(0.002, 0.002), (0.002, 0.088)], steel).parent = frother
nozzle = M.revolve("nozzle", [(0.008, 0.0), (0.008, 0.02), (0.014, 0.03), (0.014, 0.05)], steel)

os.makedirs(out, exist_ok=True)
for target in targets:
    shot, f = target.split(":")
    f = int(f)
    for k, ob in surfaces.items():
        path = f"{src}/{shot}/{k}_{f:05d}"
        if k == "milk":
            M.set_particles(ob, path + ".nbp", "conc", np.fromfile(path + ".conc", np.uint8) / 255.0)
        else:
            M.set_particles(ob, path + ".nbp")
    x, y, z, angle, active = next(l.split()[1:] for l in open(f"{src}/{shot}/tool.txt") if int(l.split()[0]) == f)
    tool = frother if shot == "froth" else nozzle
    tool.location = C.sim_to_blender((float(x), float(y), float(z)))
    frother.rotation_euler = (0, 0, float(angle))
    for ob in frother.children:
        ob.hide_render = shot != "froth"
    nozzle.hide_render = shot == "froth" or not int(active)
    C.render_still(os.path.abspath(f"{out}/{shot}_{f:05d}.png"))
    print("rendered", target, flush=True)
