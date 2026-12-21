"""demo_cookie_crush の出力を Blender (Eevee) で軽くマット描画する。物理の確認用。

粒子はジオメトリノードの Points to Volume -> Volume to Mesh で表面にする (追加の Python パッケージは不要)。
usage: blender -b -P render_cookie_crush.py -- <sim dir> <out dir> [frame ...]   (frame 省略時は全フレーム)
"""
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(__file__))
import common as C  # noqa: E402
import cookie_matte as M  # noqa: E402

src, out, *frames = sys.argv[sys.argv.index("--") + 1 :]

# demo_cookie_crush.cpp と同じ寸法 [m]
CX, CZ, FLOOR, R = 0.08, 0.08, 0.02, 0.062
CY, RIM, HEAD_R, SHAFT_R, SHAFT_L = FLOOR + 0.7 * R, FLOOR + 0.052, 0.015, 0.009, 0.09
spacing = float(open(f"{src}/spacing.txt").read())


sc = M.init_scene()
C.camera(C.sim_to_blender((CX, 0.175, CZ + 0.23)), C.sim_to_blender((CX, 0.04, CZ)), lens=70)
C.box("table", (CX, -0.006, CZ), (2, 0.005, 2), M.matte("table", (0.02, 0.02, 0.022)))


surfaces = {k: M.particle_surface(k, M.matte(k, c), spacing) for k, c in (("biscuit", (0.45, 0.22, 0.07)), ("broken", (0.22, 0.095, 0.03)), ("cream", (0.07, 0.03, 0.015)))}
# broken は NACC が破壊して粘着を失った粒子。割れ目と屑が見えるように少し濃い色にする (状態は計算結果そのもの)


# 器は手前が中身を隠さないように薄い半透明
t0 = math.asin((FLOOR - CY) / R)
M.revolve("bowl", [(0, FLOOR)] + [(R * math.cos(t), CY + R * math.sin(t)) for t in np.linspace(t0, 0, 24)] + [(R, RIM)], M.matte("bowl", (0.6, 0.75, 0.85), 0.12), origin=(CX, 0, CZ))

steel = M.matte("pestle", (0.35, 0.4, 0.45))
pestle = bpy.data.objects.new("pestle", None)
sc.collection.objects.link(pestle)
for i, prof in enumerate(
    (
        [(HEAD_R * math.cos(t), HEAD_R * math.sin(t)) for t in np.linspace(-math.pi / 2, math.pi / 2, 24)],
        [(SHAFT_R, HEAD_R * 0.6), (SHAFT_R, HEAD_R + SHAFT_L), (0, HEAD_R + SHAFT_L + 0.008)],
    )
):
    M.revolve(f"pestle{i}", prof, steel).parent = pestle

poses = {int(l.split()[0]): np.array(l.split()[1:], float) for l in open(f"{src}/pestle.txt")}
os.makedirs(out, exist_ok=True)
for f in map(int, frames or sorted(poses)):
    for k, ob in surfaces.items():
        M.set_particles(ob, f"{src}/{k}_{f:05d}.nbp")
    h, axis = poses[f][:3], poses[f][3:]
    pestle.location = C.sim_to_blender(h)
    pestle.rotation_mode = "QUATERNION"
    pestle.rotation_quaternion = Vector(C.sim_to_blender(axis)).to_track_quat("Z", "Y")
    C.render_still(os.path.abspath(f"{out}/frame_{f:05d}.png"))
    print("rendered", f, flush=True)
