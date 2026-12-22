"""demo_cookie_crush の出力を Blender (Cycles) で描画する。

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
import cookie_fragments as F  # noqa: E402
import cookie_matte as M  # noqa: E402

src, out, *frames = sys.argv[sys.argv.index("--") + 1 :]

# demo_cookie_crush.cpp と同じ寸法 [m]
CX, CZ, FLOOR, R = 0.08, 0.08, 0.02, 0.062
CY, RIM, HEAD_R, SHAFT_R, SHAFT_L = FLOOR + 0.7 * R, FLOOR + 0.052, 0.015, 0.009, 0.09
spacing = float(open(f"{src}/spacing.txt").read())


TABLE = 0.006
sc = M.init_scene()
for ob in sc.collection.all_objects:
    if ob.type == "LIGHT":
        ob.location += Vector(C.sim_to_blender((CX, 0.0, CZ)))
M.table((CX, CZ), TABLE)
M.backdrop((CX, CZ), TABLE)
glass = M.glass("glass")

# 色の濃淡は計算側が粒子ごとに書いた値 (*.shade: 0..160 = 焼きむら, 255 = チョコ片)
dough = [(0.0, (0.18, 0.078, 0.022)), (0.28, (0.29, 0.14, 0.042)), (0.62, (0.39, 0.20, 0.066)), (0.70, (0.035, 0.014, 0.007)), (1.0, (0.035, 0.014, 0.007))]
broken = [(0.0, (0.085, 0.035, 0.011)), (0.28, (0.16, 0.070, 0.021)), (0.62, (0.25, 0.12, 0.038)), (0.70, (0.030, 0.012, 0.006)), (1.0, (0.030, 0.012, 0.006))]
rigid = os.path.exists(f"{src}/frag_def.txt")  # 計算が剛体の欠片なら多面体で、MPM なら粒子の表面化で描く
if rigid:
    fragments, surfaces = F.Fragments(src, dough, broken), {}
else:
    surfaces = {
        k: M.particle_surface(k, M.ramp_material(k, "shade", stops, rough=0.75, bump=0.0008, bump_scale=1100.0), spacing, attr="shade")
        for k, stops in (("biscuit", dough), ("broken", broken))
    }
    surfaces["cream"] = M.particle_surface("cream", M.matte("cream", (0.055, 0.022, 0.01), 0.4), spacing)

# 器: 厚みのある丸い器と台座。内側の面は計算の器 (球を底で切った形) と同じ
T = 0.0045
t0 = math.asin((FLOOR - CY) / R)
rim = math.asin((RIM - CY) / R)
ro = R + T
t1 = math.asin(max((TABLE + 0.008 - CY) / ro, -1.0))
profile = [(0, TABLE + 0.0035), (0.019, TABLE + 0.0035), (0.024, TABLE + 0.0002), (0.030, TABLE + 0.0002), (0.0325, TABLE + 0.003)]
profile += [(ro * math.cos(t), CY + ro * math.sin(t)) for t in np.linspace(t1, rim, 28)]
rr, ry = (R + T / 2) * math.cos(rim), CY + (R + T / 2) * math.sin(rim)
profile += [(rr + 0.0016, ry + 0.0022), (rr, ry + 0.0034), (rr - 0.0016, ry + 0.0022)]
profile += [(R * math.cos(t), CY + R * math.sin(t)) for t in np.linspace(rim, t0, 28)] + [(0, FLOOR)]
M._solid(M.revolve("bowl", profile, glass, origin=(CX, 0, CZ)))

pestle = M.pestle_mesh(HEAD_R, SHAFT_R, SHAFT_L, glass)  # 当たり判定 (球とカプセル) と同じ太さ
# 砕き始める前は、参照と同じく机に置いておく (計算上の乳棒は器の上の離れた位置にあり、何にも触れていない)
lying = M.pestle_mesh(HEAD_R, SHAFT_R, SHAFT_L, glass)
lying.location = C.sim_to_blender((CX - 0.12, TABLE + HEAD_R, CZ))
lying.rotation_euler = Vector(C.sim_to_blender((-0.8, 0.0, 0.55))).to_track_quat("Z", "Y").to_euler()
rest = M.group("rest", *M.frother_body(0.075), *M.whisk_ring())
rest.location = C.sim_to_blender((CX + 0.125, TABLE + 0.012, CZ - 0.06))
rest.rotation_mode = "QUATERNION"
rest.rotation_quaternion = Vector(C.sim_to_blender((-0.5, 0.09, -0.86))).to_track_quat("Z", "Y")
M.coffee_beans((CX, CZ), TABLE, [(0.0, 0.0, 0.06), (-0.12, 0.0, 0.032), (-0.16, 0.03, 0.035), (0.125, -0.06, 0.02), (0.085, -0.14, 0.03), (-0.255, 0.0, 0.028), (-0.29, 0.02, 0.03)], xmin=-0.36)

# 参照の画角: (注視点, 距離, 仰角, 画面内のずらし)。frame の範囲で切り替える (1:00 は机を広く、器は右端)
CAMERAS = [
    (24, ((CX - 0.165, 0.04, CZ), 0.62, 14.0, (0.0, 0.0))),
    (72, ((CX, 0.047, CZ), 0.37, 9.0, (0.0, -0.01))),
    (120, ((CX, 0.055, CZ), 0.72, 11.0, (-0.02, 0.04))),
    (10**9, ((CX, 0.047, CZ), 0.41, 13.0, (0.0, 0.0))),
]

poses = {int(l.split()[0]): np.array(l.split()[1:], float) for l in open(f"{src}/pestle.txt")}
os.makedirs(out, exist_ok=True)
for f in map(int, frames or sorted(poses)):
    if rigid:
        fragments.set_frame(f)
    for k, ob in surfaces.items():
        path = f"{src}/{k}_{f:05d}"
        if k == "cream":
            M.set_particles(ob, path + ".nbp")
        else:
            M.set_particles(ob, path + ".nbp", "shade", np.fromfile(path + ".shade", np.uint8) / 255.0)
    wide = f < CAMERAS[0][0]  # 1:00 だけは机の上を広く見せるので、道具の置き場所を画面内に寄せる
    lying.location = C.sim_to_blender((CX - (0.255 if wide else 0.12), TABLE + HEAD_R, CZ))
    rest.location = C.sim_to_blender((CX + (-0.085 if wide else 0.125), TABLE + 0.012, CZ - 0.06))
    target, dist, elev, pan = next(c for end, c in CAMERAS if f < end)
    M.camera(target, dist, elev, pan=pan, fstop=3.5)
    h, axis = poses[f][:3], poses[f][3:]
    waiting = h[1] > RIM + 0.05
    pestle.location = C.sim_to_blender(h)
    pestle.rotation_mode = "QUATERNION"
    pestle.rotation_quaternion = Vector(C.sim_to_blender(axis)).to_track_quat("Z", "Y")
    pestle.hide_render, lying.hide_render = bool(waiting), not waiting
    C.render_still(os.path.abspath(f"{out}/frame_{f:05d}.png"))
    print("rendered", f, flush=True)
