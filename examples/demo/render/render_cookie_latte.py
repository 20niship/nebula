"""demo_cookie_latte の出力を Blender (Cycles) で描画する。

usage: blender -b -P render_cookie_latte.py -- <latte の出力 root> <out dir> <spacing> <shot>:<frame>[:<camera>]...
camera = mid (既定) | near | far | whip。時間は SAMPLES 環境変数 (サンプル数) で調整できる。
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

src, out, spacing, *targets = sys.argv[sys.argv.index("--") + 1 :]

# demo_cookie_latte.cpp と同じ寸法 [m]
CX = CZ = 0.08
FLOOR, RB, RT, RIM, WALL, TABLE = 0.012, 0.031, 0.040, 0.104, 0.004, 0.004


def radius(y):
    return RB + (RT - RB) * min(max((y - FLOOR) / (RIM - FLOOR), 0.0), 1.0)


sc = M.init_scene()
# 光源は器の中心を基準に置く
for ob in sc.collection.all_objects:
    if ob.type == "LIGHT":
        ob.location += Vector(C.sim_to_blender((CX, 0.0, CZ)))
M.table((CX, CZ), TABLE)
M.backdrop((CX, CZ), TABLE)
glass = M.glass("glass")

# マグ: 厚い底・口の丸み・内側の面を持つ回転体と、左の取っ手
outer = [(0, TABLE + 0.0002), (RB + WALL - 0.002, TABLE + 0.0002), (RB + WALL, TABLE + 0.003)]
outer += [(radius(y) + WALL, y) for y in np.linspace(FLOOR, RIM - 0.002, 12)]
lip = [(RT + WALL * (0.5 + 0.5 * math.cos(t)), RIM - 0.0006 + 0.0016 * math.sin(t)) for t in np.linspace(0.25, math.pi - 0.25, 7)]
inner = [(radius(y), y) for y in np.linspace(RIM - 0.002, FLOOR + 0.003, 12)] + [(RB - 0.002, FLOOR), (0, FLOOR)]
M._solid(M.revolve("mug", outer + lip + inner, glass, origin=(CX, 0, CZ)))
M.tube("handle", [(CX - radius(y) - WALL + 0.0015 - d, y, CZ) for d, y in ((0, 0.086), (0.016, 0.090), (0.027, 0.076), (0.022, 0.052), (0.009, 0.036), (0, 0.033))], 0.0048, glass)

# 机の小物: 左に乳棒、右奥にフォーマー、豆と砂糖
pestle = M.pestle_mesh(0.015, 0.0085, 0.085, glass)
pestle.location = C.sim_to_blender((CX - 0.092, TABLE + 0.015, CZ - 0.05))
pestle.rotation_euler = Vector(C.sim_to_blender((-0.75, 0.0, 0.66))).to_track_quat("Z", "Y").to_euler()
rest = M.group("rest", *M.frother_body(0.075), *M.whisk_ring())
rest.location = C.sim_to_blender((CX + 0.135, TABLE + 0.012, CZ - 0.015))
rest.rotation_mode = "QUATERNION"
rest.rotation_quaternion = Vector(C.sim_to_blender((-0.45, 0.09, -0.89))).to_track_quat("Z", "Y")
M.coffee_beans((CX, CZ), TABLE, [(0.0, 0.0, 0.052), (-0.095, -0.05, 0.028), (-0.125, -0.022, 0.028), (0.135, -0.015, 0.02), (0.09, -0.1, 0.03)])

colors = {"crumb": (0.17, 0.085, 0.040), "filling": (0.045, 0.019, 0.01)}  # 濡れた欠片は乾いた状態より暗い
wall = (CX, CZ, FLOOR, RIM, RB, RT)
surfaces = {k: M.particle_surface(k, M.matte(k, c, 0.7, bump=0.0006), float(spacing), wall=wall, offset=-0.0003) for k, c in colors.items()}
# チョコは泡立てたもの (ムース状) として、細かい気泡の凹凸を描画で足す
surfaces["choco"] = M.particle_surface("choco", M.matte("choco", (0.042, 0.012, 0.004), 0.65, bump=0.0005, bump_scale=1600.0), float(spacing), wall=wall, smooth=3, offset=-0.0004)  # 層の境目は上の層を手前にする
cream_mat = M.matte("cream", (0.86, 0.84, 0.79), 0.45, Subsurface_Weight=0.6, Subsurface_Scale=0.004)
surfaces["cream"] = M.particle_surface("cream", cream_mat, float(spacing), wall=wall, smooth=7, offset=-0.0005)  # 筋の間の隙間を埋めて、段差をならす
# ミルクの色は粒子の濃度 (欠片から溶け出した細かい粉) で白から薄茶色へ変える
stops = [(0.0, (0.82, 0.80, 0.74)), (0.10, (0.64, 0.52, 0.42)), (0.30, (0.38, 0.25, 0.17)), (0.55, (0.20, 0.11, 0.063)), (0.80, (0.105, 0.048, 0.024)), (1.0, (0.052, 0.022, 0.010))]
milk_mat = M.ramp_material("milk", "conc", stops, rough=0.35, speckle=1.3, bump=0.0002, bump_scale=2200.0)
surfaces["milk"] = M.particle_surface("milk", milk_mat, float(spacing), attr="conc", wall=wall, smooth=3)

# 欠片を塊のまま移した場合、ミルクのショットは粒子ではなく欠片の形で描く (撹拌以降は崩れるので粒子)
chunks = None
if os.path.exists(f"{src}/milk/chunks.bin"):
    dough = [(0.0, (0.12, 0.052, 0.015)), (0.28, (0.20, 0.095, 0.029)), (0.62, (0.28, 0.14, 0.046)), (0.70, (0.028, 0.012, 0.006)), (1.0, (0.028, 0.012, 0.006))]  # 濡れて少し暗い
    inside = [(v, tuple(0.65 * x for x in c)) for v, c in dough]
    chunks = F.Chunks(f"{src}/milk", dough, inside)
    chunks.fragments.show(False)


def read_nbp(path):
    raw = open(path, "rb").read()
    n = int(np.frombuffer(raw, np.uint32, 1, 4)[0])
    lo, hi = np.frombuffer(raw, np.float32, 3, 8), np.frombuffer(raw, np.float32, 3, 20)
    return lo + np.frombuffer(raw, np.uint16, 3 * n, 36).reshape(n, 3) * ((hi - lo) / 65535.0)


# 飛沫と舞う欠片 (計算側の二次粒子) は大きさの違う小さな球で描く
def droplets(name, mat, radius):
    import bmesh
    me = []
    for k, s in enumerate((0.5, 0.75, 1.0, 1.6)):
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=1, radius=radius * s)
        mesh = bpy.data.meshes.new(f"{name}{k}")
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mat)
        me.append(mesh)
    return me, []


spray_kinds = {"spray": droplets("spray", M.matte("spraymat", (0.82, 0.80, 0.74), 0.3), 0.0009), "spraycrumb": droplets("bit", M.matte("bitmat", (0.12, 0.055, 0.022), 0.8), 0.0009)}

# ミルクの色の方位平均 (描画側の塗り分け。物理の結果ではない。既定は無効)。
# 壁条件が二値だと壁際の流れが格子の軸に沿った 4 回対称の偏りを持ち、濃度が柱になって出た。今は計算側 (--wall-soft) で直したので既定では使わない。
# 高さと半径ごとの平均に AZIMUTH の割合で寄せて隠す。既定は 0 (計算結果そのまま)。壁際の濃度の偏りは物理側 (壁条件をなだらかにする --wall-soft) で直したので、描画では隠さない
AZIMUTH = float(os.environ.get("AZIMUTH", "0"))


def azimuthal_mean(pos, conc):
    r = np.hypot(pos[:, 0] - CX, pos[:, 2] - CZ)
    edge = RB + (RT - RB) * np.clip((pos[:, 1] - FLOOR) / (RIM - FLOOR), 0.0, 1.0)
    # 半径は壁からの距離で、(高さ 3 mm, 距離 3 mm) の区画を双一次補間する
    gy = np.clip((pos[:, 1] - FLOOR) / 0.003, 0.0, None)
    gr = np.clip((edge - r) / 0.003, 0.0, None)
    iy, ir = gy.astype(int), gr.astype(int)
    fy, fr = gy - iy, gr - ir
    total, weight = np.zeros((iy.max() + 2, ir.max() + 2)), np.zeros((iy.max() + 2, ir.max() + 2))
    corners = [(a, b, (fy if a else 1 - fy) * (fr if b else 1 - fr)) for a in (0, 1) for b in (0, 1)]
    for a, b, w in corners:
        np.add.at(total, (iy + a, ir + b), w * conc)
        np.add.at(weight, (iy + a, ir + b), w)
    table = total / np.maximum(weight, 1e-9)
    mean = sum(w * table[iy + a, ir + b] for a, b, w in corners)
    return conc + AZIMUTH * (mean - conc)


steel = C.material("steel", (0.55, 0.56, 0.58, 1), 0.25, Metallic=1.0)
# 撹拌中のフォーマー: 羽根は demo_cookie_latte.cpp の当たり判定と同じ 4 枚、その上は軸と本体
frother = M.group("frother", *M.frother_body(0.088))
for k in range(4):
    a = math.pi / 2 * k
    blade = C.box("blade", (0, 0, 0), (0.0065, 0.0045, 0.0013), steel)
    blade.parent = frother
    blade.location = (0.0075 * math.cos(a), 0.0075 * math.sin(a), 0)
    blade.rotation_euler = (0.7, 0, a)
# ホイップの口 (白い樹脂)
white = M.matte("nozzle", (0.7, 0.7, 0.7), 0.3)
nozzle = M.group(
    "nozzle",
    M._solid(M.revolve("tip", [(0.0, 0.0), (0.0075, 0.0), (0.0085, 0.022), (0.0, 0.022)], white)),
    M._solid(M.revolve("neck", [(0.0, 0.022), (0.013, 0.022), (0.014, 0.038), (0.022, 0.05), (0.022, 0.09), (0.0, 0.09)], white)),
)

# 参照の画角: (距離, 仰角, 注視点の高さ, 画面内のずらし)
CAMERAS = {"mid": (0.62, 9.0, 0.058, (-0.055, 0.02)), "far": (0.78, 9.0, 0.062, (-0.02, 0.02)), "near": (0.44, 7.0, 0.050, (-0.03, -0.01)), "whip": (0.74, 9.0, 0.078, (-0.055, 0.02))}

os.makedirs(out, exist_ok=True)
for target in targets:
    shot, f, *cam = target.split(":")
    f = int(f)
    dist, elev, ty, pan = CAMERAS[cam[0] if cam else "mid"]
    M.camera((CX, ty, CZ), dist, elev, pan=pan)
    for k, ob in surfaces.items():
        path = f"{src}/{shot}/{k}_{f:05d}"
        if k == "milk":
            conc = np.fromfile(path + ".conc", np.uint8) / 255.0
            M.set_particles(ob, path + ".nbp", "conc", azimuthal_mean(read_nbp(path + ".nbp"), conc) if AZIMUTH > 0 and len(conc) else conc)
        else:
            M.set_particles(ob, path + ".nbp")
        ob.hide_render = len(ob.data.vertices) == 0
    if chunks:
        if shot == "milk":
            surfaces["crumb"].hide_render = surfaces["filling"].hide_render = True
        chunks.fragments.show(shot == "milk")
        if shot == "milk":  # 結合している粒は欠片の形に含まれるので隠し直す
            chunks.set_particles([read_nbp(f"{src}/{shot}/{k}_{f:05d}.nbp") for k in ("crumb", "filling")])
    for kind, (meshes, objects) in spray_kinds.items():
        path = f"{src}/{shot}/{kind}_{f:05d}.nbp"
        pts = read_nbp(path) if os.path.exists(path) else np.zeros((0, 3))
        while len(objects) < len(pts):
            ob = bpy.data.objects.new(f"{kind}{len(objects)}", meshes[len(objects) % len(meshes)])
            bpy.context.scene.collection.objects.link(ob)
            objects.append(ob)
        for i, ob in enumerate(objects):
            ob.hide_render = i >= len(pts)
            if i < len(pts):
                ob.location = C.sim_to_blender(pts[i].tolist())
    x, y, z, angle, active = next(l.split()[1:] for l in open(f"{src}/{shot}/tool.txt") if int(l.split()[0]) == f)
    tool = frother if shot == "froth" else nozzle
    tool.location = C.sim_to_blender((float(x), float(y), float(z)))
    frother.rotation_euler = (0, 0, float(angle))
    # 撹拌中は置いてあるフォーマーを隠す (同じ 1 本を手に持っている)
    for ob in frother.children:
        ob.hide_render = shot != "froth"
    for ob in rest.children:
        ob.hide_render = shot == "froth"
    for ob in nozzle.children:
        ob.hide_render = shot != "whip" or not int(active)  # 絞り終えた口金は画面から外す
    C.render_still(os.path.abspath(f"{out}/{shot}_{f:05d}.png"))
    print("rendered", target, flush=True)
