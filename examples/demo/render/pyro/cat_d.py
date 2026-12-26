"""カテゴリ D (爆発試験) の背景と見た目。"""
import math
import os
import random
import struct
import sys

import bmesh
import bpy
import numpy as np
import openvdb as vdb
from mathutils import Quaternion, Vector

from scene_common import *  # noqa: F401,F403
from scene_common import _clump_mesh
from cat_c import merge_static


# ── demo_pyro の Lagrange 出力 (液滴・剛体・布) ─────────────
def parcel_volume(shot, group, look):
    """parcels<group>_%04d.pyv を体積として読み込む hook を返す。--look '{"parcels": 0}' で描かない (描画の速さの比較用)。"""
    main = sys.modules["__main__"]
    if not shot["look"].get("parcels", 1):
        return lambda f: None
    sim = shot["_sim_dir"]
    lk = dict(main.LOOK, emission=0, flame_emission=0, **look)
    vmat = main.volume_material(lk)
    if lk.get("fill"):  # 多重散乱の代わりの薄い自発光。少ない散乱回数でも水しぶきが灰色に沈まない (描画上の近似)
        nt = vmat.node_tree
        out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        attr, mul, em, add = (nt.nodes.new(t) for t in ("ShaderNodeAttribute", "ShaderNodeMath", "ShaderNodeEmission", "ShaderNodeAddShader"))
        attr.attribute_name, mul.operation = "density", "MULTIPLY"
        mul.inputs[1].default_value = lk["fill"]
        em.inputs["Color"].default_value = (0.78, 0.86, 1.0, 1)
        nt.links.new(attr.outputs["Fac"], mul.inputs[0])
        nt.links.new(mul.outputs[0], em.inputs["Strength"])
        nt.links.new(out.inputs["Volume"].links[0].from_socket, add.inputs[0])
        nt.links.new(em.outputs[0], add.inputs[1])
        nt.links.new(add.outputs[0], out.inputs["Volume"])
    state = {"obj": None}

    def update(f):
        if state["obj"]:
            old = state["obj"].data
            os.remove(old.filepath)
            bpy.data.objects.remove(state["obj"])
            bpy.data.volumes.remove(old)
            state["obj"] = None
        path = os.path.join(sim, "parcels%d_%04d.pyv" % (group, f))
        if not os.path.exists(path):
            return
        _, cell, _, tiles, data = main.read_pyv(path)
        if len(tiles) == 0:
            return
        nx, ny = main.read_pyv(path)[0][:2]
        tx, ty, tz = tiles % (nx // 8), (tiles // (nx // 8)) % (ny // 8), tiles // ((nx // 8) * (ny // 8))
        lo = np.array([tx.min(), ty.min(), tz.min()]) * 8
        ext = (np.array([tx.max(), ty.max(), tz.max()]) + 1) * 8 - lo
        dense = np.zeros((ext[2], ext[1], ext[0]), np.float32)
        for k in range(len(tiles)):
            x, y, z = int(tx[k]) * 8 - lo[0], int(ty[k]) * 8 - lo[1], int(tz[k]) * 8 - lo[2]
            dense[z : z + 8, y : y + 8, x : x + 8] = data[0, k]
        dense[dense < lk["density_cut"]] = 0
        g = vdb.FloatGrid()
        g.copyFromArray(np.ascontiguousarray(dense.transpose(2, 1, 0)), ijk=(int(lo[0]), int(lo[1]), int(lo[2])), tolerance=0.002)
        g.transform = vdb.createLinearTransform(voxelSize=cell)
        g.name = "density"
        g.gridClass = vdb.GridClass.FOG_VOLUME
        vpath = os.path.abspath(os.path.join(sim, "vdb", "parcels%d_%d_%04d.vdb" % (group, os.getpid(), f)))
        vdb.write(vpath, grids=[g])
        vol = bpy.data.volumes.new("parcels%d" % group)
        vol.filepath = vpath
        vol.materials.append(vmat)
        o = link(bpy.data.objects.new("parcels%d" % group, vol))
        o.location = (cell * 0.5,) * 3
        vol.grids.load()
        state["obj"] = o

    return update


def body_objects(shot, materials, rough=0.12):
    """bodies_%04d.bin の剛体を直方体 (少し歪ませた数種の形) で描く。"""
    sim = shot["_sim_dir"]
    rng = random.Random(9)
    meshes = {}
    for kind, m in materials.items():
        variants = []
        for k in range(4):
            bm = bmesh.new()
            bmesh.ops.create_cube(bm, size=1.0)
            for v in bm.verts:
                v.co += Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))) * (rough if k else 0.0)
            me = bpy.data.meshes.new("body%d_%d" % (kind, k))
            bm.to_mesh(me)
            bm.free()
            me.materials.append(m)
            variants.append(me)
        meshes[kind] = variants
    pool = []

    def update(f):
        path = os.path.join(sim, "bodies_%04d.bin" % f)
        if not os.path.exists(path):
            return
        raw = open(path, "rb").read()
        n = struct.unpack_from("<I", raw)[0]
        rec = np.frombuffer(raw, np.float32, n * 11, 4).reshape(n, 11)
        while len(pool) < n:
            i = len(pool)
            kind = int(rec[i][10])
            o = link(bpy.data.objects.new("body", meshes[kind][i % 4]))
            o.rotation_mode = "QUATERNION"
            pool.append(o)
        for i, o in enumerate(pool):
            x, y, z, qw, qx, qy, qz, sx, sy, sz, _ = (float(v) for v in rec[i])
            o.location = (x, y, z)
            o.rotation_quaternion = Quaternion((qw, qx, qy, qz))
            o.scale = (sx, sy, sz)

    return update


def camera_shake(t0, amp, decay=3.0, freq=23.0, shot_tilt=False):
    """爆風がカメラに届いた瞬間からの減衰振動 [rad]。"""
    base = {}

    def update(t):
        cam = bpy.context.scene.camera
        base.setdefault("r", tuple(cam.rotation_euler))
        base["r"] = (base["r"][0] if not shot_tilt else cam.rotation_euler.x, base["r"][1], base["r"][2])
        u = t - t0
        a = amp * math.exp(-decay * u) if u > 0 else 0.0
        r = base["r"]
        cam.rotation_euler = (r[0] + a * math.sin(u * freq), r[1] + a * 0.4 * math.sin(u * freq * 1.7), r[2] + a * 0.6 * math.sin(u * freq * 1.31 + 1.0))

    return update


def hooks(shot, per_frame=(), per_time=()):
    fps, ts = shot.get("fps", 30), shot.get("time_scale", 1.0)

    def hook(t_sim):
        f = int(round(t_sim / ts * fps))
        for u in per_frame:
            u(f)
        for u in per_time:
            u(t_sim)

    return hook


def merge_background(shot):
    """木や小石などの静止物をマテリアルごとに結合する (--look '{"merge_static": 0}' で切る)。フレームごとに作る物より先に呼ぶ。"""
    if shot["look"].get("merge_static", 1):
        merge_static([o for o in bpy.context.scene.collection.objects if o.modifiers])


def sea(y0, size=60000.0):
    """うねりと細かい波の法線を持つ海面。y0 は波の模様と格子の中心の y。"""
    m = bpy.data.materials.new("sea")
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.004, 0.012, 0.045, 1)
    b.inputs["Roughness"].default_value = 0.32
    b.inputs["IOR"].default_value = 1.33
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    prev = None
    for scale, stretch, dist in ((0.035, 3.0, 2.5), (0.15, 2.0, 0.8)):
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (scale / stretch, scale, scale)
        mp.inputs["Location"].default_value = (0, -y0 * scale, 0)
        nt.links.new(geo.outputs["Position"], mp.inputs["Vector"])
        tex = nt.nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = 1.0
        tex.inputs["Detail"].default_value = 3.0
        nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
        bn = nt.nodes.new("ShaderNodeBump")
        bn.inputs["Strength"].default_value = 0.6
        bn.inputs["Distance"].default_value = dist
        nt.links.new(tex.outputs["Fac"], bn.inputs["Height"])
        if prev:
            nt.links.new(prev.outputs["Normal"], bn.inputs["Normal"])
        prev = bn
    nt.links.new(prev.outputs["Normal"], b.inputs["Normal"])
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=2, y_segments=2, size=size * 0.5)
    o = mesh_obj("sea", bm, m)
    o.location = (0, y0, 0)
    return o


def ship(x, y, length, m):
    hullh = length * 0.06
    box((x, y, hullh * 0.5), (length, length * 0.11, hullh), m, bevel=hullh * 0.3)
    box((x - length * 0.05, y, hullh * 1.6), (length * 0.3, length * 0.07, hullh * 1.2), m)
    box((x + length * 0.02, y, hullh * 2.6), (length * 0.1, length * 0.05, hullh), m)
    for dx, h in ((-0.02, 0.17), (0.12, 0.12), (-0.3, 0.08)):
        cylinder((x + dx * length, y, hullh), (x + dx * length, y, length * h), length * 0.006, m, seg=6)


def swordfish(shot):
    Y = shot["domain"][1]
    world((0.14, 0.23, 0.40), (0.36, 0.50, 0.62), clouds=0.65, cloud_color=(0.30, 0.37, 0.48), cloud_scale=2.2)
    sun((-0.25, -0.8, 0.55), 4.6, color=(0.95, 0.98, 1.0))
    sea(Y)
    cx, cy = 650.0, Y - 300.0
    hull = mat((0.015, 0.02, 0.03), 0.7, noise=0.1)
    ship(cx - 75, cy - 560, 95, hull)  # 艦は水柱の手前に置かないと隠れる
    ship(cx + 85, cy - 540, 50, hull)
    # 手前のリーフに砕ける白波
    foam = mat((0.72, 0.77, 0.8), 0.8, noise=0.4, noise_scale=3.0)
    rng = random.Random(6)
    for dist, n, w in ((150, 60, 1.0), (255, 45, 0.7), (520, 25, 0.6)):
        for _ in range(n):
            x = cx + rng.uniform(-0.5, 0.5) * dist * 0.9
            y = Y - 1900 + dist - rng.gauss(0, 7.0) - 6.0 * math.sin(x * 0.09 + dist)
            L = rng.uniform(1.0, 7.0) * w
            for k in range(6):
                sphere((x + rng.uniform(-L, L), y - rng.uniform(-1, 1), 0.0), rng.uniform(0.25, 0.7), foam, scale=(L * 0.5, 0.8, 0.35), rough=0.35, seed=k, sub=1)
    water = parcel_volume(shot, 0, dict(density_scale=shot["look"].get("water_density", 0.2), albedo=(0.965, 0.997, 1.0), anisotropy=0.0, bounces=10, density_cut=0.03))  # 1960 年代のカラーフィルムの青緑寄り
    return hooks(shot, per_frame=(water,))


def concrete_mat(color, y0):
    """縦の雨だれ汚れと斑のある古いコンクリート。y0 は模様の原点の y。"""
    m = bpy.data.materials.new("oldconc")
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = 0.93
    geo = nt.nodes.new("ShaderNodeNewGeometry")

    def noise(scale, detail=8.0):
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = scale
        mp.inputs["Location"].default_value = (0, -y0 * scale[1], 0)
        nt.links.new(geo.outputs["Position"], mp.inputs["Vector"])
        t = nt.nodes.new("ShaderNodeTexNoise")
        t.inputs["Scale"].default_value = 1.0
        t.inputs["Detail"].default_value = detail
        t.inputs["Roughness"].default_value = 0.7
        nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
        return t.outputs["Fac"]

    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    nt.links.new(noise((1.8, 1.8, 0.18)), mul.inputs[0])
    nt.links.new(noise((0.35, 0.35, 0.35)), mul.inputs[1])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.17
    ramp.color_ramp.elements[0].color = (*[c * 0.3 for c in color], 1)
    ramp.color_ramp.elements[1].position = 0.34
    ramp.color_ramp.elements[1].color = (*[c * 1.35 for c in color], 1)
    nt.links.new(mul.outputs[0], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    bn = nt.nodes.new("ShaderNodeBump")
    bn.inputs["Strength"].default_value = 0.5
    bn.inputs["Distance"].default_value = 0.05
    nt.links.new(noise((6, 6, 6)), bn.inputs["Height"])
    nt.links.new(bn.outputs["Normal"], b.inputs["Normal"])
    return m


def prism(pts, y0, y1, m):
    """正面形 pts (x, z) を y0..y1 に押し出す。"""
    bm = bmesh.new()
    a = [bm.verts.new((x, y0, z)) for x, z in pts]
    c = [bm.verts.new((x, y1, z)) for x, z in pts]
    bm.faces.new(a)
    bm.faces.new(c[::-1])
    for i in range(len(pts)):
        k = (i + 1) % len(pts)
        bm.faces.new((a[i], a[k], c[k], c[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return mesh_obj("prism", bm, m)


def blast(shot):
    Y = shot["domain"][1]
    world((0.24, 0.27, 0.27), (0.50, 0.52, 0.50), clouds=0.55, cloud_color=(0.30, 0.32, 0.33), cloud_scale=1.6)
    sun((0.45, -0.65, 0.6), 1.8, color=(0.95, 0.96, 1.0), angle=20.0)
    ground("dirt")
    rng = random.Random(2)
    box((11, Y - 19, 0.006), (40, 14, 0.012), mat((0.10, 0.085, 0.035), 0.97, noise=0.6, noise_scale=1.4, bump=1.0))
    tufts(11, Y - 17, 36, 12, 2200, 0.22, color=(0.11, 0.13, 0.03))
    tufts(11, Y - 12.5, 20, 3, 500, 0.3, color=(0.22, 0.17, 0.06))
    for _ in range(300):
        sphere((rng.uniform(1, 21), Y - rng.uniform(10, 18), 0.02), rng.uniform(0.03, 0.14), mat((0.16, 0.14, 0.11), 0.95), scale=(1, 1, 0.5), rough=0.4, seed=rng.randint(0, 9), sub=1)
    treeline(Y + 30, -45, 75, 4.5, 220, color=(0.028, 0.05, 0.016), depth=8)
    conc = concrete_mat((0.145, 0.14, 0.10), Y)
    dark = mat((0.012, 0.011, 0.009), 0.95, noise=0)
    # 背の高い本体 (上部は面取り) と左右の下屋
    prism(((4.6, 3.9), (17.4, 3.9), (17.4, 10.2), (15.6, 12.6), (6.6, 12.6), (4.6, 10.6)), Y - 3.0, Y - 8.6, conc)
    box((11, Y - 5.0, 2.0), (12.8, 4.4, 4.0), dark)
    box((11, Y - 9.0, 4.2), (12.6, 1.7, 0.55), conc, bevel=0.03)
    box((11, Y - 8.65, 9.7), (13.2, 0.3, 0.55), conc, bevel=0.03)
    box((3.0, Y - 7.0, 2.9), (3.4, 3.6, 5.8), conc, bevel=0.04)
    box((0.3, Y - 8.0, 1.6), (2.2, 2.0, 3.2), conc, bevel=0.04)
    box((18.5, Y - 8.0, 2.2), (2.0, 2.6, 4.4), conc, bevel=0.04)
    for x, sx in ((5.5, 0.5), (8.5, 0.55), (13.5, 0.55), (16.8, 0.5)):
        box((x, Y - 9.3, 2.0), (sx, 1.8, 4.0), conc, bevel=0.03)
    for z in (6.2, 8.1):
        box((11, Y - 8.62, z), (12.8, 0.02, 0.05), dark)
    for x, z in ((13.6, 7.4), (14.4, 7.4), (13.6, 8.6), (14.4, 8.6), (13.6, 6.2), (14.4, 6.2)):
        box((x, Y - 8.62, z), (0.55, 0.02, 0.8), mat((0.22, 0.23, 0.2), 0.9, noise=0.8, noise_scale=0.2))
    steel = mat((0.03, 0.03, 0.03), 0.6, metal=0.6, noise=0)
    for dx in (0.0, 0.9):
        cylinder((5.2 + dx, Y - 6.5, 12.6), (3.6 + dx, Y - 6.5, 17.0), 0.09, steel, seg=6)
    for k in range(6):
        cylinder((5.2 - k * 0.27, Y - 6.5, 12.6 + k * 0.73), (6.1 - k * 0.27 - 0.27, Y - 6.5, 13.3 + k * 0.73), 0.04, steel, seg=4)
    person((20.3, Y - 13.0, 0.0), color=(0.55, 0.57, 0.55), seed=4)
    bodies = body_objects(shot, {
        0: mat((0.17, 0.105, 0.052), 0.85, noise=0.55, noise_scale=0.2),
        1: mat((0.035, 0.13, 0.13), 0.6, metal=0.3, noise=0.5, noise_scale=0.4),
        2: mat((0.05, 0.028, 0.015), 0.85, emit=(1.0, 0.3, 0.05), emit_strength=0.6, noise=0.5, noise_scale=0.2),
        3: mat((0.13, 0.12, 0.095), 0.95, noise=0.5, noise_scale=0.15),
    })
    grey = parcel_volume(shot, 0, dict(density_scale=2.6, albedo=(0.30, 0.29, 0.255), anisotropy=0.25, bounces=2, density_cut=0.02))
    white = parcel_volume(shot, 1, dict(density_scale=3.0, albedo=(0.85, 0.85, 0.83), anisotropy=0.2, bounces=4, density_cut=0.02, fill=0.035))
    merge_background(shot)
    fire = point_light((11, Y - 12.0, 3.0), 0.0, (1.0, 0.42, 0.1), radius=2.0)
    inner = point_light((7.0, Y - 8.6, 1.6), 0.0, (1.0, 0.5, 0.15), radius=0.4)

    def light(t):
        inner.data.energy = 900.0 * math.exp(-t / 0.12)
        fire.data.energy = 9000.0 * min(1.0, max(0.0, t - 1.05) / 0.2) * math.exp(-max(0.0, t - 1.5) / 0.8)

    scene, base_ev = bpy.context.scene, shot["look"]["exposure"]

    def flash_exposure(t):
        # 火球がカメラを覆う瞬間の露出オーバー (参考の 3.6 秒)。look "flash_ev": 0 で切る
        x = t - 1.12
        k = min(1.0, x / 0.2) * math.exp(-max(0.0, x - 0.35) / 0.25) if x > 0 else 0.0
        scene.view_settings.exposure = base_ev + shot["look"].get("flash_ev", 1.3) * k

    return hooks(shot, per_frame=(bodies, grey, white), per_time=(light, flash_exposure, camera_shake(0.1, 0.006, 5.0, 40.0), camera_shake(1.2, 0.01, 3.0)))


SHOTS = {
    "swordfish-underwater-eruption": {"scene": swordfish, "look": dict(bounces=6, step_scale=1.8, view="Standard", glare=0.1, exposure=0.0)},
    "building-blast-debris": {"scene": blast, "look": dict(density_scale=4.0, albedo=(0.33, 0.31, 0.28), emission=14, flame_emission=2.2, temp_bias=850, bounces=2, step_scale=1.8, view="Standard", glare=0.3)},
}
