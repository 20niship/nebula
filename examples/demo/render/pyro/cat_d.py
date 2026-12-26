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


def height_tint(shot, look, low, high, z0, z1, ramp=(1.2, 3.0)):
    """流体の煙の散乱色を高さで変える (低い所は土砂を含んだ暗い柱、上の傘は白い水蒸気と塵)。
    ramp [s] の間に効かせ始める。--look '{"height_tint": 0}' で切る。戻り値は per_time の hook。"""
    main = sys.modules["__main__"]
    if not shot["look"].get("height_tint", 1):
        return lambda t: None
    original = main.volume_material
    state = {}
    z0, z1 = shot["look"].get("tint_z", (z0, z1))

    def make(lk):
        m = original(lk)
        if lk.get("height_tint_target"):
            nt = m.node_tree
            pv = next(n for n in nt.nodes if n.type == "PRINCIPLED_VOLUME")
            geo = nt.nodes.new("ShaderNodeNewGeometry")
            sep = nt.nodes.new("ShaderNodeSeparateXYZ")
            nt.links.new(geo.outputs["Position"], sep.inputs[0])
            mr = nt.nodes.new("ShaderNodeMapRange")
            mr.inputs["From Min"].default_value = z0
            mr.inputs["From Max"].default_value = z1
            nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            nt.links.new(mr.outputs["Result"], mix.inputs["Factor"])
            mix.inputs["B"].default_value = (*high, 1)
            nt.links.new(mix.outputs["Result"], pv.inputs["Color"])
            state["a"] = mix.inputs["A"]
        return m

    main.volume_material = make
    look["height_tint_target"] = True

    def update(t):
        if "a" in state:
            u = min(1.0, max(0.0, (t - ramp[0]) / (ramp[1] - ramp[0])))
            state["a"].default_value = (*[h + (l - h) * u for l, h in zip(low, high)], 1)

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


def cloth_object(shot, material):
    sim = shot["_sim_dir"]
    state = {"obj": None}

    def update(f):
        path = os.path.join(sim, "cloth_%04d.bin" % f)
        if state["obj"]:
            me = state["obj"].data
            bpy.data.objects.remove(state["obj"])
            bpy.data.meshes.remove(me)
            state["obj"] = None
        if not os.path.exists(path):
            return
        raw = open(path, "rb").read()
        nv, nt = struct.unpack_from("<2I", raw)
        x = np.frombuffer(raw, np.float32, nv * 3, 8).reshape(nv, 3)
        idx = np.frombuffer(raw, np.uint32, nt * 3, 8 + nv * 12).reshape(nt, 3)
        me = bpy.data.meshes.new("cloth")
        me.from_pydata(x.tolist(), [], idx.tolist())
        me.materials.append(material)
        for p in me.polygons:
            p.use_smooth = True
        state["obj"] = link(bpy.data.objects.new("cloth", me))

    return update


def sheet_material(color=(0.85, 0.87, 0.9), translucency=0.45, rough=0.3):
    m = bpy.data.materials.new("sheet")
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    tr = nt.nodes.new("ShaderNodeBsdfTranslucent")
    tr.inputs["Color"].default_value = (*color, 1)
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = translucency
    nt.links.new(b.outputs[0], mix.inputs[1])
    nt.links.new(tr.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    return m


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


def camera_pullback(t0, t1, vfov, tilt=0.0):
    """t0..t1 [s] で画角を vfov へ広げ (引き)、tilt [rad] だけ上を向く。撮影者の引きの再現 (演出)。"""
    base = {}

    def update(t):
        cam = bpy.context.scene.camera
        base.setdefault("v", cam.data.angle_y)
        base.setdefault("x", cam.rotation_euler.x)
        u = min(1.0, max(0.0, (t - t0) / (t1 - t0)))
        u = u * u * (3.0 - 2.0 * u)
        cam.data.angle_y = base["v"] + (math.radians(vfov) - base["v"]) * u
        cam.rotation_euler.x = base["x"] + tilt * u  # camera_shake より先に呼ぶ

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


def bakerrisk(shot):
    Y = shot["domain"][1]
    world((0.24, 0.45, 0.72), (0.62, 0.74, 0.84), clouds=0.25)
    sun((0.35, -0.55, 0.75), 3.8)
    ground("concrete")
    box((13, Y - 14, 0.003), (90, 26, 0.006), mat((0.42, 0.33, 0.22), 0.95, noise=0.3, noise_scale=1.2, bump=0.5))  # 土ぼこりをかぶった舗装
    rng = random.Random(3)
    # 手前の砂利と草
    gravel = mat((0.30, 0.19, 0.10), 0.95, noise=0.5, noise_scale=0.15, bump=1.0)
    box((13, Y - 26.5, 0.005), (60, 7.0, 0.01), gravel)
    for _ in range(1400):
        sphere((rng.uniform(-2, 28), Y - rng.uniform(23.2, 29), 0.01), rng.uniform(0.015, 0.06), gravel, scale=(1, 1, 0.6), rough=0.4, seed=rng.randint(0, 7), sub=1)
    tufts(13, Y - 23.6, 22, 1.2, 70, 0.28, color=(0.08, 0.11, 0.03))
    # 地面に這うケーブル
    cable = mat((0.03, 0.03, 0.035), 0.6, noise=0)
    for y0 in (Y - 13.5, Y - 15.5, Y - 18.5):
        p = (-4.0, y0 - rng.uniform(-1, 1), 0.03)
        for k in range(1, 17):
            q = (-4.0 + k * 2.2, y0 - rng.uniform(-0.6, 0.6), 0.03)
            cylinder(p, q, 0.035, cable, seg=5)
            p = q
    # 遠景の丘 (灌木に覆われた斜面)
    hill = mat((0.065, 0.07, 0.03), 1.0, noise=0.7, noise_scale=1.6, bump=1.0)
    ridge(Y + 70, 27, hill, x0=-160, x1=190, seed=3, step=3.0, depth=45)
    for _ in range(3600):
        x, u = rng.uniform(-55, 85), rng.random()
        # ridge の斜面 (手前の麓 y=Y+25 → 稜線 y=Y+70) に灌木を置く
        tree((x, Y + 25.0 + u * 45.0, u * 20.0 - 0.5), rng.uniform(1.0, 2.4), color=(0.062 + 0.06 * rng.random(), 0.068 + 0.045 * rng.random(), 0.03), seed=rng.randint(0, 40), trunk=False)
    steel = mat((0.05, 0.04, 0.032), 0.55, metal=0.6, noise=0.5, noise_scale=0.3)
    rust = mat((0.085, 0.048, 0.028), 0.65, metal=0.5, noise=0.6, noise_scale=0.25)
    # 波板の囲い
    x0, x1, y0, y1, H = 5.0, 21.0, Y - 7.5, Y - 11.0, 2.3  # y0 が奥、y1 が手前
    n = 64
    for k in range(n + 1):
        x = x0 + (x1 - x0) * k / n
        for y in (y0, y1):
            box((x, y, H / 2), ((x1 - x0) / n * 0.82, 0.1, H * (0.97 + 0.03 * rng.random())), rust if k % 3 else steel)
            cylinder((x + 0.11, y - 0.06, 0), (x + 0.11, y - 0.06, H), 0.03, steel, seg=6)
    for x in (x0, x1):
        box((x, (y0 + y1) / 2, H / 2), (0.15, y0 - y1, H), rust)
    for z in (0.25, H - 0.1):
        cylinder((x0, y1 - 0.09, z), (x1, y1 - 0.09, z), 0.045, steel, seg=8)
    # 背後のフェンス
    for i in range(20):
        x = -2 + i * 1.7
        cylinder((x, Y + 3, 0), (x, Y + 3, 4.3), 0.06, steel, seg=6)
    for z in (3.3, 4.25):
        cylinder((-2, Y + 3, z), (30.3, Y + 3, z), 0.05, steel, seg=6)
    # 計器箱と看板
    box((10.6, Y - 13.4, 0.3), (1.0, 0.6, 0.45), steel, bevel=0.05)
    sx, sy = 14.3, Y - 18.5
    box((sx, sy, 0.88), (2.5, 0.08, 1.15), mat((0.68, 0.7, 0.7), 0.5, noise=0.05))
    ink = mat((0.02, 0.02, 0.025), 0.8, noise=0)
    box((sx - 1.02, sy - 0.05, 1.3), (0.26, 0.01, 0.16), mat((0.45, 0.03, 0.03), 0.6, noise=0))
    for row in range(4):
        z = 1.12 - row * 0.2
        for x0_, w in ((-1.1, 0.95), (0.15, 0.85)):
            x = sx + x0_
            while x < sx + x0_ + w:
                ww = rng.uniform(0.04, 0.12)
                box((x + ww / 2, sy - 0.05, z), (ww, 0.01, rng.uniform(0.06, 0.09)), ink)
                x += ww + 0.035
    for x in (sx - 1.0, sx + 1.0):
        cylinder((x, sy, 0), (x, sy, 0.35), 0.045, steel, seg=8)
        sphere((x, sy, 0.07), 0.08, ink, sub=2)
    merge_background(shot)
    water = parcel_volume(shot, 0, dict(density_scale=0.1, albedo=(0.995, 0.998, 1.0), anisotropy=0.0, density_cut=0.02, fill=0.02))
    cloth = cloth_object(shot, sheet_material((0.72, 0.84, 1.0), translucency=0.06, rough=0.25))
    return hooks(shot, per_frame=(cloth, water), per_time=(camera_shake(0.08, 0.006, 4.0),))


def pine(x, y, h, rng, needle, trunk):
    """幹の高い松 (樹冠は上部に寄る)。"""
    cylinder((x, y, 0), (x, y, h * 0.75), h * 0.012, trunk, r1=h * 0.006, seg=6)
    for i in range(7):
        u = i / 6
        r = h * (0.13 - 0.07 * u) * rng.uniform(0.8, 1.25)
        o = link(bpy.data.objects.new("pine", _clump_mesh(needle, rng.randint(0, 4))))
        o.location = (x + rng.uniform(-1, 1) * h * 0.04, y - rng.uniform(-1, 1) * h * 0.04, h * (0.52 + 0.46 * u))
        o.scale = (r, r, r * 0.7)
        o.rotation_euler.z = rng.uniform(0, 6.28)


def merge_background(shot):
    """木や小石などの静止物をマテリアルごとに結合する (--look '{"merge_static": 0}' で切る)。フレームごとに作る物より先に呼ぶ。"""
    if shot["look"].get("merge_static", 1):
        merge_static([o for o in bpy.context.scene.collection.objects if o.modifiers])


def woodworks(shot):
    Y = shot["domain"][1]
    world((0.045, 0.13, 0.36), (0.36, 0.52, 0.74), clouds=0.12)
    sun((0.55, -0.55, 0.6), 4.6, color=(1.0, 0.93, 0.82))
    ground("sand")
    box((15, Y - 26, 0.008), (50, 34, 0.016), mat((0.34, 0.30, 0.23), 0.95, noise=0.35, noise_scale=1.5, bump=0.8))
    rng = random.Random(5)
    needle, trunk = (0.014, 0.028, 0.012), mat((0.06, 0.035, 0.02), 0.95, noise_scale=0.3)
    for _ in range(420):
        x = rng.uniform(-55, 95)
        pine(x, Y - rng.uniform(-78, -48), rng.uniform(9, 17) * (1.0 if x < 18 or x > 36 else 0.85), rng, needle, trunk)
    treeline(Y + 46, -60, 100, 5.0, 240, color=(0.018, 0.033, 0.012), depth=5)
    for _ in range(500):
        sphere((rng.uniform(-10, 45), Y - rng.uniform(24, 50), 0.02), rng.uniform(0.03, 0.12), mat((0.2, 0.17, 0.12), 0.95), scale=(1, 1, 0.5), rough=0.4, seed=rng.randint(0, 9), sub=1)
    # CLT の 2 階建て試験体
    clt = mat((0.50, 0.25, 0.075), 0.6, noise=0.35, noise_scale=0.35)
    seam, dark = mat((0.16, 0.07, 0.025), 0.8), mat((0.015, 0.012, 0.01), 0.9, noise=0)
    conc = mat((0.62, 0.6, 0.55), 0.85, noise=0.15, noise_scale=1.0)
    for x, y in ((23.3, Y - 13), (26.6, Y - 13)):
        box((x, y, 2.6), (2.8, 4.5, 5.2), clt, bevel=0.03)
        for z in (0.06, 2.6, 5.2):
            box((x, y, z), (2.95, 4.65, 0.14), seam)
        for k in range(-2, 3):
            box((x + k * 0.55, y - 2.26, 2.6), (0.025, 0.01, 5.2), seam)
    box((30.0, Y - 15, 1.2), (2.2, 3.0, 2.4), clt, bevel=0.03)
    box((34.0, Y - 20, 1.9), (5.0, 4.0, 3.8), conc, bevel=0.06)
    box((34.3, Y - 22.01, 1.45), (2.4, 0.04, 2.9), dark)
    for dx in (-1.3, 1.3):
        box((34.3 + dx, Y - 22.05, 1.5), (0.14, 0.1, 3.0), conc)
    for _ in range(14):
        box((rng.uniform(-3, 6), Y - rng.uniform(8, 16), 0.3), (rng.uniform(0.8, 2.5), 0.8, rng.uniform(0.3, 0.7)), clt, yaw=rng.uniform(-0.4, 0.4))
    tint = height_tint(shot, shot["look"], (0.3, 0.29, 0.27), (0.97, 0.96, 0.94), 4.0, 11.0)
    stem = parcel_volume(shot, 0, dict(height_tint_target=False, density_scale=0.9, albedo=(0.17, 0.16, 0.15), anisotropy=0.2, density_cut=0.04))
    dust = parcel_volume(shot, 1, dict(height_tint_target=False, density_scale=1.0, albedo=(0.80, 0.73, 0.62), anisotropy=0.2, bounces=3, density_cut=0.04))
    merge_background(shot)
    flash = point_light((15, Y - 20, 4.0), 0.0, (1.0, 0.55, 0.2), radius=3.0)

    def light(t):
        flash.data.energy = 60000.0 * math.exp(-max(t - 0.05, 0.0) / shot["look"].get("flash_tau", 0.35))

    return hooks(shot, per_frame=(stem, dust), per_time=(light, tint, camera_pullback(1.4, 3.6, 36.5, 0.045), camera_shake(0.1, 0.007, 3.0, shot_tilt=True)))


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
    "bakerrisk-natural-gas-vce": {"scene": bakerrisk, "look": dict(density_scale=1.5, albedo=(0.82, 0.86, 0.9), hot_albedo=(0.82, 0.74, 0.66), bounces=2, step_scale=1.8, flame_power=2.0, emission=0.8, emission_start=720, flame_emission=0.3, temp_bias=650, emission_tint=(1.0, 0.72, 0.45), view="Standard", exposure=-0.15, debris_color=(0.8, 0.8, 0.82), glare=0.15)},
    "woodworks-clt-blast-wall": {"scene": woodworks, "look": dict(density_scale=1.3, density_cut=0.1, tint_z=(3.0, 9.0), bounces=3, step_scale=2.2, albedo=(0.92, 0.90, 0.88), emission=2.8, emission_start=700, flame_emission=0.5, temp_bias=650, emission_tint=(1.0, 0.76, 0.34), flame_sigma=3.0, flame_radiance=6.0, flash_tau=0.18, view="Standard", exposure=-0.3, glare=0.15)},
    "swordfish-underwater-eruption": {"scene": swordfish, "look": dict(bounces=6, step_scale=1.8, view="Standard", glare=0.1, exposure=0.0)},
    "building-blast-debris": {"scene": blast, "look": dict(density_scale=4.0, albedo=(0.33, 0.31, 0.28), emission=14, flame_emission=2.2, temp_bias=850, bounces=2, step_scale=1.8, view="Standard", glare=0.3)},
}
