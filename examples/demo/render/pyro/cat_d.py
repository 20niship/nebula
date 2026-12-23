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


# ── demo_pyro の Lagrange 出力 (液滴・剛体・布) ─────────────
def parcel_volume(shot, group, look):
    """parcels<group>_%04d.pyv を体積として読み込む hook を返す。"""
    main = sys.modules["__main__"]
    sim = shot["_sim_dir"]
    lk = dict(main.LOOK, emission=0, flame_emission=0, **look)
    vmat = main.volume_material(lk)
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
        g.copyFromArray(np.ascontiguousarray(dense.transpose(2, 0, 1)[:, ::-1, :]), ijk=(int(lo[0]), int(-(lo[2] + ext[2])), int(lo[1])), tolerance=0.002)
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
            o.location = B((x, y, z))
            # sim (Y-up) の回転と寸法を Blender (Z-up) へ: (x, y, z) -> (x, -z, y)
            o.rotation_quaternion = Quaternion((qw, qx, -qz, qy))
            o.scale = (sx, sz, sy)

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
        co = np.stack([x[:, 0], -x[:, 2], x[:, 1]], axis=1)
        me = bpy.data.meshes.new("cloth")
        me.from_pydata(co.tolist(), [], idx.tolist())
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


def camera_shake(t0, amp, decay=3.0, freq=23.0):
    """爆風がカメラに届いた瞬間からの減衰振動 [rad]。"""
    base = {}

    def update(t):
        cam = bpy.context.scene.camera
        base.setdefault("r", tuple(cam.rotation_euler))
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


def sea(size=60000.0):
    """うねりと細かい波の法線を持つ海面。"""
    m = bpy.data.materials.new("sea")
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.008, 0.022, 0.06, 1)
    b.inputs["Roughness"].default_value = 0.32
    b.inputs["IOR"].default_value = 1.33
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    prev = None
    for scale, stretch, dist in ((0.035, 3.0, 2.5), (0.15, 2.0, 0.8)):
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (scale / stretch, scale, scale)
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
    return mesh_obj("sea", bm, m)


def ship(x, z, length, m):
    hullh = length * 0.06
    box((x, hullh * 0.5, z), (length, hullh, length * 0.11), m, bevel=hullh * 0.3)
    box((x - length * 0.05, hullh * 1.6, z), (length * 0.3, hullh * 1.2, length * 0.07), m)
    box((x + length * 0.02, hullh * 2.6, z), (length * 0.1, hullh, length * 0.05), m)
    for dx, h in ((-0.02, 0.17), (0.12, 0.12), (-0.3, 0.08)):
        cylinder((x + dx * length, hullh, z), (x + dx * length, length * h, z), length * 0.006, m, seg=6)


def swordfish(shot):
    world((0.17, 0.27, 0.45), (0.40, 0.52, 0.63), clouds=0.4, cloud_color=(0.45, 0.52, 0.62), cloud_scale=3.0)
    sun((-0.25, 0.55, 0.8), 4.6, color=(0.95, 0.98, 1.0))
    sea()
    cx, cz = 650.0, 300.0
    hull = mat((0.015, 0.02, 0.03), 0.7, noise=0.1)
    ship(cx - 110, cz - 900, 170, hull)
    ship(cx + 190, cz - 1100, 110, hull)
    # 手前のリーフに砕ける白波
    foam = mat((0.72, 0.77, 0.8), 0.8, noise=0.4, noise_scale=3.0)
    rng = random.Random(6)
    for dist, n, w in ((150, 60, 1.0), (255, 45, 0.7), (520, 25, 0.6)):
        for _ in range(n):
            x = cx + rng.uniform(-0.5, 0.5) * dist * 0.9
            z = 1900 - dist + rng.gauss(0, 3.0)
            L = rng.uniform(1.0, 7.0) * w
            for k in range(6):
                sphere((x + rng.uniform(-L, L), 0.0, z + rng.uniform(-1, 1)), rng.uniform(0.25, 0.7), foam, scale=(L * 0.5, 0.35, 0.8), rough=0.35, seed=k, sub=1)
    water = parcel_volume(shot, 0, dict(density_scale=0.18, albedo=(0.99, 0.999, 1.0), anisotropy=0.0, bounces=14, density_cut=0.03))
    return hooks(shot, per_frame=(water,))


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
    "swordfish-underwater-eruption": {"scene": swordfish, "look": dict(bounces=6, view="Standard", glare=0.1, exposure=0.0)},
    "building-blast-debris": {"scene": blast, "look": dict(density_scale=4.0, albedo=(0.33, 0.31, 0.28), emission=10, flame_emission=1.8, temp_bias=600, view="Standard", glare=0.3)},
}
