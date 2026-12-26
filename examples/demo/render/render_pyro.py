"""demo_pyro の出力を Blender (Cycles) で描画する。

  blender -b -P render/render_pyro.py -- <sim_dir> [--quality preview|final] [--times 0,0.5,1] [--every N]
                                         [--frames 0,10,20] [--out DIR] [--res-scale S] [--samples N] [--motion-blur] [--overwrite]

見た目の設定と物体の配置は ../pyro/shots.py にある。
"""
import argparse
import json
import math
import os
import random
import struct
import sys
import time

import bmesh
import bpy
import numpy as np
import openvdb as vdb
from mathutils import Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "pyro"), os.path.join(HERE, "..", "pyro")]
sys.dont_write_bytecode = True
import scene_common as sc  # noqa: E402
import shots  # noqa: E402

# preview は速さ優先 (サンプルを減らしてデノイズ、体積の刻みを粗く、反射回数を制限)
QUALITY = {
    "preview": dict(samples=8, adaptive=0.05, volume_bounces=2, step_rate=2.0, max_steps=384, max_bounces=4, res_scale=0.75),
    "final": dict(samples=96, adaptive=0.01, volume_bounces=8, step_rate=0.5, max_steps=1536, max_bounces=8, res_scale=1.5),
}

# 見た目の既定値。shots.py の shot の look で上書きする
LOOK = dict(
    density_scale=12.0,  # 密度 -> 消散係数 [1/m]
    albedo=(0.35, 0.33, 0.31),  # 散乱色
    hot_albedo=None,  # 高温部の散乱色 (None なら albedo)
    anisotropy=0.35,
    emission=40.0,  # 黒体発光の強さ (超過温度 1500K で [1/m])
    emission_start=350.0,  # 発光し始める超過温度 [K]
    emission_power=3.0,
    flame_emission=6.0,  # 炎チャンネルの発光
    flame_power=1.0,  # 炎チャンネルのべき乗 (>1 で反応の強い薄い面だけが光る)
    temp_scale=1.0,  # 黒体色を決める温度の倍率
    temp_bias=300.0,
    emission_tint=(1.0, 1.0, 1.0),
    exposure=0.0,
    view="AgX",
    look="AgX - Medium High Contrast",
    glare=0.6,
    glare_threshold=1.5,
    flame_sigma=0.0,  # >0: 炎を光学的に厚い煤として扱う (吸収係数 = flame_sigma * flame^flame_power [1/m]、発光 = 吸収係数 * 源関数)。手前の炎が奥を隠し、輝度は源関数で頭打ちになる
    flame_radiance=1.0,  # flame_sigma>0 の時の源関数の輝度 (超過温度 1500K で)。温度の emission_power 乗
    hot_clear=0.0,  # 高温部で煤の吸収を弱める割合 (炎の中の煤は燃え尽きるため。0 なら密度そのまま)
    density_cut=0.01,  # これ未満の薄い霧は描かない
    emission_mask=0.0,  # >0 なら密度がこれ未満の所の黒体発光を弱める (成層の重力波で温度偏差だけがある澄んだ空気を光らせない)
    bounces=0,  # 体積の多重散乱回数の下限 (白い煙・粉塵は増やすと明るく柔らかくなる)
    albedo_ramps=None,  # 場所で散乱色を変える [(軸, 色を完全に使う座標, 使わない座標, 色)] (Blender 座標、z が高さ)。粗い土の多い下層などの色分け
    dense_albedo=None,  # (色, 下限, 上限): 密度が下限から上限へ上がるほど散乱色をこの色にする (濃い煤の塊を黒くする)
)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser()
    p.add_argument("sim_dir")
    p.add_argument("--quality", choices=QUALITY, default="preview")
    p.add_argument("--out", default=None)
    p.add_argument("--frames", default=None, help="フレーム番号のカンマ区切り")
    p.add_argument("--times", default=None, help="出力時間軸の秒 (カンマ区切り)")
    p.add_argument("--every", type=int, default=0)
    p.add_argument("--res-scale", type=float, default=0.0)
    p.add_argument("--samples", type=int, default=0)
    p.add_argument("--motion-blur", action="store_true", help="--velocity 付きで計算した出力が必要")
    p.add_argument("--keep-vdb", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--look", default=None, help="見た目の設定を上書きする JSON (調整用)")
    return p.parse_args(argv)


def read_pyv(path):
    with open(path, "rb") as f:
        raw = f.read()
    assert raw[:4] == b"PYV1", path
    nx, ny, nz = struct.unpack_from("<3I", raw, 4)
    cell, t = struct.unpack_from("<2f", raw, 16)
    nc, cnt = struct.unpack_from("<2I", raw, 24)
    tiles = np.frombuffer(raw, np.uint32, cnt, 32)
    data = np.frombuffer(raw, np.float16, nc * cnt * 512, 32 + cnt * 4).reshape(nc, cnt, 8, 8, 8)  # [c, tile, z, y, x]
    return (nx, ny, nz), cell, t, tiles, data


def write_vdb(pyv, path, look, with_velocity):
    (nx, ny, nz), cell, t, tiles, data = read_pyv(pyv)
    names = ["density", "temperature", "flame"]
    if len(tiles) == 0:
        return None
    tx = tiles % (nx // 8)
    ty = (tiles // (nx // 8)) % (ny // 8)
    tz = tiles // ((nx // 8) * (ny // 8))
    lo = np.array([tx.min(), ty.min(), tz.min()]) * 8
    hi = (np.array([tx.max(), ty.max(), tz.max()]) + 1) * 8
    ext = hi - lo
    grids = []
    nchan = 6 if (with_velocity and data.shape[0] >= 6) else 3
    dense = np.zeros((nchan, ext[2], ext[1], ext[0]), np.float32)
    for k in range(len(tiles)):
        x, y, z = int(tx[k]) * 8 - lo[0], int(ty[k]) * 8 - lo[1], int(tz[k]) * 8 - lo[2]
        dense[:, z : z + 8, y : y + 8, x : x + 8] = data[:nchan, k]
    d = dense[0]
    d[d < look["density_cut"]] = 0.0
    # sim も Blender も Z-up。配列の並び [z, y, x] を [x, y, z] にするだけ
    origin = (int(lo[0]), int(lo[1]), int(lo[2]))

    def conv(a):
        return np.ascontiguousarray(a.transpose(2, 1, 0))

    for i, name in enumerate(names):
        g = vdb.FloatGrid()
        g.copyFromArray(conv(dense[i]), ijk=origin, tolerance=[0.002, 4.0, 0.002][i])
        g.transform = vdb.createLinearTransform(voxelSize=cell)
        g.name = name
        g.gridClass = vdb.GridClass.FOG_VOLUME
        grids.append(g)
    if nchan == 6:
        vel = np.stack([conv(dense[3]), conv(dense[4]), conv(dense[5])], axis=-1)
        g = vdb.Vec3SGrid()
        g.copyFromArray(np.ascontiguousarray(vel), ijk=origin)
        g.transform = vdb.createLinearTransform(voxelSize=cell)
        g.name = "velocity"
        grids.append(g)
    vdb.write(path, grids=grids)
    return cell


def volume_material(look):
    m = bpy.data.materials.new("vol")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N = nt.nodes.new
    L = nt.links.new

    def attr(name):
        a = N("ShaderNodeAttribute")
        a.attribute_name = name
        return a.outputs["Fac"]

    def math_(op, a, b=None):
        n = N("ShaderNodeMath")
        n.operation = op
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L(v, n.inputs[i])
        return n.outputs[0]

    dens, temp, flame = attr("density"), attr("temperature"), attr("flame")
    pv = N("ShaderNodeVolumePrincipled")
    pv.inputs["Density Attribute"].default_value = ""
    sigma = math_("MULTIPLY", dens, look["density_scale"])
    if look["hot_clear"] > 0:
        mc = N("ShaderNodeMapRange")
        mc.inputs["From Min"].default_value = 500.0
        mc.inputs["From Max"].default_value = 1200.0
        mc.inputs["To Min"].default_value = 1.0
        mc.inputs["To Max"].default_value = 1.0 - look["hot_clear"]
        L(temp, mc.inputs["Value"])
        sigma = math_("MULTIPLY", sigma, mc.outputs["Result"])
    L(sigma, pv.inputs["Density"])
    pv.inputs["Color"].default_value = (*look["albedo"], 1)
    pv.inputs["Anisotropy"].default_value = look["anisotropy"]
    pv.inputs["Temperature Attribute"].default_value = ""
    pv.inputs["Blackbody Intensity"].default_value = 0.0
    if look["hot_albedo"] is not None:
        mr = N("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 200.0
        mr.inputs["From Max"].default_value = 900.0
        L(temp, mr.inputs["Value"])
        mix = N("ShaderNodeMix")
        mix.data_type = "RGBA"
        L(mr.outputs["Result"], mix.inputs["Factor"])
        mix.inputs["A"].default_value = (*look["albedo"], 1)
        mix.inputs["B"].default_value = (*look["hot_albedo"], 1)
        L(mix.outputs["Result"], pv.inputs["Color"])
    if look["albedo_ramps"]:
        geo = N("ShaderNodeNewGeometry")
        sep = N("ShaderNodeSeparateXYZ")
        L(geo.outputs["Position"], sep.inputs[0])
        color = None
        for axis, x0, x1, rgb in look["albedo_ramps"]:
            mr = N("ShaderNodeMapRange")
            mr.interpolation_type = "SMOOTHSTEP"
            mr.inputs["From Min"].default_value = x0
            mr.inputs["From Max"].default_value = x1
            mr.inputs["To Min"].default_value = 1.0
            mr.inputs["To Max"].default_value = 0.0
            L(sep.outputs[axis], mr.inputs["Value"])
            mix = N("ShaderNodeMix")
            mix.data_type = "RGBA"
            L(mr.outputs["Result"], mix.inputs["Factor"])
            if color is None:
                mix.inputs["A"].default_value = (*look["albedo"], 1)
            else:
                L(color, mix.inputs["A"])
            mix.inputs["B"].default_value = (*rgb, 1)
            color = mix.outputs["Result"]
        L(color, pv.inputs["Color"])
    if look["dense_albedo"]:
        rgb, lo, hi = look["dense_albedo"]
        mr = N("ShaderNodeMapRange")
        mr.interpolation_type = "SMOOTHSTEP"
        mr.inputs["From Min"].default_value = lo
        mr.inputs["From Max"].default_value = hi
        L(dens, mr.inputs["Value"])
        mix = N("ShaderNodeMix")
        mix.data_type = "RGBA"
        L(mr.outputs["Result"], mix.inputs["Factor"])
        col = pv.inputs["Color"]
        if col.is_linked:
            L(col.links[0].from_socket, mix.inputs["A"])
        else:
            mix.inputs["A"].default_value = tuple(col.default_value)
        mix.inputs["B"].default_value = (*rgb, 1)
        L(mix.outputs["Result"], col)

    # 黒体発光: 色は温度から、強さは温度のべき乗 + 炎チャンネル
    bb = N("ShaderNodeBlackbody")
    tk = math_("ADD", math_("MULTIPLY", temp, look["temp_scale"]), look["temp_bias"])
    L(math_("MINIMUM", math_("MAXIMUM", tk, 800.0), 6500.0), bb.inputs["Temperature"])
    hot = math_("MAXIMUM", math_("SUBTRACT", temp, look["emission_start"]), 0.0)
    hot = math_("POWER", math_("DIVIDE", hot, 1500.0 - look["emission_start"]), look["emission_power"])
    strength = math_("ADD", math_("MULTIPLY", hot, look["emission"]), math_("MULTIPLY", flame if look["flame_power"] == 1.0 else math_("POWER", flame, look["flame_power"]), look["flame_emission"]))
    absorb = None
    if look["flame_sigma"] > 0:  # 放射平衡 (Kirchhoff): 出る光 = 吸収係数 * 黒体の輝度
        kf = math_("MULTIPLY", math_("POWER", flame, look["flame_power"]), look["flame_sigma"])
        strength = math_("MULTIPLY", kf, math_("MULTIPLY", hot, look["flame_radiance"]))
        absorb = N("ShaderNodeVolumeAbsorption")
        absorb.inputs["Color"].default_value = (0, 0, 0, 1)
        L(kf, absorb.inputs["Density"])
    if look["emission_mask"] > 0:
        strength = math_("MULTIPLY", strength, math_("MINIMUM", math_("DIVIDE", dens, look["emission_mask"]), 1.0))
    tint = N("ShaderNodeMix")
    tint.data_type = "RGBA"
    tint.blend_type = "MULTIPLY"
    tint.inputs["Factor"].default_value = 1.0
    L(bb.outputs["Color"], tint.inputs["A"])
    tint.inputs["B"].default_value = (*look["emission_tint"], 1)
    em = N("ShaderNodeEmission")
    L(tint.outputs["Result"], em.inputs["Color"])
    L(strength, em.inputs["Strength"])
    add = N("ShaderNodeAddShader")
    L(pv.outputs[0], add.inputs[0])
    L(em.outputs[0], add.inputs[1])
    shader = add.outputs[0]
    if absorb:
        add2 = N("ShaderNodeAddShader")
        L(shader, add2.inputs[0])
        L(absorb.outputs[0], add2.inputs[1])
        shader = add2.outputs[0]
    out = N("ShaderNodeOutputMaterial")
    L(shader, out.inputs["Volume"])
    return m


def setup_compositor(scene, look):
    if look["glare"] <= 0:
        return
    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")
    gl = nt.nodes.new("CompositorNodeGlare")
    gl.glare_type = "BLOOM"
    gl.quality = "MEDIUM"
    for key, val in (("Threshold", look["glare_threshold"]), ("Strength", look["glare"]), ("Size", 0.6)):
        if key in gl.inputs:
            gl.inputs[key].default_value = val
    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(rl.outputs["Image"], gl.inputs["Image"])
    nt.links.new(gl.outputs["Image"], comp.inputs["Image"])


def setup_render(scene, shot, look, q, res_scale, samples):
    scene.render.engine = "CYCLES"
    c = scene.cycles
    prefs = bpy.context.preferences.addons["cycles"].preferences
    device = "CPU"
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
        except TypeError:
            continue
        if any(d.type == backend for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == backend
            device = "GPU"
            break
    c.device = device
    final = q["samples"] >= 64
    c.samples = samples or q["samples"]
    c.use_adaptive_sampling = True
    c.adaptive_threshold = q["adaptive"]
    c.use_denoising = True
    c.denoiser = "OPTIX" if device == "GPU" else "OPENIMAGEDENOISE"
    bounces = max(1, look["bounces"])  # 白い煙・粉塵は bounces を大きくして指定する
    c.volume_bounces = min(q["volume_bounces"], bounces) if final else look.get("volume_bounces", min(q["volume_bounces"], bounces))
    scale_step = look.get("step_scale", 1.0)  # >1 で速く粗くする
    c.volume_step_rate = q["step_rate"] * scale_step if final else max(q["step_rate"], scale_step)
    c.volume_preview_step_rate = c.volume_step_rate
    c.volume_max_steps = q["max_steps"]
    c.max_bounces = q["max_bounces"]
    c.transparent_max_bounces = 64
    c.caustics_reflective = c.caustics_refractive = False
    c.use_light_tree = False  # ライトは数個なので不要
    c.sample_clamp_indirect = 8.0
    w, h = shot["camera"].get("resolution", [960, 540])
    scale = res_scale or q["res_scale"]
    w = int(w * scale) // 2 * 2
    h = int(h * scale) // 2 * 2
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.render.use_persistent_data = True
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = look["view"]
    try:
        scene.view_settings.look = look["look"] if look["view"] == "AgX" else "None"
    except TypeError:
        pass
    scene.view_settings.exposure = look["exposure"]


def setup_camera(scene, spec):
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    pos, tgt = Vector(spec["position"]), Vector(spec["target"])
    cam.location = pos
    cam.rotation_euler = (tgt - pos).to_track_quat("-Z", "Y").to_euler()
    cam.data.sensor_fit = "VERTICAL"
    cam.data.angle_y = math.radians(spec["vfov"])
    cam.data.clip_end = 5000.0
    scene.camera = cam


# ── 粒子 (破片・火花・水しぶき) ─────────────────────────────
class Particles:
    def __init__(self, look):
        rng = np.random.default_rng(1)
        self.meshes = {}
        debris = sc.mat(tuple(look.get("debris_color", (0.05, 0.045, 0.04))), 0.9, noise=0.3, noise_scale=0.3, bump=0)
        spark = sc.mat((0.02, 0.01, 0.0), 0.8, emit=(1.0, 0.45, 0.12), emit_strength=look.get("spark_strength", 40.0), noise=0)
        spray = sc.mat((0.8, 0.85, 0.9), 0.4, noise=0)
        for t, material in enumerate((debris, spark, spray)):
            variants = []
            for k in range(4):
                bm = bmesh.new()
                bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.5)
                for v in bm.verts:
                    v.co *= float(rng.uniform(0.4, 1.6))
                    if t == 0:
                        v.co.z *= 0.35  # 板状の破片
                me = bpy.data.meshes.new("p%d_%d" % (t, k))
                bm.to_mesh(me)
                bm.free()
                me.materials.append(material)
                variants.append(me)
            self.meshes[t] = variants
        self.pool = []

    def update(self, path):
        n, rec = 0, None
        if os.path.exists(path):
            with open(path, "rb") as f:
                raw = f.read()
            n = struct.unpack_from("<I", raw)[0]
            rec = np.frombuffer(raw, np.float32, n * 10, 4).reshape(n, 10)
        while len(self.pool) < n:
            o = bpy.data.objects.new("p", self.meshes[0][0])
            bpy.context.scene.collection.objects.link(o)
            self.pool.append(o)
        for i, o in enumerate(self.pool):
            if i >= n:
                o.hide_render = True
                continue
            x, y, z, size, typ, life, spin, vx, vy, vz = (float(v) for v in rec[i])
            o.hide_render = False
            o.data = self.meshes[int(typ)][i % 4]
            o.location = (x, y, z)
            v = Vector((vx, vy, vz))
            if int(typ) == 1:  # 火花は速度方向に伸ばす
                o.rotation_euler = v.to_track_quat("Z", "Y").to_euler()
                o.scale = (size, size, size + v.length * 0.012)
                o.scale *= 0.4 + 0.6 * life
            else:
                o.rotation_euler = (spin, spin * 0.7, spin * 1.3)
                o.scale = (size, size, size)


def parcel_volume(sim, group, look):
    """parcels<group>_%04d.pyv を体積として読み込む hook を返す。"""
    lk = dict(LOOK, emission=0, flame_emission=0, **look)
    vmat = volume_material(lk)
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
        _, cell, _, tiles, data = read_pyv(path)
        if len(tiles) == 0:
            return
        nx, ny = read_pyv(path)[0][:2]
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
        o = sc.link(bpy.data.objects.new("parcels%d" % group, vol))
        o.location = (cell * 0.5,) * 3
        vol.grids.load()
        state["obj"] = o

    return update


def body_objects(sim, materials, rough=0.12):
    """bodies_%04d.bin の剛体を直方体 (少し歪ませた数種の形) で描く。"""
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
            o = sc.link(bpy.data.objects.new("body", meshes[kind][i % 4]))
            o.rotation_mode = "QUATERNION"
            pool.append(o)
        for i, o in enumerate(pool):
            x, y, z, qw, qx, qy, qz, sx, sy, sz, _ = (float(v) for v in rec[i])
            o.location = (x, y, z)
            o.rotation_quaternion = Quaternion((qw, qx, qy, qz))
            o.scale = (sx, sy, sz)

    return update


# ── shots.py の形状を描く ───────────────────────────────────
_meshes = {}


def unit_mesh(kind, material, top=1.0):
    """大きさ 1 のメッシュ。同じ (形, 材質) はインスタンスにして BVH を共有する。"""
    key = (kind, material.name, top)
    if key not in _meshes:
        bm = bmesh.new()
        if kind == "box":
            bmesh.ops.create_cube(bm, size=1.0)
        elif kind in ("sphere", "ellipsoid"):
            bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
        elif kind == "cylinder":
            bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=0.5, radius2=0.5 * top, depth=1.0)
        else:  # plane
            bmesh.ops.create_grid(bm, x_segments=2, y_segments=2, size=0.5)
        me = bpy.data.meshes.new(kind)
        bm.to_mesh(me)
        bm.free()
        me.materials.append(material)
        _meshes[key] = me
    return _meshes[key]


def draw(shape):
    """形状を 1 つ置く。戻り値は hook(t) のリスト。"""
    p, kind = shape.props, shape.kind
    color = tuple(p.get("color", (0.3, 0.28, 0.25)))
    hooks = []
    if "haze" in p:
        track = p["haze"] if isinstance(p["haze"], list) else None
        material, set_density = sc.haze_mat(color, track[0][1] if track else p["haze"], p.get("glow", 0.0))
        if track:
            hooks.append(lambda t: set_density(shots.keys(track, t)[0]))
    elif "sea" in p:
        material = sc.sea_mat(shape.center[1])
    elif "checker" in p:
        material = sc.checker_mat(*p["checker"])
    else:
        noise = p.get("noise", 0.0)
        material = sc.mat(color, p.get("rough", 0.8), p.get("metal", 0.0), noise=noise, noise_scale=p.get("noise_scale", 1.0), bump=0.3 if noise else 0.0)
    o = sc.link(bpy.data.objects.new(kind, unit_mesh(kind, material, p.get("top", 1.0))))
    if "p0" in p:  # Rod
        a, d = Vector(p["p0"]), Vector(p["p1"]) - Vector(p["p0"])
        o.location = a + d * 0.5
        o.rotation_mode = "QUATERNION"
        o.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(d.normalized())
        o.scale = (p["r"] * 2, p["r"] * 2, d.length)
    else:
        o.location = shape.center
        s = shape.size
        o.scale = (s, s, s) if kind == "sphere" else (*s, 1.0) if kind == "plane" else s
        o.rotation_euler.z = p.get("yaw", 0.0)
    if "show" in p:
        t0, t1 = p["show"]
        hooks.append(lambda t: setattr(o, "hide_render", not t0 <= t <= t1))
    if "collapse" in p:  # 地面 (z=0) を支点に沈んで傾く
        c = p["collapse"]
        pivot = sc.link(bpy.data.objects.new("pivot", None))
        pivot.location = (o.location.x, o.location.y, 0.0)
        o.location = (0.0, 0.0, o.location.z)
        o.parent = pivot

        def collapse(t):
            u = min(1.0, max(0.0, (t - c["start"]) / c["duration"])) ** 2
            pivot.scale.z = 1.0 - c["sink"] * u
            pivot.rotation_euler.y = -math.radians(c["tilt"]) * u

        hooks.append(collapse)
    return hooks


def build_scene(spec, sim_dir, shot, look):
    """空・太陽・物体・ライトを作り、時刻で変わるものをまとめた hook(t_sim) を返す。"""
    anim, sky = spec["anim"], dict(spec["sky"])
    if sky.pop("kind", "") == "altocumulus":
        sc.altocumulus_world()
    else:
        sc.world(**sky)
    suns = []
    for k in spec["suns"]:
        k = dict(k)
        shadow = k.pop("shadow", True)
        o = sc.sun(**k)
        o.data.use_shadow = shadow
        suns.append(o)
    hooks = [h for shape in spec["scenery"](spec) for h in draw(shape)]
    for li in anim.get("lights", []):
        if "area" in li:
            o = sc.area_light(li["position"], li["energy"][0][1], li["area"], li["color"], target=li["target"])
        else:
            o = sc.point_light(li["position"], li["energy"][0][1], li["color"], li["radius"])
        hooks.append(lambda t, o=o, track=li["energy"]: setattr(o.data, "energy", shots.keys(track, t)[0]))
    view = bpy.context.scene.view_settings
    if "exposure" in anim:
        hooks.append(lambda t: setattr(view, "exposure", shots.keys(anim["exposure"], t)[0]))
    if "exposure_add" in anim:
        hooks.append(lambda t: setattr(view, "exposure", look["exposure"] + shots.keys(anim["exposure_add"], t)[0]))
    if "sun" in anim:
        hooks.append(lambda t: setattr(suns[0].data, "energy", shots.keys(anim["sun"], t)[0]))
    if "sky" in anim:
        nodes = bpy.context.scene.world.node_tree.nodes
        ramp = next(n for n in nodes if n.type == "VALTORGB").color_ramp
        bg = next(n for n in nodes if n.type == "BACKGROUND")

        def sky_hook(t):
            horizon, zenith, strength = shots.keys(anim["sky"], t)
            ramp.elements[0].color = (*horizon, 1)
            ramp.elements[1].color = (*[a * 0.6 + b * 0.4 for a, b in zip(horizon, zenith)], 1)
            ramp.elements[2].color = (*zenith, 1)
            bg.inputs["Strength"].default_value = strength

        hooks.append(sky_hook)
    cam = bpy.context.scene.camera
    base_loc, base_rot = cam.location.copy(), tuple(cam.rotation_euler)
    if "pan_x" in anim:
        hooks.append(lambda t: setattr(cam.location, "x", base_loc.x + anim["pan_x"] * t))
    if "shake" in anim:  # 爆風がカメラに届いた瞬間からの減衰振動 (開始時刻, 振幅 [rad], 減衰, 角周波数)
        def shake(t):
            d = [0.0, 0.0, 0.0]
            for t0, amp, decay, freq in anim["shake"]:
                if t > t0:
                    u = t - t0
                    a = amp * math.exp(-decay * u)
                    d = [d[0] + a * math.sin(u * freq), d[1] + a * 0.4 * math.sin(u * freq * 1.7), d[2] + a * 0.6 * math.sin(u * freq * 1.31 + 1.0)]
            cam.rotation_euler = [r + x for r, x in zip(base_rot, d)]

        hooks.append(shake)
    frame_hooks = [parcel_volume(sim_dir, i, lk) for i, lk in enumerate(anim.get("parcels", []))]
    if "body_colors" in anim:
        frame_hooks.append(body_objects(sim_dir, {i: sc.mat(c, 0.85, noise=0.0, bump=0.0) for i, c in enumerate(anim["body_colors"])}))

    def hook(t_sim):
        f = int(round(t_sim / shot.get("time_scale", 1.0) * shot.get("fps", 30)))
        for h in frame_hooks:
            h(f)
        for h in hooks:
            h(t_sim)

    return hook


def main():
    a = parse_args()
    with open(os.path.join(a.sim_dir, "shot.json")) as f:
        shot = json.load(f)
    name = shot["name"]
    spec = shots.SHOTS[name]
    look = dict(LOOK)
    look.update(spec["look"])
    if a.look:
        look.update(json.loads(a.look))
    q = QUALITY[a.quality]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc.reset_cache()
    _meshes.clear()
    scene = bpy.context.scene
    setup_render(scene, shot, look, q, a.res_scale, a.samples)
    setup_camera(scene, shot["camera"])
    setup_compositor(scene, look)
    base_step_rate = scene.cycles.volume_step_rate
    hook = build_scene(spec, a.sim_dir, shot, look)
    particles = Particles(look)
    vmat = volume_material(look)

    fps = shot.get("fps", 30)
    total = int(shot["frames"])
    step = max(1, int(shot.get("output_every", 1)))
    if a.frames:
        frames = [int(x) for x in a.frames.split(",")]
    elif a.times:
        frames = [round(float(x) * fps) for x in a.times.split(",")]
    else:
        frames = list(range(0, total, max(1, a.every) * step))
    frames = [min(total - 1, max(0, f)) // step * step for f in frames]

    out = a.out or os.path.join(a.sim_dir, "png_" + a.quality)
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.join(a.sim_dir, "vdb"), exist_ok=True)
    stats = {}
    vol_obj = None
    for f in frames:
        png = os.path.join(out, "frame_%04d.png" % f)
        pyv = os.path.join(a.sim_dir, "frame_%04d.pyv" % f)
        if (os.path.exists(png) and not a.overwrite) or not os.path.exists(pyv):
            continue
        t0 = time.time()
        vpath = os.path.abspath(os.path.join(a.sim_dir, "vdb", "%s_%04d.vdb" % (a.quality, f)))
        cell = write_vdb(pyv, vpath, look, a.motion_blur)
        if cell and "cell" in shot:
            # upres の出力はボクセルが細かい分だけ刻み幅の倍率を上げ、光路の刻みの長さを保つ (描画時間を増やさない)
            scene.cycles.volume_step_rate = scene.cycles.volume_preview_step_rate = base_step_rate * max(1.0, shot["cell"] / cell)
        if vol_obj:
            old = vol_obj.data
            bpy.data.objects.remove(vol_obj)
            bpy.data.volumes.remove(old)
            vol_obj = None
        if cell:
            vol = bpy.data.volumes.new("sim")
            vol.filepath = vpath
            vol.materials.append(vmat)
            vol_obj = bpy.data.objects.new("sim", vol)
            scene.collection.objects.link(vol_obj)
            vol_obj.location = (cell * 0.5, cell * 0.5, cell * 0.5)
            vol.render.step_size = 0.0
            if a.motion_blur and "velocity" in [g.name for g in vol.grids] or a.motion_blur:
                vol.velocity_grid = "velocity"
                vol.velocity_unit = "SECOND"
                scene.render.use_motion_blur = True
                scene.render.motion_blur_shutter = 0.5
        t_sim = f / fps * shot.get("time_scale", 1.0)
        particles.update(os.path.join(a.sim_dir, "particles_%04d.bin" % f))
        hook(t_sim)
        scene.render.filepath = os.path.abspath(png)
        bpy.ops.render.render(write_still=True)
        stats[f] = time.time() - t0
        print("rendered %s frame %d in %.1fs" % (name, f, stats[f]), flush=True)
        if not a.keep_vdb and os.path.exists(vpath):
            os.remove(vpath)
    if stats:
        path = os.path.join(a.sim_dir, "render_stats_%s.json" % a.quality)
        prev = {}
        if os.path.exists(path):
            with open(path) as f:
                prev = json.load(f).get("frames", {})
        prev.update({str(k): v for k, v in stats.items()})
        with open(path, "w") as f:
            json.dump(dict(shot=name, quality=a.quality, resolution=[scene.render.resolution_x, scene.render.resolution_y], samples=scene.cycles.samples,
                           device=scene.cycles.device, seconds_per_frame=sum(prev.values()) / len(prev), frames=prev), f, indent=1)


main()
