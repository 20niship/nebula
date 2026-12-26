"""demo_pyro の出力を Blender (Cycles) で描画する。

  blender -b -P render/render_pyro.py -- <sim_dir> [--quality preview|final] [--times 0,0.5,1] [--every N]
                                         [--frames 0,10,20] [--out DIR] [--res-scale S] [--samples N] [--motion-blur] [--overwrite]

見た目の設定と背景はカテゴリ別の render/pyro/cat_<a|b|c|d>.py にある。
"""
import argparse
import importlib
import json
import math
import os
import struct
import sys
import time

import bmesh
import bpy
import numpy as np
import openvdb as vdb
from mathutils import Vector

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pyro"))
import scene_common as sc  # noqa: E402

QUALITY = {
    "preview": dict(samples=24, volume_bounces=1, step_rate=1.0, max_steps=768, res_scale=0.75),
    "final": dict(samples=96, volume_bounces=4, step_rate=0.5, max_steps=1536, res_scale=1.5),
}

# 見た目の既定値。cat_*.py の SHOTS[name]["look"] で上書きする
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
    albedo_ramps=None,  # 場所で散乱色を変える [(軸, 色を完全に使う座標, 使わない座標, 色)] (軸 0:x 1:y 2:z、z が高さ)。粗い土の多い下層などの色分け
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
    origin = tuple(int(v) for v in lo)

    def conv(a):
        return np.ascontiguousarray(a.transpose(2, 1, 0))  # 配列 [z, y, x] -> OpenVDB の [x, y, z] (座標はどちらも Z-up)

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
    # look の samples / volume_bounces / max_bounces は shot ごとの速度調整 (preview のみ。無指定は従来どおり)
    fast = look if q["samples"] < 64 else {}
    c.samples = samples or fast.get("samples") or q["samples"]
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.02 if q["samples"] < 64 else 0.01
    c.use_denoising = True
    c.denoiser = "OPTIX" if device == "GPU" else "OPENIMAGEDENOISE"
    c.volume_bounces = fast.get("volume_bounces", max(q["volume_bounces"], look["bounces"]))
    c.volume_step_rate = q["step_rate"] * look.get("step_scale", 1.0)  # >1 で速く粗くする
    c.volume_preview_step_rate = c.volume_step_rate
    c.volume_max_steps = q["max_steps"]
    c.max_bounces = fast.get("max_bounces", 8)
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
    pos, tgt = sc.B(spec["position"]), sc.B(spec["target"])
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
            o.location = sc.B((x, y, z))
            v = sc.B((vx, vy, vz))
            if int(typ) == 1:  # 火花は速度方向に伸ばす
                o.rotation_euler = v.to_track_quat("Z", "Y").to_euler()
                o.scale = (size, size, size + v.length * 0.012)
                o.scale *= 0.4 + 0.6 * life
            else:
                o.rotation_euler = (spin, spin * 0.7, spin * 1.3)
                o.scale = (size, size, size)


def collapse_update(animated, t):
    for ob, o in animated:
        u = min(1.0, max(0.0, (t - o["collapse_start"]) / o.get("collapse_duration", 1.0)))
        u *= u
        ob.scale.z = 1.0 - o.get("sink", 0.0) * u
        ob.rotation_euler.x = math.radians(o.get("rotation", (0, 0, 0))[0] + o.get("tilt", 0.0) * u)


def build_obstacles(shot):
    """shot の障害物を look 指定に従って描く。崩落するものは (object, spec) を返す。"""
    animated = []
    for o in shot.get("obstacles", []):
        look = o.get("look", "concrete")
        if look == "none":
            continue
        c, s = o["center"], o["size"]
        if look == "building":
            ob = sc.building(c, s, color=tuple(o.get("color", (0.45, 0.43, 0.4))), seed=int(c[0] * 7 + c[1]))
        elif look == "tower":
            ob = sc.cooling_tower(c, s)
        elif look == "walls":
            m = sc.mat(tuple(o.get("color", (0.16, 0.15, 0.14))), 0.75, metal=0.2, noise=0.3, noise_scale=0.8)
            h = s[0] / 2
            gap = s[0] * 0.12
            th = o.get("thickness", 0.2)
            for off, size in (((-h, -gap), (th, s[0] - 2 * gap, s[2])), ((h, gap), (th, s[0] - 2 * gap, s[2])),
                              ((-gap, h), (s[0] - 2 * gap, th, s[2])), ((gap, -h), (s[0] - 2 * gap, th, s[2]))):
                # カメラ側 (-y) の壁は隙間を開けて中の炎が見えるようにする
                if off[1] == -h:
                    for side in (-1, 1):
                        sc.box((c[0] + side * s[0] * 0.33, c[1] - h, c[2]), (s[0] * 0.34, th, s[2]), m)
                    continue
                sc.box((c[0] + off[0], c[1] + off[1], c[2]), size, m)
                sc.box((c[0] + off[0] * 1.02, c[1] + off[1] * 1.02, c[2]), (size[0] * 1.02, size[1] * 1.02, 0.12), sc.mat((0.3, 0.3, 0.3), 0.4, metal=0.8))
            continue
        else:
            color = tuple(o.get("color", (0.36, 0.34, 0.31)))
            m = sc.mat(color, 0.85, noise=0.3, noise_scale=max(0.3, min(s) * 0.5))
            if o.get("shape") == "cylinder":
                ob = sc.cylinder((c[0], c[1], c[2] - s[2] / 2), (c[0], c[1], c[2] + s[2] / 2), s[0] / 2, m)
            else:
                ob = sc.box(c, s, m, bevel=min(s) * 0.03)
            if any(o.get("rotation", ())):  # [roll, pitch, yaw] 度。R = Rz(yaw) Ry(pitch) Rx(roll) は Blender の XYZ オイラー角と同じ
                ob.rotation_mode = "XYZ"
                ob.rotation_euler = tuple(math.radians(v) for v in o["rotation"])
        if "collapse_start" in o:
            animated.append((ob, o))
    return animated


def main():
    a = parse_args()
    with open(os.path.join(a.sim_dir, "shot.json")) as f:
        shot = json.load(f)
    name = shot["name"]
    shot["_sim_dir"] = a.sim_dir  # cat_*.py が追加の出力 (液滴・剛体・布) を読むのに使う
    cat = importlib.import_module("cat_" + shot.get("category", "A").lower())
    cfg = cat.SHOTS.get(name, {})
    look = dict(LOOK)
    look.update(getattr(cat, "LOOK", {}))
    look.update(cfg.get("look", {}))
    if a.look:
        look.update(json.loads(a.look))
    q = QUALITY[a.quality]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc.reset_cache()
    scene = bpy.context.scene
    setup_render(scene, shot, look, q, a.res_scale, a.samples)
    setup_camera(scene, shot["camera"])
    setup_compositor(scene, look)
    base_step_rate = scene.cycles.volume_step_rate
    animated = build_obstacles(shot)
    hook = None
    shot["look"] = look  # 背景側の on/off フラグ (--look で上書きできる)
    if "scene" in cfg:
        hook = cfg["scene"](shot)  # 戻り値があれば hook(t_sim) をフレームごとに呼ぶ
    else:
        sc.world((0.25, 0.4, 0.65), (0.6, 0.68, 0.75))
        sc.sun((0.4, -0.5, 0.8), 3.0)
        sc.ground("checker")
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
        collapse_update(animated, t_sim)
        if hook:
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
