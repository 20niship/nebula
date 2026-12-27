#!/usr/bin/env python3
"""demo_channel の .nbp/.nbf を Blender (Cycles) で Beauty / Clay 両パス描く。

- 水: 粒子密度場の等値面 + Transmission + Volume Absorption (Beer-Lambert)
- 泡: kind で描き分け (spray=水質感の小滴, foam=白い泡, bubble=非表示)
- 岩: make_channel.py のメッシュ。頂点属性 wet で濡れ部を濃色・低ラフネスに
- Clay: 同一メッシュオブジェクトのままマテリアルだけ差し替えて再描画
  (ジオメトリ 1:1 一致。頂点/面/泡位置のハッシュを出力して検証可能)

  cd examples/demo && uv run python channel/render_channel.py ../../out/channel --frames 147 255
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "render"))
import bpy  # noqa: E402
import common as C  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter, map_coordinates  # noqa: E402
from nbp import load_nbf, load_nbp, surface_mesh  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("--assets", default=os.path.join(HERE, "..", "..", "..", "out", "channel", "assets"))
ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "..", "out", "channel", "png"))
ap.add_argument("--frames", type=int, nargs="+", default=[90])
ap.add_argument("--res", type=int, nargs=2, default=[960, 540])
ap.add_argument("--samples", type=int, default=48)
ap.add_argument("--voxel", type=float, default=0.008)
ap.add_argument("--foam-radius", type=float, default=0.0022)
ap.add_argument("--spray-radius", type=float, default=0.002)
ap.add_argument("--foam-ref", type=float, default=3.0)
ap.add_argument("--passes", default="beauty,clay")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
scene = json.load(open(f"{a.assets}/scene.json"))
WATER = scene["water"]

sc = C.reset_scene(tuple(a.res), a.samples)
sc.view_settings.exposure = -0.65
try:
    sc.view_settings.look = "Medium High Contrast"
except Exception:
    pass
C.sky_world(32, 210, 0.05)
cam_cfg = scene["camera"]
cam = C.camera(cam_cfg["pos"], cam_cfg["target"], 35.0)
cam.data.sensor_fit = "VERTICAL"
cam.data.angle_y = math.radians(cam_cfg["vfov_deg"])
cam.data.dof.use_dof = True
cam.data.dof.aperture_fstop = cam_cfg["fstop"]
cam.data.dof.focus_distance = float(np.linalg.norm(
    np.array(cam_cfg["target"]) - np.array(cam_cfg["pos"])))
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy = 3.5
sun.data.angle = math.radians(4.0)
sun.rotation_euler = (math.radians(46), 0, math.radians(5))
bpy.context.collection.objects.link(sun)


def principled(name, base, rough, **kw):
    return C.material(name, base, rough, **kw)


# ── 岩マテリアル (Beauty: 濡れ属性で濃色化+鏡面化 / Clay: 無彩色マット) ──
def rock_beauty():
    """多スケールの岩肌: 大きな明暗 + Voronoi割れ目 + 細粒バンプ +
    水際の藻色 + 塩/フジツボの白点 + 濡れ部の濃色化・艶 (coat)。"""
    m = principled("rock", (0.16, 0.155, 0.15, 1), 0.85)
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    coord = nt.nodes.new("ShaderNodeTexCoord")

    def noise(scale, detail=10.0, rough=0.65):
        t = nt.nodes.new("ShaderNodeTexNoise")
        t.inputs["Scale"].default_value = scale
        t.inputs["Detail"].default_value = detail
        t.inputs["Roughness"].default_value = rough
        nt.links.new(coord.outputs["Object"], t.inputs["Vector"])
        return t

    def ramp_of(src, c0, c1, p0=0.0, p1=1.0):
        r = nt.nodes.new("ShaderNodeValToRGB")
        r.color_ramp.elements[0].position, r.color_ramp.elements[0].color = p0, c0
        r.color_ramp.elements[1].position, r.color_ramp.elements[1].color = p1, c1
        nt.links.new(src, r.inputs["Fac"])
        return r

    def mixrgb(blend, fac, c1, c2):
        mx = nt.nodes.new("ShaderNodeMixRGB")
        mx.blend_type = blend
        if isinstance(fac, float):
            mx.inputs["Fac"].default_value = fac
        else:
            nt.links.new(fac, mx.inputs["Fac"])
        nt.links.new(c1, mx.inputs["Color1"])
        if isinstance(c2, tuple):
            mx.inputs["Color2"].default_value = c2
        else:
            nt.links.new(c2, mx.inputs["Color2"])
        return mx

    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "wet"
    # 基本色: 大スケール明暗 (黒玄武岩〜茶灰色)
    base = ramp_of(noise(14).outputs["Fac"], (0.003, 0.003, 0.004, 1),
                   (0.032, 0.029, 0.027, 1))
    mid = ramp_of(noise(55).outputs["Fac"], (0.55, 0.55, 0.55, 1), (1.25, 1.2, 1.15, 1))
    col = mixrgb("MULTIPLY", 1.0, base.outputs["Color"], mid.outputs["Color"])
    # Voronoi 割れ目を暗く
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 42.0
    nt.links.new(coord.outputs["Object"], vor.inputs["Vector"])
    crack = ramp_of(vor.outputs["Distance"], (0.25, 0.25, 0.25, 1), (1, 1, 1, 1), 0.0, 0.16)
    col = mixrgb("MULTIPLY", 1.0, col.outputs["Color"], crack.outputs["Color"])
    # 濡れ部: 濃色化
    wet_col = ramp_of(attr.outputs["Fac"], (1, 1, 1, 1), (0.40, 0.44, 0.48, 1))
    col = mixrgb("MULTIPLY", 1.0, col.outputs["Color"], wet_col.outputs["Color"])
    # 水際の藻色 (wet に比例して緑茶色を混ぜる)
    algae_fac = nt.nodes.new("ShaderNodeMath")
    algae_fac.operation = "MULTIPLY"
    algae_fac.inputs[1].default_value = 0.38
    nt.links.new(attr.outputs["Fac"], algae_fac.inputs[0])
    col = mixrgb("MIX", algae_fac.outputs[0], col.outputs["Color"], (0.015, 0.045, 0.018, 1))
    # 塩・フジツボの白点 (乾いた部分ほど目立つ)
    speck = ramp_of(noise(320, 4).outputs["Fac"], (0, 0, 0, 1), (1, 1, 1, 1), 0.76, 0.86)
    dry = nt.nodes.new("ShaderNodeMath")
    dry.operation = "MULTIPLY"
    dry.inputs[1].default_value = 0.28
    nt.links.new(speck.outputs["Color"], dry.inputs[0])
    col = mixrgb("MIX", dry.outputs[0], col.outputs["Color"], (0.55, 0.56, 0.54, 1))
    nt.links.new(col.outputs["Color"], bsdf.inputs["Base Color"])
    # ラフネス: 乾 0.88 / 濡 0.16、細粒ノイズで揺らす
    wet_rough = ramp_of(attr.outputs["Fac"], (0.34, 0.34, 0.34, 1), (0.12, 0.12, 0.12, 1))
    nt.links.new(wet_rough.outputs["Color"], bsdf.inputs["Roughness"])
    # 濡れ部の艶膜
    coat = ramp_of(attr.outputs["Fac"], (0, 0, 0, 1), (0.45, 0.45, 0.45, 1))
    nt.links.new(coat.outputs["Color"], bsdf.inputs["Coat Weight"])
    bsdf.inputs["Coat Roughness"].default_value = 0.22
    # バンプ 2段 (中粒 + 細粒)
    bump1 = nt.nodes.new("ShaderNodeBump")
    bump1.inputs["Strength"].default_value, bump1.inputs["Distance"].default_value = 0.9, 0.012
    nt.links.new(noise(90).outputs["Fac"], bump1.inputs["Height"])
    bump2 = nt.nodes.new("ShaderNodeBump")
    bump2.inputs["Strength"].default_value, bump2.inputs["Distance"].default_value = 0.7, 0.004
    nt.links.new(noise(420, 6).outputs["Fac"], bump2.inputs["Height"])
    nt.links.new(bump1.outputs["Normal"], bump2.inputs["Normal"])
    nt.links.new(bump2.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def add_foam_layer(nt, bsdf):
    """頂点属性 foam (密度) をノイズで割いてレース状の白泡にする。"""
    foam = nt.nodes.new("ShaderNodeAttribute")
    foam.attribute_name = "foam"
    aer = nt.nodes.new("ShaderNodeAttribute")
    aer.attribute_name = "aer"
    coord = nt.nodes.new("ShaderNodeTexCoord")
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "DISTANCE_TO_EDGE"
    vor.inputs["Scale"].default_value = 55.0
    warp = nt.nodes.new("ShaderNodeTexNoise")
    warp.inputs["Scale"].default_value, warp.inputs["Detail"].default_value = 14.0, 6.0
    add = nt.nodes.new("ShaderNodeVectorMath")
    add.operation = "MULTIPLY_ADD"
    add.inputs[1].default_value = (0.09, 0.09, 0.09)
    nt.links.new(coord.outputs["Object"], warp.inputs["Vector"])
    nt.links.new(warp.outputs["Color"], add.inputs[0])
    nt.links.new(coord.outputs["Object"], add.inputs[2])
    nt.links.new(add.outputs[0], vor.inputs["Vector"])

    def math_node(op, x, y):
        n = nt.nodes.new("ShaderNodeMath")
        n.operation = op
        n.use_clamp = True
        for i, v in enumerate((x, y)):
            if isinstance(v, float):
                n.inputs[i].default_value = v
            else:
                nt.links.new(v, n.inputs[i])
        return n.outputs[0]

    # 密度が高いほどセルの内側まで白くなる
    lace = math_node("SUBTRACT", math_node("MULTIPLY", foam.outputs["Fac"], 0.55), vor.outputs["Distance"])
    lace = math_node("MULTIPLY", lace, 7.0)
    mask = math_node("MULTIPLY", lace, math_node("MULTIPLY", foam.outputs["Fac"], 2.5))
    base = nt.nodes.new("ShaderNodeMixRGB")
    base.inputs["Color1"].default_value = bsdf.inputs["Base Color"].default_value
    base.inputs["Color2"].default_value = (0.02, 0.17, 0.20, 1)  # 気泡を含む水
    nt.links.new(aer.outputs["Fac"], base.inputs["Fac"])
    white = nt.nodes.new("ShaderNodeMixRGB")
    white.inputs["Color2"].default_value = (0.72, 0.78, 0.80, 1)
    nt.links.new(mask, white.inputs["Fac"])
    nt.links.new(base.outputs[0], white.inputs["Color1"])
    nt.links.new(white.outputs[0], bsdf.inputs["Base Color"])
    for name, lo, hi in (("Roughness", 0.07, 0.7), ("Transmission Weight", 0.55, 0.0)):
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = lo, hi
        nt.links.new(mask, mr.inputs["Value"])
        nt.links.new(mr.outputs[0], bsdf.inputs[name])


def water_beauty():
    m = principled("water", (0.006, 0.060, 0.070, 1), 0.07,
                   Transmission_Weight=0.35, IOR=1.33, Specular_IOR_Level=0.10)
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    coord = nt.nodes.new("ShaderNodeTexCoord")
    # 細波バンプ 2スケール (再構成メッシュの滑らかさを補う)
    prev = None
    for scale, strength, dist in [(55, 0.45, 0.006), (170, 0.35, 0.0025)]:
        t = nt.nodes.new("ShaderNodeTexNoise")
        t.inputs["Scale"].default_value, t.inputs["Detail"].default_value = scale, 8.0
        nt.links.new(coord.outputs["Object"], t.inputs["Vector"])
        b = nt.nodes.new("ShaderNodeBump")
        b.inputs["Strength"].default_value, b.inputs["Distance"].default_value = strength, dist
        nt.links.new(t.outputs["Fac"], b.inputs["Height"])
        if prev is not None:
            nt.links.new(prev, b.inputs["Normal"])
        prev = b.outputs["Normal"]
    nt.links.new(prev, bsdf.inputs["Normal"])
    add_foam_layer(nt, bsdf)
    vol = nt.nodes.new("ShaderNodeVolumeAbsorption")
    vol.inputs["Color"].default_value = (0.08, 0.55, 0.50, 1)  # 浅瀬エメラルド
    vol.inputs["Density"].default_value = 8.0                   # 深場スレートブルーへ
    out = nt.nodes["Material Output"]
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    return m

MAT = {
    "beauty": dict(rock=rock_beauty(), water=water_beauty(),
                   foam=principled("foam", (0.88, 0.92, 0.94, 1), 0.5, Subsurface_Weight=0.35),
                   spray=principled("spray", (0.80, 0.93, 0.95, 1), 0.08,
                                    Transmission_Weight=0.85, IOR=1.33)),
    "clay": dict(rock=principled("rock_clay", (0.16, 0.16, 0.16, 1), 0.95),
                 water=principled("water_clay", (0.40, 0.40, 0.40, 1), 0.92),
                 foam=principled("foam_clay", (0.62, 0.62, 0.62, 1), 0.92),
                 spray=principled("spray_clay", (0.55, 0.55, 0.55, 1), 0.92)),
}

# ── 岩メッシュ + wet 属性 (水位 + 飛沫到達帯) ──
T = np.load(f"{a.assets}/terrain.npz")
verts, faces = T["verts"], T["faces"]
rock = C.mesh_object("rock", verts, faces, MAT["beauty"]["rock"])
WET_BASE = np.clip((WATER + 0.16 - verts[:, 2]) / 0.18, 0, 1).astype(np.float32)
wet = WET_BASE.copy()
attr = rock.data.attributes.new("wet", "FLOAT", "POINT")
attr.data.foreach_set("value", wet)


def instances(name, P, radius, mat, seed=3):
    """点群に小球をインスタンス化。スケールは位置ハッシュで決定的に。"""
    if len(P) == 0:
        return None
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(P))
    me.vertices.foreach_set("co", np.ascontiguousarray(P, np.float32).ravel())
    rng = np.random.default_rng(seed)
    scale = rng.uniform(0.35, 1.15, len(P)).astype(np.float32)
    at = me.attributes.new("pscale", "FLOAT", "POINT")
    at.data.foreach_set("value", scale)
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    gn = bpy.data.node_groups.new(name + "_gn", "GeometryNodeTree")
    gn.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    gn.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n_in, n_out = gn.nodes.new("NodeGroupInput"), gn.nodes.new("NodeGroupOutput")
    ico = gn.nodes.new("GeometryNodeMeshIcoSphere")
    ico.inputs["Radius"].default_value = radius
    ico.inputs["Subdivisions"].default_value = 1
    inst = gn.nodes.new("GeometryNodeInstanceOnPoints")
    named = gn.nodes.new("GeometryNodeInputNamedAttribute")
    named.data_type = "FLOAT"
    named.inputs["Name"].default_value = "pscale"
    setmat = gn.nodes.new("GeometryNodeSetMaterial")
    setmat.inputs["Material"].default_value = mat
    gn.links.new(n_in.outputs[0], inst.inputs["Points"])
    gn.links.new(ico.outputs["Mesh"], inst.inputs["Instance"])
    gn.links.new(named.outputs["Attribute"], inst.inputs["Scale"])
    gn.links.new(inst.outputs["Instances"], setmat.inputs["Geometry"])
    gn.links.new(setmat.outputs[0], n_out.inputs[0])
    ob.modifiers.new("gn", "NODES").node_group = gn
    ob["_gn_setmat"] = setmat.name
    return ob


def set_pass(objs, pass_name):
    for key, ob in objs.items():
        if ob is None:
            continue
        if key in ("foam", "spray"):
            gn = ob.modifiers["gn"].node_group
            gn.nodes[ob["_gn_setmat"]].inputs["Material"].default_value = MAT[pass_name][key]
        else:
            ob.data.materials.clear()
            ob.data.materials.append(MAT[pass_name][key])


def set_density(ob, verts_w, points, lo, hi, name, ref):
    """泡/気泡の粒子密度を水面頂点の属性にする。ref 個/マス で 1。"""
    cell = 0.012
    shape = np.ceil((np.asarray(hi) - lo) / cell).astype(int) + 1
    grid = np.histogramdd(points, bins=shape, range=[(l, l + n * cell) for l, n in zip(lo, shape)])[0]
    grid = gaussian_filter(grid.astype(np.float32), 0.9)
    val = map_coordinates(grid, ((verts_w - lo) / cell - 0.5).T, order=1)
    at = ob.data.attributes.new(name, "FLOAT", "POINT")
    at.data.foreach_set("value", np.clip(val / ref, 0, 1).astype(np.float32))


for f in a.frames:
    t0 = time.time()
    pos, spd, lo, hi = load_nbp(f"{a.src}/frame_{f:05d}.nbp")
    v, fa = surface_mesh(pos, lo, hi, a.voxel, sigma=1.3, level=0.38)
    water_ob = C.mesh_object("water", v, fa, MAT["beauty"]["water"])
    fp, kind = load_nbf(f"{a.src}/foam_{f:05d}.nbf") \
        if os.path.exists(f"{a.src}/foam_{f:05d}.nbf") else (np.zeros((0, 3), np.float32), np.zeros(0, np.uint8))
    # 泡は水面直下に沈むので、上下に広げて密度を取り水面の模様にする
    surf = fp[kind == 2]
    surf = np.concatenate([surf + np.array([0, 0, dz], np.float32) for dz in (0.0, 0.012, 0.024)])
    set_density(water_ob, v, surf, lo, hi, "foam", a.foam_ref)
    set_density(water_ob, v, fp[kind == 3], lo, hi, "aer", a.foam_ref)
    # 動的ウェットマップ: そのフレームの泡・飛沫に近い岩頂点を濡らす
    splash = fp[kind != 3][::3]
    if len(splash):
        from scipy.spatial import cKDTree
        d, _ = cKDTree(splash).query(verts, workers=-1)
        wet_now = np.maximum(WET_BASE, np.exp(-((d / 0.07) ** 2))).astype(np.float32)
        attr.data.foreach_set("value", wet_now)
    foam_ob = instances("foam", fp[kind == 2][::6] + np.array([0, 0, 0.012], np.float32), a.foam_radius, MAT["beauty"]["foam"])
    spray_ob = instances("spray", fp[kind == 1], a.spray_radius, MAT["beauty"]["spray"], seed=5)
    objs = dict(rock=rock, water=water_ob, foam=foam_ob, spray=spray_ob)
    sig = hashlib.sha256(v.tobytes() + fa.tobytes() + fp.tobytes() + kind.tobytes()).hexdigest()[:16]
    for pass_name in a.passes.split(","):
        set_pass(objs, pass_name)
        C.render_still(f"{a.out}/frame_{f:05d}_{pass_name}.png")
        print(f"frame {f} {pass_name}: {len(pos)} water -> {len(fa)} tris, "
              f"foam {(kind == 2).sum()} spray {(kind == 1).sum()} geom_sig {sig} "
              f"{time.time() - t0:.1f}s", flush=True)
    for ob in (water_ob, foam_ob, spray_ob):
        if ob:
            bpy.data.objects.remove(ob)
