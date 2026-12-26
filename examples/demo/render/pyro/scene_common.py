"""render_pyro.py の共通部品: 材質・空・ライト。形状の定義は ../../pyro/shots.py。"""
import math

import bmesh
import bpy
from mathutils import Vector


def link(ob):
    bpy.context.scene.collection.objects.link(ob)
    return ob


# ── マテリアル ─────────────────────────────────────────────
_cache = {}


def mat(color, rough=0.8, metal=0.0, emit=None, emit_strength=0.0, noise=0.25, noise_scale=1.0, bump=0.3):
    """ノイズで色むらと凹凸を付けた Principled マテリアル (noise_scale は模様の大きさ [m])。"""
    key = (tuple(color), rough, metal, emit, emit_strength, noise, noise_scale, bump)
    if key in _cache:
        return _cache[key]
    m = bpy.data.materials.new("m%d" % len(_cache))
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    col = (*color, 1.0)
    b.inputs["Base Color"].default_value = col
    if noise > 0:
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        tex = nt.nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = 1.0 / max(noise_scale, 1e-3)
        tex.inputs["Detail"].default_value = 8.0
        tex.inputs["Roughness"].default_value = 0.65
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.35
        ramp.color_ramp.elements[0].color = (*[c * (1 - noise) for c in color], 1)
        ramp.color_ramp.elements[1].position = 0.65
        ramp.color_ramp.elements[1].color = (*[min(1, c * (1 + noise)) for c in color], 1)
        nt.links.new(geo.outputs["Position"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
        if bump > 0:
            bn = nt.nodes.new("ShaderNodeBump")
            bn.inputs["Strength"].default_value = bump
            bn.inputs["Distance"].default_value = noise_scale * 0.15
            nt.links.new(tex.outputs["Fac"], bn.inputs["Height"])
            nt.links.new(bn.outputs["Normal"], b.inputs["Normal"])
    if emit is not None:
        b.inputs["Emission Color"].default_value = (*emit, 1.0)
        b.inputs["Emission Strength"].default_value = emit_strength
    _cache[key] = m
    return m


def checker_mat(c1, c2, size):
    m = bpy.data.materials.new("checker")
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = 0.8
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Location"].default_value = (0, 0, 0.01)
    tex = nt.nodes.new("ShaderNodeTexChecker")
    tex.inputs["Color1"].default_value = (*c1, 1)
    tex.inputs["Color2"].default_value = (*c2, 1)
    tex.inputs["Scale"].default_value = 1.0 / size
    nt.links.new(geo.outputs["Position"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], b.inputs["Base Color"])
    return m


def mesh_obj(name, bm, material, smooth=False):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if material:
        me.materials.append(material)
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
    return link(bpy.data.objects.new(name, me))


def sea_mat(y0):
    """うねりと細かい波の法線を持つ海面。y0 は波の模様の原点の y。"""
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
    return m


def haze_mat(color, density, glow=0.0):
    """一様な体積。glow > 0 は発光する薄い雲 (吸収 + 発光)、0 は散乱する霞。戻り値は (材質, 密度を設定する関数)。"""
    m = bpy.data.materials.new("haze")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    if glow > 0:
        ab, em, add = (nt.nodes.new("ShaderNode" + k) for k in ("VolumeAbsorption", "Emission", "AddShader"))
        ab.inputs["Color"].default_value = (0, 0, 0, 1)
        em.inputs["Color"].default_value = (*color, 1)
        nt.links.new(ab.outputs[0], add.inputs[0])
        nt.links.new(em.outputs[0], add.inputs[1])
        nt.links.new(add.outputs[0], out.inputs["Volume"])

        def set_density(d):
            ab.inputs["Density"].default_value = d
            em.inputs["Strength"].default_value = d * glow
    else:
        v = nt.nodes.new("ShaderNodeVolumePrincipled")
        v.inputs["Color"].default_value = (*color, 1)
        v.inputs["Density Attribute"].default_value = ""
        nt.links.new(v.outputs[0], out.inputs["Volume"])

        def set_density(d):
            v.inputs["Density"].default_value = d
    set_density(density)
    return m, set_density


# ── 空 ─────────────────────────────────────────────────────
def world(zenith, horizon, strength=1.0, clouds=0.0, cloud_color=(0.9, 0.9, 0.92), cloud_scale=2.2, below=None, sun_dir=None, sun_glow=(0, 0, 0)):
    """地平線→天頂のグラデーション + ノイズの雲。sun_dir は Blender 座標。"""
    w = bpy.data.worlds.new("w")
    bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    N = nt.nodes.new
    tc = N("ShaderNodeTexCoord")
    sep = N("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    ramp = N("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.elements[0].position, cr.elements[0].color = 0.0, (*horizon, 1)
    cr.elements[1].position, cr.elements[1].color = 0.45, (*zenith, 1)
    mid = cr.elements.new(0.12)
    mid.color = (*[(a * 0.6 + b * 0.4) for a, b in zip(horizon, zenith)], 1)
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    color = ramp.outputs["Color"]
    if clouds > 0:
        mp = N("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (1.0, 1.0, 3.0)
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        noise = N("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = cloud_scale
        noise.inputs["Detail"].default_value = 12.0
        noise.inputs["Roughness"].default_value = 0.62
        nt.links.new(mp.outputs["Vector"], noise.inputs["Vector"])
        mr = N("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.66 - 0.22 * clouds
        mr.inputs["From Max"].default_value = 0.78 - 0.16 * clouds
        nt.links.new(noise.outputs["Fac"], mr.inputs["Value"])
        mix = N("ShaderNodeMix")
        mix.data_type = "RGBA"
        nt.links.new(mr.outputs["Result"], mix.inputs["Factor"])
        nt.links.new(color, mix.inputs["A"])
        mix.inputs["B"].default_value = (*cloud_color, 1)
        color = mix.outputs["Result"]
    bg = N("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = strength
    nt.links.new(color, bg.inputs["Color"])
    out = N("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs[0], out.inputs[0])


def sun(direction, strength=3.0, color=(1, 0.96, 0.9), angle=0.6):
    """direction は「太陽のある方向」。"""
    li = bpy.data.lights.new("sun", "SUN")
    li.energy = strength
    li.color = color
    li.angle = math.radians(angle)
    o = link(bpy.data.objects.new("sun", li))
    o.rotation_euler = Vector(direction).normalized().to_track_quat("Z", "Y").to_euler()
    return o


def area_light(pos, energy, size, color=(1, 1, 1), target=None):
    li = bpy.data.lights.new("area", "AREA")
    li.energy, li.size, li.color = energy, size, color
    o = link(bpy.data.objects.new("area", li))
    o.location = pos
    if target is not None:
        o.rotation_euler = (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
    return o


def point_light(pos, energy, color, radius=0.5):
    li = bpy.data.lights.new("pt", "POINT")
    li.energy, li.color, li.shadow_soft_size = energy, color, radius
    o = link(bpy.data.objects.new("pt", li))
    o.location = pos
    return o


def altocumulus_world():
    """低い夕日の空: 地平は暖かく、上は青灰色。高層のうろこ雲。"""
    w = bpy.data.worlds.new("sky")
    bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    tc = N("ShaderNodeTexCoord")
    sep = N("ShaderNodeSeparateXYZ")
    L(tc.outputs["Generated"], sep.inputs[0])
    ramp = N("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.elements[0].position, cr.elements[0].color = 0.0, (0.50, 0.28, 0.14, 1)
    cr.elements[1].position, cr.elements[1].color = 0.40, (0.085, 0.115, 0.14, 1)
    e = cr.elements.new(0.17)
    e.color = (0.26, 0.31, 0.32, 1)
    L(sep.outputs["Z"], ramp.inputs["Fac"])

    def noise(scale, detail, zscale):
        mp = N("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (1.0, 1.0, zscale)
        L(tc.outputs["Generated"], mp.inputs["Vector"])
        n = N("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        n.inputs["Roughness"].default_value = 0.6
        L(mp.outputs["Vector"], n.inputs["Vector"])
        return n.outputs["Fac"]

    def step(src, a, b):
        m = N("ShaderNodeMapRange")
        m.inputs["From Min"].default_value = a
        m.inputs["From Max"].default_value = b
        L(src, m.inputs["Value"])
        return m.outputs["Result"]

    def mul(a, b):
        m = N("ShaderNodeMath")
        m.operation = "MULTIPLY"
        L(a, m.inputs[0])
        L(b, m.inputs[1])
        return m.outputs[0]

    color = ramp.outputs["Color"]
    for scale, lo, hi, mscale, mlo, col in ((55.0, 0.50, 0.62, 5.0, 0.44, (1.0, 0.84, 0.70, 1)), (9.0, 0.45, 0.75, 3.0, 0.46, (0.55, 0.46, 0.40, 1)), (4.0, 0.46, 0.70, 2.0, 0.42, (0.36, 0.30, 0.27, 1))):
        fac = mul(mul(step(noise(scale, 4.0, 2.2), lo, hi), step(noise(mscale, 6.0, 3.0), mlo, mlo + 0.14)), mul(step(sep.outputs["Z"], 0.09, 0.2), step(sep.outputs["X"], -0.12, 0.2)))
        mix = N("ShaderNodeMix")
        mix.data_type = "RGBA"
        L(fac, mix.inputs["Factor"])
        L(color, mix.inputs["A"])
        mix.inputs["B"].default_value = col
        color = mix.outputs["Result"]
    bg = N("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.5
    L(color, bg.inputs["Color"])
    out = N("ShaderNodeOutputWorld")
    L(bg.outputs[0], out.inputs[0])


def reset_cache():
    _cache.clear()
