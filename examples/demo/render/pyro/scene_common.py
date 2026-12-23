"""render_pyro.py の共通部品: 空・地面・手続き生成の構造物。

座標はすべてシミュレーションの Y-up [m] で指定し、ここで Blender の Z-up (x, -z, y) に変換する。
"""
import math
import random

import bmesh
import bpy
from mathutils import Matrix, Vector


def B(p):
    """sim (Y-up) -> Blender (Z-up)"""
    return Vector((p[0], -p[2], p[1]))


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


# ── 基本形状 ───────────────────────────────────────────────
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


def box(center, size, material, rot_y=0.0, bevel=0.0):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(size[0], size[2], size[1]), verts=bm.verts)
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=2, affect="EDGES")
    o = mesh_obj("box", bm, material)
    o.location = B(center)
    o.rotation_euler.z = rot_y
    return o


def cylinder(p0, p1, r0, material, r1=None, seg=24, smooth=True, caps=True):
    r1 = r0 if r1 is None else r1
    a, b = B(p0), B(p1)
    d = b - a
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=caps, segments=seg, radius1=r0, radius2=r1, depth=d.length)
    o = mesh_obj("cyl", bm, material, smooth)
    o.location = (a + b) * 0.5
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(d.normalized())
    return o


def sphere(center, radius, material, scale=(1, 1, 1), rough=0.0, seed=0, sub=3):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=radius)
    if rough > 0:
        rng = random.Random(seed)
        for v in bm.verts:
            v.co *= 1.0 + rough * (rng.random() - 0.5) * 2
    o = mesh_obj("sph", bm, material, rough == 0.0)
    o.location = B(center)
    o.scale = (scale[0], scale[2], scale[1])
    return o


# ── 地面と地形 ─────────────────────────────────────────────
def ground(kind, size=4000.0, center=(0, 0, 0)):
    if kind == "none":
        return
    m = {
        "checker": lambda: checker_mat((0.22, 0.22, 0.22), (0.32, 0.32, 0.32), 1.0),
        "concrete": lambda: mat((0.36, 0.34, 0.31), 0.9, noise=0.25, noise_scale=2.5),
        "asphalt": lambda: mat((0.09, 0.09, 0.095), 0.75, noise=0.35, noise_scale=3.0),
        "grass": lambda: mat((0.075, 0.11, 0.03), 0.95, noise=0.55, noise_scale=1.6, bump=1.0),
        "drygrass": lambda: mat((0.20, 0.16, 0.07), 0.95, noise=0.55, noise_scale=1.0, bump=1.0),
        "dirt": lambda: mat((0.17, 0.11, 0.065), 0.95, noise=0.4, noise_scale=3.0, bump=0.8),
        "sand": lambda: mat((0.32, 0.21, 0.12), 0.95, noise=0.25, noise_scale=6.0),
        "floor": lambda: mat((0.12, 0.09, 0.06), 0.7, noise=0.3, noise_scale=0.6),
        "water": lambda: mat((0.012, 0.03, 0.055), 0.12, noise=0.15, noise_scale=1.5, bump=1.0),
    }[kind]()
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=2, y_segments=2, size=size * 0.5)
    o = mesh_obj("ground", bm, m)
    o.location = B(center)
    return o


def ridge(z, height, material, x0=-600, x1=600, seed=1, step=8.0, depth=30.0):
    """遠景の丘陵 (z の位置に x 方向へ伸びる起伏)。"""
    rng = random.Random(seed)
    bm = bmesh.new()
    xs = [x0 + i * step for i in range(int((x1 - x0) / step) + 1)]
    ph = [rng.random() * 6.28 for _ in range(3)]
    prev = None
    for x in xs:
        h = height * (0.65 + 0.2 * math.sin(x * 0.011 + ph[0]) + 0.12 * math.sin(x * 0.037 + ph[1]) + 0.06 * rng.random())
        a = bm.verts.new(B((x, 0, z + depth)))
        t = bm.verts.new(B((x, h, z)))
        if prev:
            bm.faces.new((prev[0], a, t, prev[1]))
        prev = (a, t)
    return mesh_obj("ridge", bm, material, True)


# ── 植生 ───────────────────────────────────────────────────
_leaf_mesh = {}


def _clump_mesh(color, seed):
    """葉の塊: 小さな三角形をたくさん球状に散らしたメッシュ (輪郭がほつれて樹木らしく見える)。"""
    key = (tuple(color), seed)
    if key not in _leaf_mesh:
        rng = random.Random(seed)
        bm = bmesh.new()
        for _ in range(420):
            while True:
                c = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)))
                if c.length <= 1:
                    break
            s = 0.16
            vs = [bm.verts.new(c + Vector((rng.uniform(-s, s), rng.uniform(-s, s), rng.uniform(-s, s)))) for _ in range(3)]
            bm.faces.new(vs)
        me = bpy.data.meshes.new("leaf")
        bm.to_mesh(me)
        bm.free()
        me.materials.append(mat(color, 0.9, noise=0.5, noise_scale=0.7, bump=0))
        _leaf_mesh[key] = me
    return _leaf_mesh[key]


def tree(pos, height, width=None, color=(0.04, 0.085, 0.022), seed=0, trunk=True):
    rng = random.Random(seed)
    width = width or height * 0.65
    x, y, z = pos
    if trunk:
        cylinder((x, y, z), (x, y + height * 0.55, z), height * 0.03, mat((0.08, 0.055, 0.035), 0.95, noise_scale=0.3), r1=height * 0.012, seg=8)
    n = 7
    for i in range(n):
        u = i / (n - 1)
        r = width * 0.32 * (1.05 - 0.5 * u) * rng.uniform(0.85, 1.2)
        o = link(bpy.data.objects.new("leaves", _clump_mesh(color, seed % 5)))
        o.location = B((x + rng.uniform(-1, 1) * width * 0.22 * (1 - u), y + height * (0.38 + 0.55 * u), z + rng.uniform(-1, 1) * width * 0.22 * (1 - u)))
        o.scale = (r, r, r * 1.1)
        o.rotation_euler = (rng.random(), rng.random(), rng.random() * 6.28)


def treeline(z, x0, x1, height, count, color=(0.035, 0.07, 0.02), seed=3, depth=6.0, base=0.0):
    rng = random.Random(seed)
    for i in range(count):
        x = x0 + (x1 - x0) * (i + rng.random()) / count
        tree((x, base, z + rng.uniform(-depth, depth)), height * rng.uniform(0.7, 1.25), color=color, seed=seed + i, trunk=False)


def tufts(cx, cz, w, d, count, height, color=(0.34, 0.26, 0.11), seed=5):
    """立ち枯れの草むら (数種の株を複製)。"""
    rng = random.Random(seed)
    meshes = []
    for k in range(4):
        bm = bmesh.new()
        for _ in range(45):
            a = rng.uniform(0, 6.28)
            r = rng.uniform(0, 0.3)
            base = Vector((r * math.cos(a), r * math.sin(a), 0))
            tip = base + Vector((rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35), rng.uniform(0.6, 1.0)))
            s = Vector((0.012, 0.0, 0.0))
            vs = [bm.verts.new(base - s), bm.verts.new(base + s), bm.verts.new(tip)]
            bm.faces.new(vs)
        me = bpy.data.meshes.new("tuft%d" % k)
        bm.to_mesh(me)
        bm.free()
        me.materials.append(mat(color, 0.9, noise=0.4, noise_scale=0.5, bump=0))
        meshes.append(me)
    for _ in range(count):
        o = link(bpy.data.objects.new("tuft", rng.choice(meshes)))
        o.location = B((cx + rng.uniform(-w, w) * 0.5, 0, cz + rng.uniform(-d, d) * 0.5))
        s = height * rng.uniform(0.5, 1.25)
        o.scale = (s, s, s)
        o.rotation_euler.z = rng.uniform(0, 6.28)


# ── 建造物 ─────────────────────────────────────────────────
def building(center, size, color=(0.45, 0.43, 0.40), floors=None, roof=True, window_color=(0.025, 0.035, 0.045), seed=0):
    """窓と階の帯を持つ建物。戻り値は親オブジェクト (崩落アニメーション用。原点は底面中心)。"""
    cx, cy, cz = center
    w, h, d = size
    parent = link(bpy.data.objects.new("bld", None))
    parent.location = B((cx, cy - h / 2, cz))
    objs = [box((0, h / 2, 0), (w, h, d), mat(color, 0.85, noise=0.2, noise_scale=2.0))]
    floors = floors or max(1, int(h / 3.2))
    fh = h / floors
    win = mat(window_color, 0.15, metal=0.3, noise=0.6, noise_scale=1.3, bump=0)
    trim = mat(tuple(min(1, c * 1.2) for c in color), 0.8)
    rng = random.Random(seed)
    nx, nz = max(1, int(w / 2.6)), max(1, int(d / 2.6))
    for f in range(floors):
        y = (f + 0.55) * fh
        for i in range(nx):
            x = -w / 2 + (i + 0.5) * w / nx
            for s in (1, -1):
                if rng.random() < 0.94:
                    objs.append(box((x, y, s * (d / 2 + 0.02)), (w / nx * 0.62, fh * 0.55, 0.08), win))
        for i in range(nz):
            z = -d / 2 + (i + 0.5) * d / nz
            for s in (1, -1):
                objs.append(box((s * (w / 2 + 0.02), y, z), (0.08, fh * 0.55, d / nz * 0.62), win))
        objs.append(box((0, (f + 1) * fh, 0), (w + 0.25, fh * 0.08, d + 0.25), trim))
    if roof:
        objs.append(box((w * 0.18, h + 0.7, 0), (w * 0.25, 1.4, d * 0.4), trim))
    for o in objs:
        o.parent = parent
    return parent


def cooling_tower(center, size, color=(0.34, 0.30, 0.26)):
    cx, cy, cz = center
    w, h, _ = size
    parent = link(bpy.data.objects.new("tower", None))
    parent.location = B((cx, cy - h / 2, cz))
    bm = bmesh.new()
    seg, rows = 64, 24
    rings = []
    for j in range(rows + 1):
        u = j / rows
        r = w / 2 * (0.60 + 0.40 * (abs(u - 0.75) / 0.75) ** 2)
        y = h * (0.06 + 0.94 * u)
        rings.append([bm.verts.new(B((r * math.cos(a), y, r * math.sin(a)))) for a in (i / seg * 6.2832 for i in range(seg))])
    for j in range(rows):
        for i in range(seg):
            bm.faces.new((rings[j][i], rings[j][(i + 1) % seg], rings[j + 1][(i + 1) % seg], rings[j + 1][i]))
    o = mesh_obj("shell", bm, mat(color, 0.95, noise=0.3, noise_scale=h * 0.12, bump=0.1), True)
    o.parent = parent
    leg = mat((0.2, 0.19, 0.17), 0.9)
    for i in range(28):
        a, b = i / 28 * 6.2832, (i + 0.5) / 28 * 6.2832
        r0, r1 = w / 2 * 1.03, w / 2 * 0.97
        c = cylinder((r0 * math.cos(a), 0, r0 * math.sin(a)), (r1 * math.cos(b), h * 0.075, r1 * math.sin(b)), w * 0.006, leg, seg=6)
        c.parent = parent
    return parent


def person(pos, height=1.75, color=(0.05, 0.07, 0.14), seed=0, helmet=None):
    rng = random.Random(seed)
    x, y, z = pos
    k = height / 1.75
    body = mat(color, 0.9, noise=0.2, noise_scale=0.2)
    pants = mat((0.02, 0.02, 0.025), 0.9)
    for s in (-1, 1):
        cylinder((x + s * 0.11 * k, y, z), (x + s * 0.09 * k, y + 0.88 * k, z), 0.085 * k, pants, seg=8)
        cylinder((x + s * 0.25 * k, y + 1.42 * k, z), (x + s * 0.3 * k, y + 0.82 * k, z + rng.uniform(-0.1, 0.1)), 0.065 * k, body, seg=8)
    cylinder((x, y + 0.85 * k, z), (x, y + 1.48 * k, z), 0.19 * k, body, r1=0.22 * k, seg=10)
    sphere((x, y + 1.66 * k, z), 0.12 * k, mat((0.30, 0.17, 0.11), 0.8), sub=2)
    if helmet:
        sphere((x, y + 1.74 * k, z), 0.14 * k, mat(helmet, 0.35), scale=(1, 0.7, 1), sub=2)


def lattice_tower(pos, height, base, color=(0.12, 0.12, 0.13)):
    x, y, z = pos
    m = mat(color, 0.6, metal=0.6, noise=0)
    r = base / 2
    n = 6
    for i in range(n):
        u0, u1 = i / n, (i + 1) / n
        r0, r1 = r * (1 - 0.6 * u0), r * (1 - 0.6 * u1)
        c0 = [(x + sx * r0, y + height * u0, z + sz * r0) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        c1 = [(x + sx * r1, y + height * u1, z + sz * r1) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for k in range(4):
            cylinder(c0[k], c1[k], base * 0.02, m, seg=5)
            cylinder(c0[k], c1[(k + 1) % 4], base * 0.012, m, seg=4)
            cylinder(c1[k], c1[(k + 1) % 4], base * 0.012, m, seg=4)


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
    """direction は sim 座標で「太陽のある方向」。"""
    li = bpy.data.lights.new("sun", "SUN")
    li.energy = strength
    li.color = color
    li.angle = math.radians(angle)
    o = link(bpy.data.objects.new("sun", li))
    o.rotation_euler = B(direction).normalized().to_track_quat("Z", "Y").to_euler()
    return o


def area_light(pos, energy, size, color=(1, 1, 1), target=None):
    li = bpy.data.lights.new("area", "AREA")
    li.energy, li.size, li.color = energy, size, color
    o = link(bpy.data.objects.new("area", li))
    o.location = B(pos)
    if target is not None:
        o.rotation_euler = (B(target) - B(pos)).to_track_quat("-Z", "Y").to_euler()
    return o


def point_light(pos, energy, color, radius=0.5):
    li = bpy.data.lights.new("pt", "POINT")
    li.energy, li.color, li.shadow_soft_size = energy, color, radius
    o = link(bpy.data.objects.new("pt", li))
    o.location = B(pos)
    return o


def reset_cache():
    _cache.clear()
    _leaf_mesh.clear()


__all__ = ["B", "link", "mat", "checker_mat", "mesh_obj", "box", "cylinder", "sphere", "ground", "ridge", "tree", "treeline", "tufts",
           "building", "cooling_tower", "person", "lattice_tower", "world", "sun", "area_light", "point_light", "reset_cache", "Matrix"]
