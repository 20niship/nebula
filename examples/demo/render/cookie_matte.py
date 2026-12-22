"""クッキーラテのデモ描画 (render_cookie_*.py) で共通の部品 (Cycles)。

机・コーヒー豆・ガラスの器・道具はすべてここで手続き的に作り、画像やメッシュのファイルは使わない。
粒子はジオメトリノードの Points to Volume -> Volume to Mesh で表面にする。
"""
import math
import os
import random

import bmesh
import bpy
import numpy as np
from mathutils import Vector

import common as C


def positions(path):
    """.nbp の位置だけを読む (render/nbp.py は scipy を使うので、ここでは依存しない)。"""
    with open(path, "rb") as f:
        head = f.read(36)
        assert head[:4] == b"NBP1", path
        n = int(np.frombuffer(head, np.uint32, 1, 4)[0])
        lo, hi = np.frombuffer(head, np.float32, 3, 8), np.frombuffer(head, np.float32, 3, 20)
        q = np.frombuffer(f.read(n * 6), np.uint16).reshape(n, 3)
    return lo + q.astype(np.float32) * ((hi - lo) / 65535.0)


def init_scene():
    """暗い背景と映り込み用の面光源を持つ Cycles のシーン。SAMPLES 環境変数でサンプル数を変えられる。"""
    sc = C.reset_scene((960, 540), samples=int(os.environ.get("SAMPLES", 96)))
    sc.render.image_settings.color_depth = "8"
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.exposure = 0.3
    sc.cycles.max_bounces, sc.cycles.transparent_max_bounces, sc.cycles.transmission_bounces = 12, 16, 12
    sc.world = bpy.data.worlds.new("w")
    sc.world.use_nodes = True
    # カメラから見える背景は暗いまま、ガラスの反射と屈折には明るい帯のある部屋が映るようにする (黒一色だとガラスが黒く硬く見える)
    nt = sc.world.node_tree
    bg = nt.nodes["Background"]
    tex, sep, ramp, path, pick = (nt.nodes.new(t) for t in ("ShaderNodeTexCoord", "ShaderNodeSeparateXYZ", "ShaderNodeValToRGB", "ShaderNodeLightPath", "ShaderNodeMix"))
    nt.links.new(tex.outputs["Generated"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    el = ramp.color_ramp.elements
    while len(el) < 4:
        el.new(1.0)
    for e, (pos, v) in zip(el, ((0.0, 0.006), (0.08, 0.055), (0.35, 0.065), (1.0, 0.12))):
        e.position, e.color = pos, (v, v, v * 1.04, 1)
    pick.data_type = "RGBA"
    nt.links.new(path.outputs["Is Camera Ray"], pick.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], pick.inputs["A"])
    pick.inputs["B"].default_value = (0.0055, 0.0055, 0.0058, 1)
    nt.links.new(pick.outputs["Result"], bg.inputs["Color"])
    # (位置 (シミュ座標の器の中心からの相対), 大きさ (幅, 高さ), 出力 [W])。ガラスの輪郭は縦長の光の映り込みで出る
    for pos, size, power in (
        ((-0.35, 0.45, 0.30), (0.25, 0.25), 3.2),  # 主光源 (左上手前)
        ((0.42, 0.22, 0.10), (0.05, 0.40), 1.2),  # 右の縦長
        ((-0.45, 0.18, -0.10), (0.04, 0.40), 0.9),  # 左の縦長
        ((0.15, 0.35, -0.45), (0.30, 0.10), 2.2),  # 後ろからの縁取り
        ((0.0, 0.70, 0.0), (0.45, 0.45), 1.0),  # 天井
    ):
        light = bpy.data.lights.new("area", "AREA")
        light.shape, light.size, light.size_y, light.energy = "RECTANGLE", size[0], size[1], power
        ob = bpy.data.objects.new("area", light)
        sc.collection.objects.link(ob)
        ob.location = Vector(C.sim_to_blender(pos))
        ob.rotation_euler = (-ob.location + Vector((0, 0, 0.04))).to_track_quat("-Z", "Y").to_euler()
        ob.visible_camera = False
    return sc


def matte(name, color, rough=0.6, bump=0.0, bump_scale=900.0, **inputs):
    """不透明な材質。bump > 0 で細かい凹凸 (泡やざらつき) を描画上だけ足す。"""
    m = C.material(name, (*color, 1), rough, **inputs)
    if bump > 0.0:
        nt = m.node_tree
        geo, noise, node = nt.nodes.new("ShaderNodeNewGeometry"), nt.nodes.new("ShaderNodeTexNoise"), nt.nodes.new("ShaderNodeBump")
        noise.inputs["Scale"].default_value = bump_scale
        node.inputs["Distance"].default_value = bump
        nt.links.new(geo.outputs["Position"], noise.inputs["Vector"])
        nt.links.new(noise.outputs["Fac"], node.inputs["Height"])
        nt.links.new(node.outputs["Normal"], nt.nodes["Principled BSDF"].inputs["Normal"])
    return m


def glass(name, tint=(0.97, 0.98, 0.98)):
    """ガラス。影の光線は素通しにする (コースティクスを解かずに中身へ光を届けるため)。"""
    m = C.material(name, (*tint, 1), 0.015, Transmission_Weight=1.0, IOR=1.47)
    nt = m.node_tree
    path, mix, tr = nt.nodes.new("ShaderNodeLightPath"), nt.nodes.new("ShaderNodeMixShader"), nt.nodes.new("ShaderNodeBsdfTransparent")
    out = nt.nodes["Material Output"]
    nt.links.new(path.outputs["Is Shadow Ray"], mix.inputs["Fac"])
    nt.links.new(nt.nodes["Principled BSDF"].outputs[0], mix.inputs[1])
    nt.links.new(tr.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return m


def camera(target, distance, elevation=10.0, lens=85.0, pan=(0.0, 0.0), fstop=2.8):
    """target (シミュ座標) を手前 (+z) やや上から見る。pan は画面幅に対する被写体のずらし量 (右と下が正)。"""
    e = math.radians(elevation)
    loc = (target[0], target[1] + distance * math.sin(e), target[2] + distance * math.cos(e))
    cam = bpy.context.scene.camera or C.camera(C.sim_to_blender(loc), C.sim_to_blender(target), lens=lens)
    cam.location = Vector(C.sim_to_blender(loc))
    cam.rotation_euler = (Vector(C.sim_to_blender(target)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens, cam.data.sensor_width = lens, 36.0
    cam.data.shift_x, cam.data.shift_y = -pan[0], pan[1]
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance, cam.data.dof.aperture_fstop = distance, fstop


def _solid(ob):
    """回転体などの面の向きを外向きに揃える (屈折には向きが要る)。"""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(ob.data)
    bm.free()
    return ob


def tube(name, points, radius, mat, closed=False):
    """points (シミュ座標) を通る滑らかな管。"""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions, cu.bevel_depth, cu.bevel_resolution, cu.use_fill_caps = "3D", radius, 8, True
    sp = cu.splines.new("BEZIER")
    sp.bezier_points.add(len(points) - 1)
    for bp, p in zip(sp.bezier_points, points):
        bp.co = C.sim_to_blender(p)
        bp.handle_left_type = bp.handle_right_type = "AUTO"
    sp.use_cyclic_u = closed
    ob = bpy.data.objects.new(name, cu)
    bpy.context.collection.objects.link(ob)
    cu.materials.append(mat)
    return ob


def group(name, *children):
    g = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(g)
    for c in children:
        c.parent = g
    return g


def frother_body(y0):
    """ミルクフォーマーの本体と軸 (グループの原点 = 先端の輪の中心、+y 向き)。y0 は軸の長さ。"""
    black = matte("plastic", (0.006, 0.006, 0.007), 0.32)
    steel = C.material("chrome", (0.55, 0.56, 0.58, 1), 0.22, Metallic=1.0)
    prof = [(0, y0), (0.006, y0), (0.008, y0 + 0.008), (0.011, y0 + 0.028), (0.0165, y0 + 0.07), (0.0175, y0 + 0.095), (0.0135, y0 + 0.115), (0, y0 + 0.12)]
    return [_solid(revolve("body", prof, black)), _solid(revolve("shaft", [(0, 0.0), (0.0018, 0.0), (0.0018, y0), (0, y0)], steel))]


def whisk_ring(y=0.0):
    """フォーマー先端のコイル状の輪。"""
    steel = C.material("chrome2", (0.55, 0.56, 0.58, 1), 0.22, Metallic=1.0)
    pts = []
    for i in range(241):
        a = 2 * math.pi * i / 240
        r = 0.011 + 0.0016 * math.cos(22 * a)
        pts.append((r * math.cos(a), y + 0.0016 * math.sin(22 * a), r * math.sin(a)))
    return [tube("coil", pts, 0.0007, steel), tube("spoke", [(-0.011, y, 0), (0, y, 0), (0.011, y, 0)], 0.0009, steel)]


def pestle_mesh(head_r, shaft_r, shaft_l, mat):
    """乳棒。原点 = 先端の球の中心、+y 向き。"""
    prof = [(head_r * math.cos(t), head_r * math.sin(t)) for t in np.linspace(-math.pi / 2, math.radians(48), 20)]
    prof += [(shaft_r, head_r * 0.95), (shaft_r * 0.85, head_r + 0.3 * shaft_l), (shaft_r * 1.15, head_r + shaft_l), (shaft_r * 0.8, head_r + shaft_l + 0.007), (0, head_r + shaft_l + 0.008)]
    return _solid(revolve("pestle", prof, mat))


def coffee_beans(center, table, keep_out, seed=3, count=190, xmin=-0.24):
    """机に散らばる焙煎豆と砂糖の粒。keep_out = [(dx, dz, 半径)] は器と道具の場所。"""
    rng = random.Random(seed)
    nu, nv = 48, 48
    V, F = [], []
    for j in range(nv + 1):
        t = math.pi * (j / nv - 0.5)
        for i in range(nu):
            p = 2 * math.pi * i / nu
            x, z = 0.0062 * math.cos(t) * math.cos(p), 0.0043 * math.cos(t) * math.sin(p)
            y = 0.0026 * math.sin(t)
            if y > 0:  # 平らな面: 高さを抑え、長軸に沿った細い S 字の溝を 1 本入れる
                y = 0.0012 * (y / 0.0026) ** 0.35
                g = (z - 0.00045 * math.sin(x * 750)) / 0.00042
                y -= 0.0011 * math.exp(-g * g) * max(0.0, 1.0 - (x / 0.0058) ** 4)
            V.append((x, y, z))
    for j in range(nv):
        for i in range(nu):
            a, b, c, d = j * nu + i, j * nu + (i + 1) % nu, (j + 1) * nu + (i + 1) % nu, (j + 1) * nu + i
            F += [(a, c, b), (a, d, c)]
    bean = _solid(C.mesh_object("bean", V, F, matte("bean", (0.034, 0.013, 0.005), 0.42)))
    bean.hide_render = True

    def free(x, z):
        return all(math.hypot(x - kx, z - kz) > r for kx, kz, r in keep_out)

    n = 0
    while n < count:
        # 器の手前と左右に多く、奥はまばら
        x, z = rng.uniform(xmin, 0.24), rng.triangular(-0.14, 0.19, 0.07)
        if not free(x, z):
            continue
        ob = bpy.data.objects.new("b", bean.data)
        bpy.context.collection.objects.link(ob)
        flip = rng.random() < 0.3  # 裏返った豆は丸い背が上
        ob.location = C.sim_to_blender((center[0] + x, table + (0.0013 if flip else 0.0024), center[1] + z))
        ob.rotation_euler = (math.pi * flip + rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12), rng.uniform(0, 2 * math.pi))
        s = rng.uniform(0.85, 1.1)
        ob.scale = (s, s, s)
        n += 1
    white = matte("sugar", (0.7, 0.7, 0.72), 0.25)
    grain = C.mesh_object("grain", [(1, 0, 0), (-0.5, 0, 0.87), (-0.5, 0, -0.87), (0, 1.2, 0)], [(0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)], white, smooth=False)
    grain.hide_render = True
    for i in range(2600):
        # 半分は右後ろにこぼれた山、残りは全体に薄く
        x, z = (rng.gauss(0.075, 0.03), rng.gauss(0.035, 0.022)) if i % 2 else (rng.uniform(xmin, 0.2), rng.uniform(-0.1, 0.16))
        if not free(x, z):
            continue
        ob = bpy.data.objects.new("g", grain.data)
        bpy.context.collection.objects.link(ob)
        ob.location = C.sim_to_blender((center[0] + x, table, center[1] + z))
        ob.rotation_euler = (rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0, 6.3))
        s = rng.uniform(0.00025, 0.00065)
        ob.scale = (s, s, s)


def backdrop(center, y):
    """被写界深度でぼける奥の小物 (暗い棚・器・瓶) と、小さな暖色の灯り。"""
    dark = matte("backdrop", (0.02, 0.013, 0.009), 0.35)
    for dx, dz, prof in (
        (-0.33, -0.75, [(0, 0), (0.055, 0), (0.062, 0.09), (0.05, 0.1), (0, 0.1)]),
        (0.20, -0.95, [(0, 0), (0.04, 0), (0.04, 0.16), (0.016, 0.2), (0.016, 0.24), (0, 0.24)]),
        (0.36, -0.7, [(0, 0), (0.03, 0), (0.075, 0.055), (0, 0.055)]),
        (-0.08, -1.1, [(0, 0), (0.09, 0), (0.09, 0.07), (0, 0.075)]),
    ):
        _solid(revolve("prop", [(r, y + h) for r, h in prof], dark, origin=(center[0] + dx, 0, center[1] + dz), segs=48))
    warm = C.material("lamp", (0, 0, 0, 1), 1.0, Emission_Color=(1.0, 0.55, 0.25, 1), Emission_Strength=1.0)
    for dx, h, dz, r in ((-0.24, 0.17, -1.2, 0.018), (0.12, 0.23, -1.4, 0.012), (0.42, 0.13, -1.1, 0.01)):
        _solid(revolve("lamp", [(r * math.cos(t), y + h + r * math.sin(t)) for t in np.linspace(-math.pi / 2, math.pi / 2, 9)], warm, origin=(center[0] + dx, 0, center[1] + dz), segs=24))


def table(center, y):
    m = C.material("table", (0.0028, 0.0028, 0.0031, 1), 0.27, IOR=1.12)
    C.box("table", (center[0], y - 0.005, center[1] - 0.6), (1.2, 0.005, 0.9), m)


def particle_surface(name, mat, spacing, attr=None, fine=False, wall=None, smooth=0, offset=0.0002):
    voxel, radius = (0.6 * spacing, 0.85 * spacing) if fine else (0.8 * spacing, 1.05 * spacing)  # 表面化の解像度と粒子半径
    """頂点だけの mesh に粒子位置を入れると、表面に変換して描くオブジェクト。

    wall = (cx, cz, 底の高さ, 口の高さ, 底の内半径, 口の内半径) を渡すと、壁から snap 以内の頂点を壁面へ寄せる。
    壁際の粒子の位置は格子の向きに依存して 0〜2 mm ばらつき (周方向に 4 回対称の周期)、そのままだと表面に縦筋が出るため。
    offset は寄せる先の壁面からのずれ。液体を欠片より少し外に置くと、壁際で 2 つの面が重なって粒状にちらつくのを防げる。
    描画上の処理で、計算結果は変えない。
    """
    sc = bpy.context.scene
    ob = bpy.data.objects.new(name, bpy.data.meshes.new(name))
    sc.collection.objects.link(ob)
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n = ng.nodes
    inp, outp = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
    pts, vol, msh, smat = n.new("GeometryNodeMeshToPoints"), n.new("GeometryNodePointsToVolume"), n.new("GeometryNodeVolumeToMesh"), n.new("GeometryNodeSetMaterial")

    def size_mode(node, value):  # 版によって enum がプロパティか入力ソケット
        if hasattr(node, "resolution_mode"):
            node.resolution_mode = value
        else:
            node.inputs["Resolution Mode"].default_value = "Size"

    size_mode(vol, "VOXEL_SIZE")
    size_mode(msh, "VOXEL_SIZE")
    vol.inputs["Voxel Size"].default_value = voxel
    vol.inputs["Radius"].default_value = radius
    msh.inputs["Voxel Size"].default_value = voxel
    msh.inputs["Threshold"].default_value = 0.1
    smat.inputs["Material"].default_value = mat
    for a, b in ((inp, pts), (pts, vol), (vol, msh), (msh, smat)):
        ng.links.new(a.outputs[0], b.inputs[0])
    tail = smat
    if smooth:  # 表面の頂点位置を近傍と平均して、ボクセルと粒子の格子による段差をならす (回数 = smooth)
        blur, pos0, setpos = n.new("GeometryNodeBlurAttribute"), n.new("GeometryNodeInputPosition"), n.new("GeometryNodeSetPosition")
        blur.data_type = "FLOAT_VECTOR"
        blur.inputs["Iterations"].default_value = smooth
        ng.links.new(pos0.outputs[0], blur.inputs["Value"])
        ng.links.new(tail.outputs[0], setpos.inputs["Geometry"])
        ng.links.new(blur.outputs["Value"], setpos.inputs["Position"])
        tail = setpos
    if wall:
        cx, cz, floor, rim, r0, r1 = wall
        snap, move, pos = n.new("GeometryNodeSetPosition"), None, n.new("GeometryNodeInputPosition")

        def op(kind, a, b=None):
            node = n.new("ShaderNodeMath")
            node.operation = kind
            for i, v in enumerate((a, b)):
                if v is None:
                    continue
                if isinstance(v, (int, float)):
                    node.inputs[i].default_value = v
                else:
                    ng.links.new(v, node.inputs[i])
            return node.outputs[0]

        sep, comb = n.new("ShaderNodeSeparateXYZ"), n.new("ShaderNodeCombineXYZ")
        ng.links.new(pos.outputs[0], sep.inputs[0])
        dx, dy = op("SUBTRACT", sep.outputs[0], cx), op("SUBTRACT", sep.outputs[1], -cz)  # Blender の y = -シミュの z
        r = op("SQRT", op("ADD", op("MULTIPLY", dx, dx), op("MULTIPLY", dy, dy)))
        h = op("MINIMUM", op("MAXIMUM", op("DIVIDE", op("SUBTRACT", sep.outputs[2], floor), rim - floor), 0.0), 1.0)
        ri = op("ADD", r0, op("MULTIPLY", h, r1 - r0))
        near_wall = op("MULTIPLY", op("GREATER_THAN", r, op("SUBTRACT", ri, 0.0028)), op("LESS_THAN", sep.outputs[2], rim))
        k = op("ADD", 1.0, op("MULTIPLY", near_wall, op("SUBTRACT", op("DIVIDE", op("ADD", ri, offset), r), 1.0)))
        ng.links.new(op("ADD", cx, op("MULTIPLY", dx, k)), comb.inputs[0])
        ng.links.new(op("ADD", -cz, op("MULTIPLY", dy, k)), comb.inputs[1])
        ng.links.new(op("MAXIMUM", sep.outputs[2], floor - 0.0002), comb.inputs[2])
        ng.links.new(tail.outputs[0], snap.inputs["Geometry"])
        ng.links.new(comb.outputs[0], snap.inputs["Position"])
        tail = snap
    if attr:  # 表面の頂点へ、一番近い粒子の属性を写す (粒子 → ボリュームの変換で属性は消えるため)
        near, idx = n.new("GeometryNodeSampleNearest"), n.new("GeometryNodeSampleIndex")
        src, pos, store = n.new("GeometryNodeInputNamedAttribute"), n.new("GeometryNodeInputPosition"), n.new("GeometryNodeStoreNamedAttribute")
        src.data_type = idx.data_type = store.data_type = "FLOAT"
        src.inputs["Name"].default_value = store.inputs["Name"].default_value = attr
        ng.links.new(inp.outputs[0], near.inputs["Geometry"])
        ng.links.new(pos.outputs[0], near.inputs["Sample Position"])
        ng.links.new(inp.outputs[0], idx.inputs["Geometry"])
        ng.links.new(src.outputs["Attribute"], idx.inputs["Value"])
        ng.links.new(near.outputs["Index"], idx.inputs["Index"])
        ng.links.new(tail.outputs[0], store.inputs["Geometry"])
        ng.links.new(idx.outputs["Value"], store.inputs["Value"])
        tail = store
    ng.links.new(tail.outputs[0], outp.inputs[0])
    ob.modifiers.new("gn", "NODES").node_group = ng
    return ob


def ramp_material(name, attr, stops, rough=0.45, speckle=0.0, **kw):
    """頂点属性の値 (0..1) で色が変わる材質。stops = [(値, (r, g, b)), ...]。speckle > 0 は細かい粒の斑点 (描画上の模様)。"""
    m = matte(name, stops[0][1], rough, **kw)
    nt = m.node_tree
    a, ramp = nt.nodes.new("ShaderNodeAttribute"), nt.nodes.new("ShaderNodeValToRGB")
    a.attribute_name = attr
    el = ramp.color_ramp.elements
    while len(el) < len(stops):
        el.new(1.0)
    for e, (v, c) in zip(el, stops):
        e.position, e.color = v, (*c, 1)
    fac = a.outputs["Fac"]
    if speckle > 0.0:  # 溶け出した粉の粒。濃度が高いほど濃く出る
        geo, noise = nt.nodes.new("ShaderNodeNewGeometry"), nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 1400.0
        nt.links.new(geo.outputs["Position"], noise.inputs["Vector"])
        sub, mul, add = (nt.nodes.new("ShaderNodeMath") for _ in range(3))
        sub.operation, mul.operation, add.operation = "SUBTRACT", "MULTIPLY", "MULTIPLY_ADD"
        nt.links.new(noise.outputs["Fac"], sub.inputs[0])
        sub.inputs[1].default_value = 0.5
        nt.links.new(sub.outputs[0], mul.inputs[0])
        nt.links.new(a.outputs["Fac"], mul.inputs[1])
        nt.links.new(mul.outputs[0], add.inputs[0])
        add.inputs[1].default_value = speckle
        nt.links.new(a.outputs["Fac"], add.inputs[2])
        fac = add.outputs[0]
    nt.links.new(fac, ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    return m


def set_particles(ob, path, attr=None, values=None):
    v = C.to_blender(positions(path)).astype(np.float32)
    ob.data.clear_geometry()
    ob.data.vertices.add(len(v))
    ob.data.vertices.foreach_set("co", v.ravel())
    if attr:
        ob.data.attributes.new(attr, "FLOAT", "POINT").data.foreach_set("value", np.asarray(values, np.float32))
    ob.data.update()


def revolve(name, profile, mat, origin=(0, 0, 0), segs=128):
    th = np.linspace(0, 2 * math.pi, segs, endpoint=False)
    V = [(origin[0] + r * math.cos(t), origin[1] + y, origin[2] + r * math.sin(t)) for t in th for r, y in profile]
    m = len(profile)
    F = []
    for i in range(segs):
        for j in range(m - 1):
            a, b, a2, b2 = i * m + j, i * m + j + 1, (i + 1) % segs * m + j, (i + 1) % segs * m + j + 1
            F += [(a, b, b2), (a, b2, a2)]
    return C.mesh_object(name, V, F, mat)
