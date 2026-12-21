"""クッキーラテのデモ描画 (render_cookie_*.py) で共通の、Eevee 軽量マット描画の部品。"""
import math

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
    """Eevee の軽いマット描画シーン。"""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    for engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):  # 版で名前が違う
        try:
            sc.render.engine = engine
            break
        except TypeError:
            pass
    sc.render.resolution_x, sc.render.resolution_y = 960, 540
    sc.eevee.taa_render_samples = 16
    sc.world = bpy.data.worlds.new("w")
    sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.05, 0.055, 0.065, 1)

    for direction, energy in (((-1, 1.5, 1), 3.0), ((1.2, 0.5, -0.5), 1.0)):
        sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
        sun.data.energy, sun.data.angle = energy, math.radians(20)
        sun.rotation_euler = (-Vector(C.sim_to_blender(direction))).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(sun)
    return sc


def matte(name, color, alpha=1.0):
    m = C.material(name, (*color, 1), 0.9, Alpha=alpha)
    if alpha < 1.0:
        m.surface_render_method = "BLENDED"
    return m


def particle_surface(name, mat, spacing, attr=None, fine=False):
    voxel, radius = (0.6 * spacing, 0.85 * spacing) if fine else (0.8 * spacing, 1.05 * spacing)  # 表面化の解像度と粒子半径
    """頂点だけの mesh に粒子位置を入れると、表面に変換して描くオブジェクト。"""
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
        ng.links.new(smat.outputs[0], store.inputs["Geometry"])
        ng.links.new(idx.outputs["Value"], store.inputs["Value"])
        tail = store
    ng.links.new(tail.outputs[0], outp.inputs[0])
    ob.modifiers.new("gn", "NODES").node_group = ng
    return ob


def ramp_material(name, attr, stops):
    """頂点属性の値 (0..1) で色が変わるマット。stops = [(値, (r, g, b)), ...]"""
    m = matte(name, stops[0][1])
    nt = m.node_tree
    a, ramp = nt.nodes.new("ShaderNodeAttribute"), nt.nodes.new("ShaderNodeValToRGB")
    a.attribute_name = attr
    el = ramp.color_ramp.elements
    while len(el) < len(stops):
        el.new(1.0)
    for e, (v, c) in zip(el, stops):
        e.position, e.color = v, (*c, 1)
    nt.links.new(a.outputs["Fac"], ramp.inputs["Fac"])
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


def revolve(name, profile, mat, origin=(0, 0, 0), segs=96):
    th = np.linspace(0, 2 * math.pi, segs, endpoint=False)
    V = [(origin[0] + r * math.cos(t), origin[1] + y, origin[2] + r * math.sin(t)) for t in th for r, y in profile]
    m = len(profile)
    F = []
    for i in range(segs):
        for j in range(m - 1):
            a, b, a2, b2 = i * m + j, i * m + j + 1, (i + 1) % segs * m + j, (i + 1) % segs * m + j + 1
            F += [(a, b, b2), (a, b2, a2)]
    return C.mesh_object(name, V, F, mat)
