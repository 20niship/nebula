"""demo_cookie_crush の出力を Blender (Eevee) で軽くマット描画する。物理の確認用。

粒子はジオメトリノードの Points to Volume -> Volume to Mesh で表面にする (追加の Python パッケージは不要)。
usage: blender -b -P render_cookie_crush.py -- <sim dir> <out dir> [frame ...]   (frame 省略時は全フレーム)
"""
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(__file__))
import common as C  # noqa: E402

src, out, *frames = sys.argv[sys.argv.index("--") + 1 :]

# demo_cookie_crush.cpp と同じ寸法 [m]
CX, CZ, FLOOR, R = 0.08, 0.08, 0.02, 0.062
CY, RIM, HEAD_R, SHAFT_R, SHAFT_L = FLOOR + 0.7 * R, FLOOR + 0.052, 0.015, 0.009, 0.09
spacing = float(open(f"{src}/spacing.txt").read())
VOXEL, RADIUS = 0.8 * spacing, 1.05 * spacing  # 表面化の解像度と粒子半径


def positions(path):
    """.nbp の位置だけを読む (render/nbp.py は scipy を使うので、ここでは依存しない)。"""
    with open(path, "rb") as f:
        head = f.read(36)
        assert head[:4] == b"NBP1", path
        n = int(np.frombuffer(head, np.uint32, 1, 4)[0])
        lo, hi = np.frombuffer(head, np.float32, 3, 8), np.frombuffer(head, np.float32, 3, 20)
        q = np.frombuffer(f.read(n * 6), np.uint16).reshape(n, 3)
    return lo + q.astype(np.float32) * ((hi - lo) / 65535.0)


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

C.camera(C.sim_to_blender((CX, 0.175, CZ + 0.23)), C.sim_to_blender((CX, 0.04, CZ)), lens=70)
for direction, energy in (((-1, 1.5, 1), 3.0), ((1.2, 0.5, -0.5), 1.0)):
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy, sun.data.angle = energy, math.radians(20)
    sun.rotation_euler = (-Vector(C.sim_to_blender(direction))).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(sun)


def matte(name, color, alpha=1.0):
    m = C.material(name, (*color, 1), 0.9, Alpha=alpha)
    if alpha < 1.0:
        m.surface_render_method = "BLENDED"
    return m


C.box("table", (CX, -0.006, CZ), (2, 0.005, 2), matte("table", (0.02, 0.02, 0.022)))


def particle_surface(name, mat):
    """頂点だけの mesh に粒子位置を入れると、表面に変換して描くオブジェクト。"""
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
    vol.inputs["Voxel Size"].default_value = VOXEL
    vol.inputs["Radius"].default_value = RADIUS
    msh.inputs["Voxel Size"].default_value = VOXEL
    msh.inputs["Threshold"].default_value = 0.1
    smat.inputs["Material"].default_value = mat
    for a, b in ((inp, pts), (pts, vol), (vol, msh), (msh, smat), (smat, outp)):
        ng.links.new(a.outputs[0], b.inputs[0])
    ob.modifiers.new("gn", "NODES").node_group = ng
    return ob


surfaces = {k: particle_surface(k, matte(k, c)) for k, c in (("biscuit", (0.45, 0.22, 0.07)), ("cream", (0.75, 0.68, 0.5)))}


def revolve(name, profile, mat, origin=(CX, 0, CZ), segs=96):
    th = np.linspace(0, 2 * math.pi, segs, endpoint=False)
    V = [(origin[0] + r * math.cos(t), origin[1] + y, origin[2] + r * math.sin(t)) for t in th for r, y in profile]
    m = len(profile)
    F = []
    for i in range(segs):
        for j in range(m - 1):
            a, b, a2, b2 = i * m + j, i * m + j + 1, (i + 1) % segs * m + j, (i + 1) % segs * m + j + 1
            F += [(a, b, b2), (a, b2, a2)]
    return C.mesh_object(name, V, F, mat)


# 器は手前が中身を隠さないように薄い半透明
t0 = math.asin((FLOOR - CY) / R)
revolve("bowl", [(0, FLOOR)] + [(R * math.cos(t), CY + R * math.sin(t)) for t in np.linspace(t0, 0, 24)] + [(R, RIM)], matte("bowl", (0.6, 0.75, 0.85), 0.12))

steel = matte("pestle", (0.35, 0.4, 0.45))
pestle = bpy.data.objects.new("pestle", None)
sc.collection.objects.link(pestle)
for i, prof in enumerate(
    (
        [(HEAD_R * math.cos(t), HEAD_R * math.sin(t)) for t in np.linspace(-math.pi / 2, math.pi / 2, 24)],
        [(SHAFT_R, HEAD_R * 0.6), (SHAFT_R, HEAD_R + SHAFT_L), (0, HEAD_R + SHAFT_L + 0.008)],
    )
):
    revolve(f"pestle{i}", prof, steel, origin=(0, 0, 0)).parent = pestle

poses = {int(l.split()[0]): np.array(l.split()[1:], float) for l in open(f"{src}/pestle.txt")}
os.makedirs(out, exist_ok=True)
for f in map(int, frames or sorted(poses)):
    for k, ob in surfaces.items():
        v = C.to_blender(positions(f"{src}/{k}_{f:05d}.nbp"))
        me = ob.data
        me.clear_geometry()
        me.vertices.add(len(v))
        me.vertices.foreach_set("co", v.astype(np.float32).ravel())
        me.update()
    h, axis = poses[f][:3], poses[f][3:]
    pestle.location = C.sim_to_blender(h)
    pestle.rotation_mode = "QUATERNION"
    pestle.rotation_quaternion = Vector(C.sim_to_blender(axis)).to_track_quat("Z", "Y")
    C.render_still(os.path.abspath(f"{out}/frame_{f:05d}.png"))
    print("rendered", f, flush=True)
