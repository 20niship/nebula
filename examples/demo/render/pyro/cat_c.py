"""カテゴリ C (粉塵) の背景と見た目。粉塵は発光しない散乱体。"""
import math
import random

import bmesh
import bpy
import numpy as np
from mathutils import Vector

from scene_common import *  # noqa: F401,F403

LOOK = dict(emission=0.0, flame_emission=0.0, glare=0.0, anisotropy=0.2, bounces=3)


def haze(x0, x1, height, z0, z1, density, color=(0.85, 0.87, 0.9)):
    """一様な大気の霞 (遠景の空気遠近)。シミュレーション領域の奥に置く。"""
    o = box(((x0 + x1) / 2, height / 2, (z0 + z1) / 2), (x1 - x0, height, z1 - z0), None)
    m = bpy.data.materials.new("haze")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    v = nt.nodes.new("ShaderNodeVolumePrincipled")
    v.inputs["Density"].default_value = density
    v.inputs["Color"].default_value = (*color, 1)
    v.inputs["Density Attribute"].default_value = ""
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(v.outputs[0], out.inputs["Volume"])
    o.data.materials.append(m)
    return o


# ── 共通の部品 ──
def merge_static(animated_roots=()):
    """静止している 1 点ものメッシュをマテリアルごとに 1 つへ結合する。窓や瓦礫を 1 個 1 オブジェクトのままにすると
    フレームごとの同期と BVH 構築が描画時間の大半を占めるため (見た目は変わらない)。"""
    bpy.context.view_layer.update()
    skip = set()
    for r in animated_roots:
        skip.add(r)
        skip.update(r.children_recursive)
    groups = {}
    for o in list(bpy.context.scene.collection.objects):
        if o.type != "MESH" or o in skip or o.data.users > 1 or len(o.data.materials) != 1 or o.material_slots[0].link == "OBJECT":
            continue
        groups.setdefault((o.data.materials[0], o.data.polygons[0].use_smooth if o.data.polygons else False), []).append(o)
    for (material, smooth), objs in groups.items():
        if len(objs) < 2:
            continue
        verts, faces = [], []
        for o in objs:
            n, m = len(verts), o.matrix_world.copy()
            verts.extend(m @ v.co for v in o.data.vertices)
            faces.extend([n + i for i in p.vertices] for p in o.data.polygons)
        me = bpy.data.meshes.new("merged")
        me.from_pydata(verts, [], faces)
        me.materials.append(material)
        if smooth:
            me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
        for o in objs:
            old = o.data
            bpy.data.objects.remove(o)
            bpy.data.meshes.remove(old)
        link(bpy.data.objects.new("merged", me))


def _capsule(bm, a, b, r0, r1=None):
    r1 = r0 if r1 is None else r1
    a, b = Vector(a), Vector(b)
    d = b - a
    rot = Vector((0, 0, 1)).rotation_difference(d.normalized()).to_matrix().to_4x4()
    rot.translation = (a + b) * 0.5
    bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=r0, radius2=r1, depth=d.length, matrix=rot)
    for p, r in ((a, r0), (b, r1)):
        _ball(bm, p, (r, r, r))


def _ball(bm, c, r):
    ret = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
    for v in ret["verts"]:
        v.co = Vector((v.co.x * r[0], v.co.y * r[1], v.co.z * r[2])) + Vector(c)


def _remeshed(bm, voxel, name):
    """部品を重ねた bmesh を継ぎ目のない 1 つの面にする。"""
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    o = link(bpy.data.objects.new(name, me))
    mod = o.modifiers.new("r", "REMESH")
    mod.mode, mod.voxel_size = "VOXEL", voxel
    out = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(o)
    bpy.data.meshes.remove(me)
    out.materials.clear()
    out.materials.append(mat((0.5, 0.5, 0.5)))
    out.polygons.foreach_set("use_smooth", np.ones(len(out.polygons), bool))
    return out


def _person_meshes(rng, pose):
    """背を向けて立つ人 (身長 1.75 m、前は +Y)。pose: 0 自然, 1 片手で撮影, 2 両手で撮影, 3 子供を抱く, 4 腕組み。"""
    J, P, H, K = bmesh.new(), bmesh.new(), bmesh.new(), bmesh.new()  # 上着, ズボン, 髪, 肌
    st, step = rng.uniform(0.08, 0.17), rng.uniform(-0.16, 0.16)
    lean = rng.uniform(-0.05, 0.05)
    for s in (-1, 1):
        knee = (s * (st * 0.9), s * step * 0.3 + 0.02, 0.48)
        _capsule(P, (s * st, s * step, 0.07), knee, 0.055, 0.068)
        _capsule(P, knee, (s * 0.09, 0, 0.93), 0.07, 0.092)
        _ball(P, (s * st, s * step + 0.05, 0.045), (0.065, 0.13, 0.05))
    _ball(P, (0, 0, 0.93), (0.165, 0.12, 0.12))
    belly = rng.uniform(0.9, 1.15)
    _capsule(J, (0, 0, 0.98), (lean, 0.0, 1.30), 0.155 * belly, 0.175)
    _capsule(J, (-0.14 + lean, 0, 1.40), (0.14 + lean, 0, 1.40), 0.10)
    for s in (-1, 1):
        sh = Vector((s * 0.215 + lean, 0, 1.40))
        if (pose == 1 and s > 0) or pose == 2:
            el, hand = sh + Vector((s * 0.14, 0.14, -0.04)), Vector((s * 0.09 + lean, 0.27, 1.66))
        elif pose == 3 and s < 0:
            el, hand = sh + Vector((s * 0.09, 0.02, -0.27)), Vector((-0.12, 0.22, 1.22))
        elif pose == 4:
            el, hand = sh + Vector((s * 0.09, 0.05, -0.27)), Vector((-s * 0.05, 0.2, 1.12))
        else:
            el = sh + Vector((s * rng.uniform(0.04, 0.11), rng.uniform(-0.03, 0.04), -0.29))
            hand = el + Vector((s * rng.uniform(-0.02, 0.05), rng.uniform(-0.02, 0.12), -0.27))
        _capsule(J, sh, el, 0.066, 0.05)
        _capsule(J, el, hand, 0.05, 0.036)
        _ball(K, hand, (0.035, 0.045, 0.055))
    head = Vector((lean * 1.2, 0.0, 1.62))
    _capsule(K, (lean, 0, 1.46), head, 0.05)
    _ball(K, head, (0.092, 0.105, 0.12))
    style = rng.randrange(4)
    if style == 0:  # フード
        _ball(J, head + Vector((0, -0.025, 0.015)), (0.135, 0.14, 0.15))
        _capsule(J, head + Vector((0, -0.05, -0.04)), (lean, -0.06, 1.42), 0.09, 0.12)
    else:
        _ball(H, head + Vector((0, -0.018, 0.028)), (0.108, 0.118, 0.11))
        if style == 1:  # 長い髪
            _capsule(H, head + Vector((0, -0.05, -0.02)), (lean, -0.09, 1.40), 0.085, 0.06)
        if style == 3:  # ニット帽
            _ball(H, head + Vector((0, -0.01, 0.11)), (0.075, 0.08, 0.055))
    if rng.random() < 0.3 and pose != 3:  # リュック
        _capsule(J, (lean, -0.19, 1.08), (lean, -0.2, 1.33), 0.12, 0.11)
    if pose == 3:  # 肩の上の子供
        _capsule(H, (-0.17, -0.02, 1.38), (-0.2, -0.01, 1.62), 0.1, 0.085)
        _ball(H, (-0.2, 0.0, 1.78), (0.085, 0.09, 0.095))
    return [_remeshed(b, 0.022, "human") for b in (J, P, H, K)]


def crowd(rng, spots, variants):
    """spots: (x, z, 身長, 向き, 上着の色, pose)。メッシュは数種類を使い回し、色はオブジェクトごとに割り当てる。"""
    cache = {}
    pants = [(0.008, 0.009, 0.014), (0.02, 0.025, 0.04), (0.04, 0.045, 0.05), (0.012, 0.012, 0.012), (0.07, 0.055, 0.035)]
    hairs = [(0.012, 0.008, 0.005), (0.08, 0.045, 0.02), (0.22, 0.2, 0.18), (0.005, 0.005, 0.006), (0.14, 0.02, 0.02), (0.02, 0.03, 0.08)]
    for n, (x, z, h, yaw, col, pose) in enumerate(spots):
        key = (pose, n % variants)
        if key not in cache:
            cache[key] = _person_meshes(random.Random(pose * 37 + n % variants + 5), pose)
        k = h / 1.75
        w = k * rng.uniform(0.92, 1.12)
        mats = (mat(col, 0.75, noise=0.35, noise_scale=0.12, bump=0.6), mat(rng.choice(pants), 0.85, noise=0.3, noise_scale=0.1),
                mat(rng.choice(hairs), 0.7, noise=0.4, noise_scale=0.05), mat((0.33, 0.18, 0.12), 0.7, noise=0.15, noise_scale=0.1, bump=0))
        for me, m in zip(cache[key], mats):
            if not me.vertices:
                continue
            o = link(bpy.data.objects.new("human", me))
            o.material_slots[0].link = "OBJECT"
            o.material_slots[0].material = m
            o.location, o.scale, o.rotation_euler.z = B((x, 0, z)), (w, w, k), yaw


_leaves = {}


def leafy_tree(x, z, height, width, color, rng, trunk=True):
    """小さな葉の房を幹の周りに不揃いに積んだ落葉樹。輪郭がほつれて先端が尖る。"""
    key = tuple(color)
    if key not in _leaves:
        meshes = []
        for k in range(3):
            r = random.Random(k + 11)
            bm = bmesh.new()
            for _ in range(520):
                c = Vector((r.gauss(0, 0.45), r.gauss(0, 0.45), r.gauss(0, 0.42)))
                s = 0.085
                bm.faces.new([bm.verts.new(c + Vector((r.uniform(-s, s), r.uniform(-s, s), r.uniform(-s, s)))) for _ in range(3)])
            me = bpy.data.meshes.new("spray%d" % k)
            bm.to_mesh(me)
            bm.free()
            me.materials.append(mat(color, 0.75, noise=0.45, noise_scale=0.35, bump=0))
            meshes.append(me)
        _leaves[key] = meshes
    if trunk:
        cylinder((x, 0, z), (x, height * 0.8, z), 0.09, mat((0.12, 0.10, 0.08), 0.9), r1=0.015, seg=5)
    n = int(9 + height * 1.6)
    for i in range(n):
        u = (i + rng.random()) / n
        spread = width * 0.5 * max(0.12, math.sin(math.pi * min(1.0, u * 0.85 + 0.12)) ** 0.8)
        r = max(0.35, width * 0.2 * (1.15 - 0.6 * u)) * rng.uniform(0.7, 1.3)
        o = link(bpy.data.objects.new("spray", rng.choice(_leaves[key])))
        o.location = B((x + rng.uniform(-1, 1) * spread, height * (0.12 + 0.86 * u), z + rng.uniform(-1, 1) * spread))
        o.scale = (r, r, r * rng.uniform(1.1, 1.7))
        o.rotation_euler = (rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), rng.random() * 6.28)


class CrumblingTower:
    """冷却塔の殻を破片 (面の小区画) に分け、下から潰れながら落ちる様子を解析式で動かす。
    頂の沈下量は流体側の固体 (高さ (1 - sink * u^2) 倍) に合わせる。"""

    ROWS, SEG, PR, PS = 30, 96, 3, 6  # 面の分割と、破片 1 個が持つ面の行・列数

    def __init__(self, o, color, rng):
        self.o = o
        (cx, cy, cz), (w, h, _) = o["center"], o["size"]
        self.h = h
        verts, faces, vpatch, centers = [], [], [], []

        def ring_point(row, col):
            u = row / self.ROWS
            r = w / 2 * (0.60 + 0.40 * (abs(u - 0.75) / 0.75) ** 2)
            a = col / self.SEG * 6.283185
            return (r * math.cos(a), r * math.sin(a), h * (0.06 + 0.94 * u))

        for pr in range(self.ROWS // self.PR):
            for ps in range(self.SEG // self.PS):
                pid, base = len(centers), len(verts)
                shift = (pr % 2) * (self.PS // 2)  # 割れ目が縦一直線にならないように段ごとにずらす
                for i in range(self.PR + 1):
                    for j in range(self.PS + 1):
                        verts.append(ring_point(pr * self.PR + i, ps * self.PS + j + shift))
                        vpatch.append(pid)
                for i in range(self.PR):
                    for j in range(self.PS):
                        q = base + i * (self.PS + 1) + j
                        faces.append((q, q + 1, q + self.PS + 2, q + self.PS + 1))
                centers.append(ring_point(pr * self.PR + self.PR // 2, ps * self.PS + self.PS // 2 + shift))
        self.v0 = np.array(verts, np.float32)
        self.vp = np.array(vpatch)
        self.c = np.array(centers, np.float32)
        n = len(centers)
        r = np.random.default_rng(rng.randrange(1 << 30))
        theta = np.arctan2(self.c[:, 1], self.c[:, 0])
        self.fac = 1.0 + 0.16 * np.sin(theta + r.uniform(0, 6.28)) + 0.07 * np.sin(3 * theta + r.uniform(0, 6.28))  # 片側が先に潰れる
        self.pile = r.uniform(0.2, 2.4, n)
        self.out = r.uniform(0.2, 1.0, n)
        self.axis = r.normal(size=(n, 3))
        self.axis /= np.linalg.norm(self.axis, axis=1)[:, None]
        self.spin = r.uniform(-1, 1, n)
        self.me = bpy.data.meshes.new("shell")
        self.me.from_pydata(verts, [], faces)
        self.me.materials.append(mat(color, 0.95, noise=0.2, noise_scale=h * 0.1, bump=0.1))
        self.me.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
        self.ob = link(bpy.data.objects.new("shell", self.me))
        self.ob.location = B((cx, cy - h / 2, cz))
        leg = mat((0.2, 0.19, 0.17), 0.9)
        rim = ring_point(self.ROWS, 0)[0]
        for i in range(28):
            a, b = i / 28 * 6.2832, (i + 0.5) / 28 * 6.2832
            r0, r1 = w / 2 * 1.03, w / 2 * 0.97
            cylinder((cx + r0 * math.cos(a), 0, cz + r0 * math.sin(a)), (cx + r1 * math.cos(b), h * 0.075, cz + r1 * math.sin(b)), w * 0.006, leg, seg=6)
        del rim

    def update(self, t):
        o = self.o
        u = min(1.0, max(0.0, (t - o["collapse_start"]) / o["collapse_duration"]))
        drop = o["sink"] * self.h * u * u
        y = self.c[:, 2] - drop * self.fac
        broken = y < self.pile
        need = np.maximum(self.c[:, 2] - self.pile, 0.0) / (self.fac * o["sink"] * self.h)
        tb = o["collapse_start"] + np.sqrt(np.clip(need, 0, 1)) * o["collapse_duration"]
        s = np.where(broken, np.clip((t - tb) / 0.7, 0.0, 1.0), 0.0)
        dz = np.where(broken, self.pile, y) - self.c[:, 2]
        radial = self.c[:, :2] / np.linalg.norm(self.c[:, :2], axis=1)[:, None]
        lean = math.radians(o.get("tilt", 0.0)) * u * u * 2.0
        off = np.zeros_like(self.c)
        off[:, :2] = radial * (self.out * (s * (2.0 - s) * 3.0 + 0.35 * u))[:, None]
        off[:, 2] = dz
        off[:, 0] += np.sin(lean) * np.maximum(y, 0.0)
        ang = self.spin * (0.12 * u + 1.6 * s)
        rel = self.v0 - self.c[self.vp]
        k, a = self.axis[self.vp], ang[self.vp][:, None]
        rot = rel * np.cos(a) + np.cross(k, rel) * np.sin(a) + k * (k * rel).sum(1)[:, None] * (1 - np.cos(a))  # Rodrigues
        p = (self.c + off)[self.vp] + rot
        p[:, 2] = np.maximum(p[:, 2], 0.05)
        self.me.vertices.foreach_set("co", p.astype(np.float32).ravel())
        self.me.update()


def rugeley(shot):
    world((0.78, 0.82, 0.90), (0.98, 0.99, 1.0), strength=1.3, clouds=0.7, cloud_color=(0.74, 0.77, 0.83), cloud_scale=1.8)
    sun((0.3, 0.8, 0.5), 1.0, angle=40)
    ground("grass")
    rng = random.Random(2)
    wet = mat((0.09, 0.095, 0.11), 0.08, noise=0.3, noise_scale=0.8, bump=0.05)
    box((41.0, 0.02, 80), (21, 0.04, 56), wet)
    white = mat((0.5, 0.5, 0.48), 0.4, noise=0)
    for i in range(14):
        box((31.5 + i * 0.32, 0.05, 95 - i * 3.5), (0.14, 0.02, 1.8), white, rot_y=0.09)
    box((30.6, 0.08, 80), (0.3, 0.16, 56), mat((0.3, 0.3, 0.28), 0.6))

    # 右手の樹林: 画面上の梢の高さ (frac = 横位置, top = 縦位置) をなぞる不揃いな落葉樹
    prof = [(0.40, 0.72), (0.45, 0.60), (0.50, 0.56), (0.56, 0.47), (0.63, 0.43), (0.70, 0.36), (0.74, 0.17), (0.80, 0.07), (0.88, 0.03), (1.10, 0.02)]

    def top_at(f):
        for (f0, t0), (f1, t1) in zip(prof, prof[1:]):
            if f0 <= f <= f1:
                return t0 + (t1 - t0) * (f - f0) / (f1 - f0)
        return prof[-1][1]

    greens = [(0.085, 0.15, 0.055), (0.13, 0.21, 0.075), (0.055, 0.10, 0.052), (0.105, 0.165, 0.09)]
    _leaves.clear()
    for layer, (dist, count, scale) in enumerate(((33, 30, 0.62), (37, 26, 0.86), (42, 30, 1.0), (49, 30, 0.95))):
        for i in range(count):
            f = 0.43 + 0.66 * (i + rng.random() * 1.2) / count
            x = 30 + (f - 0.5) * 1.087 * dist
            full = max(0.71 - top_at(f), 0.03) * 0.611 * dist + 1.75
            h = full * scale * rng.choice((0.72, 0.85, 0.92, 1.0, 1.0, 1.1)) * rng.uniform(0.92, 1.06)
            leafy_tree(x, 100 - dist + rng.uniform(-2.0, 2.0), h, min(1.6 + h * 0.2, 4.6), greens[rng.randrange(4)], rng)
    for i in range(520):  # 土手の下草と低木
        f = 0.41 + 0.70 * rng.random()
        d = rng.uniform(29, 36)
        leafy_tree(30 + (f - 0.5) * 1.087 * d, 100 - d, rng.uniform(0.5, 1.7), rng.uniform(1.0, 2.2), greens[rng.randrange(4)], rng, trunk=False)
    for i in range(330):  # 左奥の遠い木立
        x = rng.uniform(-70, 28) if i % 3 else rng.uniform(2, 24)
        z = rng.uniform(-30, -8) if i % 3 else rng.uniform(-6, 2)
        leafy_tree(x, z, rng.uniform(3.5, 9.0), rng.uniform(3.5, 6.0), greens[rng.randrange(4)], rng, trunk=False)

    # 群衆: 数人ずつのかたまりを不規則に置く (カメラから 9-16 m)
    cols = [(0.01, 0.022, 0.08), (0.01, 0.01, 0.013), (0.01, 0.01, 0.013), (0.022, 0.025, 0.03), (0.12, 0.012, 0.018), (0.015, 0.06, 0.24), (0.09, 0.1, 0.11), (0.035, 0.045, 0.03), (0.025, 0.16, 0.18), (0.45, 0.16, 0.22), (0.3, 0.32, 0.36)]
    spots = []
    taken = []
    for g in range(17):
        gf = 0.66 * (g + rng.random()) / 17
        gd = rng.uniform(10.0, 15.5)
        for _ in range(rng.choice((2, 3, 3, 4))):
            d = gd + rng.uniform(-0.9, 0.9)
            x = 30 + (gf - 0.5) * 1.087 * gd + rng.uniform(-0.65, 0.65)
            z = 100 - d
            if any((x - a) ** 2 + (z - b) ** 2 < 0.2 for a, b in taken):
                continue
            taken.append((x, z))
            h = rng.uniform(1.55, 1.86) if rng.random() > 0.08 else rng.uniform(1.05, 1.3)
            spots.append((x, z, h, rng.gauss(0, 0.45), rng.choice(cols), rng.choice((0, 0, 0, 0, 1, 2, 4, 4, 3))))
    spots.append((30 + 0.25 * 1.087 * 7.2, 100 - 7.2, 1.84, 0.12, (0.028, 0.035, 0.018), 1))  # 手前で撮影する男性
    spots.append((30 + 0.43 * 1.087 * 6.0, 94.0, 1.3, -0.1, (0.02, 0.05, 0.14), 0))  # 子供
    crowd(rng, spots, 4)
    phone = mat((0.008, 0.008, 0.01), 0.15, noise=0)
    for x, z, h, yaw, col, pose in spots:
        if pose in (1, 2):
            k = h / 1.75
            box((x + 0.07 * k - math.sin(yaw) * 0.28, 1.72 * k, z - 0.29 * k), (0.15 * k, 0.085 * k, 0.015), phone, rot_y=yaw)

    towers = [CrumblingTower(o, (0.34, 0.235, 0.19), rng) for o in shot["obstacles"]]

    def hook(t):
        for tw in towers:
            tw.update(t)

    pole = mat((0.16, 0.17, 0.18), 0.4, metal=0.8, noise=0)
    x = 30 - 0.33 * 1.087 * 40
    cylinder((x, 0, 60), (x, 9, 60), 0.09, pole)
    box((x + 0.3, 9.0, 60), (0.75, 0.16, 0.25), pole)
    if shot["look"].get("merge_static", 1):
        merge_static([tw.ob for tw in towers])
    hook(0.0)
    return hook


# ── hna: 高所から見下ろす更地と中国の中層住宅街 ──
def _slab_block(center, size, wall, rng, roof_dark=False, balcony=None):
    """連続窓とバルコニーの帯を持つ集合住宅。"""
    cx, cy, cz = center
    w, h, d = size
    parent = link(bpy.data.objects.new("blk", None))
    parent.location = B((cx, cy - h / 2, cz))
    objs = [box((0, h / 2, 0), (w, h, d), mat(wall, 0.85, noise=0.18, noise_scale=1.5))]
    win = mat((0.085, 0.105, 0.11), 0.3, noise=0.8, noise_scale=0.7, bump=0)
    slab = mat(tuple(min(1, c * 1.15) for c in (balcony or wall)), 0.7, noise=0.15)
    fh = 1.5
    floors = max(1, int(h / fh))
    nb = max(2, int(w / 1.3))
    for f in range(floors):
        y = f * fh
        for i in range(nb):
            if rng.random() < 0.92:
                objs.append(box((-w / 2 + (i + 0.5) * w / nb, y + 0.95, d / 2 + 0.02), (w / nb * 0.7, 0.75, 0.06), win))
        objs.append(box((0, y + 0.4, d / 2 + 0.14), (w * 0.98, 0.34, 0.28), slab))
        for i in range(max(1, int(d / 1.6))):
            nd = max(1, int(d / 1.6))
            for s in (-1, 1):
                objs.append(box((s * (w / 2 + 0.02), y + 0.95, -d / 2 + (i + 0.5) * d / nd), (0.06, 0.7, d / nd * 0.55), win))
    roof = mat((0.05, 0.05, 0.05) if roof_dark else (0.28, 0.28, 0.27), 0.9, noise=0.5, noise_scale=0.8)
    objs.append(box((0, h + 0.06, 0), (w * 1.02, 0.12, d * 1.02), roof))
    for k in range(int(w * d / 6) + 1):
        objs.append(box((rng.uniform(-w, w) * 0.4, h + 0.45, rng.uniform(-d, d) * 0.4), (rng.uniform(0.3, 1.4), rng.uniform(0.25, 0.9), rng.uniform(0.3, 1.2)), slab if k % 3 else roof))
    for o in objs:
        o.parent = parent
    return parent


def hna(shot):
    world((0.66, 0.73, 0.72), (0.88, 0.91, 0.87), strength=1.05, clouds=0.35, cloud_color=(0.94, 0.95, 0.95))
    sun((-0.7, 0.6, 0.35), 2.3, angle=18)
    ground("none")
    box((0, -0.5, 0), (900, 1.0, 900), mat((0.14, 0.065, 0.038), 0.95, noise=0.45, noise_scale=2.5, bump=0.8))
    rng = random.Random(8)
    white, cream, grey, pink, blue = (0.50, 0.52, 0.45), (0.50, 0.46, 0.34), (0.27, 0.30, 0.29), (0.42, 0.33, 0.28), (0.24, 0.35, 0.42)
    # 中景の集合住宅
    for x, z, w, h, d, c in ((-8, 2, 8, 12, 5, white), (1, 8, 7, 8, 4, white), (7, -6, 6, 14, 5, cream), (13, 3, 6.5, 9, 4.5, cream), (-3, -12, 9, 17, 5, grey),
                             (19, -14, 7, 13, 5, white), (38, -4, 7, 10, 5, blue), (41, 10, 6, 7, 5, white), (-14, 16, 7, 9, 6, pink), (34, -12, 5.5, 33, 5, white)):
        _slab_block((x, h / 2, z), (w, h, d), c, rng)
    _slab_block((9, 1.6, 6), (13, 3.2, 3), cream, rng)  # 更地の奥の低い長屋
    # 左手前の黒い屋根の低層棟
    for x, z, w, h, d in ((2.5, 27, 5, 4.2, 10), (-3, 32, 6, 5.0, 7), (6.5, 38, 6, 3.4, 5), (0, 42, 7, 4.5, 6), (-6, 22, 5, 6.0, 8), (10, 42.5, 3.5, 2.6, 4)):
        _slab_block((x, h / 2, z), (w, h, d), (0.30, 0.34, 0.32), rng, roof_dark=True)
    # 遠景の高層群と霞
    for row, z in enumerate((-30, -48, -70, -100, -140)):
        for i in range(22):
            x = -110 + i * 11 + rng.uniform(-4, 4) + row * 3
            h = rng.uniform(6, 14 + row * 4)
            if row < 2 and rng.random() < 0.18:
                h += 10
            building((x, h / 2, z + rng.uniform(-6, 6)), (rng.uniform(4, 8), h, rng.uniform(4, 6)), color=rng.choice([white, cream, grey, pink]), floors=int(h / 2), seed=row * 100 + i)
    if shot["look"].get("haze", 1):  # 湿った大気の霞。遠いほど白緑に溶ける
        haze(-220, 260, 70, -220, -34, 0.010, (0.80, 0.86, 0.82))
        haze(-150, 180, 45, -33, -9, 0.009, (0.80, 0.86, 0.82))
    # 中央奥の青いガラスの高層棟と赤い縦看板
    glass = mat((0.035, 0.075, 0.095), 0.2, metal=0.4, noise=0.5, noise_scale=0.6, bump=0)
    rib = mat((0.35, 0.4, 0.4), 0.6)
    box((11.0, 22, -36), (8.0, 44, 6), glass)
    for i in range(30):
        box((11.0, 1.4 * i, -32.9), (8.1, 0.12, 0.15), rib)
    for x in (7.0, 11.0, 15.0):
        box((x, 22, -32.85), (0.25, 44, 0.2), rib)
    box((14.2, 34, -32.6), (1.4, 14, 0.2), mat((0.35, 0.02, 0.015), 0.6))
    for i in range(8):
        box((14.2, 28.5 + i * 1.55, -32.45), (0.8, 0.8, 0.05), mat((0.75, 0.55, 0.12), 0.6))
    for x0, z0, n in ((-12, 10, 40), (0, -3, 24), (33, 2, 30), (-16, 30, 40)):  # 街路樹の塊
        for i in range(n):
            tree((x0 + rng.uniform(-6, 6), 0, z0 + rng.uniform(-3, 3)), rng.uniform(1.2, 3.0), color=(0.055, 0.105, 0.035), seed=i, trunk=False)
    for i in range(70):
        x = rng.uniform(-25, 55)
        tree((x, 0, rng.uniform(-24, -8) if i % 2 else rng.uniform(-2, 8) if x < 8 or x > 34 else -18), rng.uniform(1.5, 3.5), seed=i)
    # 更地の瓦礫と盛り土
    rubble = [mat(c, 0.95, noise=0.4, noise_scale=0.5) for c in ((0.19, 0.09, 0.05), (0.27, 0.15, 0.09), (0.22, 0.20, 0.18), (0.10, 0.06, 0.04))]
    for i in range(2600):
        x, z = rng.uniform(6, 40), rng.uniform(8, 44)
        s = 0.1 + 0.55 * rng.random() ** 4
        box((x, s * 0.2, z), (s * rng.uniform(0.6, 2.0), s * 0.5, s), rubble[i % 4], rot_y=rng.uniform(0, 3.14))
    for x, z, r in ((33, 24, 5.0), (37, 17, 4.0), (30, 30, 2.5), (9, 16, 2.0)):
        sphere((x, -r * 0.55, z), r, rubble[1], scale=(1.3, 1.0, 1.0), rough=0.12, seed=int(r * 10))
    heap = sphere((22, 0, 16), 5.5, rubble[2], scale=(1.0, 0.55, 0.9), rough=0.22, seed=4)

    # 解体される高層棟: 白い躯体 + 黄色い庇の帯。下階ほど解体が進み骨組みが見える
    o = shot["obstacles"][0]
    cx, cz = o["center"][0], o["center"][2]
    w, h, d = o["size"]
    root = link(bpy.data.objects.new("target", None))
    root.location = B((cx, 0, cz))
    objs = []
    body = mat((0.56, 0.55, 0.44), 0.85, noise=0.35, noise_scale=0.9)
    dark = mat((0.05, 0.045, 0.04), 0.9, noise=0.6, noise_scale=0.7)
    yellow = mat((0.60, 0.46, 0.16), 0.7, noise=0.35, noise_scale=0.6)
    win = mat((0.04, 0.05, 0.06), 0.2, noise=0.6, noise_scale=0.8, bump=0)
    objs.append(box((0, h / 2, -0.6), (w * 0.86, h, d * 0.8), body))
    for side in (-1, 1):  # 左右の張り出し (階段室と住戸)
        objs.append(box((side * w * 0.39, h / 2 + 1.0, 0.2), (w * 0.22, h + 2.0, d * 0.95), body))
    nf = int(h / 1.55)
    for f in range(nf):
        y = f * 1.55
        low = f < 4
        objs.append(box((0, y + 0.75, d / 2 - 0.9), (w * 0.56, 1.3, 0.2), dark))
        objs.append(box((0, y + 1.5, d / 2 - 0.35), (w * 0.62, 0.22, 1.3), yellow if not low else body))
        if not low:
            objs.append(box((0, y + 1.32, d / 2 + 0.28), (w * 0.62, 0.42, 0.08), yellow))
        for i in range(5):
            objs.append(box((-w * 0.25 + i * w * 0.125, y + 0.75, d / 2 - 0.15), (0.16, 1.5, 0.16), body))
        for side in (-1, 1):
            objs.append(box((side * w * 0.39, y + 0.85, d * 0.475 + 0.3), (w * 0.13, 0.8, 0.08), dark if low else win))
            for i in range(3):
                objs.append(box((side * (w / 2 + 0.02), y + 0.85, -d * 0.3 + i * d * 0.3), (0.08, 0.75, d * 0.17), dark if low or rng.random() < 0.3 else win))
        if 3 <= f <= 11 or low:  # 内壁を抜かれた開口と折れた床版
            for _ in range(5 if low else 3):
                xx = -w * 0.5 + rng.uniform(0, w * 0.24) if not low else rng.uniform(-w * 0.5, w * 0.5)
                objs.append(box((xx, y + rng.uniform(0.3, 1.0), d * 0.475 + 0.28), (rng.uniform(0.3, 1.3), rng.uniform(0.5, 1.3), 0.14), dark))
                slab = box((xx + rng.uniform(-0.4, 0.4), y + rng.uniform(0.0, 0.3), d * 0.475 + 0.45), (rng.uniform(0.5, 1.4), 0.12, 0.6), body)
                slab.rotation_euler = (rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), 0)
                objs.append(slab)
    objs.append(box((w * 0.1, h + 1.2, -0.5), (w * 0.4, 2.4, d * 0.4), body))
    for ob in objs:
        ob.parent = root
    root.rotation_euler.z = math.radians(19)  # 参考と同じく斜めに見せる (左の側面が見える)
    if shot["look"].get("merge_static", 1):
        merge_static([root, heap])

    def hook(t):
        u = min(1.0, max(0.0, (t - o["collapse_start"]) / o["collapse_duration"]))
        u2 = u * u
        # 一体で落下しながら傾く (下から潰れた分は地面の下へ消える)
        root.location = B((cx - 1.2 * u2, -h * o["sink"] * u2, cz))
        root.rotation_euler.y = -math.radians(o["tilt"]) * u2
        heap.scale.z = 0.05 + 0.6 * u
        heap.location = B((cx, -0.3, cz))

    return hook


# ── phoenix: 夕日の住宅地と迫る砂塵の壁 ──
def _altocumulus_world():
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
    for scale, lo, hi, mscale, mlo, col in ((55.0, 0.50, 0.62, 5.0, 0.44, (0.72, 0.60, 0.50, 1)), (9.0, 0.45, 0.75, 3.0, 0.46, (0.55, 0.46, 0.40, 1)), (4.0, 0.46, 0.70, 2.0, 0.42, (0.36, 0.30, 0.27, 1))):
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


def haboob(shot):
    _altocumulus_world()
    sun((0.78, 0.30, 0.55), 8.0, color=(1.0, 0.70, 0.48), angle=2.0)
    if shot["look"].get("haze", 1):
        haze(-260, -6, 70, -200, 40, 0.012, (0.80, 0.50, 0.30))
    ground("none")
    box((42, -0.5, 0), (3000, 1.0, 3000), mat((0.022, 0.013, 0.009), 0.95, noise=0.4, noise_scale=4.0))
    if shot["look"].get("haze", 1):
        haze(-600, 700, 26, -600, -40, 0.004, (0.90, 0.68, 0.48))
    rng = random.Random(5)
    walls = [mat(c, 0.9, noise=0.25, noise_scale=1.0) for c in ((0.040, 0.022, 0.015), (0.070, 0.042, 0.028), (0.022, 0.017, 0.016), (0.10, 0.075, 0.055))]
    red = mat((0.070, 0.012, 0.007), 0.8, noise=0.4, noise_scale=0.5)
    flat = mat((0.22, 0.18, 0.15), 0.8, noise=0.3, noise_scale=1.5)
    dark = mat((0.012, 0.01, 0.01), 0.5, noise=0)

    def house(x, z, w, h, d, tile):
        box((x, h / 2, z), (w, h, d), walls[rng.randrange(4)])
        if tile:  # 寄棟の瓦屋根
            o = cylinder((x, h, z), (x, h + h * 0.4, z), max(w, d) * 0.72, red, r1=max(w, d) * 0.18, seg=4, smooth=False)
            o.rotation_mode = "XYZ"
            o.rotation_euler = (0, 0, math.pi / 4)
        else:
            box((x, h + 0.12, z), (w * 1.05, 0.25, d * 1.05), flat if rng.random() < 0.5 else walls[2])
            for k in range(3):
                box((x + rng.uniform(-w, w) * 0.35, h + 0.45, z + rng.uniform(-d, d) * 0.35), (0.5, 0.4, 0.5), walls[rng.randrange(4)])
        for i in range(int(w / 0.9)):
            box((x - w / 2 + 0.6 + i * 0.9, h * 0.55, z + d / 2 + 0.03), (0.4, 0.5, 0.05), dark)

    for i in range(650):  # 地平まで続く市街
        z = rng.uniform(-30, 72)
        x = rng.uniform(-30, 114)
        house(x, z, rng.uniform(1.8, 4.5), rng.uniform(0.8, 2.2) * (1.8 if rng.random() < 0.06 else 1.0), rng.uniform(1.6, 3.5), rng.random() < 0.2)
    for i in range(900):
        x, z = rng.uniform(-30, 114), rng.uniform(-30, 76)
        tree((x, 0, z), rng.uniform(1.2, 3.4), color=(0.012, 0.014, 0.006), seed=i, trunk=False)
    # 手前の屋根と大きな樹木
    for x, z, w, h, d, t in ((33.5, 72, 4.5, 3.6, 4, True), (29, 66, 4, 3.0, 4, True), (37, 62, 3.5, 2.6, 3, True), (51, 70, 9, 3.0, 4.5, False), (55, 62, 7, 3.4, 4, False), (45, 76, 4, 2.0, 3, False), (58, 76, 5, 2.6, 4, False)):
        house(x, z, w, h, d, t)
    for x, z, h in ((38.5, 74, 7.9), (40.6, 73, 7.2), (36.4, 71, 6.4), (39.5, 76, 6.0), (41.8, 75, 5.6), (35.0, 74, 4.8), (45, 68, 4.5), (47, 78, 3.0), (31, 77, 3.6), (43, 80, 2.6)):
        for k in range(3):
            tree((x + rng.uniform(-0.9, 0.9), -k * 0.7, z + rng.uniform(-1, 1)), h, width=h * 0.55, color=(0.016, 0.016, 0.005), seed=int(x * 3) + k, trunk=False)
    # 遠くの岩山 (砂塵に飲み込まれる)
    for x, r, hh in ((63, 5.0, 4.8), (67, 3.6, 3.0), (59.5, 3.0, 2.3)):
        sphere((x, 0, 30), r, walls[2], scale=(1.0, hh / r, 0.8), rough=0.12, seed=int(x))
    if shot["look"].get("merge_static", 1):
        merge_static()
    if not shot["look"].get("prefront_haze", 1):
        return None
    # 前線より先に漂う砂塵。シミュレーションには含めず、時間とともに濃くする描画上の演出 (look の prefront_haze=0 で切れる)
    front = haze(-30, 114, 46, 34, 62, 0.001, (0.97, 0.78, 0.60))
    socket = front.data.materials[0].node_tree.nodes["Principled Volume"].inputs["Density"]

    def hook(t):
        u = min(1.0, max(0.0, (t - 2.0) / 5.5))
        socket.default_value = 0.002 + 0.026 * u * u

    return hook


SHOTS = {
    "rugeley-cooling-towers-dust": {"scene": rugeley, "look": dict(density_scale=0.8, albedo=(0.97, 0.90, 0.87), density_cut=0.02, bounces=6, debris_color=(0.18, 0.15, 0.13))},
    "hna-building-implosion-dust": {"scene": hna, "look": dict(density_scale=3.2, albedo=(0.95, 0.87, 0.76), density_cut=0.12, bounces=2, anisotropy=0.25, debris_color=(0.16, 0.13, 0.10))},
    "phoenix-haboob-duststorm": {"scene": haboob, "look": dict(density_scale=0.11, albedo=(0.99, 0.85, 0.72), anisotropy=0.1, bounces=4, look="AgX - Medium High Contrast", exposure=0.25)},
}
