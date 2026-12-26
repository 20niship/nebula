"""カテゴリ C (粉塵) の背景と見た目。粉塵は発光しない散乱体。"""
import math
import random

import bmesh
import bpy
import numpy as np
from mathutils import Vector

from scene_common import *  # noqa: F401,F403

LOOK = dict(emission=0.0, flame_emission=0.0, glare=0.0, anisotropy=0.2, bounces=3)


def haze(x0, x1, y0, y1, height, density, color=(0.85, 0.87, 0.9)):
    """一様な大気の霞 (遠景の空気遠近)。シミュレーション領域の奥に置く。"""
    o = box(((x0 + x1) / 2, (y0 + y1) / 2, height / 2), (x1 - x0, y1 - y0, height), None)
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
def merge_static(animated_roots=(), rigid_parents=()):
    """静止している 1 点ものメッシュをマテリアルごとに 1 つへ結合する。窓や瓦礫を 1 個 1 オブジェクトのままにすると
    フレームごとの同期と BVH 構築が描画時間の大半を占めるため (見た目は変わらない)。
    rigid_parents の直接の子は、親の座標系のまま親ごとに結合する (剛体として一緒に動く部品)。"""
    bpy.context.view_layer.update()
    skip = set()
    for r in animated_roots:
        skip.add(r)
        skip.update(r.children_recursive)
    for r in rigid_parents:
        skip.difference_update(r.children)
    groups = {}
    for o in list(bpy.context.scene.collection.objects):
        if o.type != "MESH" or o in skip or o.data.users > 1 or len(o.data.materials) != 1 or o.material_slots[0].link == "OBJECT":
            continue
        parent = o.parent if o.parent in rigid_parents else None
        groups.setdefault((o.data.materials[0], o.data.polygons[0].use_smooth if o.data.polygons else False, parent), []).append(o)
    for (material, smooth, parent), objs in groups.items():
        if len(objs) < 2:
            continue
        verts, faces = [], []
        for o in objs:
            n, m = len(verts), (o.matrix_basis if parent else o.matrix_world).copy()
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
        link(bpy.data.objects.new("merged", me)).parent = parent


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
    """spots: (x, y, 身長, 向き, 上着の色, pose)。メッシュは数種類を使い回し、色はオブジェクトごとに割り当てる。"""
    cache = {}
    pants = [(0.008, 0.009, 0.014), (0.02, 0.025, 0.04), (0.04, 0.045, 0.05), (0.012, 0.012, 0.012), (0.07, 0.055, 0.035)]
    hairs = [(0.012, 0.008, 0.005), (0.08, 0.045, 0.02), (0.22, 0.2, 0.18), (0.005, 0.005, 0.006), (0.14, 0.02, 0.02), (0.02, 0.03, 0.08)]
    for n, (x, y, h, yaw, col, pose) in enumerate(spots):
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
            o.location, o.scale, o.rotation_euler.z = (x, y, 0), (w, w, k), yaw


_leaves = {}


def leafy_tree(x, y, height, width, color, rng, trunk=True):
    """小さな葉の房を幹の周りに不揃いに積んだ落葉樹。輪郭がほつれて先端が尖る。"""
    key = tuple(color)
    if key not in _leaves:
        meshes = []
        for k in range(3):
            r = random.Random(k + 11)
            bm = bmesh.new()
            for _ in range(520):
                c = Vector((r.gauss(0, 0.45), r.gauss(0, 0.45), r.gauss(0, 0.42)))
                s = 0.105
                bm.faces.new([bm.verts.new(c + Vector((r.uniform(-s, s), r.uniform(-s, s), r.uniform(-s, s)))) for _ in range(3)])
            me = bpy.data.meshes.new("spray%d" % k)
            bm.to_mesh(me)
            bm.free()
            me.materials.append(mat(color, 0.75, noise=0.45, noise_scale=0.35, bump=0))
            meshes.append(me)
        _leaves[key] = meshes
    if trunk:
        cylinder((x, y, 0), (x, y, height * 0.8), 0.09, mat((0.12, 0.10, 0.08), 0.9), r1=0.015, seg=5)
    n = int(9 + height * 1.6)
    for i in range(n):
        u = (i + rng.random()) / n
        spread = width * 0.5 * max(0.12, math.sin(math.pi * min(1.0, u * 0.85 + 0.12)) ** 0.8)
        r = max(0.35, width * 0.2 * (1.15 - 0.6 * u)) * rng.uniform(0.7, 1.3)
        o = link(bpy.data.objects.new("spray", rng.choice(_leaves[key])))
        o.location = (x + rng.uniform(-1, 1) * spread, y - rng.uniform(-1, 1) * spread, height * (0.12 + 0.86 * u))
        o.scale = (r, r, r * rng.uniform(1.1, 1.7))
        o.rotation_euler = (rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), rng.random() * 6.28)


class CrumblingTower:
    """冷却塔の殻。崩れるまでは 1 枚の殻として座屈・傾斜しながら沈み、地面に達した所から不定形の破片に割れる。
    頂の沈下量は流体側の固体 (高さ (1 - sink * u^2) 倍) に合わせる。"""

    ROWS, SEG, PIECES = 36, 96, 70  # 面の分割と破片の数

    def __init__(self, o, color, rng):
        self.o = o
        (cx, cy, cz), (w, _, h) = o["center"], o["size"]
        self.h = h
        r = np.random.default_rng(rng.randrange(1 << 30))
        rows, seg = self.ROWS, self.SEG
        # 格子点を面内でずらしてから三角形にする (割れ目が格子状に見えないように)
        jr, jc = r.uniform(-0.28, 0.28, (rows + 1, seg)), r.uniform(-0.28, 0.28, (rows + 1, seg))
        jr[0] = jr[-1] = 0
        u = (np.arange(rows + 1)[:, None] + jr) / rows
        a = (np.arange(seg)[None, :] + jc) / seg * 2 * np.pi
        rad = w / 2 * (0.60 + 0.40 * (np.abs(u - 0.75) / 0.75) ** 2)
        grid = np.stack([rad * np.cos(a), rad * np.sin(a), h * (0.06 + 0.94 * u)], -1).reshape(-1, 3).astype(np.float32)
        tris = []
        for i in range(rows):
            for j in range(seg):
                q = (i * seg + j, i * seg + (j + 1) % seg, (i + 1) * seg + (j + 1) % seg, (i + 1) * seg + j)
                tris += [q[:3], (q[0], q[2], q[3])] if r.random() < 0.5 else [(q[0], q[1], q[3]), q[1:]]
        tris = np.array(tris)
        # 不定形の破片: 下ほど細かい母点への最近傍割り当て (母点ごとに縦横の伸びを変え、境界を乱す)
        sa = r.uniform(0, 2 * np.pi, self.PIECES)
        sz = h * (0.06 + 0.94 * r.uniform(0, 1, self.PIECES) ** 1.3)
        stretch = r.uniform(0.6, 1.7, self.PIECES)
        ctr = grid[tris].mean(1)
        ca = np.arctan2(ctr[:, 1], ctr[:, 0]) + r.normal(0, 0.05, len(tris))
        cz_ = ctr[:, 2] + r.normal(0, h * 0.012, len(tris))
        da = np.angle(np.exp(1j * (ca[:, None] - sa[None, :]))) * w * 0.33
        pid = np.argmin((da * stretch) ** 2 + ((cz_[:, None] - sz[None, :]) / stretch) ** 2, axis=1)
        _, pid = np.unique(pid, return_inverse=True)
        key, inv = np.unique((pid[:, None] * len(grid) + tris).ravel(), return_inverse=True)  # 破片ごとに頂点を複製
        self.vp = key // len(grid)
        self.v0 = grid[key % len(grid)]
        faces = inv.reshape(-1, 3)
        n = int(pid.max()) + 1
        self.c = np.zeros((n, 3), np.float32)
        np.add.at(self.c, self.vp, self.v0)
        self.c /= np.bincount(self.vp)[:, None]
        self.phase = r.uniform(0, 6.28, 3)
        self.pile = r.uniform(0.2, 2.4, n).astype(np.float32)
        self.out = r.uniform(0.2, 1.0, n)
        self.axis = r.normal(size=(n, 3))
        self.axis /= np.linalg.norm(self.axis, axis=1)[:, None]
        self.spin = r.uniform(-1, 1, n)
        self.me = bpy.data.meshes.new("shell")
        self.me.from_pydata(self.v0.tolist(), [], faces.tolist())
        self.me.materials.append(mat(color, 0.95, noise=0.14, noise_scale=h * 0.1, bump=0.08))
        self.me.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
        self.ob = link(bpy.data.objects.new("shell", self.me))
        self.ob.location = (cx, cy, cz - h / 2)
        leg = mat((0.2, 0.19, 0.17), 0.9)
        rim = w / 2 * (0.60 + 0.40 * (0.75 / 0.75) ** 2)
        for i in range(28):
            a0, a1 = i / 28 * 6.2832, (i + 0.5) / 28 * 6.2832
            r0, r1 = rim * 1.03, rim * 0.97
            cylinder((cx + r0 * math.cos(a0), cy - r0 * math.sin(a0), 0), (cx + r1 * math.cos(a1), cy - r1 * math.sin(a1), h * 0.075), w * 0.006, leg, seg=6)

    def _shell(self, p, u):
        """割れる前の殻の連続な変形: 片側が先に沈み、腰の高さでくびれて折れ、頂が傾く。"""
        o, h = self.o, self.h
        th = np.arctan2(p[:, 1], p[:, 0])
        z0 = p[:, 2]
        fac = 1.0 + 0.16 * np.sin(th + self.phase[0]) + 0.07 * np.sin(3 * th + self.phase[1])
        side = np.cos(th - self.phase[2])
        v = z0 / h
        z = z0 - o["sink"] * h * u * u * fac - u * h * 0.07 * (1 + side) * v
        pinch = 1.0 - min(1.0, 2.2 * u) * np.exp(-((v - 0.42) / 0.14) ** 2) * (0.22 + 0.2 * side) + 0.07 * u * np.sin(4 * th + 9 * v + self.phase[0])
        radial = p[:, :2] / np.linalg.norm(p[:, :2], axis=1)[:, None]
        q = np.empty_like(p)
        q[:, :2] = p[:, :2] * pinch[:, None] + radial * 0.3 * u
        q[:, 0] += np.sin(math.radians(o.get("tilt", 0.0)) * min(1.0, 2.0 * u) * 2.0) * np.maximum(z, 0.0)
        q[:, 2] = z
        return q

    def update(self, t):
        o = self.o
        u = min(1.0, max(0.0, (t - o["collapse_start"]) / o["collapse_duration"]))
        c = self._shell(self.c, u)
        broken = (c[:, 2] < self.pile) & (u > 0)
        fac = o["sink"] * self.h
        tb = o["collapse_start"] + np.sqrt(np.clip((self.c[:, 2] - self.pile) / fac, 0, 1)) * o["collapse_duration"]
        s = np.where(broken, np.clip((t - tb) / 0.7, 0.0, 1.0), 0.0)
        radial = self.c[:, :2] / np.linalg.norm(self.c[:, :2], axis=1)[:, None]
        c[:, :2] += radial * (self.out * s * (2.0 - s) * 3.0)[:, None]
        c[:, 2] = np.where(broken, self.pile, c[:, 2])
        ang = self.spin * 1.6 * s
        rel = self.v0 - self.c[self.vp]
        k, a = self.axis[self.vp], ang[self.vp][:, None]
        rot = rel * np.cos(a) + np.cross(k, rel) * np.sin(a) + k * (k * rel).sum(1)[:, None] * (1 - np.cos(a))  # Rodrigues
        mix = np.clip(s * 3.0, 0.0, 1.0)[self.vp][:, None]
        p = self._shell(self.v0, u) * (1 - mix) + (c[self.vp] + rot) * mix
        p[:, 2] = np.maximum(p[:, 2], 0.05)
        self.me.vertices.foreach_set("co", p.astype(np.float32).ravel())
        self.me.update()


def rugeley(shot):
    world((0.78, 0.82, 0.90), (0.98, 0.99, 1.0), strength=1.5, clouds=0.7, cloud_color=(0.74, 0.77, 0.83), cloud_scale=1.8)
    sun((0.3, -0.5, 0.8), 1.0, angle=40)
    # 雨で濡れた暗い草地
    box((0, 60, -0.5), (900, 900, 1.0), mat((0.022, 0.038, 0.014), 0.85, noise=0.55, noise_scale=1.4, bump=0.8))
    rng = random.Random(2)
    wet = mat((0.09, 0.095, 0.11), 0.08, noise=0.3, noise_scale=0.8, bump=0.05)
    box((41.0, -20, 0.02), (21, 56, 0.04), wet)
    white = mat((0.5, 0.5, 0.48), 0.4, noise=0)
    for i in range(14):
        box((31.5 + i * 0.32, -35 + i * 3.5, 0.05), (0.14, 1.8, 0.02), white, yaw=0.09)
    box((30.6, -20, 0.08), (0.3, 56, 0.16), mat((0.3, 0.3, 0.28), 0.6))

    # 右手の樹林: 画面上の梢の高さ (frac = 横位置, top = 縦位置) をなぞる不揃いな落葉樹
    prof = [(0.40, 0.72), (0.45, 0.60), (0.50, 0.56), (0.56, 0.47), (0.63, 0.43), (0.70, 0.36), (0.74, 0.17), (0.80, 0.07), (0.88, 0.03), (1.10, 0.02)]

    def top_at(f):
        for (f0, t0), (f1, t1) in zip(prof, prof[1:]):
            if f0 <= f <= f1:
                return t0 + (t1 - t0) * (f - f0) / (f1 - f0)
        return prof[-1][1]

    greens = [(0.055, 0.10, 0.038), (0.082, 0.14, 0.05), (0.034, 0.066, 0.034), (0.066, 0.108, 0.058)]
    _leaves.clear()
    for layer, (dist, count, scale) in enumerate(((33, 30, 0.62), (37, 26, 0.86), (42, 30, 1.0), (49, 30, 0.95))):
        for i in range(count):
            f = 0.43 + 0.66 * (i + rng.random() * 1.2) / count
            x = 30 + (f - 0.5) * 1.087 * dist
            full = max(0.71 - top_at(f), 0.03) * 0.611 * dist + 1.75
            h = full * scale * rng.choice((0.72, 0.85, 0.92, 1.0, 1.0, 1.1)) * rng.uniform(0.92, 1.06)
            leafy_tree(x, dist - 40 - rng.uniform(-2.0, 2.0), h, min(1.6 + h * 0.2, 4.6), greens[rng.randrange(4)], rng)
    for i in range(520):  # 土手の下草と低木
        f = 0.41 + 0.70 * rng.random()
        d = rng.uniform(29, 36)
        leafy_tree(30 + (f - 0.5) * 1.087 * d, d - 40, rng.uniform(0.5, 1.7), rng.uniform(1.0, 2.2), greens[rng.randrange(4)], rng, trunk=False)
    for i in range(330):  # 左奥の遠い木立
        x = rng.uniform(-70, 28) if i % 3 else rng.uniform(2, 24)
        y = 60 - (rng.uniform(-30, -8) if i % 3 else rng.uniform(-6, 2))
        leafy_tree(x, y, rng.uniform(3.5, 9.0), rng.uniform(3.5, 6.0), greens[rng.randrange(4)], rng, trunk=False)

    # 群衆: 数人ずつのかたまりを不規則に置く (カメラから 9-16 m)
    cols = [(0.008, 0.015, 0.05), (0.006, 0.006, 0.008), (0.006, 0.006, 0.008), (0.014, 0.016, 0.02), (0.012, 0.012, 0.014), (0.06, 0.008, 0.012), (0.01, 0.035, 0.14), (0.05, 0.055, 0.062), (0.02, 0.026, 0.018), (0.012, 0.07, 0.08), (0.22, 0.08, 0.11), (0.16, 0.17, 0.2)]
    spots = []
    taken = []
    for g in range(17):
        gf = 0.66 * (g + rng.random()) / 17
        gd = rng.uniform(10.0, 15.5)
        for _ in range(rng.choice((2, 3, 3, 4))):
            d = gd + rng.uniform(-0.9, 0.9)
            x = 30 + (gf - 0.5) * 1.087 * gd + rng.uniform(-0.65, 0.65)
            y = d - 40
            if any((x - a) ** 2 + (y - b) ** 2 < 0.2 for a, b in taken):
                continue
            taken.append((x, y))
            h = rng.uniform(1.55, 1.86) if rng.random() > 0.08 else rng.uniform(1.05, 1.3)
            spots.append((x, y, h, rng.gauss(0, 0.45), rng.choice(cols), rng.choice((0, 0, 0, 0, 1, 2, 4, 4, 3))))
    spots.append((30 + 0.25 * 1.087 * 7.2, 7.2 - 40, 1.84, 0.12, (0.028, 0.035, 0.018), 1))  # 手前で撮影する男性
    spots.append((30 + 0.43 * 1.087 * 6.0, -34.0, 1.3, -0.1, (0.02, 0.05, 0.14), 0))  # 子供
    crowd(rng, spots, 4)
    phone = mat((0.008, 0.008, 0.01), 0.15, noise=0)
    for x, y, h, yaw, col, pose in spots:
        if pose in (1, 2):
            k = h / 1.75
            box((x + 0.07 * k - math.sin(yaw) * 0.28, y + 0.29 * k, 1.72 * k), (0.15 * k, 0.015, 0.085 * k), phone, yaw=yaw)

    towers = [CrumblingTower(o, (0.23, 0.165, 0.14), rng) for o in shot["obstacles"]]

    def hook(t):
        for tw in towers:
            tw.update(t)

    pole = mat((0.16, 0.17, 0.18), 0.4, metal=0.8, noise=0)
    x = 30 - 0.33 * 1.087 * 40
    cylinder((x, 0, 0), (x, 0, 9), 0.09, pole)
    box((x + 0.3, 0, 9.0), (0.75, 0.25, 0.16), pole)
    if shot["look"].get("droplets", 1):  # レンズに付いた雨滴 (カメラ直前の薄い円板。look の droplets=0 で切れる)
        drop = bpy.data.materials.new("droplet")
        drop.use_nodes = True
        nt = drop.node_tree
        nt.nodes.clear()
        tr, em, mix, out = (nt.nodes.new("ShaderNode" + k) for k in ("BsdfTransparent", "Emission", "MixShader", "OutputMaterial"))
        em.inputs["Color"].default_value = (0.45, 0.48, 0.52, 1)
        mix.inputs["Fac"].default_value = 0.085
        nt.links.new(tr.outputs[0], mix.inputs[1])
        nt.links.new(em.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs["Surface"])
        cam = shot["camera"]
        for fx, fy, r in ((0.90, 0.16, 0.030), (0.79, 0.52, 0.026), (0.085, 0.86, 0.020), (0.62, 0.08, 0.012), (0.93, 0.62, 0.016), (0.31, 0.78, 0.010)):
            d = 1.0
            half = math.tan(math.radians(cam["vfov"]) / 2) * d
            pos = (30 + (fx - 0.5) * 2 * half, cam["position"][1] + d, cam["position"][2] + (cam["target"][2] - cam["position"][2]) / 70 * d + (0.5 - fy) * 2 * half * 9 / 16)
            sphere(pos, r * half * 1.8, drop, scale=(1.0, 0.05, 1.15))
    if shot["look"].get("merge_static", 1):
        merge_static([tw.ob for tw in towers])
    hook(0.0)
    return hook


# ── hna: 高所から見下ろす更地と中国の中層住宅街 ──
def _slab_block(center, size, wall, rng, roof_dark=False, balcony=None):
    """連続窓とバルコニーの帯を持つ集合住宅。size は (幅 x, 奥行 y, 高さ z)。"""
    cx, cy, cz = center
    w, d, h = size
    parent = link(bpy.data.objects.new("blk", None))
    parent.location = (cx, cy, cz - h / 2)
    objs = [box((0, 0, h / 2), (w, d, h), mat(wall, 0.85, noise=0.18, noise_scale=1.5))]
    win = mat((0.15, 0.175, 0.175), 0.3, noise=0.8, noise_scale=0.7, bump=0)
    slab = mat(tuple(min(1, c * 1.15) for c in (balcony or wall)), 0.7, noise=0.15)
    fh = 1.5
    floors = max(1, int(h / fh))
    nb = max(2, int(w / 1.3))
    for f in range(floors):
        z = f * fh
        for i in range(nb):
            if rng.random() < 0.92:
                objs.append(box((-w / 2 + (i + 0.5) * w / nb, -(d / 2 + 0.02), z + 0.95), (w / nb * 0.7, 0.06, 0.75), win))
        objs.append(box((0, -(d / 2 + 0.14), z + 0.4), (w * 0.98, 0.28, 0.34), slab))
        for i in range(max(1, int(d / 1.6))):
            nd = max(1, int(d / 1.6))
            for s in (-1, 1):
                objs.append(box((s * (w / 2 + 0.02), d / 2 - (i + 0.5) * d / nd, z + 0.95), (0.06, d / nd * 0.55, 0.7), win))
    roof = mat((0.045, 0.047, 0.045) if roof_dark else (0.28, 0.28, 0.27), 0.9, noise=0.5, noise_scale=0.8)
    objs.append(box((0, 0, h + 0.06), (w * 1.02, d * 1.02, 0.12), roof))
    for k in range(int(w * d / 6) + 1):
        x, y = rng.uniform(-w, w) * 0.4, -rng.uniform(-d, d) * 0.4
        sx, sz, sy = rng.uniform(0.3, 1.4), rng.uniform(0.25, 0.9), rng.uniform(0.3, 1.2)
        objs.append(box((x, y, h + 0.45), (sx, sy, sz), slab if k % 3 else roof))
    for o in objs:
        o.parent = parent
    return parent


def hna(shot):
    world((0.72, 0.78, 0.78), (0.93, 0.95, 0.92), strength=1.6, clouds=0.35, cloud_color=(0.94, 0.95, 0.95))
    sun((-0.7, -0.35, 0.6), 1.8, angle=30)
    ground("none")
    box((0, 40, -0.5), (900, 900, 1.0), mat((0.14, 0.065, 0.038), 0.95, noise=0.45, noise_scale=2.5, bump=0.8))
    rng = random.Random(8)
    white, cream, grey, pink, blue = (0.50, 0.52, 0.45), (0.50, 0.46, 0.34), (0.27, 0.30, 0.29), (0.42, 0.33, 0.28), (0.24, 0.35, 0.42)
    # 中景の集合住宅
    for x, y, w, d, h, c in ((-8, 38, 8, 5, 12, white), (1, 32, 7, 4, 8, white), (7, 46, 6, 5, 14, cream), (13, 37, 6.5, 4.5, 9, cream), (-3, 52, 9, 5, 17, grey),
                             (19, 54, 7, 5, 13, white), (38, 44, 7, 5, 10, blue), (41, 30, 6, 5, 7, white), (-14, 24, 7, 6, 9, pink), (34, 52, 5.5, 5, 33, white)):
        _slab_block((x, y, h / 2), (w, d, h), c, rng)
    _slab_block((9, 34, 1.6), (13, 3, 3.2), cream, rng)  # 更地の奥の低い長屋
    # 左手前の黒い屋根の低層棟
    for x, y, w, d, h in ((2.5, 13, 5, 10, 4.2), (-3, 8, 6, 7, 5.0), (6.5, 2, 6, 5, 3.4), (0, -2, 7, 6, 4.5), (-6, 18, 5, 8, 6.0), (10, -2.5, 3.5, 4, 2.6)):
        _slab_block((x, y, h / 2), (w, d, h), (0.22, 0.25, 0.23), rng, roof_dark=True)
    # 遠景の高層群と霞
    for row, y in enumerate((70, 88, 110, 140, 180)):
        for i in range(22):
            x = -110 + i * 11 + rng.uniform(-4, 4) + row * 3
            h = rng.uniform(6, 14 + row * 4)
            if row < 2 and rng.random() < 0.18:
                h += 10
            building((x, y - rng.uniform(-6, 6), h / 2), (rng.uniform(4, 8), rng.uniform(4, 6), h), color=rng.choice([white, cream, grey, pink]), floors=int(h / 2), seed=row * 100 + i)
    if shot["look"].get("haze", 1):  # 湿った大気の霞。遠いほど白緑に溶ける
        haze(-220, 260, 74, 260, 70, 0.012, (0.86, 0.90, 0.85))
        haze(-150, 180, 49, 73, 45, 0.012, (0.86, 0.90, 0.85))
    # 中央奥の青いガラスの高層棟と赤い縦看板
    glass = mat((0.035, 0.075, 0.095), 0.2, metal=0.4, noise=0.5, noise_scale=0.6, bump=0)
    rib = mat((0.35, 0.4, 0.4), 0.6)
    box((11.0, 76, 22), (8.0, 6, 44), glass)
    for i in range(30):
        box((11.0, 72.9, 1.4 * i), (8.1, 0.15, 0.12), rib)
    for x in (7.0, 11.0, 15.0):
        box((x, 72.85, 22), (0.25, 0.2, 44), rib)
    box((14.2, 72.6, 34), (1.4, 0.2, 14), mat((0.35, 0.02, 0.015), 0.6))
    for i in range(8):
        box((14.2, 72.45, 28.5 + i * 1.55), (0.8, 0.05, 0.8), mat((0.75, 0.55, 0.12), 0.6))
    for x0, y0, n in ((-12, 30, 40), (0, 43, 24), (33, 38, 30), (-16, 10, 40)):  # 街路樹の塊
        for i in range(n):
            tree((x0 + rng.uniform(-6, 6), y0 - rng.uniform(-3, 3), 0), rng.uniform(1.2, 3.0), color=(0.055, 0.105, 0.035), seed=i, trunk=False)
    for i in range(70):
        x = rng.uniform(-25, 55)
        tree((x, 40 - (rng.uniform(-24, -8) if i % 2 else rng.uniform(-2, 8) if x < 8 or x > 34 else -18), 0), rng.uniform(1.5, 3.5), seed=i)
    # 更地の瓦礫と盛り土
    rubble = [mat(c, 0.95, noise=0.4, noise_scale=0.5) for c in ((0.19, 0.09, 0.05), (0.27, 0.15, 0.09), (0.22, 0.20, 0.18), (0.10, 0.06, 0.04))]
    for i in range(2600):
        x, y = rng.uniform(6, 40), 40 - rng.uniform(8, 44)
        s = 0.1 + 0.55 * rng.random() ** 4
        box((x, y, s * 0.2), (s * rng.uniform(0.6, 2.0), s, s * 0.5), rubble[i % 4], yaw=rng.uniform(0, 3.14))
    for x, y, r in ((33, 16, 5.0), (37, 23, 4.0), (30, 10, 2.5), (9, 24, 2.0)):
        sphere((x, y, -r * 0.55), r, rubble[1], scale=(1.3, 1.0, 1.0), rough=0.12, seed=int(r * 10))
    heap = sphere((22, 24, 0), 5.5, rubble[2], scale=(1.0, 0.9, 0.55), rough=0.22, seed=4)

    # 解体される高層棟: 白い躯体 + 黄色い庇の帯。下階ほど解体が進み骨組みが見える
    o = shot["obstacles"][0]
    cx, cy = o["center"][0], o["center"][1]
    w, d, h = o["size"]
    root = link(bpy.data.objects.new("target", None))
    root.location = (cx, cy, 0)
    cuts = (0.0, 10.85, 20.15, h + 4.0)  # 下段・中段・上段の境 (階の境目)
    secs = []
    for z0 in cuts[:3]:
        e = link(bpy.data.objects.new("section", None))
        e.parent = root
        e.location = (0, 0, z0)
        secs.append(e)
    objs = []
    body = mat((0.56, 0.55, 0.44), 0.85, noise=0.35, noise_scale=0.9)
    dark = mat((0.05, 0.045, 0.04), 0.9, noise=0.6, noise_scale=0.7)
    yellow = mat((0.60, 0.46, 0.16), 0.7, noise=0.35, noise_scale=0.6)
    win = mat((0.04, 0.05, 0.06), 0.2, noise=0.6, noise_scale=0.8, bump=0)
    edges = (-w, -w / 6 - 0.3, w / 6 + 0.2, w)  # 上段が割れる縦の面

    def xbox(center, size, material):
        """幅方向の割れ面で分けて作る (上段が塊に分かれて崩れるため)。"""
        x0, x1 = center[0] - size[0] / 2, center[0] + size[0] / 2
        return [box(((max(x0, e0) + min(x1, e1)) / 2, center[1], center[2]), (min(x1, e1) - max(x0, e0), size[1], size[2]), material)
                for e0, e1 in zip(edges, edges[1:]) if min(x1, e1) - max(x0, e0) > 0.01]

    for z0, z1 in ((0.0, cuts[1]), (cuts[1], cuts[2]), (cuts[2], cuts[2] + 4.65), (cuts[2] + 4.65, h)):
        objs.extend(xbox((0, 0.6, (z0 + z1) / 2), (w * 0.86, d * 0.8, z1 - z0), body))
        top = z1 + (2.0 if z1 == h else 0.0)
        for side in (-1, 1):  # 左右の張り出し (階段室と住戸)
            objs.append(box((side * w * 0.39, -0.2, (z0 + top) / 2), (w * 0.22, d * 0.95, top - z0), body))
    nf = int(h / 1.55)
    for f in range(nf):
        z = f * 1.55
        low = f < 4
        objs.extend(xbox((0, -(d / 2 - 0.9), z + 0.75), (w * 0.56, 0.2, 1.3), dark))
        if low:
            objs.extend(xbox((0, -(d / 2 - 0.35), z + 1.5), (w * 0.62, 1.3, 0.22), body))
        else:  # 手前に張り出した弧状のバルコニー (床版と腰壁)
            for k in range(6):
                xa, xb = (k / 6 - 0.5) * w * 0.62, ((k + 1) / 6 - 0.5) * w * 0.62
                ya, yb = (-(d / 2 - 0.05 + 0.95 * (1 - (2 * xx / (w * 0.62)) ** 2)) for xx in (xa, xb))
                L, yaw = math.hypot(xb - xa, yb - ya), math.atan2(yb - ya, xb - xa)
                for size, zz, yy in (((L * 1.03, 0.9, 0.18), 1.5, 0.4), ((L * 1.03, 0.08, 0.4), 1.32, 0.0)):
                    objs.append(box(((xa + xb) / 2, (ya + yb) / 2 + yy, z + zz), size, yellow, yaw=yaw))
        for i in range(5):
            objs.append(box((-w * 0.25 + i * w * 0.125, -(d / 2 - 0.15), z + 0.75), (0.16, 0.16, 1.5), body))
        for side in (-1, 1):
            objs.append(box((side * w * 0.39, -(d * 0.475 + 0.3), z + 0.85), (w * 0.13, 0.08, 0.8), dark if low else win))
            for i in range(3):
                objs.append(box((side * (w / 2 + 0.02), d * 0.3 - i * d * 0.3, z + 0.85), (0.08, d * 0.17, 0.75), dark if low or rng.random() < 0.3 else win))
        if 3 <= f <= 11 or low:  # 内壁を抜かれた開口と折れた床版
            for _ in range(5 if low else 3):
                xx = -w * 0.5 + rng.uniform(0, w * 0.24) if not low else rng.uniform(-w * 0.5, w * 0.5)
                objs.append(box((xx, -(d * 0.475 + 0.28), z + rng.uniform(0.3, 1.0)), (rng.uniform(0.3, 1.3), 0.14, rng.uniform(0.5, 1.3)), dark))
                slab = box((xx + rng.uniform(-0.4, 0.4), -(d * 0.475 + 0.45), z + rng.uniform(0.0, 0.3)), (rng.uniform(0.5, 1.4), 0.6, 0.12), body)
                slab.rotation_euler = (rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), 0)
                objs.append(slab)
    objs.extend(xbox((w * 0.1, 0.5, h + 1.2), (w * 0.4, d * 0.4, 2.4), body))
    # 上段の塊: 列と高さで 6 分割し、折れた後にそれぞれ別の向きへ崩れていく
    pieces, rp = {}, random.Random(17)
    for col in range(3):
        for lv in range(2):
            e = link(bpy.data.objects.new("piece", None))
            e.parent = secs[2]
            pivot = Vector(((col - 1) * w / 3, 0, 2.3 + 4.65 * lv))
            drift = Vector(((col - 1) * rp.uniform(0.6, 1.6) + rp.uniform(-0.5, 0.5), rp.uniform(-1.4, 0.6), rp.uniform(-1.2, 0.3) - (1 - lv) * 0.8))
            spin = (rp.uniform(-0.35, 0.35), (col - 1) * 0.25 + rp.uniform(-0.2, 0.2), rp.uniform(-0.2, 0.2))
            e.location = pivot
            pieces[col, lv] = (e, pivot, drift, spin)
    for ob in objs:
        i = 2 if ob.location.z >= cuts[2] else 1 if ob.location.z >= cuts[1] else 0
        ob.location.z -= cuts[i]
        ob.parent = secs[i]
        if i == 2:
            col = 0 if ob.location.x < edges[1] else 2 if ob.location.x > edges[2] else 1
            e, pivot, _, _ = pieces[col, 1 if ob.location.z >= 4.65 else 0]
            ob.location -= pivot
            ob.parent = e
    root.rotation_euler.z = math.radians(19)  # 参考と同じく斜めに見せる (左の側面が見える)

    # 折れた所から剥がれて落ちる大きな躯体片 (放物運動)
    rc = random.Random(31)
    chunks = []
    for i in range(22):
        z0 = rc.uniform(9, 27)
        sx, sz, sy = rc.uniform(0.3, 1.6), rc.uniform(0.15, 0.8), rc.uniform(0.3, 1.0)
        ob = box((cx, cy, z0), (sx, sy, sz), body if i % 6 else yellow)
        ob.hide_render = True
        p0 = (cx + rc.uniform(-5.5, 3.0), cy - rc.uniform(2.0, 5.0), z0)
        vx, vz, vy = rc.uniform(-5.0, 1.5), rc.uniform(-3.0, 0.5), -rc.uniform(0.5, 3.5)
        chunks.append((ob, p0, (vx, vy, vz), (rc.uniform(-4, 4), rc.uniform(-4, 4), rc.uniform(-4, 4)), o["collapse_start"] + rc.uniform(0.9, 2.4)))
    if shot["look"].get("merge_static", 1):
        merge_static([root, heap] + [c[0] for c in chunks], rigid_parents=secs[:2] + [p[0] for p in pieces.values()])

    def hook(t):
        u = min(1.0, max(0.0, (t - o["collapse_start"]) / o["collapse_duration"]))
        u2 = u * u
        # 下の階から潰れて沈む (潰れた分は地面の下へ消える)。途中で折れ、上段は左手前へ倒れ込みながら落ちる
        root.location = (cx - 1.2 * u2, cy, -h * o["sink"] * u2)
        root.rotation_euler.y = -math.radians(o["tilt"]) * u2 * 0.5
        k_top = min(1.0, max(0.0, (u - 0.22) / 0.55)) ** 1.5
        k_mid = min(1.0, max(0.0, (u - 0.35) / 0.5)) ** 1.5
        secs[2].rotation_euler = (math.radians(14) * k_top, -math.radians(26) * k_top, math.radians(-8) * k_top)
        secs[2].location = (-2.6 * k_top, -1.0 * k_top, cuts[2] - 1.5 * k_top - 9.0 * max(0.0, u - 0.75) / 0.25)
        secs[1].rotation_euler = (math.radians(-4) * k_mid, math.radians(11) * k_mid, 0)
        secs[1].location = (0.8 * k_mid, 0, cuts[1])
        k_break = min(1.0, max(0.0, (u - 0.38) / 0.62)) ** 1.3
        for e, pivot, drift, turn in pieces.values():
            e.location = pivot + drift * k_break
            e.rotation_euler = tuple(a * k_break for a in turn)
        for ob, p0, v, spin, t0 in chunks:
            dt = t - t0
            z = p0[2] + v[2] * dt - 4.9 * dt * dt
            ob.hide_render = dt < 0 or z < 0
            if not ob.hide_render:
                ob.location = (p0[0] + v[0] * dt, p0[1] + v[1] * dt, z)
                ob.rotation_euler = tuple(a * dt for a in spin)
        heap.scale.z = 0.05 + 0.6 * u
        heap.location = (cx, cy, -0.3)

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


def haboob(shot):
    _altocumulus_world()
    sun((0.72, -0.62, 0.30), 6.5, color=(1.0, 0.70, 0.48), angle=2.0)
    if shot["look"].get("haze", 1):
        haze(-260, -6, 26.5, 266.5, 70, 0.012, (0.80, 0.50, 0.30))
    ground("none")
    box((42, 66.5, -0.5), (3000, 3000, 1.0), mat((0.022, 0.013, 0.009), 0.95, noise=0.4, noise_scale=4.0))
    if shot["look"].get("haze", 1):
        haze(-600, 700, 106.5, 666.5, 26, 0.004, (0.90, 0.68, 0.48))
    rng = random.Random(5)
    walls = [mat(c, 0.9, noise=0.25, noise_scale=1.0) for c in ((0.012, 0.006, 0.004), (0.022, 0.012, 0.008), (0.006, 0.005, 0.005), (0.032, 0.022, 0.016))]
    red = mat((0.10, 0.016, 0.008), 0.8, noise=0.4, noise_scale=0.5)
    flat = mat((0.10, 0.075, 0.06), 0.8, noise=0.3, noise_scale=1.5)
    dark = mat((0.012, 0.01, 0.01), 0.5, noise=0)

    def house(x, y, w, h, d, tile):  # w: 幅 (x)、h: 高さ (z)、d: 奥行 (y)
        box((x, y, h / 2), (w, d, h), walls[rng.randrange(4)])
        if tile:  # 寄棟の瓦屋根
            o = cylinder((x, y, h), (x, y, h + h * 0.4), max(w, d) * 0.72, red, r1=max(w, d) * 0.18, seg=4, smooth=False)
            o.rotation_mode = "XYZ"
            o.rotation_euler = (0, 0, math.pi / 4)
        else:
            box((x, y, h + 0.12), (w * 1.05, d * 1.05, 0.25), flat if rng.random() < 0.5 else walls[2])
            for k in range(3):
                box((x + rng.uniform(-w, w) * 0.35, y - rng.uniform(-d, d) * 0.35, h + 0.45), (0.5, 0.5, 0.4), walls[rng.randrange(4)])
        for i in range(int(w / 0.9)):
            box((x - w / 2 + 0.6 + i * 0.9, y - d / 2 - 0.03, h * 0.55), (0.4, 0.05, 0.5), dark)

    for i in range(650):  # 地平まで続く市街
        y = 66.5 - rng.uniform(-30, 72)
        x = rng.uniform(-30, 114)
        house(x, y, rng.uniform(1.8, 4.5), rng.uniform(0.8, 2.2) * (1.8 if rng.random() < 0.06 else 1.0), rng.uniform(1.6, 3.5), rng.random() < 0.2)
    for i in range(900):
        x, y = rng.uniform(-30, 114), 66.5 - rng.uniform(-30, 76)
        tree((x, y, 0), rng.uniform(1.2, 3.4), color=(0.012, 0.014, 0.006), seed=i, trunk=False)
    # 手前の屋根と大きな樹木
    for x, y, w, h, d, t in ((33.5, -5.5, 4.5, 3.6, 4, True), (29, 0.5, 4, 3.0, 4, True), (37, 4.5, 3.5, 2.6, 3, True), (51, -3.5, 9, 3.0, 4.5, False), (55, 4.5, 7, 3.4, 4, False), (45, -9.5, 4, 2.0, 3, False), (58, -9.5, 5, 2.6, 4, False)):
        house(x, y, w, h, d, t)
    for x, y, h in ((38.5, -7.5, 7.9), (40.6, -6.5, 7.2), (36.4, -4.5, 6.4), (39.5, -9.5, 6.0), (41.8, -8.5, 5.6), (35.0, -7.5, 4.8), (45, -1.5, 4.5), (47, -11.5, 3.0), (31, -10.5, 3.6), (43, -13.5, 2.6)):
        for k in range(3):
            tree((x + rng.uniform(-0.9, 0.9), y - rng.uniform(-1, 1), -k * 0.7), h, width=h * 0.55, color=(0.016, 0.016, 0.005), seed=int(x * 3) + k, trunk=False)
    # 遠くの低い岩山 (砂塵に飲み込まれる)。裾を長く引いた尾根の断面を厚みのある板にする
    ridge = ((45.6, 0.0), (48.0, 4.2), (49.6, 6.2), (50.5, 7.1), (51.1, 7.6), (51.7, 7.35), (52.3, 7.65),
             (53.0, 7.55), (53.8, 7.0), (55.0, 6.0), (57.0, 4.0), (59.2, 0.0))
    verts, faces = [], []
    for x, z in ridge:
        verts += [(x, 35, 0), (x, 35, z - 0.4), (x, 36.5, z), (x, 38.5, 0)]
    for i in range(len(ridge) - 1):
        q = 4 * i
        faces += [(q, q + 4, q + 5, q + 1), (q + 1, q + 5, q + 6, q + 2), (q + 2, q + 6, q + 7, q + 3)]
    me = bpy.data.meshes.new("ridge")
    me.from_pydata(verts, [], faces)
    me.materials.append(walls[2])
    link(bpy.data.objects.new("ridge", me))
    # 手前のヤシの木
    trunk, frond = mat((0.03, 0.018, 0.01), 0.9), mat((0.012, 0.016, 0.006), 0.8)
    for x, y, h in ((34.5, -3.5, 6.6), (47.5, 0.5, 5.8), (49.0, -0.5, 4.8), (31.0, 6.5, 5.2), (56.5, -1.5, 5.4), (27.0, 14.5, 5.0)):
        top = (x + rng.uniform(-0.3, 0.3), y, h)
        cylinder((x, y, 0), top, 0.11, trunk, r1=0.07, seg=6)
        for k in range(11):
            a_ = k / 11 * 6.2832 + rng.uniform(-0.2, 0.2)
            mid = (top[0] + math.cos(a_) * 0.75, y - math.sin(a_) * 0.75, h + rng.uniform(0.1, 0.5))
            cylinder(top, mid, 0.09, frond, r1=0.14, seg=4)
            cylinder(mid, (top[0] + math.cos(a_) * 1.45, y - math.sin(a_) * 1.45, h - rng.uniform(0.2, 0.7)), 0.14, frond, r1=0.01, seg=4)
    if shot["look"].get("merge_static", 1):
        merge_static()
    if not shot["look"].get("prefront_haze", 1):
        return None
    # 前線より先に漂う砂塵。シミュレーションには含めず、時間とともに濃くする描画上の演出 (look の prefront_haze=0 で切れる)。
    # 左ほど砂塵の層が厚く日が届きにくいので、左を濃い褐色、右を淡い桃色にする
    front = haze(-45, 130, 29.5, 39.5, 48, 0.001, (0.95, 0.68, 0.45))  # 手前の街は霞ませず黒い影のまま残す
    nt = front.data.materials[0].node_tree
    vol = nt.nodes["Principled Volume"]
    N, L = nt.nodes.new, nt.links.new
    geo = N("ShaderNodeNewGeometry")
    sep = N("ShaderNodeSeparateXYZ")
    L(geo.outputs["Position"], sep.inputs[0])

    def ramp(x0, x1, v0, v1):
        m = N("ShaderNodeMapRange")
        m.interpolation_type = "SMOOTHSTEP"
        m.inputs["From Min"].default_value = x0
        m.inputs["From Max"].default_value = x1
        m.inputs["To Min"].default_value = v0
        m.inputs["To Max"].default_value = v1
        L(sep.outputs["X"], m.inputs["Value"])
        return m.outputs["Result"]

    col = N("ShaderNodeMix")
    col.data_type = "RGBA"
    L(ramp(4.0, 48.0, 0.0, 1.0), col.inputs["Factor"])
    col.inputs["A"].default_value = (0.26, 0.10, 0.04, 1)
    col.inputs["B"].default_value = (0.90, 0.68, 0.50, 1)
    L(col.outputs["Result"], vol.inputs["Color"])
    add = N("ShaderNodeMath")
    low = N("ShaderNodeMath")
    L(ramp(-5.0, 52.0, 0.048, 0.0), low.inputs[0])
    L(ramp(-4.0, 16.0, 0.10, 0.0), low.inputs[1])  # 左端の領域の斜めの縁を隠す
    L(low.outputs[0], add.inputs[0])
    L(add.outputs[0], vol.inputs["Density"])

    def hook(t):
        u = min(1.0, max(0.0, (t - 1.5) / 6.0))
        add.inputs[1].default_value = 0.004 + 0.045 * u * u

    hook(0.0)
    return hook


SHOTS = {
    "rugeley-cooling-towers-dust": {"scene": rugeley, "look": dict(albedo_ramps=[(2, 4.0, 13.0, (0.72, 0.68, 0.66))], density_scale=1.15, albedo=(0.95, 0.87, 0.83), density_cut=0.06, bounces=4, debris_color=(0.18, 0.15, 0.13))},
    "hna-building-implosion-dust": {"scene": hna, "look": dict(look="AgX - Base Contrast", density_scale=3.2, albedo=(0.96, 0.85, 0.71), density_cut=0.12, bounces=2, anisotropy=0.25, debris_color=(0.16, 0.13, 0.10))},
    "phoenix-haboob-duststorm": {"scene": haboob, "look": dict(albedo_ramps=[(2, 3.0, 17.0, (0.82, 0.55, 0.38))], density_scale=0.085, albedo=(0.96, 0.80, 0.68), anisotropy=0.1, bounces=3, step_scale=2.0, look="AgX - High Contrast", exposure=-0.05)},
}
