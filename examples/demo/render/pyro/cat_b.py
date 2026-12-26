"""カテゴリ B (火災) の背景と見た目。"""
import math
import random

import bmesh
import bpy
from mathutils import Vector
from cat_c import merge_static
from scene_common import *  # noqa: F401,F403

FIRE = dict(view="Standard", density_scale=6, albedo=(0.12, 0.11, 0.1), emission=12, flame_emission=4.0,
            temp_scale=1.1, temp_bias=500, emission_start=220, emission_power=1.6, glare=0.15)


# ── 参考映像の画素位置から世界座標を求める ──────────────
class Cam:
    """shot のカメラ。px, py は 1280x720 換算の参考映像の画素。"""

    def __init__(self, shot, width=1280, height=720):
        c = shot["camera"]
        self.c = Vector(c["position"])
        self.f = (Vector(c["target"]) - self.c).normalized()
        self.r = self.f.cross(Vector((0, 0, 1))).normalized()
        self.u = self.r.cross(self.f)
        self.k = height / 2 / math.tan(math.radians(c["vfov"]) / 2)
        self.cx, self.cy = width / 2, height / 2

    def ray(self, px, py):
        return self.f + self.r * ((px - self.cx) / self.k) + self.u * ((self.cy - py) / self.k)

    def at(self, px, py, depth):
        return tuple(self.c + self.ray(px, py) * depth)

    def ground(self, px, py, z=0.0):
        d = self.ray(px, py)
        return tuple(self.c + d * ((z - self.c.z) / min(d.z, -1e-4)))


def broadleaf(pos, height, width, color=(0.05, 0.10, 0.025), seed=0, trunk=True, bark=(0.07, 0.055, 0.045)):
    """枝分かれした幹と、隙間のある葉の塊を多数持つ広葉樹。"""
    rng = random.Random(seed)
    x, y, z = pos
    top = (x + rng.uniform(-0.05, 0.05) * height, y, z + height * 0.5)
    bm = mat(bark, 0.95, noise=0.7, noise_scale=0.25, bump=0.8)
    if trunk:
        cylinder((x, y, z), top, height * 0.022, bm, r1=height * 0.013, seg=8)
    mesh = _leaves(color, seed % 6)
    for i in range(11):
        a = rng.uniform(0, 6.28)
        rr = rng.uniform(0.0, 0.5) ** 0.7 * width
        h = rng.uniform(0.42, 0.98)
        rr *= 1.15 - 0.6 * abs(h - 0.65) * 2
        p = (x + rr * math.cos(a), y - rr * math.sin(a), z + height * h)
        if trunk and i < 7:
            cylinder((x, y, z + height * rng.uniform(0.28, 0.5)), p, height * 0.008, bm, r1=height * 0.002, seg=5)
        r = width * rng.uniform(0.17, 0.30)
        o = link(bpy.data.objects.new("leaves", mesh))
        o.location = p
        o.scale = (r, r, r * 0.8)
        o.rotation_euler = (rng.random() * 0.5, rng.random() * 0.5, rng.random() * 6.28)


_leaf_cache = {}


def _leaves(color, seed):
    key = (tuple(color), seed, len(bpy.data.meshes) == 0)
    me = _leaf_cache.get(key)
    if me is None:
        rng = random.Random(seed)
        bm = bmesh.new()
        for _ in range(700):
            while True:
                c = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)))
                if c.length <= 1:
                    break
            a = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))).normalized() * 0.11
            b = a.orthogonal().normalized() * 0.055
            bm.faces.new([bm.verts.new(c + v) for v in (a, b, -a, -b)])
        me = bpy.data.meshes.new("leafq")
        bm.to_mesh(me)
        bm.free()
        me.materials.append(mat(color, 0.6, noise=0.5, noise_scale=0.3, bump=0))
        _leaf_cache[key] = me
    return me


def beam(p0, p1, w, material):
    """角材 (2 点を結ぶ断面 w の四角柱)。"""
    return cylinder(p0, p1, w * 0.707, material, seg=4, smooth=False)


def wet_apron(Y):
    """濡れたエプロン: ノイズで水溜まり (暗く滑らか) と乾いた舗装を分けた地面。"""
    m = mat((0.17, 0.165, 0.17), 0.8, noise=0.0)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    N = nt.nodes.new
    geo = N("ShaderNodeNewGeometry")

    def noise(scale, stretch):
        mp = N("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = stretch
        mp.inputs["Location"].default_value = (0, -Y * stretch[1], 0)  # 模様の原点はドメインの +y 端
        nt.links.new(geo.outputs["Position"], mp.inputs["Vector"])
        t = N("ShaderNodeTexNoise")
        t.inputs["Scale"].default_value = scale
        t.inputs["Detail"].default_value = 6.0
        t.inputs["Roughness"].default_value = 0.6
        nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
        return t.outputs["Fac"]

    def remap(src, a0, a1, b0, b1):
        r = N("ShaderNodeMapRange")
        r.inputs["From Min"].default_value, r.inputs["From Max"].default_value = a0, a1
        r.inputs["To Min"].default_value, r.inputs["To Max"].default_value = b0, b1
        nt.links.new(src, r.inputs["Value"])
        return r.outputs["Result"]

    wet = remap(noise(0.22, (1.0, 1.6, 1.0)), 0.50, 0.56, 0.0, 1.0)
    grain = remap(noise(18.0, (1, 1, 1)), 0.35, 0.65, 0.6, 1.4)
    mix = N("ShaderNodeMix")
    mix.data_type = "RGBA"
    nt.links.new(wet, mix.inputs["Factor"])
    mul = N("ShaderNodeVectorMath")
    mul.operation = "SCALE"
    mul.inputs[0].default_value = (0.17, 0.165, 0.17)
    nt.links.new(grain, mul.inputs["Scale"])
    nt.links.new(mul.outputs[0], mix.inputs["A"])
    mix.inputs["B"].default_value = (0.035, 0.045, 0.075, 1)
    nt.links.new(mix.outputs["Result"], b.inputs["Base Color"])
    nt.links.new(remap(wet, 0, 1, 0.9, 0.3), b.inputs["Roughness"])
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=2, y_segments=2, size=2000)
    mesh_obj("apron", bm, m)


def prism(points, depth, material):
    """カメラに正対する多角形 (points はワールド座標) を奥へ depth だけ押し出す。"""
    bm = bmesh.new()
    front = [bm.verts.new(p) for p in points]
    back = [bm.verts.new((p[0], p[1] + depth, p[2])) for p in points]
    n = len(points)
    bm.faces.new(front)
    bm.faces.new(back[::-1])
    for i in range(n):
        bm.faces.new((front[i], back[i], back[(i + 1) % n], front[(i + 1) % n]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return mesh_obj("prism", bm, material)


def engine(center, r, material, dark):
    """ファンの羽根が見えるエンジンナセル (前向き)。"""
    x, y, z = center
    cylinder((x, y + r * 2.2, z), (x, y, z), r * 0.85, material, r1=r, seg=40, caps=False)
    torus_pts = [(x + r * 0.95 * math.cos(a), y, z + r * 0.95 * math.sin(a)) for a in (i / 32 * 6.2832 for i in range(33))]
    for a, b in zip(torus_pts, torus_pts[1:]):
        cylinder(a, b, r * 0.09, material, seg=6)
    cylinder((x, y + r * 0.9, z), (x, y + r * 0.8, z), r * 0.92, dark, seg=40)
    for i in range(14):
        a = i / 14 * 6.2832
        cylinder((x, y + r * 0.45, z), (x + r * 0.86 * math.cos(a), y + r * 0.5, z + r * 0.86 * math.sin(a)), r * 0.035, material, seg=5)
    sphere((x, y + r * 0.45, z), r * 0.2, material, sub=2)


def arff(shot):
    """MCAS 岩国の航空機火災訓練装置 (黒く焼けた輸送機の模型) と濡れたエプロン。"""
    world((0.32, 0.50, 0.90), (0.75, 0.88, 1.08), clouds=0.0)
    sun((-0.55, -0.6, 0.55), 2.6)
    cam = Cam(shot)
    Y = shot["domain"][1]
    wet_apron(Y)
    hull = mat((0.022, 0.018, 0.016), 0.55, metal=0.55, noise=0.75, noise_scale=0.7, bump=0.25)
    steel = mat((0.05, 0.04, 0.035), 0.6, metal=0.7, noise=0.7, noise_scale=0.3, bump=0.3)
    dark = mat((0.004, 0.004, 0.004), 0.9, noise=0)
    nose_d = 17.0
    cx, yn, cz = cam.at(645, 312, nose_d)
    R = 2.0
    cylinder((cx, yn + 0.6, cz), (cx, yn + 10.0, cz), R, hull, seg=64)
    sphere((cx, yn + 0.6, cz), R, hull, scale=(1, 0.55, 1), sub=5)
    sphere((cx, yn - 0.1, cz - 0.45), 0.95, hull, scale=(1, 0.5, 1), sub=4)
    sphere((cx, yn - 0.42, cz - 0.5), 0.36, mat((0.008, 0.008, 0.008), 0.5), scale=(1, 0.5, 1), sub=3)
    for quad in (((513, 247), (548, 199), (586, 198), (556, 245)), ((572, 243), (598, 196), (622, 196), (611, 243)),
                 ((620, 243), (628, 195), (658, 195), (659, 243)), ((672, 196), (733, 198), (760, 246), (674, 244))):
        prism([cam.at(px, py, nose_d - 0.62) for px, py in quad], 0.3, dark)
        pts = [cam.at(px, py, nose_d - 0.66) for px, py in quad]
        for a, b in zip(pts, pts[1:] + pts[:1]):
            cylinder(a, b, 0.03, steel, seg=6)

    def bar(a, b, d, w=0.07, m=steel, d2=None):
        cylinder(cam.at(*a, d), cam.at(*b, d2 or d), w, m, seg=10)

    # 胴体上の手すりと配管
    for a, b in (((622, 130), (622, 160)), ((625, 132), (735, 172)), ((735, 172), (890, 170)), ((890, 170), (892, 220)), ((730, 156), (782, 156)), ((730, 156), (730, 180)), ((782, 156), (782, 180)), ((760, 188), (880, 188)), ((660, 138), (660, 165)), ((700, 152), (700, 175))):
        bar(a, b, 17.4, 0.045)
    for px in range(640, 740, 22):
        bar((px, 128 + (px - 640) * 0.42), (px, 148 + (px - 640) * 0.42), 17.4, 0.03)
    # 尾部を模した塔: 支柱・天板・丸い機器
    bar((835, 45), (840, 240), 19.0, 0.2)
    bar((862, 110), (858, 250), 19.0, 0.12)
    prism([cam.at(px, py, 18.6) for px, py in ((728, 22), (922, 22), (922, 47), (728, 47))], 1.4, steel)
    engine(cam.at(806, 76, 18.6), 0.42, hull, dark)
    engine(cam.at(836, 100, 18.2), 0.33, hull, dark)
    # 左の主翼・エンジン・脚
    prism([cam.at(px, py, 18.4) for px, py in ((-60, 297), (525, 160), (560, 190), (-60, 322))], 1.6, hull)
    engine(cam.at(100, 345, 16.2), 0.98, hull, dark)
    engine(cam.at(352, 293, 18.0), 0.80, hull, dark)
    bar((100, 280), (100, 300), 17.6, 0.18)
    bar((350, 225), (352, 240), 19.0, 0.16)
    for a, b in (((62, 395), (38, 415)), ((38, 415), (36, 462)), ((92, 400), (92, 462)), ((127, 398), (127, 462))):
        bar(a, b, 16.6, 0.16)
    bar((380, 340), (380, 462), 17.6, 0.16)
    bar((345, 355), (346, 458), 17.6, 0.03)
    bar((345, 367), (368, 367), 17.6, 0.03)
    # 右側の燃料配管と架台
    bar((905, 418), (1300, 436), 15.6, 0.13)
    bar((905, 432), (1010, 434), 15.8, 0.10)
    for px in (915, 1018, 1150, 1260):
        bar((px, 422), (px, 462), 15.7, 0.12)
    prism([cam.at(px, py, 15.4) for px, py in ((842, 455), (855, 385), (898, 362), (920, 408), (905, 455))], 1.0, hull)
    # 手前の縁石と砂利帯
    for px0 in range(-80, 1360, 120):
        bar((px0, 461), (px0 + 118, 461), 11.0, 0.055, mat((0.35, 0.36, 0.37), 0.5, metal=0.6, noise=0.5, noise_scale=0.2))
        bar((px0 + 20, 461), (px0 + 20, 472), 11.0, 0.03)
    rng = random.Random(7)
    for _ in range(2200):
        x, y, _ = cam.at(rng.uniform(-80, 1360), 400, 11.0 + rng.uniform(0.05, 0.9))
        sphere((x, y, 0.02), rng.uniform(0.02, 0.05), mat(rng.choice([(0.05, 0.045, 0.04), (0.14, 0.13, 0.12), (0.3, 0.28, 0.25)]), 0.9, noise=0), sub=1)
    tufts(*cam.at(1140, 400, 10.9)[:2], 0.8, 0.2, 40, 0.16, color=(0.12, 0.16, 0.04))
    # 遠景: 草地・柵・電柱・コーン・白い訓練用車両・霞んだ山
    box((cx, Y + 180, 0.01), (900, 260, 0.02), mat((0.13, 0.15, 0.06), 0.95, noise=0.5, noise_scale=8))
    for i in range(160):
        x = cx - 160 + i * 2.0
        cylinder((x, Y + 70, 0), (x, Y + 70, 1.3), 0.05, steel, seg=5)
    box((cx, Y + 70, 1.25), (320, 0.05, 0.07), steel)
    for i in range(18):
        x, w = cx + rng.uniform(-150, 150), rng.uniform(4, 16)
        box((x, Y + 150 + rng.uniform(0, 60), 1.2), (w, 5, rng.uniform(1.5, 3.5)), mat(rng.choice([(0.55, 0.57, 0.6), (0.25, 0.27, 0.3), (0.4, 0.2, 0.15)]), 0.7))
    ridge(Y + 900, 34, mat((0.20, 0.29, 0.43), 1.0, noise=0.1, noise_scale=60), x0=-900, x1=900, seed=5, step=12, depth=40)
    bar((305, 362), (305, 445), 45, 0.07)
    sphere(cam.at(305, 362, 45), 0.22, mat((0.7, 0.7, 0.7), 0.5))
    g = cam.at(268, 440, 40)
    cylinder((g[0], g[1], 0), (g[0], g[1], 0.75), 0.22, mat((0.8, 0.18, 0.02), 0.6), r1=0.04)
    white = mat((0.75, 0.77, 0.8), 0.35, metal=0.2, noise=0.15, noise_scale=0.5)
    prism([cam.at(px, py, 30) for px, py in ((1150, 365), (1180, 322), (1330, 318), (1330, 385), (1175, 388))], 3.0, white)
    prism([cam.at(px, py, 29.8) for px, py in ((1135, 388), (1330, 385), (1330, 405), (1150, 404))], 2.5, mat((0.08, 0.09, 0.1), 0.6))
    for px in (1170, 1230, 1300):
        engine(cam.at(px, 425, 29.5), 0.42, steel, dark)
    static_merge(shot)


def cushion(center, size, material, yaw=0.0, puff=0.3):
    """角を丸めた布張りのかたまり (ソファの座面・背もたれ)。"""
    o = box(center, size, material, yaw=yaw)
    b = o.modifiers.new("bevel", "BEVEL")
    b.width, b.segments = min(size) * puff, 4
    for p in o.data.polygons:
        p.use_smooth = True
    return o


def room(shot):
    """UL FSRI の区画火災実験室: 開口のある居室と家具。部屋は x=0.75..5.25、奥壁 y=4.5、開口 y=1.0。"""
    Y = shot["domain"][1]
    world((0.012, 0.012, 0.013), (0.03, 0.03, 0.032))
    wall = mat((0.55, 0.45, 0.33), 0.9, noise=0.12, noise_scale=0.8, bump=0.08)
    ceil = mat((0.35, 0.28, 0.2), 0.9, noise=0.3, noise_scale=0.6, bump=0.08)
    ground("floor")
    box((3.0, Y - 2.25, 0.006), (4.5, 3.5, 0.012), mat((0.30, 0.17, 0.085), 1.0, noise=0.45, noise_scale=0.03, bump=1.0))
    box((3.0, Y - 0.375, 1.5), (5.0, 0.25, 3.0), wall)
    for x in (0.625, 5.375):
        box((x, Y - 2.25, 1.5), (0.25, 3.5, 3.0), wall)
    box((3.0, Y - 2.25, 3.125), (5.0, 3.5, 0.25), ceil)
    # 開口の外側の壁 (実験室側) と赤い枠
    outer = mat((0.06, 0.065, 0.068), 0.8, noise=0.25, noise_scale=0.6)
    for x, w in ((-0.05, 1.6), (6.05, 1.6)):
        box((x, Y - 4.08, 2.0), (w, 0.12, 4.2), outer)
    box((3.0, Y - 4.08, 3.6), (4.5, 0.12, 1.2), outer)
    red = mat((0.35, 0.008, 0.006), 0.5, noise=0)
    cam = Cam(shot, 570, 420)
    for a, b in (((4, 34), (566, 34)), ((4, 34), (4, 440)), ((566, 34), (566, 440))):
        cylinder(cam.at(*a, 8.7), cam.at(*b, 8.7), 0.012, red, seg=6)
    area_light((2.2, Y - 7.5, 2.3), 260, 2.5, (0.9, 0.93, 1.0), target=(3, Y - 2, 0.8))
    point_light((4.75, Y - 1.9, 0.9), 25, (1.0, 0.5, 0.18), 0.25)

    fabric = mat((0.33, 0.14, 0.055), 1.0, noise=0.2, noise_scale=0.04, bump=0.6)
    white = mat((0.66, 0.60, 0.52), 0.95, noise=0.12, noise_scale=0.05, bump=0.5)
    wood = mat((0.045, 0.02, 0.008), 0.35, noise=0.5, noise_scale=0.08, bump=0.2)
    # 3 人掛けソファ (奥)
    cushion((1.95, Y - 1.05, 0.22), (2.4, 0.95, 0.34), fabric, puff=0.2)
    cushion((1.95, Y - 0.68, 0.72), (2.4, 0.28, 0.72), fabric, puff=0.45)
    for k in range(3):
        cushion((1.22 + k * 0.73, Y - 1.14, 0.46), (0.72, 0.76, 0.2), fabric)
        cushion((1.22 + k * 0.73, Y - 0.86, 0.85), (0.72, 0.24, 0.62), fabric, puff=0.5, yaw=(k - 1) * 0.06)
    for x in (0.86, 3.05):
        cushion((x, Y - 1.1, 0.45), (0.24, 0.95, 0.58), fabric, puff=0.45)
    # 右の燃える一人掛け
    cushion((4.7, Y - 1.75, 0.28), (0.9, 0.85, 0.42), white, yaw=-0.35, puff=0.25)
    cushion((4.82, Y - 1.45, 0.75), (0.85, 0.24, 0.75), white, yaw=-0.35, puff=0.45)
    for dx, dy in ((-0.45, 0.1), (0.4, -0.22)):
        cushion((4.7 + dx, Y - 1.8 + dy, 0.52), (0.2, 0.78, 0.42), white, yaw=-0.35, puff=0.45)
    # 左手前の白い肘掛け椅子
    cushion((1.22, Y - 3.55, 0.28), (0.9, 0.85, 0.48), white, yaw=0.25, puff=0.25)
    cushion((0.92, Y - 3.5, 0.72), (0.25, 0.85, 0.75), white, yaw=0.25, puff=0.45)
    cushion((1.3, Y - 3.95, 0.58), (0.8, 0.2, 0.28), white, yaw=0.25, puff=0.5)
    cushion((1.35, Y - 3.18, 0.58), (0.8, 0.2, 0.28), white, yaw=0.25, puff=0.5)
    # ローテーブルと果物の鉢
    cushion((3.27, Y - 3.35, 0.57), (1.0, 0.55, 0.06), wood, puff=0.15)
    box((3.27, Y - 3.35, 0.27), (0.88, 0.45, 0.035), wood)
    for x in (2.82, 3.72):
        for y in (Y - 3.13, Y - 3.57):
            box((x, y, 0.28), (0.07, 0.07, 0.56), wood)
    cylinder((3.22, Y - 3.35, 0.6), (3.22, Y - 3.35, 0.71), 0.1, mat((0.12, 0.07, 0.03), 0.5), r1=0.18)
    rng = random.Random(2)
    for i in range(9):
        x, z, y = 3.22 + rng.uniform(-0.12, 0.12), 0.73 + rng.uniform(0, 0.04), Y - 3.35 - rng.uniform(-0.09, 0.09)
        sphere((x, y, z), 0.045, mat(rng.choice([(0.45, 0.05, 0.02), (0.55, 0.28, 0.02), (0.2, 0.25, 0.03)]), 0.4, noise=0), sub=2)
    box((3.55, Y - 3.38, 0.615), (0.26, 0.2, 0.015), mat((0.4, 0.38, 0.33), 0.7, noise=0.3, noise_scale=0.05), yaw=0.3)
    # 籠と中の布玉
    basket = mat((0.32, 0.18, 0.06), 0.8, noise=0.8, noise_scale=0.02, bump=1.0)
    cylinder((1.55, Y - 4.02, 0.0), (1.55, Y - 4.02, 0.3), 0.17, basket, r1=0.21)
    for k in range(12):
        cylinder((1.55, Y - 4.02, 0.02 + k * 0.025), (1.55, Y - 4.02, 0.032 + k * 0.025), 0.18 + k * 0.0028, basket, seg=20)
    for dx, dy in ((-0.08, -0.02), (0.08, 0.03), (0.0, -0.06)):
        sphere((1.55 + dx, Y - 4.02 + dy, 0.34), 0.085, white, sub=3)
    # サイドテーブルと電気スタンド、右のフロアランプ
    box((0.98, Y - 0.85, 0.55), (0.42, 0.42, 0.05), wood)
    cylinder((0.98, Y - 0.85, 0), (0.98, Y - 0.85, 0.55), 0.03, wood, seg=8)
    cylinder((0.98, Y - 0.85, 0.58), (0.98, Y - 0.85, 1.2), 0.09, mat((0.2, 0.12, 0.06), 0.3), r1=0.025)
    cylinder((0.98, Y - 0.85, 1.2), (0.98, Y - 0.85, 1.48), 0.2, mat((0.75, 0.55, 0.35), 0.9), r1=0.12, caps=False)
    pole = mat((0.02, 0.02, 0.022), 0.4, metal=0.8, noise=0)
    cylinder((5.05, Y - 1.05, 0), (5.05, Y - 1.05, 1.85), 0.018, pole, seg=8)
    cylinder((5.05, Y - 1.05, 1.6), (5.05, Y - 1.05, 1.85), 0.13, mat((0.45, 0.35, 0.22), 0.8), r1=0.07, caps=False)
    for _ in range(90):  # 床に落ちた燃えかす
        sphere((rng.uniform(3.6, 5.2), rng.uniform(Y - 1.4, Y - 3.6), 0.02), rng.uniform(0.008, 0.03), mat((0.02, 0.012, 0.008), 1.0, noise=0), sub=1)
    static_merge(shot)


def straw_clump(seed, color, blades, spread, curl):
    """根元から弧を描いて垂れる細い葉と穂の束 (高さ 1 の株)。"""
    rng = random.Random(seed)
    bm = bmesh.new()
    for _ in range(blades):
        a = rng.uniform(0, 6.28)
        base = Vector((rng.gauss(0, spread), rng.gauss(0, spread), 0))
        out = Vector((math.cos(a), math.sin(a), 0))
        h, lean, bend = rng.uniform(0.45, 1.0), rng.uniform(0.05, 0.45), rng.uniform(0.1, curl)
        side = Vector((-out.y, out.x, 0)) * rng.uniform(0.0022, 0.0055)
        prev = None
        for i in range(6):
            t = i / 5
            p = base + out * (lean * h * t + bend * h * t * t * t) + Vector((0, 0, h * (t - 0.55 * bend * t * t * t)))
            w = side * (1.0 - 0.75 * t)
            cur = (bm.verts.new(p - w), bm.verts.new(p + w))
            if prev:
                bm.faces.new((prev[0], prev[1], cur[1], cur[0]))
            prev = cur
        if rng.random() < 0.12:  # 穂
            for _ in range(10):
                c = prev[0].co + Vector((rng.gauss(0, 0.015), rng.gauss(0, 0.015), rng.gauss(0, 0.04)))
                bm.faces.new([bm.verts.new(c + Vector((rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01), rng.uniform(-0.014, 0.014)))) for _ in range(3)])
    me = bpy.data.meshes.new("straw")
    bm.to_mesh(me)
    bm.free()
    m = mat(color, 0.75, noise=0.35, noise_scale=0.12, bump=0)
    me.materials.append(m)
    return me


def scatter(mesh, pos, height, rng, tilt=0.25):
    o = link(bpy.data.objects.new("straw", mesh))
    o.location = pos
    o.scale = (height, height, height)
    o.rotation_euler = (rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt), rng.uniform(0, 6.28))
    return o


def firefighter(pos, k=1.0):
    """前かがみでドリップトーチを持つ消防隊員。戻り値は親オブジェクト。"""
    root = link(bpy.data.objects.new("ff", None))
    jacket = mat((0.33, 0.24, 0.08), 0.95, noise=0.3, noise_scale=0.08, bump=0.8)
    pants = mat((0.02, 0.022, 0.028), 0.9, noise=0.3, noise_scale=0.1)
    skin = mat((0.35, 0.18, 0.11), 0.7, noise=0)
    red = mat((0.55, 0.02, 0.01), 0.3, noise=0)
    yellow = mat((0.75, 0.55, 0.02), 0.4, noise=0)
    black = mat((0.012, 0.012, 0.012), 0.6, noise=0)
    glove = mat((0.5, 0.45, 0.38), 0.9, noise=0.2, noise_scale=0.03)
    parts = []

    def limb(a, b, r0, r1, m):
        parts.append(cylinder(a, b, r0, m, r1=r1, seg=12))
        parts.append(sphere(b, r1, m, sub=2))

    limb((-0.05, 0, 0.9), (-0.2, -0.06, 0.48), 0.11, 0.085, pants)
    limb((-0.2, -0.06, 0.48), (-0.25, 0, 0.05), 0.085, 0.06, pants)
    limb((0.1, 0, 0.9), (0.16, -0.14, 0.5), 0.11, 0.085, pants)
    limb((0.16, -0.14, 0.5), (0.2, -0.08, 0.05), 0.085, 0.06, pants)
    limb((0.02, 0, 0.9), (-0.1, -0.08, 1.45), 0.16, 0.19, jacket)
    parts.append(box((0.1, 0.14, 1.27), (0.34, 0.2, 0.48), black, bevel=0.08))  # 背嚢
    for x in (-0.2, 0.06):
        parts.append(cylinder((x, -0.2, 1.42), (x + 0.08, -0.18, 1.0), 0.022, black, seg=6))
    sphere_c = (-0.17, -0.16, 1.68)
    parts.append(sphere(sphere_c, 0.1, skin, sub=3))
    parts.append(sphere((-0.17, -0.15, 1.76), 0.135, red, scale=(1, 1.08, 0.72), sub=3))
    parts.append(cylinder((-0.17, -0.15, 1.74), (-0.17, -0.15, 1.765), 0.142, yellow, seg=24, caps=False))
    for sx in (-1, 1):
        sh = (-0.1 + sx * 0.2, -0.1, 1.42)
        el = (-0.14 + sx * 0.25, -0.2, 1.13)
        ha = (-0.22 + sx * 0.1, -0.4, 0.96)
        limb(sh, el, 0.085, 0.065, jacket)
        limb(el, ha, 0.062, 0.045, jacket)
        parts.append(sphere(ha, 0.052, glove, sub=2))
    can = (-0.24, -0.42, 0.8)
    parts.append(cylinder((can[0], can[1], can[2] - 0.14), (can[0], can[1], can[2] + 0.14), 0.085, mat((0.45, 0.47, 0.5), 0.35, metal=0.8, noise=0.3, noise_scale=0.05), seg=16))
    parts.append(cylinder((can[0], can[1], can[2] - 0.12), (-0.52, -0.55, 0.42), 0.012, red, seg=6))
    for o in parts:
        o.scale *= k
        o.location *= k
        o.parent = root
    root.location = pos
    return root


def oak(pos, height, seed, Y, detail=True):
    """細く曲がった暗い幹と明るい樹皮のまだら、まばらな樹冠を持つナラ。"""
    rng = random.Random(seed)
    x, y, z = pos
    bark = lichen_bark((0.035, 0.028, 0.022), (0.45, 0.45, 0.4), 9.0, 0.5 if seed % 3 == 0 else 0.4, Y)
    r = height * rng.uniform(0.012, 0.024)
    p, pts = Vector((x, y, z)), []
    for i in range(6):
        pts.append(tuple(p))
        p += Vector((rng.uniform(-0.04, 0.04), -rng.uniform(-0.04, 0.04), 0.14)) * height
    for i in range(5):
        cylinder(pts[i], pts[i + 1], r * (1 - 0.13 * i), bark, r1=r * (1 - 0.13 * (i + 1)), seg=8, caps=False)
    mesh = _leaves((0.15, 0.17, 0.09) if seed % 2 else (0.30, 0.31, 0.21), seed % 6)
    for i in range(9 if detail else 6):
        base = Vector(pts[rng.randint(2, 5)])
        dx, dz, dy = rng.uniform(-1, 1), rng.uniform(-0.15, 0.6), -rng.uniform(-1, 1)
        q = base + Vector((dx, dy, dz)) * height * 0.22
        if detail:
            cylinder(tuple(base), tuple(q), r * 0.3, bark, r1=r * 0.08, seg=5, caps=False)
        o = link(bpy.data.objects.new("leaves", mesh))
        o.location = q
        rr = height * rng.uniform(0.08, 0.14)
        o.scale = (rr, rr, rr * 0.7)
        o.rotation_euler = (rng.random() * 0.6, rng.random() * 0.6, rng.random() * 6.28)


def static_merge(shot, animated=()):
    """静止メッシュをマテリアルごとに結合し、フレームごとの BVH 再構築を減らす (--look '{"merge_static": 0}' で切る)。"""
    if shot["look"].get("merge_static", 1):
        # merge_static は頂点だけを写すので、ベベル等のモディファイアを持つ物は結合しない
        merge_static(list(animated) + [o for o in bpy.context.scene.collection.objects if o.modifiers])


def lichen_bark(dark, light, scale, amount, Y):
    """暗い樹皮に灰白の地衣類がまだらに付いた材質。"""
    m = mat(dark, 0.95, noise=0.0, bump=0).copy()
    nt = m.node_tree
    N, L = nt.nodes.new, nt.links.new
    geo = N("ShaderNodeNewGeometry")
    pos = N("ShaderNodeVectorMath")  # 模様の原点はドメインの +y 端
    pos.operation = "SUBTRACT"
    pos.inputs[1].default_value = (0, Y, 0)
    L(geo.outputs["Position"], pos.inputs[0])
    noise = N("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.7
    L(pos.outputs[0], noise.inputs["Vector"])
    ramp = N("ShaderNodeMapRange")
    ramp.inputs["From Min"].default_value, ramp.inputs["From Max"].default_value = 1.0 - amount, 1.04 - amount
    L(noise.outputs["Fac"], ramp.inputs["Value"])
    mix = N("ShaderNodeMix")
    mix.data_type = "RGBA"
    L(ramp.outputs["Result"], mix.inputs["Factor"])
    mix.inputs["A"].default_value, mix.inputs["B"].default_value = (*dark, 1), (*light, 1)
    bsdf = nt.nodes["Principled BSDF"]
    L(mix.outputs["Result"], bsdf.inputs["Base Color"])
    bump = N("ShaderNodeBump")
    bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value = 1.0, 0.03
    fine = N("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = scale * 5.0
    L(pos.outputs[0], fine.inputs["Vector"])
    L(fine.outputs["Fac"], bump.inputs["Height"])
    L(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def hill(y, Y):
    """usfs の奥の緩い上り斜面の高さ (y が大きいほど奥。Y はドメインの +y 端)。"""
    return max(0.0, 1.0 - (Y - y)) * 0.085


def seg_dist(x, y, line):
    best = (1e9, 0.0)
    for i in range(len(line) - 1):
        ax, ay = line[i]
        dx, dy = line[i + 1][0] - ax, line[i + 1][1] - ay
        t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy + 1e-9)))
        d = math.hypot(x - ax - dx * t, y - ay - dy * t)
        if d < best[0]:
            best = (d, (i + t) / (len(line) - 1))
    return best


def usfs(shot):
    """米国森林局の計画焼却: 枯れ草の線火とナラの疎林、ドリップトーチを持つ隊員。"""
    world((0.45, 0.58, 0.75), (0.75, 0.78, 0.74), clouds=0.0, strength=1.1)
    sun((0.55, -0.45, 0.7), 4.2, color=(1.0, 0.93, 0.8))
    cam = Cam(shot)
    Y = shot["domain"][1]
    rng = random.Random(12)
    line = shot["fireline"]
    ground("drygrass")
    soil = mat((0.23, 0.17, 0.08), 0.95, noise=0.8, noise_scale=0.35, bump=0.8)
    for y0, y1 in ((Y - 1.0, Y + 12.0), (Y + 12.0, Y + 40.0), (Y + 40.0, Y + 90.0)):  # 奥の緩い斜面
        bm = bmesh.new()
        bm.faces.new([bm.verts.new(p) for p in ((-80, y0, hill(y0, Y) + 0.004), (90, y0, hill(y0, Y) + 0.004), (90, y1, hill(y1, Y) + 0.004), (-80, y1, hill(y1, Y) + 0.004))])
        mesh_obj("hill", bm, soil)
    pale = [straw_clump(i, (0.52, 0.42, 0.30), 70, 0.06, 0.6) for i in range(4)]
    tan = [straw_clump(10 + i, (0.17, 0.12, 0.065), 90, 0.08, 0.8) for i in range(3)]
    green = [straw_clump(20 + i, (0.055, 0.085, 0.028), 60, 0.07, 0.9) for i in range(2)]
    cx = shot["camera"]["position"][0]
    camy = shot["camera"]["position"][1]
    burnt = []
    for n in range(5200):
        near = n < 2600
        x = cx + (rng.uniform(-4.5, 4.5) if near else rng.uniform(-14, 14))
        y = rng.uniform(Y - 2.0, camy + 1.6) if near else rng.uniform(Y + 14, Y - 3.0)
        d, u = seg_dist(x, y, line)
        kind = rng.random()
        mesh = rng.choice(pale if kind < 0.45 else tan if kind < 0.75 else green)
        h = rng.uniform(0.25, 0.75) if kind < 0.85 else rng.uniform(0.15, 0.35)
        if d < 0.22:
            if rng.random() < 0.65:
                continue
            h *= 0.45
        elif d < 0.7 and y < Y - 5.0:
            h *= 0.6
        k = min(int(u * (len(line) - 1)), len(line) - 2)
        a = u * (len(line) - 1) - k
        if d < 1.8 and y < line[k][1] * (1 - a) + line[k + 1][1] * a:  # 火線の手前は低い青草で、炎が見える
            h *= 0.45
            if rng.random() < 0.55:
                mesh = rng.choice(green)
        o = scatter(mesh, (x, y, hill(y, Y)), h, rng)
        if d < 0.5:
            burnt.append((o, u, h))
    for _ in range(16):  # 手前の長い穂
        scatter(rng.choice(pale), (cx + rng.uniform(-2.5, 3.0), camy + rng.uniform(1.7, 3.0), 0), rng.uniform(0.65, 1.0), rng, tilt=0.5)
    # 燃え跡の黒化と熾 (火線に沿って時刻とともに広がる。流体計算とは独立の塗り分け)
    char = mat((0.008, 0.007, 0.006), 1.0, noise=0.8, noise_scale=0.05)
    ember = mat((0.01, 0.004, 0.002), 0.9, emit=(1.0, 0.18, 0.02), emit_strength=6.0, noise=0)
    marks = []
    for i in range(260):
        u = rng.random()
        j = min(int(u * (len(line) - 1)), len(line) - 2)
        a = u * (len(line) - 1) - j
        x = line[j][0] * (1 - a) + line[j + 1][0] * a + rng.gauss(0, 0.07) + abs(rng.gauss(0, 0.14))
        y = line[j][1] * (1 - a) + line[j + 1][1] * a - abs(rng.gauss(0, 0.12))
        m = ember if i % 9 == 0 else char
        o = sphere((x, y, 0.006), rng.uniform(0.008, 0.016) if m is ember else rng.uniform(0.04, 0.13), m, scale=(1, 1, 0.12), rough=0.3, seed=i % 7, sub=1)
        marks.append((o, u))
    for _ in range(140):  # 手前と隊員の前に立つ高い枯れ茎 (炎や脚を部分的に隠す)
        x, y = cx + rng.uniform(-3.0, 3.2), rng.uniform(Y - 3.5, camy + 2.2)
        if seg_dist(x, y, line)[0] > 0.3 and (y > Y - 5.0 or rng.random() < 0.25):
            scatter(rng.choice(pale), (x, y, 0), rng.uniform(0.6, 0.95), rng, tilt=0.35)
    for _ in range(18):  # 画面手前を横切る白っぽい長い茎
        scatter(rng.choice(pale), (cx + rng.uniform(-2.2, 2.4), camy + rng.uniform(1.5, 2.4), 0), rng.uniform(0.8, 1.15), rng, tilt=0.7)
    stalk = mat((0.55, 0.52, 0.46), 0.8, noise=0.3, noise_scale=0.05, bump=0)
    for _ in range(35):  # 手前で弧を描く灰白の長い茎
        x, y = cx + rng.uniform(-2.4, 2.6), camy + rng.uniform(1.6, 3.6)
        lean, h = rng.uniform(-0.7, 0.7), rng.uniform(0.45, 1.0)
        p1 = (x + lean * 0.35, y - rng.uniform(-0.15, 0.15), h * 0.75)
        cylinder((x, y, 0), p1, 0.004, stalk, r1=0.003, seg=4, caps=False)
        cylinder(p1, (x + lean, p1[1], h * rng.uniform(0.65, 0.95)), 0.003, stalk, r1=0.0012, seg=4, caps=False)
    worker = firefighter(cam.ground(690, 470), 0.98)
    # 樹木: 手前左の太い幹、中景の疎林、奥の林
    big = lichen_bark((0.05, 0.04, 0.032), (0.4, 0.4, 0.36), 6.0, 0.44, Y)
    g = cam.at(10, 300, 4.6)
    cylinder((g[0] - 0.1, g[1], 0), (g[0] + 0.05, g[1], 1.7), 0.2, big, r1=0.16, seg=16)
    cylinder((g[0] + 0.05, g[1], 1.7), (g[0] - 0.15, g[1], 3.6), 0.16, big, r1=0.11, seg=16)
    for i, px in enumerate((150, 265, 335, 440, 520, 575, 750, 800, 905, 1005, 1140, 1240)):
        d = rng.uniform(7.0, 13.0)
        x, y, _ = cam.at(px + rng.uniform(-30, 30), 250, d)
        oak((x, y, hill(y, Y)), rng.uniform(4.0, 6.0), i + 3, Y)
    trunk_bark = lichen_bark((0.028, 0.023, 0.019), (0.45, 0.45, 0.4), 11.0, 0.44, Y)
    for _ in range(38):  # 中景の細く曲がった幹
        x, y, _ = cam.at(rng.uniform(-100, 1380), 250, rng.uniform(8, 24))
        r = rng.uniform(0.035, 0.085)
        mid = (x + rng.uniform(-0.25, 0.25), y, hill(y, Y) + rng.uniform(1.2, 2.0))
        cylinder((x, y, hill(y, Y)), mid, r, trunk_bark, r1=r * 0.8, seg=8, caps=False)
        cylinder(mid, (mid[0] + rng.uniform(-0.5, 0.5), y, mid[2] + rng.uniform(1.2, 2.2)), r * 0.8, trunk_bark, r1=r * 0.35, seg=8, caps=False)
    for i in range(75):
        x, y, _ = cam.at(rng.uniform(-200, 1480), 250, rng.uniform(14, 45))
        oak((x, y, hill(y, Y)), rng.uniform(4.0, 7.0), i + 40, Y, detail=False)
    for i in range(80):
        x, y, _ = cam.at(-250 + i * 22 + rng.uniform(-10, 10), 250, rng.uniform(55, 90))
        broadleaf((x, y, hill(y, Y) + rng.uniform(-0.5, 0.5)), rng.uniform(4, 7.5), 5.0, color=(0.20, 0.22, 0.14), seed=i, trunk=False)
    for _ in range(160):  # 低木と下枝の葉
        x, y, _ = cam.at(rng.uniform(-200, 1480), 250, rng.uniform(9, 36))
        o = link(bpy.data.objects.new("bush", _leaves((0.21, 0.21, 0.12), rng.randrange(6))))
        o.location = (x, y, hill(y, Y) + rng.uniform(0.1, 0.5))
        r = rng.uniform(0.25, 0.7)
        o.scale = (r, r, r * 0.7)
    cam_ob = bpy.context.scene.camera
    base_x = cam_ob.location.x
    wx = worker.location.copy()

    def ignite(u):  # shot の着火時刻 (46 個の火源の 20 番目までは開始時に着火済み) と同じ式
        return (u * 45 - 20) * 0.2

    static_merge(shot, [worker] + [o for o, _ in marks] + [o for o, _, _ in burnt])

    def hook(t):
        for o, u in marks:
            o.hide_render = t < ignite(u)
        for o, u, h in burnt:
            burning = t > ignite(u) + 1.5
            s = h * (0.55 if burning else 1.0)
            o.scale = (h, h, s)
        cam_ob.location.x = base_x + 0.07 * t
        worker.location = (wx.x + 0.07 * t, wx.y, wx.z + 0.025 * abs(math.sin(t * 3.4)))

    return hook


def whirl(shot):
    """Texas A&M の火災旋風装置: 三角形に立てた鋼製スタッドの壁 3 枚と斜め支柱。"""
    world((0.07, 0.16, 0.45), (0.38, 0.48, 0.66), clouds=1.0, cloud_color=(0.8, 0.8, 0.82), cloud_scale=3.2)
    sun((0.15, -0.8, 0.6), 4.0)
    cam = Cam(shot)
    Y = shot["domain"][1]
    ground("asphalt")
    box((3.5, Y - 6.5, -0.04), (60, 22, 0.09), mat((0.30, 0.22, 0.17), 0.95, noise=0.75, noise_scale=0.035, bump=1.0))
    rng = random.Random(4)
    for _ in range(2500):  # 砂利
        px, py = 3.5 + rng.uniform(-7, 7), rng.uniform(Y - 4.5, Y - 11.0)
        sphere((px, py, 0.0), rng.uniform(0.008, 0.022), mat(rng.choice([(0.32, 0.28, 0.25), (0.16, 0.13, 0.11), (0.45, 0.4, 0.36)]), 0.9, noise=0), sub=1)
    galv = mat((0.27, 0.28, 0.285), 0.45, metal=0.8, noise=0.3, noise_scale=0.25, bump=0.15)
    sheet = mat((0.11, 0.115, 0.12), 0.5, metal=0.8, noise=0.4, noise_scale=0.5, bump=0.2)
    hole = mat((0.015, 0.015, 0.015), 0.8, noise=0)
    silver = mat((0.45, 0.46, 0.47), 0.35, metal=0.9, noise=0.25, noise_scale=0.2, bump=0)
    for o in shot["obstacles"]:
        (cx, cy, _), (L, th, H), yaw = o["center"], o["size"], math.radians(o["yaw"])
        along, front = (math.cos(yaw), math.sin(yaw)), (math.sin(yaw), -math.cos(yaw))  # 壁に沿う向きと表側の法線

        def w(u, z, v=0.0):
            return (cx + along[0] * u + front[0] * v, cy + along[1] * u + front[1] * v, z)

        box(w(0, H / 2), (L, 0.03, H), sheet, yaw=yaw)
        n = int(L / 0.2) + 1
        for i in range(n):
            u = -L / 2 + i * L / (n - 1)
            end = i in (0, n - 1)
            for v in (0.045, -0.045):
                box(w(u, H / 2, v), (0.09 if end else 0.04, 0.06, H), galv, yaw=yaw)
            for j in range(14):
                box(w(u, 0.3 + j * 0.33, 0.077), (0.018, 0.004, 0.04), hole, yaw=yaw)
        for z in (0.05, H * 0.83, H):
            box(w(0, z, 0.085), (L, 0.04, 0.09), galv, yaw=yaw)
    # 前面の斜め支柱と地面の枠 (参考映像の画素位置に合わせる)
    beam(cam.ground(205, 668), cam.at(590, 5, 6.85), 0.11, silver)
    beam(cam.ground(1235, 676), cam.at(815, 20, 6.85), 0.11, silver)
    beam(cam.ground(150, 582), cam.at(442, 135, 8.9), 0.08, silver)
    beam(cam.ground(1285, 560), cam.at(1008, 128, 8.9), 0.08, silver)
    for a, b in (((-40, 672), (668, 656)), ((770, 622), (1250, 660)), ((-20, 590), (440, 588)), ((1040, 566), (1300, 574))):
        beam(cam.ground(*a, z=0.06), cam.ground(*b, z=0.06), 0.09, silver)
    for px in (422, 490, 582):
        g = cam.ground(px, 640)
        cylinder(g, (g[0], g[1], 1.0), 0.025, hole, seg=6)
    for px, py in ((848, 615), (1085, 612), (1192, 590)):
        g = cam.ground(px, py)
        cylinder(g, (g[0], g[1], 1.1), 0.03, hole, seg=6)
    # 黄色の区画線・コンクリートの重し・青いバケツ
    beam(cam.ground(60, 718, z=0.012), cam.ground(238, 505, z=0.012), 0.11, mat((0.55, 0.36, 0.02), 0.7, noise=0.3, noise_scale=0.1))
    g = cam.ground(70, 660)
    cylinder(g, (g[0], g[1], 0.42), 0.28, mat((0.28, 0.27, 0.25), 0.9, noise=0.4, noise_scale=0.15))
    g = cam.ground(1220, 610)
    cylinder(g, (g[0], g[1], 0.38), 0.13, mat((0.02, 0.05, 0.25), 0.4))
    # 壁の裏の建屋、遠景の車両・人・樹木
    box(cam.at(410, 345, 13.0), (0.85, 1.5, 6.6), mat((0.42, 0.34, 0.24), 0.9, noise=0.2, noise_scale=0.6), bevel=0.03)
    box(cam.at(1150, 462, 20), (6.0, 1.0, 0.75), mat((0.36, 0.31, 0.25), 0.9, noise=0.2, noise_scale=0.6))
    white = mat((0.75, 0.76, 0.78), 0.3, metal=0.2)
    dark = mat((0.01, 0.01, 0.012), 0.6)
    for px, py, d, sz in ((215, 462, 30, (2.8, 2.0, 1.6)), (360, 466, 36, (1.6, 2.0, 1.7)), (300, 462, 42, (1.4, 2.0, 1.6))):
        p = cam.at(px, py, d)
        box(p, sz, white, bevel=0.3)
        for dx in (-sz[0] * 0.32, sz[0] * 0.32):
            cylinder((p[0] + dx, p[1] - 1.0, 0.38), (p[0] + dx, p[1] - 1.15, 0.38), 0.38, dark, seg=16)
    sphere(cam.at(262, 440, 34), 0.75, white)
    for px, col in ((148, (0.12, 0.2, 0.35)), (163, (0.03, 0.03, 0.04))):
        g = cam.at(px, 472, 27)
        person((g[0], g[1], 0), color=col)
    for i in range(46):
        px = -120 + i * 34 + rng.uniform(-18, 18)
        d = rng.uniform(46, 70)
        top = rng.uniform(268, 360) if (px < 390 or px > 1000) else rng.uniform(330, 400)
        h = cam.at(px, top, d)[2]
        x, y, _ = cam.at(px, 450, d)
        broadleaf((x, y, 0), h, h * rng.uniform(0.6, 0.85), color=(0.045, 0.085, 0.022), seed=i, trunk=i % 3 == 0)
    for i in range(60):
        x, y, _ = cam.at(-150 + i * 27, 450, 80)
        broadleaf((x, y, 0), rng.uniform(4, 6.5), 5.0, color=(0.03, 0.06, 0.02), seed=i + 100, trunk=False)
    static_merge(shot)


# 火災 shot の速度設定 (preview のみ効く。--look '{"samples": 24, "step_scale": 2, "volume_bounces": 1, "max_bounces": 8}' で回2の画質に戻る)
FAST = dict(samples=10, step_scale=3.0, volume_bounces=0, max_bounces=3)

SHOTS = {
    "arff-fuel-fire-iwakuni": {"scene": arff, "look": dict(FIRE, density_scale=3.0, albedo=(0.2, 0.18, 0.17), hot_clear=0.85, flame_sigma=2.5, flame_power=2.0,
                                                          flame_radiance=2.4, emission_power=2.5, emission_start=100, temp_bias=350, emission_tint=(1.0, 0.72, 0.55),
                                                          glare=0.08, view="AgX", exposure=-0.25, **FAST)},
    "ul-fsri-room-flashover": {"scene": room, "look": dict(FIRE, density_scale=4.0, albedo=(0.22, 0.09, 0.065), hot_clear=0.55, flame_sigma=5.0, flame_power=2.0,
                                                         flame_radiance=4.0, emission_power=3.0, emission_start=150, temp_bias=700, emission=0.2,
                                                         emission_tint=(1.0, 0.93, 0.96), glare=0.45, glare_threshold=1.2, view="AgX",
                                                         exposure=0.3, bounces=1, samples=10, step_scale=3.0, max_bounces=4,
                                                         albedo_ramps=[(2, 2.7, 1.7, (0.07, 0.035, 0.028))])},
    "usfs-prescribed-burn-line": {"scene": usfs, "look": dict(FIRE, density_scale=0.55, albedo=(0.5, 0.5, 0.52), hot_clear=0.9, emission=0.1, emission_start=150,
                                                            flame_sigma=9.0, flame_power=1.6, flame_radiance=9.0, emission_power=2.0, temp_bias=900,
                                                            emission_tint=(1.0, 0.92, 0.85), glare=0.15, view="Standard", exposure=0.0, **FAST)},
    "fire-whirl-texas-am": {"scene": whirl, "look": dict(FIRE, density_scale=3.5, albedo=(0.09, 0.085, 0.08), hot_clear=0.9, flame_sigma=3.5, flame_power=4.5,
                                                        flame_radiance=7.0, emission_power=5.0, emission_start=200, temp_bias=180, emission_tint=(1.0, 0.92, 0.85),
                                                        glare=0.08, view="Standard", exposure=-0.7, **dict(FAST, samples=16, step_scale=2.0))},
}
