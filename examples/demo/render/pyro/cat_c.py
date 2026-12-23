"""カテゴリ C (粉塵) の背景と見た目。粉塵は発光しない散乱体。"""
import math
import random

import bpy
import bmesh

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


# ── rugeley: 雨上がりの道路脇の群衆、右手の土手の樹林、奥の冷却塔 ──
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

    # 右手の樹林: 画面右ほど高い斜めの稜線 (frac = 画面の横位置, top = 画面の縦位置)
    prof = [(0.47, 0.71), (0.55, 0.62), (0.63, 0.53), (0.70, 0.38), (0.77, 0.24), (0.86, 0.05), (1.05, -0.05)]

    def top_at(f):
        for (f0, t0), (f1, t1) in zip(prof, prof[1:]):
            if f0 <= f <= f1:
                return t0 + (t1 - t0) * (f - f0) / (f1 - f0)
        return prof[-1][1]

    for layer, dist in enumerate((34, 39, 44, 50)):
        for i in range(34):
            f = 0.47 + 0.62 * (i + rng.random()) / 34
            x = 30 + (f - 0.5) * 1.087 * dist
            h = 1.75 + max(0.7 - top_at(f), 0.01) * 0.611 * dist * rng.uniform(0.68, 1.1)
            g = rng.uniform(0.45, 1.35)
            col = (0.095 * g, 0.175 * g, 0.075 * g)
            tree((x, 0, 100 - dist + rng.uniform(-2, 2)), h, width=min(h * 0.6, 4.5), color=col, seed=layer * 100 + i, trunk=False)
            tree((x + rng.uniform(-1, 1), 0, 100 - dist + rng.uniform(-1, 3)), h * rng.uniform(0.35, 0.65), width=3.0, color=col, seed=layer * 100 + i + 50, trunk=False)
    for i in range(400):  # 土手の下草
        f = 0.45 + 0.65 * rng.random()
        d = rng.uniform(31, 40)
        tree((30 + (f - 0.5) * 1.087 * d, -0.4, 100 - d), rng.uniform(0.8, 2.0), width=2.2, color=(0.12, 0.23, 0.06), seed=i, trunk=False)
    treeline(-20, -60, 130, 7, 170, depth=8)
    treeline(48, -2, 9.5, 3.6, 30, depth=4)

    # 群衆 (カメラから 9-14 m)。服の色はばらつかせる
    cols = [(0.015, 0.03, 0.11), (0.012, 0.012, 0.015), (0.012, 0.012, 0.015), (0.14, 0.015, 0.02), (0.02, 0.07, 0.26), (0.08, 0.09, 0.1), (0.04, 0.05, 0.035), (0.03, 0.2, 0.22), (0.3, 0.12, 0.16)]
    for i in range(40):
        d = rng.uniform(10.0, 16.0)
        f = 0.0 + 0.68 * rng.random() if i > 24 else 0.68 * (i + rng.random() * 0.9) / 25
        x = 30 + (f - 0.5) * 1.087 * d
        h = rng.uniform(1.5, 1.86) if i % 9 else 1.15
        col = rng.choice(cols)
        person((x, 0, 100 - d), height=h, seed=i, color=col)
        k = h / 1.75
        r = rng.random()
        if r < 0.3:  # フード
            sphere((x, 1.66 * k, 100 - d + 0.03), 0.15 * k, mat(col, 0.9), scale=(1, 1.1, 1), sub=2)
        elif r < 0.75:  # 髪・帽子
            sphere((x, 1.71 * k, 100 - d + 0.02), 0.128 * k, mat(rng.choice([(0.02, 0.012, 0.008), (0.12, 0.07, 0.03), (0.25, 0.23, 0.2), (0.008, 0.008, 0.01)]), 0.7), scale=(1.05, 0.85, 1.05), sub=2)
        if i % 5 == 0:  # リュック
            sphere((x, 1.22 * k, 100 - d + 0.2), 0.19 * k, mat((0.01, 0.01, 0.012), 0.7), scale=(1, 1.3, 0.7), sub=2)
    # 手前でスマートフォンを掲げる男性と子供
    d = 7.2
    x = 30 + 0.25 * 1.087 * d
    olive = (0.028, 0.035, 0.018)
    person((x, 0, 100 - d), height=1.86, seed=900, color=olive)
    sleeve = mat(olive, 0.9, noise=0.2, noise_scale=0.2)
    cylinder((x + 0.2, 1.42, 100 - d), (x + 0.42, 1.55, 100 - d - 0.25), 0.075, sleeve, seg=8)
    cylinder((x + 0.42, 1.55, 100 - d - 0.25), (x + 0.12, 1.98, 100 - d - 0.35), 0.06, sleeve, seg=8)
    box((x + 0.08, 2.04, 100 - d - 0.36), (0.18, 0.1, 0.02), mat((0.01, 0.01, 0.012), 0.2, noise=0))
    d = 6.0
    person((30 + 0.43 * 1.087 * d, -0.05, 100 - d), height=1.3, seed=901, color=(0.02, 0.05, 0.14))

    towers = []
    for o in shot["obstacles"]:
        c, s = o["center"], o["size"]
        towers.append((cooling_tower(c, s, color=(0.33, 0.22, 0.18)), o))
        rim = cylinder((c[0], s[1] - 0.25, c[2]), (c[0], s[1], c[2]), s[0] * 0.335, mat((0.25, 0.17, 0.14), 0.9), seg=64, caps=False)
        rim.parent = towers[-1][0]
        rim.location = B((0, s[1] - 0.12, 0))

    def hook(t):
        for ob, o in towers:
            u = min(1.0, max(0.0, (t - o["collapse_start"]) / o["collapse_duration"]))
            u2 = u * u
            ob.scale.z = 1.0 - o["sink"] * u2
            ob.rotation_euler.y = math.radians(o["tilt"]) * u2 * 2.5
            ob.rotation_euler.x = math.radians(o["tilt"]) * u2

    pole = mat((0.16, 0.17, 0.18), 0.4, metal=0.8, noise=0)
    x = 30 - 0.33 * 1.087 * 40
    cylinder((x, 0, 60), (x, 9, 60), 0.09, pole)
    box((x + 0.3, 9.0, 60), (0.75, 0.16, 0.25), pole)
    return hook


# ── hna: 高所から見下ろす更地と中国の中層住宅街 ──
def _slab_block(center, size, wall, rng, roof_dark=False, balcony=None):
    """連続窓とバルコニーの帯を持つ集合住宅。"""
    cx, cy, cz = center
    w, h, d = size
    parent = link(bpy.data.objects.new("blk", None))
    parent.location = B((cx, cy - h / 2, cz))
    objs = [box((0, h / 2, 0), (w, h, d), mat(wall, 0.85, noise=0.18, noise_scale=1.5))]
    win = mat((0.035, 0.045, 0.055), 0.2, metal=0.2, noise=0.7, noise_scale=0.9, bump=0)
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
    world((0.62, 0.68, 0.70), (0.84, 0.86, 0.85), strength=0.85, clouds=0.3, cloud_color=(0.92, 0.93, 0.94))
    sun((-0.7, 0.6, 0.35), 3.2, angle=6)
    ground("none")
    box((0, -0.5, 0), (900, 1.0, 900), mat((0.14, 0.065, 0.038), 0.95, noise=0.45, noise_scale=2.5, bump=0.8))
    rng = random.Random(8)
    white, cream, grey, pink, blue = (0.56, 0.57, 0.53), (0.55, 0.50, 0.38), (0.30, 0.31, 0.32), (0.45, 0.33, 0.30), (0.25, 0.36, 0.48)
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
    haze(-220, 260, 60, -220, -20, 0.008)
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
    body = mat((0.55, 0.54, 0.46), 0.85, noise=0.2, noise_scale=1.5)
    dark = mat((0.05, 0.045, 0.04), 0.9, noise=0.6, noise_scale=0.7)
    yellow = mat((0.70, 0.45, 0.07), 0.6, noise=0.15)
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
                objs.append(box((side * (w / 2 + 0.02), y + 0.85, -d * 0.3 + i * d * 0.3), (0.08, 0.75, d * 0.17), dark if low else win))
    objs.append(box((w * 0.1, h + 1.2, -0.5), (w * 0.4, 2.4, d * 0.4), body))
    for ob in objs:
        ob.parent = root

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
    cr.elements[1].position, cr.elements[1].color = 0.40, (0.06, 0.11, 0.17, 1)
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
    for scale, lo, hi, mscale, mlo, col in ((55.0, 0.50, 0.62, 5.0, 0.44, (0.80, 0.66, 0.52, 1)), (9.0, 0.52, 0.80, 3.0, 0.50, (0.62, 0.50, 0.42, 1))):
        fac = mul(mul(step(noise(scale, 4.0, 2.2), lo, hi), step(noise(mscale, 6.0, 3.0), mlo, mlo + 0.14)), mul(step(sep.outputs["Z"], 0.09, 0.2), step(sep.outputs["X"], -0.12, 0.2)))
        mix = N("ShaderNodeMix")
        mix.data_type = "RGBA"
        L(fac, mix.inputs["Factor"])
        L(color, mix.inputs["A"])
        mix.inputs["B"].default_value = col
        color = mix.outputs["Result"]
    bg = N("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.6
    L(color, bg.inputs["Color"])
    out = N("ShaderNodeOutputWorld")
    L(bg.outputs[0], out.inputs[0])


def haboob(shot):
    _altocumulus_world()
    sun((0.92, 0.22, 0.22), 6.0, color=(1.0, 0.62, 0.34), angle=1.0)
    haze(-260, -6, 70, -200, 40, 0.012, (0.80, 0.50, 0.30))
    ground("none")
    box((42, -0.5, 0), (3000, 1.0, 3000), mat((0.07, 0.04, 0.025), 0.95, noise=0.4, noise_scale=4.0))
    haze(-600, 700, 26, -600, -40, 0.004, (0.90, 0.68, 0.48))
    rng = random.Random(5)
    walls = [mat(c, 0.9, noise=0.25, noise_scale=1.0) for c in ((0.10, 0.055, 0.035), (0.16, 0.10, 0.065), (0.06, 0.045, 0.04), (0.20, 0.15, 0.11))]
    red = mat((0.11, 0.022, 0.012), 0.8, noise=0.4, noise_scale=0.5)
    flat = mat((0.30, 0.24, 0.20), 0.8, noise=0.3, noise_scale=1.5)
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
        tree((x, 0, z), rng.uniform(1.2, 3.4), color=(0.022, 0.028, 0.010), seed=i, trunk=False)
    # 手前の屋根と大きな樹木
    for x, z, w, h, d, t in ((33.5, 72, 4.5, 3.6, 4, True), (29, 66, 4, 3.0, 4, True), (37, 62, 3.5, 2.6, 3, True), (51, 70, 9, 3.0, 4.5, False), (55, 62, 7, 3.4, 4, False), (45, 76, 4, 2.0, 3, False), (58, 76, 5, 2.6, 4, False)):
        house(x, z, w, h, d, t)
    for x, z, h in ((38.5, 74, 7.9), (40.6, 73, 7.2), (36.4, 71, 6.4), (39.5, 76, 6.0), (41.8, 75, 5.6), (35.0, 74, 4.8), (45, 68, 4.5), (47, 78, 3.0), (31, 77, 3.6), (43, 80, 2.6)):
        for k in range(3):
            tree((x + rng.uniform(-0.9, 0.9), -k * 0.7, z + rng.uniform(-1, 1)), h, width=h * 0.55, color=(0.028, 0.030, 0.008), seed=int(x * 3) + k, trunk=False)
    # 遠くの岩山 (砂塵に飲み込まれる)
    for x, r, hh in ((60, 7, 3.6), (64, 5, 2.4), (55, 4, 1.8)):
        sphere((x, 0, -14), r, walls[2], scale=(1.3, hh / r, 1.0), rough=0.15, seed=int(x))


SHOTS = {
    "rugeley-cooling-towers-dust": {"scene": rugeley, "look": dict(density_scale=0.8, albedo=(0.97, 0.90, 0.87), density_cut=0.02, bounces=6, debris_color=(0.18, 0.15, 0.13))},
    "hna-building-implosion-dust": {"scene": hna, "look": dict(density_scale=2.6, albedo=(0.90, 0.81, 0.70), density_cut=0.03, bounces=3, anisotropy=0.25, debris_color=(0.16, 0.13, 0.10))},
    "phoenix-haboob-duststorm": {"scene": haboob, "look": dict(density_scale=0.15, albedo=(0.95, 0.77, 0.62), anisotropy=0.15, bounces=4, look="AgX - High Contrast", exposure=0.15)},
}
