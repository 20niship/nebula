"""カテゴリ A (火球・キノコ雲) の背景と見た目。"""
import bpy
from scene_common import *  # noqa: F401,F403

# 火球の共通設定。AgX は鮮やかな橙が白っぽくなるので Standard を使う
FIREBALL = dict(view="Standard", density_scale=14, albedo=(0.2, 0.18, 0.17), emission=14, flame_emission=1.6,
                temp_scale=1.25, temp_bias=550, emission_start=250, emission_power=2.0, glare=0.12)


def checker(c1, c2, size, y0):
    """市松の目の基準を y = y0 に置いた checker_mat (目の位置はワールド座標で決まるため)。"""
    m = checker_mat(c1, c2, size)
    mapping = next(n for n in m.node_tree.nodes if n.type == "MAPPING")
    mapping.inputs["Location"].default_value = (0, -y0, 0.01)
    return m


def embergen(shot):
    Y = shot["domain"][1]
    bpy.context.scene.cycles.transparent_max_bounces = 64  # 8 だと薄い体積の影が地面に黒い輪郭で残る
    world((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    sun((0.45, -0.45, 0.8), 3.0)
    sun((-0.5, -0.3, 0.8), 0.9).data.use_shadow = False  # 影が黒くつぶれないための補助光
    box((6, Y - 6, -0.15), (16, 16, 0.3), checker((0.3, 0.3, 0.3), (0.42, 0.42, 0.42), 0.6, Y))


def refloop(shot):
    Y = shot["domain"][1]
    bpy.context.scene.cycles.transparent_max_bounces = 64
    world((0.10, 0.19, 0.36), (0.22, 0.32, 0.45), clouds=0.75, cloud_color=(0.62, 0.66, 0.72), cloud_scale=2.6)
    sun((0.45, -0.55, 0.75), 3.2)
    sun((-0.5, -0.2, 0.8), 0.8).data.use_shadow = False  # 影が黒くつぶれないための補助光
    ground("none")
    box((6, Y + 100, -0.15), (600, 300, 0.3), checker((0.07, 0.055, 0.035), (0.10, 0.08, 0.055), 0.6, Y))
    box((6, Y + 900, -0.2), (3000, 1300, 0.3), mat((0.06, 0.12, 0.22), 0.6, noise=0))


def houdini(shot):
    world((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    sun((0.3, -0.6, 0.8), 2.0)


def haze_disc(center, radius, thick, color, density=0.06, glow=1.0, seed=0):
    """薄い円盤状の体積 (ウィルソン雲・水平の層雲)。流体計算には無い現象を描くための演出。"""
    import bmesh

    m = bpy.data.materials.new("haze%d" % seed)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new
    tc = N("ShaderNodeTexCoord")
    ln = N("ShaderNodeVectorMath")
    ln.operation = "LENGTH"
    L(tc.outputs["Object"], ln.inputs[0])
    noise = N("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.5
    noise.inputs["Detail"].default_value = 5.0
    mp = N("ShaderNodeMapping")
    mp.inputs["Location"].default_value = (seed * 1.7, seed * 0.9, 0)
    mp.inputs["Scale"].default_value = (1.0, 1.0, 3.0)
    L(tc.outputs["Object"], mp.inputs["Vector"])
    L(mp.outputs["Vector"], noise.inputs["Vector"])

    def op(o, a, b):
        n = N("ShaderNodeMath")
        n.operation = o
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L(v, n.inputs[i])
        return n.outputs[0]

    fall = op("MAXIMUM", op("SUBTRACT", 1.0, op("POWER", ln.outputs["Value"], 2.0)), 0.0)
    nz = op("MAXIMUM", op("MULTIPLY", op("SUBTRACT", noise.outputs["Fac"], 0.38), 5.0), 0.0)
    dens = op("MULTIPLY", op("MULTIPLY", fall, nz), 1.0)
    dmul = N("ShaderNodeMath")
    dmul.operation = "MULTIPLY"
    L(dens, dmul.inputs[0])
    dmul.inputs[1].default_value = density
    ab = N("ShaderNodeVolumeAbsorption")
    ab.inputs["Color"].default_value = (0, 0, 0, 1)
    L(dmul.outputs[0], ab.inputs["Density"])
    em = N("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1)
    emul = N("ShaderNodeMath")
    emul.operation = "MULTIPLY"
    L(dmul.outputs[0], emul.inputs[0])
    emul.inputs[1].default_value = glow
    L(emul.outputs[0], em.inputs["Strength"])
    add = N("ShaderNodeAddShader")
    L(ab.outputs[0], add.inputs[0])
    L(em.outputs[0], add.inputs[1])
    out = N("ShaderNodeOutputMaterial")
    L(add.outputs[0], out.inputs["Volume"])
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
    o = mesh_obj("haze", bm, m)
    o.location = center
    o.scale = (radius, radius * 0.6, thick)
    return o


def track(keys, t):
    """(時刻, 値...) の列を線形補間する。"""
    if t <= keys[0][0]:
        return keys[0][1:]
    for a, b in zip(keys, keys[1:]):
        if t <= b[0]:
            u = (t - a[0]) / (b[0] - a[0])
            return tuple(x + (y - x) * u if not isinstance(x, tuple) else tuple(i + (j - i) * u for i, j in zip(x, y)) for x, y in zip(a[1:], b[1:]))
    return keys[-1][1:]


def moab_site(shot):
    Y = shot["domain"][1]
    world((0.18, 0.31, 0.56), (0.42, 0.46, 0.48), strength=1.1, clouds=0.15)
    sun((-0.8, -0.35, 0.45), 5.6, color=(1.0, 0.9, 0.76))
    sun((0.75, -0.6, 0.3), 0.45, color=(0.36, 0.45, 0.85)).data.use_shadow = False  # 影側の青紫 (空と地面の照り返し)
    box((0, Y + 300, -0.15), (3000, 1400, 0.3), mat((0.11, 0.068, 0.012), 0.97, noise=0.6, noise_scale=7.0, bump=0))
    treeline(Y + 260, -220, 260, 11, 420, depth=18)
    for k in range(5):
        box((-2 + k * 1.7, Y - 40 + k * 2, 0.25), (0.5, 0.5, 0.5), mat((0.7, 0.7, 0.68), 0.7))
    # 起爆の閃光: 画面の飽和と自動露出の戻りを模した演出 (流体計算には含まれない)
    cx = shot["domain"][0] / 2
    flash = [haze_disc((cx, Y - (cx + 3), 2.5), 7.0, 5.0, (1.0, 0.9, 0.75), 0.025, 11.0, 5), haze_disc((cx, Y - (cx + 3), 9.0), 3.0, 11.0, (1.0, 0.82, 0.8), 0.016, 5.0, 6)]
    flash_light = point_light((cx, Y - cx, 3.0), 0.0, (1.0, 0.85, 0.6), 3.0)
    view = bpy.context.scene.view_settings
    ramp = next(n for n in bpy.context.scene.world.node_tree.nodes if n.type == "VALTORGB").color_ramp
    blue = [tuple(e.color) for e in ramp.elements]

    def hook(t):
        k = max(0.0, 1.0 - t / 0.14)
        for o in flash:
            o.hide_render = k <= 0.0
        flash_light.data.energy = 2.5e4 * k + 6.0e3 * max(0.0, 1.0 - t / 1.2)
        g = track([(0.0, 1.0), (1.2, 1.0), (2.6, 0.0)], t)[0]  # 初期のフィルムの色かぶり
        for e, c in zip(ramp.elements, blue):
            e.color = (c[0] * (1 + 0.15 * g), c[1] * (1 + 0.02 * g), c[2] * (1 - 0.42 * g), 1)
        view.exposure = track([(0.0, 0.55), (0.15, -0.35), (1.2, -0.45), (2.2, 0.0)], t)[0]

    return hook


def castle(shot):
    Y = shot["domain"][1]
    world((0.85, 0.42, 0.05), (1.0, 0.72, 0.18), strength=0.9, clouds=0.25, cloud_color=(1.0, 0.8, 0.3))
    light = sun((-0.55, -0.7, 0.45), 5.5, color=(1.0, 0.92, 0.58))
    box((24, Y + 600, -0.2), (3000, 2000, 0.4), mat((0.16, 0.075, 0.012), 0.45, noise=0.4, noise_scale=3.0))
    # ウィルソン雲の円盤 (衝撃波後の凝結)。(オブジェクト, 出現時刻, 消える時刻) は計算時刻 [s]
    discs = [
        (haze_disc((24, Y - 24, 25), 26, 1.1, (1.0, 0.95, 0.5), 0.16, 1.3, 1), 1.2, 99.0),
        (haze_disc((20, Y - 30, 21), 20, 0.7, (1.0, 0.92, 0.45), 0.18, 1.2, 2), 1.6, 9.0),
        (haze_disc((28, Y - 20, 17.5), 24, 0.6, (1.0, 0.86, 0.34), 0.12, 1.1, 3), 2.0, 12.0),
    ]
    for i, (x, z, r) in enumerate(((-30, 3.5, 40), (55, 5.0, 46), (10, 2.0, 60), (70, 10.0, 30), (-20, 12.0, 26))):
        haze_disc((x, Y + 60 + 5 * i, z), r, 0.8, (1.0, 0.62, 0.16), 0.08, 0.85, 10 + i)
    w = bpy.context.scene.world.node_tree
    ramp = next(n for n in w.nodes if n.type == "VALTORGB").color_ramp
    bg = next(n for n in w.nodes if n.type == "BACKGROUND")
    #       時刻, 地平線, 天頂, 明るさ (フィルムの露出と色の推移)
    sky = [
        (0.0, (1.0, 0.16, 0.05), (0.55, 0.02, 0.02), 0.9),
        (1.0, (1.0, 0.55, 0.12), (0.8, 0.25, 0.04), 1.1),
        (2.6, (0.95, 0.85, 0.2), (0.75, 0.55, 0.06), 1.1),
        (6.0, (1.0, 0.72, 0.18), (0.8, 0.4, 0.05), 0.95),
        (10.0, (0.55, 0.16, 0.03), (0.06, 0.02, 0.01), 0.75),
        (13.0, (0.07, 0.025, 0.012), (0.004, 0.002, 0.003), 0.7),
        (15.5, (0.012, 0.006, 0.005), (0.0008, 0.0008, 0.0015), 0.7),
    ]

    # 終盤の暗い空で傘と柱の内側に残る熱の照り返し (流体からは計算しない点光源の演出)
    glows = [(point_light((24, Y - 26, 26), 0.0, (1.0, 0.72, 0.45), 8.0), 160000.0), (point_light((22, Y - 26, 16), 0.0, (1.0, 0.5, 0.22), 7.0), 12000.0)]

    def hook(t):
        for li, energy in glows:
            li.data.energy = energy * track([(0, 0.0), (8.0, 0.0), (11.5, 0.22), (15.0, 1.2)], t)[0]
        horizon, zenith, strength = track(sky, t)
        ramp.elements[0].color = (*horizon, 1)
        ramp.elements[1].color = (*[a * 0.6 + b * 0.4 for a, b in zip(horizon, zenith)], 1)
        ramp.elements[2].color = (*zenith, 1)
        bg.inputs["Strength"].default_value = strength
        light.data.energy = track([(0, 1.0), (2.6, 7.0), (10.0, 7.0), (15.5, 2.6)], t)[0]
        for o, t0, t1 in discs:
            o.hide_render = not (t0 <= t <= t1)

    return hook


def bleve(shot):
    Y = shot["domain"][1]
    world((0.22, 0.20, 0.20), (0.50, 0.33, 0.24), clouds=0.3, cloud_color=(0.4, 0.3, 0.25))
    light = sun((0.5, -0.6, 0.55), 2.2, color=(1.0, 0.85, 0.7))
    ground("dirt", center=(0, Y, 0))
    treeline(Y + 45, -90, 130, 9, 240, color=(0.02, 0.035, 0.012), depth=8)
    m = mat((0.45, 0.43, 0.40), 0.45, metal=0.5, noise=0.3, noise_scale=0.8)
    cylinder((14.5, Y - 19.5, 1.6), (21.5, Y - 19.5, 1.6), 1.3, m)
    for x in (14.5, 21.5):
        sphere((x, Y - 19.5, 1.6), 1.3, m, scale=(0.6, 1, 1))
    for x in (15.5, 18, 20.5):
        box((x, Y - 19.5, 0.25), (0.5, 2.8, 0.5), mat((0.1, 0.08, 0.06), 0.9))
    sand = mat((0.33, 0.20, 0.09), 0.97, noise=0.35, noise_scale=1.2, bump=1.0)
    for x, y, r in ((5, Y - 22, 6), (10, Y - 26, 4), (31, Y - 23, 5.5), (36, Y - 18, 6), (-2, Y - 18, 7)):
        sphere((x, y, -r * 0.45), r, sand, scale=(1.4, 1.0, 0.9), rough=0.07, seed=int(x))
    # 手前の試験架台と残骸。流体の領域 (y >= 0) より手前に置き、炎と煙の前のシルエットにする
    iron = mat((0.012, 0.008, 0.006), 0.85, metal=0.3, noise=0.3, noise_scale=0.3)
    for x, y, h, lean, r in ((14.6, Y - 38.5, 5.2, 0.35, 0.18), (16.0, Y - 37.5, 3.4, -0.3, 0.13), (20.8, Y - 38.0, 4.4, -0.55, 0.17), (22.4, Y - 39.0, 2.6, 0.7, 0.12)):
        cylinder((x, y, 0), (x + lean, y, h), r, iron, seg=8)
        cylinder((x + lean, y, h), (x + lean * 3, y - 0.3, h * 0.8), r * 0.6, iron, seg=6)
    cylinder((14.7, Y - 38.5, 3.2), (16.1, Y - 37.5, 2.3), 0.07, iron, seg=6)
    cylinder((20.5, Y - 38.0, 2.8), (22.8, Y - 39.0, 1.9), 0.07, iron, seg=6)
    cylinder((15.5, Y - 39.0, 0.25), (19.0, Y - 38.2, 0.9), 0.16, iron, seg=8)
    for i, (x, y, r) in enumerate(((16.8, Y - 38.0, 0.75), (19.2, Y - 39.0, 0.55), (13.4, Y - 40.0, 0.6), (23.0, Y - 37.5, 0.8), (18.0, Y - 37.0, 0.4))):
        sphere((x, y, r * 0.25), r, iron, scale=(1.6, 1.0, 0.7), rough=0.55, seed=i, sub=3)
    w = bpy.context.scene.world.node_tree
    ramp = next(n for n in w.nodes if n.type == "VALTORGB").color_ramp
    fire = point_light((18, Y - 27, 6), 0.0, (1.0, 0.45, 0.15), 3.0)

    def hook(t):
        k = track([(0.0, 1.0), (0.6, 1.0), (3.0, 0.8), (7.2, 0.6)], t)[0]
        ramp.elements[0].color = (0.5 + 0.3 * k, 0.33 - 0.06 * k, 0.24 - 0.14 * k, 1)
        ramp.elements[2].color = (0.22 + 0.2 * k, 0.20 - 0.08 * k, 0.20 - 0.15 * k, 1)
        fire.data.energy = track([(0.0, 4.0e4), (0.25, 5.0e3), (3.0, 8.0e3), (5.1, 7.0e4), (7.2, 6.0e4)], t)[0]
        # 後半は煙越しの拡散光で白っぽい橙の霞になる (参考のカメラの露出上昇を模す)
        light.data.energy = track([(0.0, 2.2), (3.0, 3.5), (7.2, 9.0)], t)[0]
        light.data.color = track([(0.0, (1.0, 0.85, 0.7)), (3.0, (1.0, 0.85, 0.7)), (5.1, (1.0, 0.45, 0.1))], t)[0]
        bpy.context.scene.view_settings.exposure = track([(0.0, 1.3), (0.3, 0.0), (1.6, 0.0), (3.1, 0.45), (5.1, 1.45), (7.2, 2.3)], t)[0]

    return hook


def petrol(shot):
    Y = shot["domain"][1]
    world((0.10, 0.09, 0.07), (0.17, 0.14, 0.10))
    sun((-0.6, -0.5, 0.6), 2.5, color=(1.0, 0.9, 0.75))
    ground("dirt", center=(0, Y, 0))
    import random

    rng = random.Random(4)
    stone = mat((0.16, 0.13, 0.09), 0.95, noise=0.5, noise_scale=0.08)
    for _ in range(900):
        x, y = rng.uniform(-1, 10), Y - rng.uniform(-1, 8)
        sphere((x, y, 0.0), rng.uniform(0.01, 0.045), stone, rough=0.3, seed=rng.randint(0, 9), sub=1)
    white = mat((0.75, 0.73, 0.68), 0.3, noise=0.1)
    cylinder((4.5, Y - 4.5, 0), (4.5, Y - 4.5, 0.38), 0.13, white, r1=0.17)
    box((4.5, Y - 4.33, 0.6), (0.4, 0.16, 0.42), white, bevel=0.03)
    view = bpy.context.scene.view_settings

    def hook(t):
        # 参考は閃光の後と燃え尽きた後に露出が落ちて煙が暗く写る
        view.exposure = track([(0.0, 0.0), (0.06, -0.8), (0.3, -0.7), (0.45, 0.0), (0.6, 0.45), (0.8, 0.45), (1.05, -2.3)], t)[0]

    return hook


SHOTS = {
    "embergen-gasoline-explosion": {"scene": embergen, "look": dict(FIREBALL, hot_clear=0.6, temp_bias=1100, emission=120, emission_start=260, emission_power=2.4, density_scale=45, albedo=(0.24, 0.23, 0.23), dense_albedo=((0.02, 0.018, 0.018), 0.25, 1.0))},
    "ground_explosion_refloop": {"scene": refloop, "look": dict(FIREBALL, hot_clear=0.65, density_scale=45, bounces=2, albedo=(0.8, 0.66, 0.52), glare=0.1, emission=30, temp_bias=1400, emission_start=300, emission_power=2.2, emission_tint=(1.0, 0.9, 0.8))},
    "houdini-pyro-fireball": {"scene": houdini, "look": dict(FIREBALL, hot_clear=0.65, albedo=(0.34, 0.33, 0.32), emission=110, temp_bias=2200, emission_start=280, emission_power=2.4, density_scale=40, emission_tint=(1.0, 0.72, 0.8), glare=0.05)},
    "moab-ground-fireball": {"scene": moab_site, "look": dict(FIREBALL, density_scale=4.6, anisotropy=0.15, step_scale=1.2, albedo_ramps=[(2, 0.8, 3.5, (0.72, 0.55, 0.36))], bounces=4, albedo=(0.86, 0.85, 0.83), emission=6, flame_emission=0.8, temp_bias=1500, emission_start=420, glare=0.35, glare_threshold=1.2)},
    "moab-dust-ring": {"scene": moab_site, "look": dict(FIREBALL, density_scale=4.6, anisotropy=0.15, step_scale=1.2, albedo_ramps=[(2, 0.8, 3.5, (0.72, 0.55, 0.36))], bounces=4, albedo=(0.85, 0.83, 0.79), emission=6, flame_emission=0.8, temp_bias=1500, emission_start=420, glare=0.3)},
    "castle-bravo-mushroom": {"scene": castle, "look": dict(FIREBALL, density_scale=2.0, bounces=4, albedo=(0.98, 0.95, 0.74), emission_mask=0.15, emission=0.7, flame_emission=0.3, temp_scale=0.9, temp_bias=2100, emission_start=60, emission_power=1.5, emission_tint=(1.0, 0.95, 0.55), glare=0.5)},
    "bam-castor-bleve": {"scene": bleve, "look": dict(FIREBALL, hot_clear=0.5, samples=18, step_scale=1.85, dense_albedo=((0.14, 0.065, 0.028), 0.8, 3.0), density_scale=3.0, bounces=1, albedo=(0.72, 0.42, 0.22), emission=2.1, flame_emission=0.45, temp_bias=800, temp_scale=1.0, emission_start=180, emission_power=1.6, emission_tint=(1.0, 0.6, 0.36), glare=0.05)},
    "slowmo-petrol-fireball": {"scene": petrol, "look": dict(FIREBALL, hot_clear=0.55, density_scale=30, albedo=(0.86, 0.86, 0.88), hot_albedo=(0.3, 0.27, 0.24), bounces=2, emission=40, flame_emission=2.0, temp_bias=950, emission_start=420, debris_color=(0.03, 0.025, 0.02))},
}
