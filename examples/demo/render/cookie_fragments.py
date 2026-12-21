"""demo_cookie_crush (--solver rigid) の欠片を描く。

計算と同じ母点からクッキーの各層をボロノイの多面体に切り分け、計算が出力した剛体変換で動かす。
表面の凹凸・焼きむら・チョコ片は描画上の模様。凹凸は位置の関数なので、結合している欠片どうしの割れ面は噛み合う。
"""
import math

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector, noise

import common as C
import cookie_matte as M

# demo_cookie_crush.cpp と同じ寸法 [m]
RC, TB, TC = 0.0225, 0.0045, 0.003
H = 2 * TB + TC


def _prism(y0, y1, radius, waves):
    """縁が波形の円板 (厚み y0..y1)。"""
    bm = bmesh.new()
    n = 168
    ring = []
    for y in (y0, y1):
        verts = []
        for k in range(n):
            th = 2 * math.pi * k / n
            r = radius * (1 + waves * math.cos(28 * th))
            verts.append(bm.verts.new((r * math.cos(th), y, r * math.sin(th))))
        ring.append(verts)
    bm.faces.new(ring[0])
    bm.faces.new(ring[1][::-1])
    for k in range(n):
        bm.faces.new((ring[0][k], ring[1][k], ring[1][(k + 1) % n], ring[0][(k + 1) % n]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def _clip(bm, co, no, fracture):
    geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
    bmesh.ops.bisect_plane(bm, geom=geom, plane_co=co, plane_no=no, clear_outer=True, dist=1e-7)
    edges = [e for e in bm.edges if e.is_boundary]
    if edges:
        for f in bmesh.ops.holes_fill(bm, edges=edges, sides=0)["faces"]:
            f[fracture] = 1


def _cell(seeds, i, y0, y1, radius, waves, flat):
    """母点 i のボロノイ領域で円板を切る。flat は母点の高さを無視する (下の層に付くクリーム)。"""
    bm = _prism(y0, y1, radius, waves)
    fracture = bm.faces.layers.int.new("fracture")
    a = seeds[i]
    for j, b in enumerate(seeds):
        if j == i or not bm.faces:
            continue
        d = b - a
        if flat:
            d = Vector((d.x, 0, d.z))
        mid = (a + b) / 2
        if d.length > 1e-6:
            _clip(bm, mid, d.normalized(), fracture)
    return bm


def _refine(bm, max_edge, amp):
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    for _ in range(5):
        long = [e for e in bm.edges if e.calc_length() > max_edge]
        if not long:
            break
        bmesh.ops.subdivide_edges(bm, edges=long, cuts=1)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
    for v in bm.verts:  # 位置だけで決まる凹凸
        v.co += amp * noise.noise_vector(v.co * 420.0) + 0.5 * amp * noise.noise_vector(v.co * 1300.0)


def _shade(p, chips):
    wave = math.sin(310 * p.x + 1.7) * math.sin(270 * p.z) + math.sin(590 * (p.x + p.z)) * math.sin(430 * (p.x - p.z) + 700 * p.y)
    if any((p - c).length < 0.0021 for c in chips):
        return 1.0
    return min(max(70 + 35 * wave + 30 * noise.noise(p * 900.0), 0), 160) / 255.0


def _sim(v):
    return Vector(C.sim_to_blender((v[0], v[1], v[2])))


def _object(name, bm, mats, chips):
    """bmesh (クッキーの座標系) を Blender の mesh にする。割れ面は材質 1、クリームは材質 0 だけ。"""
    fracture = bm.faces.layers.int["fracture"]
    index = [f[fracture] if len(mats) > 1 else 0 for f in bm.faces]
    shade = [_shade(v.co, chips) for v in bm.verts]
    for v in bm.verts:
        v.co = _sim(v.co)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    me.polygons.foreach_set("material_index", np.array(index, np.int32))
    me.attributes.new("shade", "FLOAT", "POINT").data.foreach_set("value", np.array(shade, np.float32))
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.rotation_mode = "QUATERNION"
    return ob


class Fragments:
    def __init__(self, src, dough, broken):
        cookies, chips, cells, seeds, grains = {}, {}, [], {}, []
        for line in open(f"{src}/frag_def.txt"):
            t = line.split()
            if t[0] == "cookie":
                v = list(map(float, t[2:]))
                cookies[int(t[1])] = (Quaternion(v[:4]), Vector(v[4:]))
            elif t[0] == "chip":
                chips.setdefault(int(t[1]), []).append(Vector(map(float, t[2:])))
            elif t[0] == "cell":
                cells.append(tuple(map(int, t[1:])))
            elif t[0] == "seed":
                seeds.setdefault((int(t[1]), int(t[2])), []).append(Vector(map(float, t[4:])))
            elif t[0] == "grain":
                grains.append((int(t[1]), int(t[2]), float(t[3]), Vector(map(float, t[4:]))))
        self.src, self.cookies = src, cookies
        dm = M.ramp_material("dough", "shade", dough, rough=0.75, bump=0.0006, bump_scale=1100.0)
        bk = M.ramp_material("fracture", "shade", broken, rough=0.85, bump=0.0012, bump_scale=900.0, speckle=0.0)
        cream = M.matte("cream", (0.055, 0.022, 0.01), 0.4)
        self.parts = []  # (欠片番号, クッキー番号, object, 粒の位置 | None)
        self.centers = {}  # object 名 -> 欠片の中心 (クッキーの座標系)
        for f, ck, layer, i in cells:
            y0, y1 = (TC / 2, H / 2) if layer else (-H / 2, -TC / 2)
            s = seeds[(ck, layer)]
            bm = _cell(s, i, y0, y1, RC, 0.025, False)
            if bm.faces:
                _refine(bm, 0.0012, 0.00035)
                self.centers[f"cell{f}"] = sum((v.co for v in bm.verts), Vector()) / len(bm.verts)
                self.parts.append((f, ck, _object(f"cell{f}", bm, [dm, bk], chips[ck]), None))
            else:
                bm.free()
            if layer == 0:
                bm = _cell(s, i, -TC / 2, TC / 2, RC * 0.9, 0.0, True)
                if bm.faces:
                    _refine(bm, 0.0015, 0.00025)
                    self.centers[f"cream{f}"] = sum((v.co for v in bm.verts), Vector()) / len(bm.verts)
                    self.parts.append((f, ck, _object(f"cream{f}", bm, [cream], chips[ck]), None))
                else:
                    bm.free()
        # 粒: 形の違う数種類の塊を使い回す
        shapes = []
        for k in range(6):
            bm = bmesh.new()
            bm.faces.layers.int.new("fracture")
            bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
            for v in bm.verts:
                v.co *= 1.0 + 0.7 * noise.noise(v.co * 1.7 + Vector((k * 5.0, 0, 0)))
            me = bpy.data.meshes.new(f"grain{k}")
            bm.to_mesh(me)
            bm.free()
            me.materials.append(bk)
            me.attributes.new("shade", "FLOAT", "POINT").data.foreach_set("value", np.full(len(me.vertices), 0.15 + 0.07 * k, np.float32))
            shapes.append(me)
        rng = np.random.default_rng(5)
        for f, ck, r, p in grains:
            ob = bpy.data.objects.new(f"g{f}", shapes[f % 6])
            bpy.context.scene.collection.objects.link(ob)
            ob.rotation_mode = "QUATERNION"
            s = r * rng.uniform(0.7, 1.7)
            ob.scale = (s, s, s)
            self.parts.append((f, ck, ob, p))

    def set_frame(self, frame):
        self.set_pose(np.fromfile(f"{self.src}/frags_{frame:05d}.bin", np.float32).reshape(-1, 8))

    def show(self, visible):
        for _, _, ob, _ in self.parts:
            ob.hide_render = not visible

    def set_pose(self, pose):
        """pose: 欠片ごとに (qw, qx, qy, qz, tx, ty, tz, detached)。"""
        for f, ck, ob, grain in self.parts:
            q = Quaternion(pose[f, :4].tolist())
            t = Vector(pose[f, 4:7].tolist())
            qc, o = self.cookies[ck]
            r = q @ qc
            loc = q @ o + t
            if grain is not None:
                loc = loc + r @ grain
                ob.hide_render = pose[f, 7] < 0.5  # 結合している粒は欠片の形に含まれる
            elif pose[f, 7] > 0.25:  # ひびの入った欠片は少し縮めて、割れ目を見せる (描画上の処理)
                c = self.centers[ob.name]
                ob.scale = (0.97, 0.97, 0.97)
                loc = loc + r @ (c * 0.03)
            else:
                ob.scale = (1, 1, 1)
            ob.location = _sim(loc)
            ob.rotation_quaternion = (r.w, r.x, -r.z, r.y)  # 座標系の変換 (x, y, z) -> (x, -z, y)


class Chunks:
    """demo_cookie_latte がマグへ塊のまま移した欠片。ミルクの中では塊ごとの粒子の動きに剛体変換を当てはめる。"""

    def __init__(self, shot_dir, dough, broken):
        self.fragments = Fragments(shot_dir, dough, broken)
        raw = np.fromfile(f"{shot_dir}/chunks.bin", np.uint8).tobytes()
        n = int(np.frombuffer(raw, np.uint32, 1)[0])
        self.pose = np.frombuffer(raw, np.float32, 9 * n, 4).reshape(n, 9)
        off = 4 + 36 * n
        self.parts = []  # crumb, filling の順: (塊番号, 初期位置)
        for _ in range(2):
            cnt = int(np.frombuffer(raw, np.uint32, 1, off)[0])
            rec = np.frombuffer(raw, np.dtype([("body", "<u4"), ("p", "<f4", 3)]), cnt, off + 4)
            self.parts.append((rec["body"].astype(np.int64), rec["p"].astype(float)))
            off += 4 + 16 * cnt

    def set_particles(self, positions):
        """positions = (crumb の位置, filling の位置)。初期位置からの剛体変換を塊ごとに最小二乗で求めて欠片を置く。"""
        body = np.concatenate([b for b, _ in self.parts])
        p0 = np.concatenate([p for _, p in self.parts])
        p1 = np.concatenate(positions)
        assert len(p0) == len(p1)
        transforms = {}
        for b in np.unique(body):
            a, c = p0[body == b], p1[body == b]
            ca, cc = a.mean(0), c.mean(0)
            u, _, vt = np.linalg.svd((a - ca).T @ (c - cc))
            d = np.sign(np.linalg.det(u @ vt))
            rot = (u @ np.diag([1, 1, d]) @ vt).T if len(a) >= 3 else np.eye(3)
            transforms[int(b)] = (Matrix(rot.tolist()).to_quaternion(), Vector((cc - rot @ ca).tolist()))
        pose = np.zeros((len(self.pose), 8))
        for i, row in enumerate(self.pose):
            q, t = Quaternion(row[:4].tolist()), Vector(row[4:7].tolist())
            if int(row[8]) in transforms:
                rq, rt = transforms[int(row[8])]
                q, t = rq @ q, rq @ t + rt
                pose[i] = (*q, *t, row[7])
            else:
                pose[i] = (1, 0, 0, 0, 0, -1, 0, 0)  # 粒子を持たない欠片は机の下へ
        self.fragments.set_pose(pose)
