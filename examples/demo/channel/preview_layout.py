#!/usr/bin/env python3
"""地形レイアウト確認用プレビュー: 岩メッシュ + 静水面だけを低サンプルで描く。"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "..", "out", "channel")
sys.path.insert(0, os.path.join(HERE, "..", "render"))
import bpy, common as C, numpy as np

scene = json.load(open(f"{OUT}/assets/scene.json"))
sc = C.reset_scene((768, 432), 12)
sc.view_settings.exposure = -0.6
C.sky_world(32, 210, 0.25)
cfg = scene["camera"]
cam = C.camera(cfg["pos"], cfg["target"], 35.0)
cam.data.sensor_fit = "VERTICAL"
cam.data.angle_y = math.radians(cfg["vfov_deg"])
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy = 2.2
sun.rotation_euler = (math.radians(52), 0, math.radians(145))
bpy.context.collection.objects.link(sun)

T = np.load(f"{OUT}/assets/terrain.npz")
rock = C.mesh_object("rock", T["verts"], T["faces"],
                     C.material("rock", (0.05, 0.05, 0.05, 1), 0.55))
# 静水面 (小波つき平面)
xs = np.linspace(-0.5, 3.2, 120); ys = np.linspace(-0.6, 2.0, 90)
X, Y = np.meshgrid(xs, ys)
Z = scene["water"] + 0.006 * np.sin(14 * X + 9 * Y) + 0.004 * np.sin(23 * Y - 11 * X)
verts = np.stack([X, Y, Z], -1).reshape(-1, 3).astype(np.float32)
idx = np.arange(120 * 90).reshape(90, 120)
q = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
faces = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]).astype(np.int32)
C.mesh_object("water", verts, faces,
              C.material("water", (0.01, 0.16, 0.18, 1), 0.12,
                         Transmission_Weight=0.4, IOR=1.33))
os.makedirs(f"{OUT}", exist_ok=True)
C.render_still(f"{OUT}/layout_preview.png")
print("preview done", cfg)
