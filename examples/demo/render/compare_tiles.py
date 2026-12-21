# /// script
# dependencies = ["pillow"]
# ///
"""参照フレームと生成画像を、上下に並べたタイル画像にする。
usage: uv run compare_tiles.py spec.json
spec: [{"out": "cut1.jpg", "cells": [["0:64", "ref.jpg", "gen.png"], ...]}, ...]
"""
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

W, H, BAR, SIDE = 480, 270, 26, 34
FONTS = ("/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
font = next((ImageFont.truetype(f, 16) for f in FONTS if os.path.exists(f)), None) or ImageFont.load_default(16)

for cut in json.load(open(sys.argv[1])):
    cells = cut["cells"]
    sheet = Image.new("RGB", (SIDE + W * len(cells), BAR + 2 * H + 4), (17, 17, 17))
    d = ImageDraw.Draw(sheet)
    for row, name in enumerate(("参照", "生成")):
        d.multiline_text((8, BAR + row * (H + 4) + H // 2 - 20), "\n".join(name), font=font, fill=(230, 230, 230))
    for i, (label, ref, gen) in enumerate(cells):
        x = SIDE + i * W
        d.text((x + 6, 4), label, font=font, fill=(230, 230, 230))
        for row, path in enumerate((ref, gen)):
            sheet.paste(Image.open(path).convert("RGB").resize((W - 4, H)), (x, BAR + row * (H + 4)))
    sheet.save(cut["out"], quality=88)
    print(cut["out"], sheet.size)
