#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["pyvista", "numpy"]
# ///
"""LBM の .vti 出力を PyVista で描画する (2D/3D 両対応、オフスクリーン可)。

nebula の LBM は可視化を自作せず、物理演算 + VTK (.vti) / CSV 出力に徹する。
このスクリプトは lbm_cavity2d / lbm_cylinder2d / lbm_cavity3d が書いた
.vti (density / velocity / vorticity / speed / solid_mask) を読んで描画する。

使い方:
  # 対話表示 (2D はそのまま、3D は中央 z スライス)
  uv run tools/lbm_view.py cavity2d.vti --scalar vorticity
  # PNG 出力 (オフスクリーン。表示のない環境では xvfb-run を前置する)
  xvfb-run -a python tools/lbm_view.py cavity3d.vti --screenshot out.png \
      --scalar speed --slice z --slice-pos 0.5 --streamlines --glyphs
  # 3D ボリュームレンダリング / 速度ベクトル glyph のみ等
  python tools/lbm_view.py cavity3d.vti --volume --screenshot vol.png
  python tools/lbm_view.py cylinder2d.vti --glyphs --glyph-stride 4 \
      --screenshot glyph.png

依存: tools/requirements-lbm-view.txt (pyvista, numpy)。
ヘッドレス環境では Xvfb + ソフトウェア GL (llvmpipe) でオフスクリーン描画できる。
"""
import argparse
import os
import sys


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Render nebula LBM .vti output with PyVista")
    p.add_argument("vti", help="input .vti file")
    p.add_argument("--scalar", default="speed",
                   help="scalar field to color by: speed|density|vorticity "
                        "(z component)|vorticity_mag|solid_mask|<any point array> "
                        "(default: speed)")
    p.add_argument("--screenshot", default=None,
                   help="save PNG (off-screen) instead of opening a window")
    p.add_argument("--window-size", nargs=2, type=int, default=[1280, 960],
                   metavar=("W", "H"), help="render window / PNG size (default 1280x960)")
    p.add_argument("--cmap", default="turbo", help="colormap (default: turbo)")
    p.add_argument("--clim", nargs=2, type=float, default=None, metavar=("MIN", "MAX"),
                   help="color limits (default: data range; vorticity is symmetrized)")
    p.add_argument("--background", default="white", help="background color (default: white)")
    p.add_argument("--show-edges", action="store_true", help="show mesh edges")
    # 3D 表示モード
    p.add_argument("--slice", default=None, choices=["x", "y", "z"],
                   help="slice normal axis for 3D data (default: z)")
    p.add_argument("--slice-pos", type=float, default=0.5,
                   help="slice position as fraction 0..1 along the axis (default: 0.5)")
    p.add_argument("--volume", action="store_true",
                   help="3D volume rendering instead of a slice (ignored for 2D)")
    p.add_argument("--opacity", default="sigmoid",
                   help="volume opacity transfer function (default: sigmoid)")
    # ベクトル表示
    p.add_argument("--streamlines", action="store_true", help="overlay streamlines")
    p.add_argument("--glyphs", action="store_true", help="overlay velocity arrow glyphs")
    p.add_argument("--glyph-stride", type=int, default=0,
                   help="glyph subsampling stride in points (0 = auto spatial binning, ~1200 arrows)")
    p.add_argument("--no-solid", action="store_true", help="do not overlay solid_mask")
    p.add_argument("--title", default=None, help="title text drawn on the image")
    return p


def resolve_scalar(grid, name: str) -> str:
    """--scalar 指定を実在する点配列名へ解決する (渦度は派生配列を作る)。"""
    import numpy as np

    if name in ("vorticity", "vorticity_z", "vorticity_mag"):
        if "vorticity" not in grid.array_names:
            raise SystemExit(f"error: {name} requested but no 'vorticity' array "
                             f"(arrays: {grid.array_names})")
        vort = np.asarray(grid["vorticity"], dtype=float)
        if vort.ndim == 2 and vort.shape[1] == 3:
            grid["vorticity_z"] = vort[:, 2]
            grid["vorticity_mag"] = np.linalg.norm(vort, axis=1)
        else:  # スカラー渦度として書かれた場合
            grid["vorticity_z"] = vort.ravel()
            grid["vorticity_mag"] = np.abs(vort.ravel())
        return "vorticity_mag" if name == "vorticity_mag" else "vorticity_z"
    if name not in grid.array_names:
        raise SystemExit(f"error: scalar '{name}' not in {grid.array_names}")
    return name


def seed_points(pv, mesh, per_axis: int = 16):
    """streamlines の種点: 表示メッシュの bounds 内に格子状に配置する。"""
    import numpy as np

    b = mesh.bounds  # xmin xmax ymin ymax zmin zmax
    axes = []
    for lo, hi in ((b[0], b[1]), (b[2], b[3]), (b[4], b[5])):
        if hi - lo > 1e-12:
            axes.append(np.linspace(lo, hi, per_axis + 2)[1:-1])
        else:
            axes.append(np.array([lo]))
    xx, yy, zz = np.meshgrid(*axes, indexing="ij")
    pts = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    return pv.PolyData(pts)


def glyph_mesh(pv, mesh, stride: int):
    """速度ベクトルの矢印 glyph を作る (点数を間引いてから glyph 化)。"""
    import numpy as np

    if "velocity" not in mesh.array_names:
        return None
    pts = np.asarray(mesh.points)
    vel = np.asarray(mesh["velocity"], dtype=float)
    if stride > 0:
        idx = np.arange(0, len(pts), stride)
    else:
        # 自動: 空間ビンで間引く (x最速の線形間引きだと列状に偏るため)。
        # 目標 ~1200 本。stride 指定時はその線形間引きを使う。
        target = 1200
        span = np.ptp(pts, axis=0)
        active = span > 1e-12
        if len(pts) <= target or not active.any():
            idx = np.arange(len(pts))
        else:
            vol = float(np.prod(span[active]))
            bin_size = (vol / target) ** (1.0 / int(active.sum()))
            keys = np.floor((pts - pts.min(axis=0)) / bin_size).astype(np.int64)
            _, idx = np.unique(keys, axis=0, return_index=True)
            idx.sort()
    sub = pv.PolyData(pts[idx])
    sub["velocity"] = vel[idx]
    speed = np.linalg.norm(vel[idx], axis=1)
    sub["speed"] = speed
    diag = float(np.linalg.norm(np.ptp(pts, axis=0))) or 1.0
    smax = float(speed.max()) if speed.size else 0.0
    if smax <= 0:
        return None
    factor = 0.04 * diag / smax  # 最大矢印長 = 対角の 4%
    return sub.glyph(orient="velocity", scale="speed", factor=factor)


def main() -> int:
    args = build_parser().parse_args()
    try:
        import pyvista as pv
    except ImportError:
        print("pyvista is not installed. Run: uv run tools/lbm_view.py ... "
              "or pip install -r tools/requirements-lbm-view.txt", file=sys.stderr)
        return 1

    grid = pv.read(args.vti)
    print(f"{args.vti}: dimensions={grid.dimensions} arrays={grid.array_names}")
    scalar = resolve_scalar(grid, args.scalar)

    dims = grid.dimensions
    is_3d = dims[2] > 1
    volume = bool(args.volume and is_3d)
    if args.volume and not is_3d:
        print("note: --volume ignored for 2D data", file=sys.stderr)

    # 表示対象メッシュ: 3D はスライス (volume 時は全体)、2D はそのまま
    if is_3d and not volume:
        normal = args.slice or "z"
        axis = "xyz".index(normal)
        spacing = grid.spacing[axis] if hasattr(grid, "spacing") else 1.0
        origin = list(grid.origin) if hasattr(grid, "origin") else [0.0, 0.0, 0.0]
        center = [origin[i] + 0.5 * (dims[i] - 1) *
                  (grid.spacing[i] if hasattr(grid, "spacing") else 1.0)
                  for i in range(3)]
        center[axis] = origin[axis] + args.slice_pos * (dims[axis] - 1) * spacing
        mesh = grid.slice(normal=normal, origin=center)
    else:
        mesh = grid

    clim = args.clim
    if clim is None and scalar == "vorticity_z":
        import numpy as np
        m = float(np.abs(np.asarray(grid[scalar])).max()) or 1.0
        clim = [-m, m]  # 渦度は符号付きなので対称レンジ

    off_screen = args.screenshot is not None
    plotter = pv.Plotter(off_screen=off_screen, window_size=args.window_size)
    plotter.set_background(args.background)

    if volume:
        plotter.add_volume(grid, scalars=scalar, cmap=args.cmap,
                           opacity=args.opacity, clim=clim)
    else:
        # 固体内部は NaN にして灰色で塗る (同一平面の重ね描きは z-fighting する)
        if not args.no_solid and "solid_mask" in mesh.array_names:
            import numpy as np
            mesh = mesh.copy()
            vals = np.asarray(mesh[scalar], dtype=float).copy()
            vals[np.asarray(mesh["solid_mask"]) > 0.5] = np.nan
            mesh[scalar] = vals
        plotter.add_mesh(mesh, scalars=scalar, cmap=args.cmap, clim=clim,
                         show_edges=args.show_edges, nan_color="gray",
                         nan_opacity=1.0,
                         scalar_bar_args={"title": scalar})

    if volume and not args.no_solid and "solid_mask" in grid.array_names:
        try:
            solid_src = grid if volume else mesh
            solid = solid_src.threshold(0.5, scalars="solid_mask")
            if solid.n_points > 0:
                plotter.add_mesh(solid, color="gray", opacity=1.0)
        except Exception as exc:  # 固体表示は補助
            print(f"solid overlay skipped: {exc}", file=sys.stderr)

    if args.streamlines and not volume and "velocity" in mesh.array_names:
        try:
            import numpy as np
            diag = float(np.linalg.norm(np.ptp(np.asarray(mesh.points), axis=0))) or 1.0
            lines = mesh.streamlines_from_source(
                seed_points(pv, mesh), vectors="velocity",
                max_length=3.0 * diag, initial_step_length=0.5)
            if lines.n_points > 0:
                plotter.add_mesh(lines, color="black", line_width=2)
        except Exception as exc:  # streamlines は補助表示
            print(f"streamlines skipped: {exc}", file=sys.stderr)

    if args.glyphs:
        try:
            arrows = glyph_mesh(pv, grid if volume else mesh, args.glyph_stride)
            if arrows is not None and arrows.n_points > 0:
                plotter.add_mesh(arrows, color="black")
        except Exception as exc:
            print(f"glyphs skipped: {exc}", file=sys.stderr)

    # カメラ: 2D / スライスは面に正対、volume は斜め上から
    if not is_3d:
        plotter.view_xy()
    elif volume:
        plotter.view_isometric()
    else:
        {"x": plotter.view_yz, "y": plotter.view_xz,
         "z": plotter.view_xy}[args.slice or "z"]()
    plotter.add_axes()
    if args.title:
        plotter.add_title(args.title, font_size=12)

    if args.screenshot:
        parent = os.path.dirname(os.path.abspath(args.screenshot))
        os.makedirs(parent, exist_ok=True)
        plotter.screenshot(args.screenshot)
        print(f"wrote {args.screenshot}")
    else:
        plotter.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
