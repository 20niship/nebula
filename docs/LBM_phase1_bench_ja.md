# Phase 1 原因切り分けベンチ 解釈ガイド

作成: 2026-12-27。ベース: nebula `feat/lbm`（75306ce）。
本書は「修正」ではなく、実 GPU（RTX 3060）で原因を確定するための
切り分けベンチの使い方と判定表である。原因確定と性能修正は、
このベンチの結果を見てから行う。

制約の再確認: FluidX3D のコードは読まない・移植しない（公開論文と
README 公表仕様のみ）。物理は Vulkan compute、機能は `#define` 切替、
切り分け用 define は既定 off で、既定構成（base）の結果と速度は変えない。

---

## 1. 実行方法（1 コマンド）

```sh
python scripts/lbm_phase1_bench.py
```

ビルド → 全構成実行（256³、D3Q19 BGK、周期境界の空箱、steps=30、
reps=5 中央値、ウォームアップ 10 step）→ CSV 集計 → 要約表示まで行う。
Linux / Windows 両対応（cmake が PATH にあること）。

- 結果: `lbm_phase1_bench.csv` と標準出力の要約表。そのまま共有してほしい。
- 絞り込み: `--only AA_FP16`、スモーク: `--quick`（64³）、
  帯域前提の変更: `--peak-gbs 360`（既定は RTX 3060 の 360 GB/s）。
- 直接実行も可: `./build/lbm_phase1_bench --n 256 --steps 30 --reps 5`

注意: 計測は submit + wait の壁時計時間で、dispatch 記録時間を含む
（30 step まとめ記録なので無視できる水準【推定】）。
GPU クロック変動の影響を減らすため、他 GPU 負荷のない状態で実行し、
可能なら 2 回実行して中央値が再現するか確認してほしい。

## 2. 構成一覧（AA/AB × FP32/FP16 × variant）

無効化 variant は物理結果が正しくなくてよい（メモリアクセスと演算の
切り分け専用）。define は `LBMEngine::benchDefines` 経由で渡り、
既定（空）では従来と完全に同じ define 集合になる。

| variant | 無効化する要因 | 意図 |
|---|---|---|
| `base` | なし | 基準。既存実測（256³）と一致するか確認 |
| `no_flags` | flags 読み（全セル内部セル扱い） | flags バッファ読み・分岐のコスト |
| `no_fastpath` | 内部セル fast path（全セル境界処理経路） | 方向ごとの近傍 flag 読み・周期 wrap・座標変換のコスト |
| `no_collide` | 衝突演算（streaming の読み書きのみ） | 演算律速か帯域律速か |
| `no_read` | 人口読み（衝突+書きのみ） | 読み帯域の寄与 |
| `no_write` | 人口書き（読み+衝突のみ） | 書き帯域の寄与 |
| `self_write` | 近傍書き → 自セル書き | 書き込み先の散らばり（キャッシュ/メモリコントローラ）の影響 |
| `no_fp16_convert` | half 変換（packed 経路は atomic 半ワード更新も） | FP16 変換命令・競合回避のコスト（FP16 のみ） |
| `wg64` / `wg128` / `wg512` | workgroup サイズ（既定 256） | 占有率・スケジューリングの影響 |
| `collider_on` | なし（球 Collider 有効） | Collider 使用時の速度（未測定だった分） |
| `collider_pass_skip` | flags 再構築 pass のみ停止 | Collider pass 自体のコスト |
| `collider_no_wallvel` | step の壁速度読みのみ停止 | 壁速度バッファ読みのコスト |
| `emitter_on` | なし（球 Emitter 有効） | Emitter 使用時の速度 |
| `emitter_pass_skip` | emit pass のみ停止 | emit pass 自体のコスト |

Collider / Emitter は半径 n/8 の球を中心に置く。pass_skip 系は
「有効化したまま dispatch だけ止める」ため、step 側の define
（`LBM_COLLIDERS` 等）とバッファ確保は有効時のまま残る。

## 3. metric の定義

各値の種別を明記する。

- MLUPS【実測】: `セル数 × steps / 計測秒 / 1e6`、reps 中央値。
- 理論帯域【理論】: `MLUPS × B/step / 1000` [GB/s]。
  B/step 前提は人口読み書きのみ: D3Q19 FP32 = 2×19×4 = 152、
  FP16 = 2×19×2 = 76。flags（1 B/cell 読み）・壁速度・
  Collider/Emitter pass の流量は含まないため、Collider 有効構成の
  帯域効率は過小評価になる。
- 帯域効率【理論】: `理論帯域 / ピーク帯域`（既定 360 GB/s【実測前提:
  ユーザー申告の RTX 3060 ピーク】）。
- ref 比【実測同士の比】: FluidX3D ピーク値（ユーザー実測
  FP32 1984 / FP16S 3557 MLUPS）に対する比率。
  Phase 1 目標は 80%（FP32 1587 / FP16 2846 MLUPS）。

現状値（PHASE0_ja.md §5.1、256³【実測】から計算【理論】）:

| 構成 | MLUPS | 帯域効率 | FluidX3D 比 |
|---|---:|---:|---:|
| AA FP32 | 1065 | 45% | 54% |
| AA FP16 | 1312 | 28% | 37% |
| AB FP32 | 1810 | 76% | 91% |
| AB FP16 | 2211 | 47% | 62% |

## 4. 判定表（結果 → 原因 → 次の修正候補）

PHASE0 の仮説: (a) AA の読み書き同一バッファによるアクセスパターン不利、
(b) AA の添字計算・分岐の重さ、(c) FP16 変換コスト。
加えて FP16 全般の低効率（変換・アクセス粒度・レジスタ圧）。

| 観測 | 解釈 | 次の修正候補 |
|---|---|---|
| `no_collide` が base とほぼ同じ | 帯域律速。衝突演算は隠れている | アクセスパターン側（下記） |
| `no_collide` が base より大幅に速い | 演算/レジスタ律速 | 衝突式の簡約、レジスタ圧削減、占有率改善 |
| AA の `self_write` が AB 並みに速い | 仮説 (a): 近傍書きの散らばりが AA の主因 | Esoteric-Pull 化（Lehmann 2022 論文仕様から独自実装）検討 |
| AA の `self_write` でも遅いまま | 書き先ではなく読み側/同一バッファ競合 | AA 読みパターン見直し、Esoteric-Pull でも読み書きが揃うか検討 |
| `no_read` と `no_write` の差が大きい | 読み/書きどちらかの帯域・キャッシュが偏る | 偏る側のアクセス粒度・順序見直し |
| `no_flags` が速い | flags 読み/分岐が効いている | flags を人口バッファへ埋め込む等の削減 |
| `no_fastpath` が base とほぼ同じ | fast path が効いていない（表面セル割合か分岐） | fast path 判定・flags 構築の見直し |
| `no_fastpath` が大幅に遅い | fast path は効いている（現状維持） | — |
| FP16 `no_fp16_convert` が大幅に速い | 仮説 (c): half 変換/atomic が主因 | 変換のベクトル化、packed/native 経路の選択見直し |
| FP16 `no_fp16_convert` でも効率が低い | 変換ではなくアクセス粒度/占有率 | uint32 ペア詰めロード、workgroup 調整 |
| `wg64/128/512` のどれかが明確に速い | 占有率/スケジューリング | 既定 workgroup 変更を検討（全エンジン作法との整合を確認） |
| `collider_on` ≪ `collider_pass_skip` | flags 再構築 pass が重い | pass の dispatch 範囲絞り込み（形状 AABB 化） |
| `collider_pass_skip` ≪ `base` かつ `collider_no_wallvel` で回復 | 壁速度読みが重い | 壁速度の格納形式・読むセルの限定 |
| `emitter_on` ≪ `emitter_pass_skip` | emit pass が重い | emit dispatch 範囲・形状判定の見直し |

「大幅」の目安は base 比 ±10% 超（reps 中央値の再現性を確認した上で）。
単独要因で説明できない場合は、速い variant 同士の組み合わせ
（例: `no_collide` + `self_write`）を第二弾として追加する。

## 5. スモーク結果（lavapipe）

実 GPU 性能ではない。CSV が正しく出ることの確認用。

- `--quick`（64³、steps=5、reps=2）で AA FP32 全 variant と
  AA FP16 の一部まで実行し、CSV 出力を確認した（lavapipe では
  variant ごとのシェーダーコンパイルが重く、全 62 構成完走は
  時間の都合で打ち切った）。
- AB FP16 全 16 variant は 32³ で完走し、CSV 17 行（ヘッダ+16）を
  確認した。
- 全 variant のシェーダーは glslc で AA/AB × FP32/FP16 × 各 define
  （packed FP16 の no_fp16_convert 含む）コンパイル確認済み。
- lavapipe では `no_flags` が base の 5〜14 倍速く見えるが、これは
  CPU ソフトウェア Vulkan 特有の可能性が高く、実 GPU の結論には
  使わない。実 GPU で同じ傾向が出るかを見るのが本ベンチの目的。

## 6. 未検証

- 実 GPU での全構成数値（ユーザー計測待ち）。原因確定はその後。
- Collider/Emitter 有効時の実 GPU 速度（本ベンチで初めて測る）。
- packed FP16 経路（native 非対応 GPU）の速度。
- 256³ 以外の格子サイズでの傾向（96³ 参考値は PHASE0_ja.md §5.7）。
