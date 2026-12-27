# Phase 1 原因切り分けベンチ 解釈ガイド

作成: 2026-12-27。ベース: nebula `feat/lbm`（75306ce、追加切り分けは cfea59d）。
本書は「修正」ではなく、実 GPU（RTX 3060）で原因を確定するための
切り分けベンチの使い方と判定表である。原因確定と性能修正は、
このベンチの結果を見てから行う。

第一弾（cfea59d）の実 GPU 計測結果と解釈は §7、追加切り分け
variant（flags 系 3 種・wg32・collider 系）は §2.1 と §4.1。
Phase 1 修正（周期端 fast path・Collider AABB 既定化）後の再測は §8。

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

### 2.1 追加切り分け variant（第一弾結果を受けて追加）

第一弾で `no_flags` が AA FP32 1.94 倍 / AA FP16 3.09 倍 /
AB FP32 1.12 倍 / AB FP16 1.89 倍【実測】と大きく効いたが、
`no_flags` は (i) flags 読みの省略、(ii) rawFlag 定数化による
slow path のコンパイル時消去、(iii) 端セルも fast path 実行、
の 3 つを同時に変えている。これらを分離する。

| variant | 変える要因 | 意図 |
|---|---|---|
| `flags_read_all_fast` | flags は読むが全セル fast 扱い（slow path は消える） | `no_flags` との差 = flags 読み自体。`base` との差 = slow path 肥大 + 端セルの slow 実行 |
| `flags_const_slow_kept` | flags は定数だが slow path を保持（push constant への到達しない分岐で消去を防ぐ） | `no_flags` との差 = slow path 肥大（レジスタ圧・占有率）。flags 読みは無い |
| `split_slow_pipeline` | fast/slow を別 pipeline・別 dispatch（全領域を 2 回 dispatch、担当外は flags 読み後 return。結果は base と一致） | slow path 分離で fast 側の占有率が回復するか。2 回 dispatch + flags 2 回読みの上乗せ込みで評価 |
| `wg32` | workgroup 32 | wg64 が効いた構成でさらに小さい workgroup が効くか |
| `collider_full` | Collider pass を全領域 dispatch に戻す（既定は物体 AABB だけ dispatch。結果は `collider_on` と一致） | Collider 低下の主因である flags 再構築 pass の範囲絞り込み効果。平面・メッシュ SDF・周期境界を跨ぐ物体・分解時は既定でも全領域に戻る |
| `no_periodic_fast` | 周期端セルを fast path に入れない従来動作 | Phase 1 修正（周期端 fast path）の効果切り分け |

`flags_const_slow_kept` の slow path 保持方法: rawFlag を定数
`LBM_FLAG_FAST` にした上で `if (pc.lesCs > 1e30) rawFlag = LBM_FLUID;`
という到達しない分岐を入れる。push constant の値はコンパイラに
分からないため slow path がバイナリに残る（ベンチ構成では
lesCs = 0.1 なので実行時は常に fast 側）。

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

### 4.1 追加切り分けの判定表

| 観測 | 確定すること | 次の修正候補 |
|---|---|---|
| `flags_read_all_fast` ≒ `no_flags` ≫ `base` | flags 読みは無罪。slow path 肥大か端セル slow 実行が主因 | 下の 2 行で分離 |
| `flags_read_all_fast` ≪ `no_flags` | flags 読み自体（1 B/cell の追加流量・依存）が主因 | flags を人口バッファへ埋め込む、読みのベクトル化等 |
| `flags_const_slow_kept` ≪ `no_flags`（base 寄り） | slow path を含むカーネル肥大（レジスタ圧・占有率）が主因 | split pipeline 化、slow path の簡約、レジスタ圧削減 |
| `flags_const_slow_kept` ≒ `no_flags` | 肥大は無罪。端セル（表面）の slow 実行そのものか flags 読みが主因 | `flags_read_all_fast` と合わせて判定。端セルなら fast 判定範囲の拡大 |
| `split_slow_pipeline` ≫ `base`（no_flags に迫る） | 分離で占有率が回復する。2 回 dispatch の上乗せを引いても有効 | split を既定化（担当セルだけ dispatch する形への発展含む） |
| `split_slow_pipeline` ≒ `base` | 分離しても回復しない（肥大以外が主因、または 2 回 dispatch が相殺） | flags 読み・端セル実行側へ |
| `wg32` > `wg64` > `base` | 占有率律速が続いている | workgroup 既定変更 + レジスタ圧削減 |
| `wg32` < `wg64` | wg64 が最適点 | wg64 既定化を検討 |
| `collider_aabb` ≒ `base` | Collider 低下は pass の全領域 dispatch が主因で、AABB 化で解消 | AABB dispatch を既定化 |
| `collider_aabb` ≒ `collider_on` | pass 範囲以外（step 側の壁速度読み等）が主因 | 壁速度の格納形式・読むセルの限定 |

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

- 追加切り分け variant（§2.1）の実 GPU 数値（ユーザー計測待ち）。
  原因確定はその後。
- Collider/Emitter 有効時の実 GPU 速度は §7 で計測済み。
- packed FP16 経路（native 非対応 GPU）の速度。
- 256³ 以外の格子サイズでの傾向（96³ 参考値は PHASE0_ja.md §5.7）。

## 7. 第一弾の実 GPU 計測結果と解釈（cfea59d）

【実測: RTX 3060、256³、steps=30、reps=5 中央値、MLUPS。
テスト 16 ケース通過】`no_read` / `no_write` は定数畳み込みの
影響があり得るため判断に使わない。

| variant | AA FP32 | AA FP16 | AB FP32 | AB FP16 |
|---|---:|---:|---:|---:|
| base | 1024 | 1283 | 1784 | 2082 |
| no_flags | 1989 | 3966 | 1997 | 3935 |
| no_fastpath | 983 | 985 | 1511 | 1453 |
| no_collide | 1594 | 1571 | 1763 | 3193 |
| self_write | 1043 | 1289 | 1462 | 2164 |
| no_fp16_convert | — | 1303 | — | 2156 |
| wg64 | 1487 | 1682 | 1689 | 2680 |
| wg128 | 1131 | 1285 | 1750 | 2190 |
| wg512 | 1023 | 1148 | 1712 | 2040 |
| collider_on | 863 | 949 | 1218 | 1343 |
| collider_pass_skip | 1022 | 1276 | 1768 | 2141 |
| collider_no_wallvel | 858 | 960 | 1218 | 1355 |
| emitter_on | 1041 | 1271 | 1728 | 2128 |

base の帯域効率【理論: MLUPS × B/step / 360 GB/s】と
FluidX3D 比【実測同士: FP32 1984 / FP16S 3557 MLUPS 基準】:

| 構成 | MLUPS【実測】 | 帯域効率【理論】 | FluidX3D 比 |
|---|---:|---:|---:|
| AA FP32 | 1024 | 43% | 52% |
| AA FP16 | 1283 | 27% | 36% |
| AB FP32 | 1784 | 75% | 90% |
| AB FP16 | 2082 | 44% | 59% |

読み（推定）:

- `no_flags` は AA FP32 1.94 倍 / AA FP16 3.09 倍 / AB FP32
  1.12 倍 / AB FP16 1.89 倍。4 構成とも約 300 GB/s【理論】
  （効率約 84%）に揃い、FluidX3D 比 100〜112% に達する。
  つまり streaming 本体のアクセスパターンは帯域を出せており、
  遅れは flags 周り（読み / slow path 肥大 / 端セル実行の
  どれか）に集中している。分離は §2.1 の追加 variant で行う。
- `wg64` が AA FP32 1.45 倍 / AA FP16 1.31 倍 / AB FP16
  1.29 倍効く（AB FP32 は 0.95 倍で逆効果）ことは、
  レジスタ圧・占有率律速の傍証【推定】。slow path を含む
  カーネル肥大が原因の可能性がある。
- `no_collide` は AB FP32 でほぼ不変（帯域律速）だが
  AA と AB FP16 では 1.2〜1.5 倍効く。演算そのものより
  占有率経由の影響と見るのが自然【推定】。
- `self_write` はほぼ不変で、書き込み散らばり仮説 (a) は
  主因ではない。`no_fp16_convert` もほぼ不変で、half 変換
  仮説 (c) も主因ではない。FP16 の低効率は flags 周りと
  占有率で説明できる可能性がある【推定】。
- Collider 低下は 16〜36%（AA FP32 -16% / AA FP16 -26% /
  AB FP32 -32% / AB FP16 -36%）。`collider_pass_skip` が
  base 並みに戻り `collider_no_wallvel` では戻らないため、
  主因は flags 再構築 pass の全領域 dispatch【推定】。
  `collider_aabb` variant で範囲絞り込みの効果を測る。
- Emitter はほぼ無影響（±3% 以内）。


## 8. Phase 1b 実測と修正（d53f5f7 以降）

【実測: RTX 3060、256³、MLUPS。テスト 17 ケース通過】並びは
AA_FP32 / AA_FP16 / AB_FP32 / AB_FP16。

| variant | AA FP32 | AA FP16 | AB FP32 | AB FP16 |
|---|---:|---:|---:|---:|
| base | 1088 | 1327 | 1839 | 2250 |
| no_flags | 2077 | 4081 | 2068 | 4114 |
| flags_read_all_fast | 2050 | 3978 | 2056 | 4069 |
| flags_const_slow_kept | 2074 | 4084 | 2060 | 4097 |
| split_slow_pipeline | 1028 | 1319 | 1252 | 1756 |
| no_fastpath | 1029 | 1009 | 1562 | 1515 |
| wg32 | 1516 | 1605 | 1887 | 2544 |
| wg64 | 1578 | 1737 | 1883 | 2777 |
| collider_on | 882 | 986 | 1258 | 1405 |
| collider_aabb | 1096 | 1295 | 1789 | 2159 |

読み（推定）: flags の読みも slow path がバイナリに残ることも
原因ではなく、端セル（256³ で約 2.3%）が slow path を実行する
ことに差が集中している。slow path は方向ごとに近傍座標の wrap・
内部添字変換・近傍 flag のバイト抽出読み・分岐を行うため
セルあたりコストが fast path の数倍あり、x 方向の端を含む
subgroup では分岐発散で両経路が直列実行される（未確認の仮説を
含む）。split では改善しないため不採用（variant としては残す）。

slow path のセルあたりコスト（コード上の数え上げ、D3Q19）:
方向ごとに、読み側で周期 wrap（軸ごとの分岐）+ 内部添字変換 +
人口読み、書き側で wrap + 添字変換 + 近傍 flag のバイト抽出読み
（19 回の散らばった読み）+ 流体/壁の分岐 + 人口書きを行う。
fast path は方向ごとに定数オフセット計算 + 人口読み書きのみ。
256³・wg256 では 1 workgroup が x 方向 1 行に対応し、slow セルを
含む subgroup は全体の約 26%【理論: y/z 端の行 1.6% + 残りの行で
x 端を含む 2/8 subgroup】。混合 subgroup は両経路を直列実行する
ため、端セル 2.3% でも全体が約半分になる【推定】。

修正（本 patch）:

1. 周期境界の端セルも fast path を通す。巻き戻し先が流体なら
   fast 印を付け、halo 層への読み書きは `lbm_periodic_halo.comp`
   の面スラブコピー（AB は step 後、AA は奇相の前後）が反対側
   端セルとつなぐ。追加メモリ 0 B/cell（既存 halo 層を再利用）、
   コピー流量は表面セル分のみ【理論: 256³ D3Q19 で約 2.0M スロット
   × 読み書き 8 B (FP32) ≒ 16 MB/step、step 本体 2.55 GB/step の
   約 0.6%】。非周期の壁・固体・Zou-He ghost が近傍にあるセルは
   slow path のままで、この修正は効かない（壁面 cavity 等）。
   周期軸寸法が最大速度の 2 倍以下の極小ドメインも従来動作。
   `no_periodic_fast` variant で従来動作と比較できる。
2. Collider flags 再構築の AABB dispatch を既定化
   （`collider_aabb` が base 並みに回復したため）。全領域版は
   `collider_full` variant とフォールバック用に残す。
3. wg64 の採否は修正後に測り直す。1 コマンド:
   `python scripts/lbm_phase1_bench.py --only wg` と
   `--only base`（base = wg256）で AA/AB × FP32/FP16 の
   base / wg32 / wg64 / wg128 を比較する。採否基準: 4 構成の
   うち 3 構成以上で wg64 が base を 5% 以上上回り、残り構成の
   低下が 2% 以内なら既定を 64 にする。構成で勝敗が割れる場合は
   既定 256 を維持し、構成別の define 選択は Phase 1 の範囲外とする。
   lavapipe の数値では採否を決めない。

metric 現状（修正前 base【実測】、帯域効率【理論: MLUPS × B/step /
360 GB/s、B/step は FP32 152 / FP16 76】、FluidX3D 比【実測同士:
FP32 1984 / FP16S 3557】、目標 80%【理論】）:

| 構成 | MLUPS | 帯域効率 | FluidX3D 比 | 目標 MLUPS (80%) |
|---|---:|---:|---:|---:|
| AA FP32 | 1088 | 46% | 55% | 1587 |
| AA FP16 | 1327 | 28% | 37% | 2846 |
| AB FP32 | 1839 | 78% | 93% | 1587 |
| AB FP16 | 2250 | 48% | 63% | 2846 |

修正後の期待値【推定】: 端セルの slow 実行が主因なら base は
no_flags（2077 / 4081 / 2068 / 4114）近くまで上がり、4 構成とも
FluidX3D 比 100% 前後になる。実 GPU 再測で確認すること。

## 9. 壁・固体ケースと対策 variant `wall_lean`（Phase 2 並行作業 B）

Phase 1 修正で周期端セルは fast path に入ったが、壁・固体・Zou-He
ghost に接する流体セルは slow path のままである。本節はその
ベンチケース・slow 比率【理論】・対策試作と、実 GPU 再測の
判定表である。lavapipe 数値では採否を決めない。

### 9.1 ケースと slow 比率【理論: 幾何カウント】

全ケース D3Q19 BGK、tau=0.8、n³（既定 256³、円柱・球半径 n/8）。
slow セル = fast 印なし流体セル、slow 比率 = slow / 全流体セル。
CSV の `slow_ratio` はホストが flags 構築と同じ判定で数えた正確な
幾何カウント、`slow_ratio_theoretical` は閉形式/近似式の値である。
`mixed_subgroup32_ratio_theoretical` は dispatch 線形順（x 最速）の
32 lane 連続グループのうち fast 流体と slow 流体の両方を含む割合
（NVIDIA warp=32 前提。AMD wave64 では値が変わる）。

256³ での値【理論】:

| ケース | 境界・固体 | slow 比率 | うち壁面のみ | 混合 subgroup 比率 |
|---|---|---:|---:|---:|
| `periodic_box` | 全周期・空箱 | 0% | — | 0% |
| `cavity_still` | 全壁・静止 | 2.33% | 100% | 24.6% |
| `cavity_lid` | 全壁・蓋 (+z 面) 移動壁 0.05 | 2.33% | 100% | 24.6% |
| `channel` | x 周期 + y/z 壁 + 体積力 | 1.56% | 100% | 0% |
| `cylinder_periodic` | 円柱 (軸 z) + 全周期 + 体積力 | 0.42% | 0% | 5.7% |
| `cylinder_zouhe` | 円柱 + x Zou-He 入口/出口 + y 壁 + z 周期 | 2.05% | 79.7% | 30.5% |
| `sphere_periodic` | 球 + 全周期 + 体積力 | 0.10% | 0% | 1.2% |

閉形式: cavity `1-(1-2/n)³`、channel `1-(1-2/n)²`。
円柱・球は固体隣接帯を半径 r..r+1.2 の円環/球殻とみなす近似で、
正確な値は CSV の幾何カウント側を見る。

読み【推定】: slow 比率そのものより混合 subgroup 比率が効く。
Phase 1 の周期空箱では slow 2.3%・混合約 26% で base が
`no_flags` の約 1/1.9 だった。同じモデル
`T/T_fast ≒ 1 + m·k`（m=混合比率、k=混合グループで slow path が
追加する fast グループ何個分の時間か）では k≒3.5【推定: Phase 1
実測からの逆算】。このモデルでは cavity / cylinder_zouhe
（m≈0.25〜0.30）は周期空箱修正前と同程度の低下が残り、
channel（m=0、slow 行は全 lane slow のグループだけ）と
sphere（m≈0.01）は低下が小さいはずである。実測でこの順序に
なるか自体が判定材料になる（§9.4）。

### 9.2 variant（壁・固体ケース）

| variant | 内容 | 意図 |
|---|---|---|
| `base` | 既定（wg256） | 基準 |
| `wall_lean` | 対策試作（下記 §9.3）。結果は base と一致する想定 | 対策効果 |
| `wall_lean_wg64` | wall_lean + wg64 | wg との相互作用 |
| `flags_read_all_fast` | flags は読むが全セル fast（物理は誤り） | slow 実行を消した場合の上限 |
| `wg32` / `wg64` / `wg256` | workgroup 変更（wg256 は base と同一、再現性確認） | 占有率・混合粒度 |
| `split_slow_pipeline` | fast/slow 別 dispatch（結果一致） | 分離で回復するか再確認 |

主ケース（cavity_lid / channel / cylinder_zouhe / cylinder_periodic）
は上記全て、副ケース（cavity_still は cavity_lid と slow 比率同一、
sphere_periodic は固体のみ）は base / wall_lean /
flags_read_all_fast / wg64 に絞る。`--variants` で明示指定すれば
適用制限を外して任意 variant（例 `no_fastpath`）も測れる。
MLUPS は公称セル数基準（固体セル含む）。流体セル基準は CSV の
`mlups_fluid_median` を見る。

### 9.3 対策試作 `wall_lean`（`LBM_BENCH_WALL_LEAN`、既定 off）

slow path のセルあたりコスト数え上げ（D3Q19、コード上）:
方向ごとに読み側で周期 wrap（軸ごとの分岐）+ 座標→内部添字変換
（乗算含む）+ `internalCells` 再計算 + 人口読み、書き側で wrap +
添字変換 + 近傍 flag のバイト抽出読み（19 回の散らばった読み）+
流体/壁分岐 + 壁面軸ループ（反射時）+ 人口書き。fast path は
方向ごとに定数オフセット + 人口読み書きのみ。

対策は streaming 方式を変えず、結果が base と一致する形で
slow path 自体を軽くする:

1. 近傍添字を `ii + 定数オフセット + 周期巻き戻し補正` で求める。
   補正は軸ごとの閾値比較だけ（decomposition 時は補正なしで
   halo セルを指し、通常経路と同じ添字）。`icells`/stride は
   1 回だけ計算する。
2. 「壁面のみ slow」印（flags の空きビット 0x40。非流体近傍が
   非周期面の外だけの流体セルに、この define 時のみホストが付ける）
   のセルでは近傍 flag を 19 回読まず、反射方向・壁速度の面を
   位置の閾値比較で決める。角（2 軸以上外）は通常経路で halo
   flag が Solid になるため反射し固体力にも数える、という
   既存セマンティクスを再現する。Zou-He ghost へは push する。
3. 固体・非活性に接するセルは近傍 flag を読むが、添字・wrap・
   面判定は (1) の軽量形にする。Collider のセルごと壁速度
   （`LBM_COLLIDERS`）と静的固体速度（`config.solidVelocity`）の
   優先順位は通常経路どおり。Collider pass は印を付け直さない
   ため再構築範囲内では印が消えて (3) に戻る（範囲外では近傍が
   変わらないので印は有効）。範囲外静的固体の壁速度が非 0 の
   とき全領域フォールバックする既存動作は変えていない。

追加メモリ 0 B/cell（flags の空きビットのみ）。型判定マスクは
下位 7bit から 6bit（`LBM_FLAG_TYPE_MASK`）へ変更したが、印を
付けない既定構成では flags の値も結果も従来どおり。
周期軸寸法が格子最大速度未満の極小ドメインでは巻き戻し補正が
1 回の加減で済まないため init で理由付きエラーにする。

期待効果【推定】: 壁面のみセルでは方向あたり flag 読み 19 回と
wrap/添字変換の大半が消え、slow path の命令数は通常経路の
概ね 1/2〜1/3 になる見込み（人口読み書き 38 回と衝突演算は
不変）。§9.1 のモデルで k が 3.5→1.2〜1.8 になれば、混合比率
0.25 の cavity で base 比 1.3〜1.5 倍、混合比率の小さい
channel / sphere ではほぼ不変、が予測である。固体隣接セル
（cylinder / sphere）は flag 読みが残るため改善幅は小さい。
これは命令数からの推定であり、実 GPU 計測で置き換えること。

一致テスト: `LBM wall lean slow path matches base`（cavity 移動壁・
channel・Zou-He 円柱+移動固体速度・球・cavity+移動球 Collider、
AA/AB × FP32/FP16、固体力含む、場は FP32 1e-6 / FP16 1e-4、固体力は和の集積を考慮し FP16 5e-3 判定）。

### 9.4 実 GPU 再測手順（1 コマンド）と判定表

```sh
python scripts/lbm_phase1_bench.py --wall        # 代表 variant 一式
python scripts/lbm_phase1_bench.py --wall-full   # 適用 variant 全て (wg32/256・split 含む)
python scripts/lbm_phase1_bench.py --cases cavity_lid,channel --variants base,wall_lean,wg64
```

既定 256³、steps=30、reps=5 中央値。結果 CSV と要約表
（同一ケース base 比、slow% 付き）をそのまま共有してほしい。
他 GPU 負荷のない状態で、可能なら 2 回実行して中央値の再現性を
確認すること（wg256 と base の差が再現性の目安になる）。

| 観測 | 解釈 | 採否・次の手 |
|---|---|---|
| cavity / cylinder_zouhe の base が periodic_box base より 30% 以上遅く、channel / sphere はほぼ同等 | 混合 subgroup モデルが正しい。壁面 slow 実行が主因 | wall_lean の効果を見る（次行） |
| 全ケース base が periodic_box とほぼ同等 | 壁・固体 slow は実用上問題ない（Phase 1 の低下は周期端特有だった） | wall_lean は既定化しない。variant として残す |
| wall_lean が cavity / cylinder_zouhe で base 比 +15% 以上、他ケース・periodic_box で低下 2% 以内 | 対策が効く | 既定化候補。define 名を正式名へ改め、印付けを常時化して再検証 |
| wall_lean が +5% 未満しか効かないが flags_read_all_fast は大幅に速い | slow path 命令数ではなく分岐発散/メモリ待ちが主因 | 境界セルの別 dispatch + コンパクション（slow セルだけ集める）を次候補にする |
| flags_read_all_fast も base とほぼ同じ | slow 実行は主因でない（壁ケースの低下要因は別） | 帯域・halo コピー・Zou-He pass 等を切り分ける |
| wg64 / wg32 が wall_lean より効く、または wall_lean_wg64 が最速 | 占有率が支配的 | wg 既定変更の判定（§8）と合わせて決める |
| split_slow_pipeline が wall ケースで base より速い | 分離が壁ケースでは有効（周期空箱とは異なる） | コンパクション dispatch の設計材料にする |
| cylinder / sphere で wall_lean が効かず cavity で効く | 固体隣接セルの flag 読みが残存コスト | 近傍反射マスクの事前計算（追加バッファ）を次候補にする |

採否基準（wall_lean 既定化）: 上表 3 行目を満たし、一致テストが
実 GPU でも FP16 1e-4 以内で通ること。満たさなければ既定 off の
まま variant として残し、次候補（コンパクション等）に進む。
