# Lattice Boltzmann method (LBM) in nebula

等温単相・弱圧縮性流れ向けの格子ボルツマン法ソルバー。**物理演算は全て
Vulkan compute** (`shaders/lbm/*.comp`) で行い、CPU solver / OpenMP は持たない。
ホスト側に残るのは初期条件・境界マスクの構築とアップロード、dispatch 制御、
readback、VTK/CSV 書き出しだけ。初期人口 (平衡分布) の構築も GPU の
`lbm_init.comp` で行う。可視化レンダラは持たず、PyVista
(`tools/lbm_view.py`) に任せる。

## 構成 (既存 core / Pyro の作法)

| 部品 | 場所 | 役割 |
|---|---|---|
| 格子表・設定 enum | `src/engine/lbm/LBMLattice.{h,cpp}` | 速度ベクトル・重み・cs^2・制約メタデータ。物理演算は持たない |
| push constants | `src/engine/lbm/LBMSimPC.h` | 252 bytes (共通範囲 `sizeof(SimPC)`=252) |
| GPU エンジン | `src/engine/lbm/LBMEngine.{h,cpp}` | `EngineBase` 直系。設定は Pyro 流に `config` へ直接書く |
| VTK/CSV 出力 | `src/engine/lbm/LBMOutput.{h,cpp}` | `.vti` (appended binary) + 統計 CSV |
| シェーダー | `shaders/lbm/lbm_step.comp` / `lbm_zouhe.comp` / `lbm_macroscopic.comp` / `lbm_init.comp` / `lbm_halo.comp` / `lbm_reduce.comp` / `lbm_collider.comp` / `lbm_emit.comp` / `lbm_voxelize.comp` / `lbm_common.glsl` / `lbm_lattice.glsl` | fused collide-stream / Zou-He 補正 / 巨視量再計算 / 初期化 / halo exchange / 固体力 reduction / Collider flags 再構築 / Emitter 速度注入 / STL ボクセル化 |
| examples | `examples/lbm_cavity2d.cpp` / `lbm_cylinder2d.cpp` / `lbm_cavity3d.cpp` / `lbm_moving_body.cpp` | headless (HeadlessCtx + argparse)、`.vti`+`.csv` 出力 |
| テスト | `tests/test_lbm.cpp` (`vulkan_tests` 内、doctest) | 解析解・文献値・自己一致 |
| ベンチ/検証 | `benchmarks/lbm_bench.cpp` / `lbm_validate.cpp` | Vulkan MLUPS CSV / 検証レポート Markdown |
| 可視化 | `tools/lbm_view.py` | PyVista で `.vti` を描画 |

バッファは `AttributeBuffer` の bindless descriptor に登録し、dispatch は
`local_size_x=256`、pass ごとに compute barrier を入れる既存作法に沿う。
格子・衝突演算子・streaming・格納・LES・sparse・固体力は shader macro
(define) でコンパイル時切替し、ホスト `Config` (enum) → define 集合 →
pipeline variant キャッシュという `ComputePipeline::init` の ShaderDefines
作法で対応付ける。Q・方向・重み・対向方向は GLSL 側で macro により静的に
決まるためループは展開できる。

LBM 固有の逸脱は 2 点。Force システムは使わない (体積力は Guo forcing として
衝突項に入るためシェーダー注入方式と合わない。`config.bodyForce` で与える)。
巨視量 (rho, u) は常駐させず出力時に再計算する (メモリ削減のため)。

## 格子一覧

| 格子 | Q | cs^2 | max speed | 用途・制約 | 出典 |
|---|---:|---:|---:|---|---|
| D2Q5 | 5 | 1/3 | 1 | 拡散・熱用。4次等方性なし。regularized/LES/Zou-He 不可 | 拡散用標準格子 (w0=1/3, w_axis=1/6) |
| D2Q9 | 9 | 1/3 | 1 | 2D 標準 | Qian, d'Humières & Lallemand, Europhys. Lett. 17 (1992) |
| D2Q13 | 13 | 2/5 | 2 | 多速度・高次等方性。Zou-He 不可 | Peng et al., Comput. Fluids (2019) |
| D2Q17 | 17 | ≈0.37025 | 3 | 多速度・6次モーメント厳密。Zou-He 不可 | Shan, Yuan & Chen, J. Fluid Mech. 550 (2006) |
| D2Q21 | 21 | 2/3 | 3 | 多速度・6次モーメント厳密。Zou-He 不可 | Kim et al. (2008) / Meng & Zhang, JCP (2011) |
| D3Q7 | 7 | 1/4 | 1 | 拡散・熱用。4次等方性なし。regularized/LES/Zou-He 不可 | 拡散用標準格子 (w0=1/4, w_axis=1/8。本実装の規約) |
| D3Q13 | 13 | 1/3 | 1 | face diagonal のみ。4次等方性なし。regularized/LES 不可、Zou-He 可 | d'Humières |
| D3Q15 | 15 | 1/3 | 1 | 3D 標準 (axis+corner) | Qian et al. (1992) |
| D3Q19 | 19 | 1/3 | 1 | 3D 標準 (axis+edge) | d'Humières et al. (1994) |
| D3Q27 | 27 | 1/3 | 1 | 3D 標準 (axis+edge+corner) | 標準格子 |
| D3Q33 | 33 | 2/5 | 2 | 多速度 (D3Q27 + (2,0,0) shell)。Zou-He 不可。重みは本実装の選択 (下記) | 速度集合は Ricot et al., JCP 228 (2009) |
| D3Q39 | 39 | 2/3 | 3 | 多速度・6次モーメント厳密。Zou-He 不可 | Latt et al., Phil. Trans. R. Soc. A 378 (2020) |

- 平衡分布は一般の cs^2 に対応する 2 次 Hermite 展開
  `f_i^eq = w_i rho (1 + e_i·u/cs^2 + (e_i·u)^2/(2 cs^4) - |u|^2/(2 cs^2))`、
  粘性 `nu = cs^2 (tau - 1/2)`。Guo forcing・移動壁補正・Zou-He の係数も
  `2/cs^2` で一般化してある。
- D3Q33 の重みは文献標準が定まっていないため、cs^2=2/5 で質量・2次・4次
  等方性と `<ex^2 ey^2 ez^2>=cs^6` を満たす解を採用した (6次ガウス
  モーメント全成分は満たさない)。文献標準とは主張しない。
- 多速度格子 (max speed > 1) では壁を跨ぐ人口も同じ bounce-back 反射で
  処理する近似になる (halfway 壁位置の標準結果はそのままでは成り立たない)。
  Zou-He は内側 2 層以上に未知人口が及ぶため弾く (理由付きエラー)。
- 使えない組み合わせ (4次等方性の無い格子での regularized / LES、多速度・
  拡散格子での Zou-He、sparse + decomposition)
  は `LBMEngine::validateConfig` が理由付きで弾く。黙って間違った結果は出さない。

## 数値仕様

- 格子単位系 dx = dt = 1。セル添字は x 最速の線形配置。内部的には全周に
  halo 層 (厚さ = 格子の最大速度成分、2D 格子では z 方向 halo なし) を持ち、
  境界条件は halo セルの種別で表す (halfway bounce-back)。
- 衝突: BGK / TRT (Lambda = 3/16) / regularized (非平衡部を応力テンソルから
  再構成)。Smagorinsky LES (実効 tau を局所増加) オプション。
- streaming: AB (two-grid push) / AA (in-place 単一バッファ)、fused
  collide-stream、SoA 配置。AA と AB の結果は一致する (テストで確認)。
- 境界: 周期 (軸ごと)、halfway bounce-back 固体マスク (形状/SDF から生成)、
  移動壁 (面速度 / 一様固体速度)、Zou-He 速度入口・密度出口、Guo 体積力。
- 出口反射抑制 sponge 層 (既定 off): 面ごとに
  `faces[f].spongeWidth` / `spongeStrength` を init 前に設定すると、
  `LBM_SPONGE` define variant の step カーネルが衝突後・streaming 前に
  面から width セル以内の人口を参照平衡分布
  `f^eq(density, velocity)` へ二次プロファイルで緩和する (Zou-He 密度
  出口では法線速度成分だけ局所速度を保ち、流出を塞がない)。別 pass に
  すると AA 奇相のスロット所有と競合するため step 内で適用し、AA/AB・
  分解・単一で一致する。小格子実測 (D2Q9 256x16、右向き音響パルスを
  Zou-He 密度出口へ入射、反射波の密度変動 RMS を t=160..320 で測定):
  幅 48・強さ 0.05 で RMS 1.60e-3 -> 5.23e-4 (約 1/3)、最大偏差
  7.59e-3 -> 1.56e-3 (約 1/5)。強さ 0.2 以上は流出を塞いで反射を
  悪化させるため、幅を広く・強さは 0.02..0.05 程度が目安
  (2048x1024 円柱なら幅 64..128 から)。円柱 example は
  `--sponge-width` / `--sponge-strength` で有効化できる。
  Zou-He の辺・角セルは対向人口が不定なため平衡近似 `w_i*rho` で代用する。
- sparse brick skip: 流体を含まない brick の dispatch を省略する
  (brick リスト dispatch。非活性マスク対応)。
- domain decomposition: 単一 GPU 上でタイルごとに別バッファを持ち、
  halo exchange カーネルで境界を跨いだ人口を転送する (方向スロット単位)。
  AA/AB 両対応、sparse と併用不可 (brick リストは全体座標で構築され、
  タイル境界を跨ぐ brick の所有・dispatch が定まらないため。タイルごとの
  brick リスト化は未実装)。AB は毎ステップ、送り側 halo から受け側境界
  担当セルへ転送する (post-exchange)。AA は相依存の 2 種を使う: 偶相後の
  pre-exchange (隣接タイル担当セルの opp スロットを受け側 halo へ入れる。
  次の奇相読みと Zou-He の halo 参照のため、送り側が流体のスロットだけを
  転送して反射・Zou-He スロットを上書きしない) と奇相後の post-exchange
  (AB と同型)。exchange は Zou-He の前に実行する (Zou-He が読む既知人口が
  接線方向のタイル境界を跨いで halo にある場合に間に合わせるため。未知
  人口の送り側は ghost で隣接タイルが無く、上書きは起きない)。step カーネル自体は変更しない。
  交換量 (理論): 面法線方向に交差する方向数を q_face (D3Q19 で 5、D2Q9 で
  3、D3Q27 で 9) とすると、AB は面セルあたり q_face スロット/step、AA は
  pre + post の 2 ステップで 2*q_face、平均 q_face/step で同数。タイル
  一辺 L セル (立方体) の内部面 1 枚あたりの通信量は
  q_face * L^2 * (格納バイト数) /step、計算量は L^3 セル/step なので
  通信/計算比は q_face * 格納バイト数 / L [byte/cell/step]。例 (理論、
  D3Q19 FP16 2 byte): L=256 で面 1 枚 5*256^2*2 = 0.625 MiB/step、
  全 6 面で 3.75 MiB/step、セルあたり 0.234 byte/step。halo 込み確保量は
  ((L+2h)/L)^3 倍 (h=1、L=256 で約 1.024 倍)。単一ドメインと一致する
  ことをテストで確認する (周期・壁・固体・Zou-He・Collider・Emitter・
  多速度格子・FP32/FP16 native/packed・分割バッファ・wall_lean、
  偶数/奇数ステップ)。multi-GPU 実機は未検証。
- STL GPU ボクセル化 (Phase 3 項目2): `loadSTL()` (ASCII / binary 両対応)
  で読んだ三角形群を `bakeMeshSDFOnGPU(tris, res, marginCells)` で
  `LocalMeshSDF` に GPU ベイクできる (`lbm_voxelize.comp`、グリッド点
  ごとに全三角形への最近傍距離 + 内外符号。グリッド規約・符号判定は
  CPU 版 `bakeLocalMeshSDF` と同一、法線 0 の三角形は幾何法線で代用)。
  `uploadColliderMeshSDF()` へ渡せば移動・回転は既存のメッシュ SDF
  Collider が担う。静的障害物は `setSolidMaskFromTriangles(tris,
  translation, rotation)` で LBM 格子セル中心を直接ボクセル化して
  固体マスクにできる。どちらも init() 後に呼ぶ。一時バッファは
  三角形 48 B/個 + 出力 4 B/グリッド点で、bindless スロットは
  消費せず、ホスト側の読み戻しは固定 chunk ストリーミング。
  計算量は理論上 O(グリッド点数 × 三角形数) のブルートフォース
  (空間分割なし)。大きなメッシュ × 高解像度ではベイク時間が伸びる。
- 固体力: 運動量交換による drag/lift をセルごとにスクラッチへ書き、
  GPU reduction (`lbm_reduce.comp`) で partial まで集計する
  (最終合計のみホスト。固体マスクへの反射のみで、壁面力は含まない)。

## 単位 (m / s)・Emitter・Collider

内部計算は格子単位 (dx = dt = 1) のままで、`LBMEngine::cellSize` [m]・
`dt` [s]・`origin` [m] (ドメイン最小角、右手系 Z-up) を与えると、Emitter /
Collider は他のエンジンと同じく m と s で指定できる。セル (x,y,z) の中心は
`origin + (x+0.5, y+0.5, z+0.5) * cellSize`。変換はエンジン内 (ホストの
push constants 構築と GPU pass) で行う:

- 速度: `u_lattice = u_phys [m/s] * dt / cellSize`
  (`latticeVelocity()` / `physicalVelocity()`)
- 粘性: `nu_lattice = nu_phys [m^2/s] * dt / cellSize^2`
  (`setViscosityPhysical()` で tau へ換算、`viscosityPhysical()` で逆換算)
- `config` 側の量 (tau、面速度、bodyForce、solidVelocity、初期速度) は
  従来どおり格子単位。`writeVTI()` は速度を物理速度 [m/s]、格子間隔を
  cellSize [m] で書き出す (spacing は格子間隔だけを変える)。`solid_mask` には
  Collider の固体セルも含まれる。

### Emitter (PyroEngine と同じ書き方)

`addEmitter()` / `clearEmitters()`。全形状 (AABB / SPHERE / ELLIPSE /
RING / ELLIPSOID) に対応し、形状内の流体セルの速度を
`inflowVelocity + radialSpeed` (放射方向、Ring は水平外向き) へ
`velRate` [1/s] で寄せる (`u' = mix(u, target, 1 - exp(-velRate*w*dt))`、
w は Pyro と同じ正規化距離フォールオフ)。人口は非平衡部を保って平衡部だけ
差し替えるため密度は変わらない。`center_vel` [m/s] で中心が移動し
(注入は移動前の中心、Pyro と同じ)、`step_count` の意味も Pyro と同じ
(-1: 最初の 1 ステップのみ、0: 無限、>0: 指定回数。1 LBM ステップ = 1 回)。
dispatch は形状 AABB と担当領域の交差箱だけ (`lbm_emit.comp`、
形状は `LBM_EMIT_SHAPE` define 切替)。

`densityRate` / `temperature` / `fuelRate` / `expansion` は LBM (等温単相、
スカラー場・発散源なし) では未対応で、指定されると理由付きエラーになる。
`noise` / `breakup` / `setValue` も同様に未対応 (形状は解析的)。

### Collider (ParticleGridEngine と同じ書き方)

`setColliders(const ColliderSet&)`。平面・球・箱・円柱・カプセル・
メッシュ SDF の移動・回転に対応する (最大 64 個)。位置・姿勢は
`setColliders()` で与え、エンジンは自動積分しない (動かす場合はステップ
ごとに呼び直す。`step(cmd, nSteps)` の記録中は同じ姿勢)。
線速度・角速度は壁速度 `v + omega x r` として bounce-back 補正に効く
(平面・球・カプセルは角速度フィールドを持たないため線速度のみ。
反発・摩擦係数は no-slip bounce-back では使わない)。

毎ステップ `lbm_collider.comp` が、静的 flags (固体マスク・非活性・ghost)
を土台に SDF で固体フラグ (内部セル印 0x80 を含む) を GPU で作り直し
(dispatch は物体 AABB (前ステップ分との和集合 + 余白) だけが既定。
平面・メッシュ SDF・周期境界を跨ぐ物体・domain decomposition 時は
全領域 dispatch に戻る。結果はどちらも同じ)、
セルごとの壁速度 (格子単位) を書き、固体から流体に戻ったセルは直前の
壁速度の平衡分布 (rho=1) で埋め直す。CPU は毎ステップ flags を作らない
(プリミティブ配列のアップロードのみ)。`lbm_step.comp` は
`LBM_COLLIDERS` define 有効時のみセルごとの壁速度を読む。AA / AB・
FP32 / FP16 (native / packed)・sparse・domain decomposition の全組み合わせ
で動く (sparse の brick リストは静的マスク基準のまま。Collider は固体を
増やすだけなので活性 brick の判定は変わらない)。空の `ColliderSet` /
`clearColliders()` で静的 flags へ戻る。メッシュ SDF は
`uploadColliderMeshSDF()` (init 後) でアップロードして index を
`ColliderSet::addMeshSDF()` へ渡す。

Collider の形状は周期境界で折り返されない (境界をまたぐ物体は周期像を
追加で登録する)。流体に戻ったセルの埋め直しは質量・運動量を保存しない。
メッシュ SDF の `softBand` は未対応 (指定するとエラー)。

追加メモリは Collider 有効時のみタイルごとに baseFlags (flags と同量) +
壁速度 12 B/内部セル + プリミティブ配列で、`memoryReport()` の auxiliary
に別掲する。Emitter / Collider を使わない場合は pass 自体が無く、
step カーネルも define 無しでコンパイルされるため結果・速度は変わらない。


## メモリ量 (bytes/cell)

巨視量 (rho, u) を常駐させず、出力・検証時に分布関数から再計算する。
flags は 1 byte/cell。理論値は AA FP16 = `2Q+1`、AA FP32 = `4Q+1`、
AB FP16 = `4Q+1`、AB FP32 = `8Q+1`。

| 格子 | Q | AA FP16 | AA FP32 | AB FP16 | AB FP32 |
|---|---:|---:|---:|---:|---:|
| D2Q5 | 5 | 11 | 21 | 21 | 41 |
| D2Q9 | 9 | 19 | 37 | 37 | 73 |
| D2Q13 | 13 | 27 | 53 | 53 | 105 |
| D2Q17 | 17 | 35 | 69 | 69 | 137 |
| D2Q21 | 21 | 43 | 85 | 85 | 169 |
| D3Q7 | 7 | 15 | 29 | 29 | 57 |
| D3Q13 | 13 | 27 | 53 | 53 | 105 |
| D3Q15 | 15 | 31 | 61 | 61 | 121 |
| D3Q19 | 19 | **39** | 77 | 77 | 153 |
| D3Q27 | 27 | 55 | 109 | 109 | 217 |
| D3Q33 | 33 | 67 | 133 | 133 | 265 |
| D3Q39 | 39 | 79 | 157 | 157 | 313 |

FP16 格納は偏差形 `f_i - w_i` を half で格納し演算は FP32。
`VK_KHR_16bit_storage` (`storageBuffer16BitAccess`) が使えれば `uint16_t`
配列 (native)、無ければ `packHalf2x16` で方向ペアを `uint32_t` に詰め
atomic 半ワード更新するフォールバックになる (奇数 Q では確保量が理論値より
増える。例: D3Q19 packed は分布関数 40 B/cell)。halo 層・macro・brick
リスト・力集計等の固定費は `memoryReport()` が実確保量として別掲する。

### ホストメモリ (Phase 2 項目3)

初期化・readback・出力でセル数比例のホスト配列を持たない。転送 staging と
作業バッファは固定 chunk `C = hostTransferChunkBytes` (既定 16 MiB、上限
64 MiB) 単位で、初期場コールバック評価・flags 構築・macro readback・
`readPopulations` の plane scatter・統計集計・固体力 partial 集計・
sparse brick リスト upload・`writeVTI` の配列ごとの書き出し (渦度は
y バンド / x ブロック単位) をストリーミングする。固体・非活性マスクの
常駐は 2 bit/cell にビット詰めする。API が全体配列を返す出力
(rho/velocity 16 B/cell、`readPopulations` 4Q B/cell) 自体は呼び出し側の
要求として残る。GPU 側の macro (初回 readback 後 16 B/cell) と初期場
(16 B/cell) の常駐は従来どおり。

削減前後のホストピーク (理論、B/cell。N = 公称セル数、C = chunk バイト数。
作業バッファ最大 C + staging 最大 C の合計 2C を数える):

| 経路 | 削減前 | 削減後 |
|---|---:|---:|
| マスク常駐 | 2 | 0.25 |
| 初期場評価 + upload | 16 (場) + 16 (staging) + 2 = 34 | 2C/N + 0.25 |
| flags 構築 + upload | 約 1 (タイル内部) + 1 (staging) + 2 = 約 4 | 2C/N + 0.25 |
| macro readback | 16 (中間) + 16 (staging) + 16 (出力) + 2 = 50 | 16 (出力) + 2C/N + 0.25 |
| 統計集計 | 50 (macro readback 経由) | 2C/N + 0.25 |
| readPopulations (D3Q19) | 76 (出力) + 38..76 (生データ) + 38..76 (staging) + 2 | 76 (出力) + 2C/N + 0.25 |
| writeVTI | 約 50 (macro readback ピーク) + 配列 33 | 約 2.25C/N + 0.25 |
| sparse brick リスト | 活性 brick 数 x 24 (常駐 + upload 配列) | 2C/N (個数のみ常駐) |

例 (理論): C = 16 MiB、N = 200M セルで 2C/N = 0.17 B/cell。
N = 256^3 = 16.7M セルでは 2C/N = 2.0 B/cell で、chunk 固定費が相対的に
大きい (小さい格子では `hostTransferChunkBytes` を下げられる)。
結果不変は chunk を 4 KiB に強制したテストで確認する (人口・巨視量・
統計・固体力・VTI バイト列が既定 chunk と一致)。

### 分割バッファと上限表 (Phase 2 項目1)

単一 SSBO の上限 (デバイスの `maxStorageBufferRange` / `maxBufferSize`。
実測例: RTX 3060 で D3Q19 AA FP16 が約 1.1 億セル = 約 4 GiB で頭打ち、
lavapipe は `maxStorageBufferRange` 128 MiB) を超える大規模格子のため、
論理バッファを複数 SSBO (チャンク) に割る分割バッファ variant
(`LBM_SPLIT_BUFFERS`) を持つ。

- 有効化: `config.maxBufferBytes` (0 = 自動) で単一バッファ上限を与え、
  いずれかの論理バッファが上限を超えた場合だけ分割する。自動時は上限
  約 4 GiB (4 GiB - 1)、チャンクは上限以下の最大の 2 の冪で最大 1 GiB。
  正の値を指定すれば物理バッファは全てその値以下になり、小さい値で
  小格子でも分割経路を強制できる (テストで使用)。デバイス上限が自動
  閾値より小さい場合は明示指定すること (エンジンはデバイス limits を
  取得しない)。64 未満は理由付きエラー。
- 割り方: 分布関数は plane ごとにチャンク化する
  (`buffers[base + plane*nChunks + (idx>>s)]`、`s` はチャンクあたり
  要素数の log2、`nChunks = ceil(internalCells / 2^s)`)。flags・
  baseFlags・wallVel・macro・初期場・固体力スクラッチ/partials・brick
  リスト・Collider プリミティブ・メッシュ SDF は線形にチャンク化する。
  チャンク選択は `lbm_common.glsl` 内に閉じ、呼び出し側カーネルは
  変更しない (周期 halo コピーも共通アクセサ `lbmCopyDistRaw` 経由)。
  `pc.*Idx` は先頭チャンクの bindless index で、チャンクは
  連続スロットに置く。`getDistBuffer()` は分割時に先頭チャンクのみ返す。
- 既定構成 (分割なし) は define 集合・結果・速度とも従来どおり。
  分割時も論理バイト数・実確保量 (bytes/cell) は変わらない (チャンクは
  実サイズで確保し、パディングを入れない)。分割 variant の速度は
  実 GPU 未計測 (アドレス計算が増える)。
- 判定対象は init 時点で分かるバッファ (分布関数・flags・macro 予約分・
  brick・固体力と、設定済みの初期場・有効化済み Collider)。init 後に
  追加されるバッファ (Collider 有効化・メッシュ SDF・初期場設定) が
  単一上限を超え分割も有効でない場合は、理由付きエラーにする
  (先に設定して init し直すか、`maxBufferBytes` を小さくして分割を
  強制すること)。
- bindless 本数はチャンクが消費する。総数
  `Σ_tile [ (AA 1 / AB 2) * planes * ceil(internal / chunkElems)
  + ceil(flagsBytes / chunkBytes) (+ Collider 時 baseFlags + wallVel) ]
  + ceil(16*cells / chunkBytes) [macro 予約] (+ 初期場・brick・固体力・
  Collider プリミティブ・メッシュ SDF のチャンク数)` が 48
  (`MAX_BINDLESS_BUFFERS`) を超える構成は理由付きエラー
  (対処: `maxBufferBytes` を大きくしてチャンクを太くする、タイル数を
  減らす、補助機能を切る)。macro は遅延確保だが予約して数え、初期場は
  必要なことが分かっている場合だけ数える。

上限表 (理論値。実効上限は VRAM と bindless 本数が先に効く):

| 量 | 分割なし | 分割時 | 根拠 |
|---|---|---|---|
| 単一物理 SSBO | 上限以下 (自動時 約 4 GiB) | チャンク以下 (最大 1 GiB) | `maxBufferBytes` / チャンク定義 |
| タイル内部セル数 | `(2^32-1)/Q` (D3Q19: 226,050,910、D2Q9: 477,218,588、D3Q39: 110,127,366) | `2^32-1-65535*256` = 4,278,190,335 | 非分割は plane offset `plane*internal` の uint32 溢れ防止。分割は内部添字 uint32 + dispatch gid の余裕 |
| 全体セル数 | `(2^32-1)/4` = 1,073,741,823 | 同左 (維持) | macro / 初期場の vec4 ワード添字 `globalIndex*4`。1B セルは AA FP16 でも分布関数+flags で約 39 GB のため単一 GPU では VRAM が先に効く |
| 軸長 | 内部軸長 `<= 2^31-1` かつ `ix*iy <= 2^31-1` | 同左 | 座標 int、fast path の `strideZ = ix*iy` int32。薄い大面積ドメイン (例: 1 x 800,000,000) は理由付きエラー |
| Collider 時タイル内部セル数 | `(2^32-1)/3` = 1,431,655,765 | 同左 | wallVel ワード添字 `internalIdx*3` |
| bindless 本数 | 48 | 48 (チャンク込みで数える) | `MAX_BINDLESS_BUFFERS`。超過は理由付きエラー |

例 (理論): D3Q19 AA FP16 native、チャンク 1 GiB では
300M セルで分布関数 19 本 + flags 1 本 + macro 5 本 + 初期場 5 本 = 30 本
(分布関数+flags 11.7 GB)。plane が 1 GiB を超える約 512M セル超では
分布関数が 38 本になり、初期場なしでも約 600M セル
(38 + flags 1 + macro 9 = 48 本、分布関数+flags 23.4 GB) が
bindless 上限になる。AB FP32 D3Q19 は 200M セルで 42 本
(分布関数+flags 30.6 GB) で、VRAM が先に効く。

### FluidX3D との比較

| 軸 | 本実装 | FluidX3D |
|---|---|---|
| D3Q19 FP16 メモリ | **39 B/cell** (理論値) | 55 B/cell 公称 (rho/u 常駐 16 B/cell を含む) |
| 帯域 (D3Q19 FP16) | 約 76 B/step (読み書き 38×2、flags 除く) | 77 B/step 公称 |
| 格子切替 | 同一バイナリで 12 格子を実行時切替 (define variant) | コンパイル時選択 (D2Q9/D3Q15/D3Q19/D3Q27) |
| 衝突 | BGK/TRT/regularized + LES | SRT 中心 + LES 等 |
| 機能 | sparse / decomposition / 固体力 / Zou-He | 自由表面・熱・粒子連成・multi-GPU 等 (本実装に無い) |
| ライセンス | nebula のライセンスに従う | 商用利用禁止等の制限あり (コードは取り込んでいない) |
| 速度 | 実 GPU 未検証。CPU 実行同士 (lavapipe vs pocl) では下記 | 実 GPU 実測値が公開されている |

速度で勝ったとは主張しない。実 GPU 計測ができてから同じ土俵で比較する。

### CPU 実行同士の速度比較と高速化 (2026-12-27)

FluidX3D は OpenCL のため lavapipe (Vulkan) では動かない。代わりに
pocl (CPU OpenCL、AMD EPYC 9D25、4 compute units) で FluidX3D v3.9 の
BENCHMARK setup を 64^3・nu=0.1 (tau=0.8)・300 step に変更して実測した
(コードは取り込んでいない。clone 側の setup 編集のみ)。
本実装は lavapipe (CPU ソフトウェア Vulkan) で同格子・同 tau・周期境界・
BGK、`lbm_bench --quick --only D3Q19,D2Q9 --reps 3 --steps 20` 中央値。
どちらも CPU 実行で実 GPU 性能ではなく、VM 競合下 (load average 2〜10)
のため絶対値は参考値。mesa-opencl-icd (rusticl/llvmpipe) でも試したが
FluidX3D が起動直後に segfault し計測できなかった。

| 実装 | D3Q19 64^3 MLUPS |
|---|---:|
| FluidX3D pocl FP16S (平均 / peak) | 2.20 / 4 |
| FluidX3D pocl FP32 (平均 / peak) | 3.44 / 6 |
| FluidX3D pocl FP16S 128^3 (平均 / peak) | 2.35 / 4 |
| 本実装 lavapipe AA FP16 | 1.63 |
| 本実装 lavapipe AA FP32 | 1.47 |
| 本実装 lavapipe AB FP16 | 1.81 |
| 本実装 lavapipe AB FP32 | 2.28 |

CPU 実行同士では FluidX3D (pocl) が本実装 (lavapipe) の約 1.3〜2.1 倍。
差の要因として、pocl の AVX-512 向けベクトル化、FluidX3D カーネルが
近傍添字を 1 回だけ計算し flag を自セル分しか読まないこと
(Esoteric-Pull + 固体セルの暗黙 bounce-back)、コンパイル時定数の
グリッド寸法などが考えられる。

この知見で本実装に入れた高速化 (原理的に実 GPU でも効くもの):

- 内部セル fast path: 全近傍が流体セルであるセルに
  flags 上位ビット (0x80) をホストで付け、`lbm_step.comp` では
  方向ごとの近傍 flag 読み・周期 wrap・座標→添字変換を省略して
  内部添字への定数オフセットだけで streaming する。
  周期境界の端セルも、巻き戻し先が流体なら fast path に入る
  (Phase 1 修正。halo 層への読み書きは `lbm_periodic_halo.comp` の
  面スラブコピー pass が反対側端セルとつなぐ。AB は step 後、
  AA は奇相の前後にコピーする。追加メモリは既存 halo 層の再利用で
  0 B/cell、コピー流量は表面セル分のみ)。非周期の壁・固体・
  Zou-He ghost が近傍にあるセルは従来どおり slow path で、
  この修正は効かない (壁面だけの cavity 等では端セルは slow のまま)。
  周期軸の寸法が最大速度の 2 倍以下の極小ドメインも従来動作。
- 人口配列を `float[39]` 固定から `float[LBM_Q]` にし、レジスタ圧を削減。
- 周期 wrap の剰余演算を条件付き加減算に置換。
- 体積力がゼロのとき Guo ソース項の計算を省略 (一様分岐)。
- 平衡分布の式を定数畳み込みしやすい形に整理。

効果 (lavapipe、同一条件の前後比較): D2Q9 256^2 で 6.8〜9.5 倍
(0.77〜1.19 → 6.19〜11.36 MLUPS)、D3Q19 64^3 で 3.1〜4.5 倍
(0.36〜0.55 → 1.47〜2.28 MLUPS)。
`#pragma unroll` の明示は lavapipe で遅くなったため不採用 (戻した)。
ベクトル化ロード (float4 等) は SoA 配置では方向が連続しないため不採用
(レーン方向の連続アクセスが既に coalescing する)。restrict は
bindless 配列経由では別名解析の改善が見込めず不採用。
workgroup size は既存作法の 256 を維持。

## 使い方

```cpp
#include "engine/lbm/LBMEngine.h"
LBMEngine engine;
engine.config.lattice = nebula::LBMLattice::D3Q19;
engine.config.nx = engine.config.ny = engine.config.nz = 128;
engine.config.tau = 0.8;
engine.config.collision = nebula::LBMCollision::TRT;
engine.config.streaming = nebula::LBMStreaming::AA;
engine.config.storage = nebula::LBMStorage::FP16;
engine.config.periodic = {false, false, false};
engine.config.faces[5].velocity = {0.08, 0, 0};  // +z 面 (lid) 移動壁
engine.setSolidSDF(sdf);                          // 任意 (負=固体内部)
engine.init(device, allocator, descriptorPool, cmdPool, queue, SHADER_DIR,
            ctx.supportsFp16Native);
VkCommandBuffer cmd = /* begin */;
engine.step(cmd, 1000);                           // submit は呼び出し側
engine.writeVTI("out.vti");                       // density/velocity/vorticity/speed/solid_mask
```

物理単位 + Emitter / Collider (他のエンジンと同じ書き方):

```cpp
engine.cellSize = 0.05f;                          // [m]
engine.dt       = 0.005f;                         // [s]
engine.origin   = {0.0f, 0.0f, 0.0f};             // ドメイン最小角 [m]
engine.setViscosityPhysical(0.05);                // nu [m^2/s] から tau を決める
auto emitter = std::make_shared<SphereEmitter>(); // 流入
emitter->center = {0.7f, 1.2f, 1.2f};             // [m]
emitter->radius = 0.8f;
emitter->inflowVelocity = {0.5f, 0.0f, 0.0f};     // [m/s]
emitter->velRate = 20.0f;                         // [1/s]
emitter->step_count = 0;                          // 無限
engine.addEmitter(emitter);
engine.init(/* ... */);
for (int step = 0; step < steps; ++step) {
  ColliderSet cols;                               // 移動・回転する物体
  cols.addSphere(centerAt(step), 0.4f, 0.3f, 0.0f, velocityAt(step));
  cols.addBox(boxCenter, {0.5f, 0.15f, 0.7f}, 0.3f, 0.0f, {0, 0, 0},
              glm::angleAxis(omega * step * engine.dt, glm::vec3(0, 0, 1)),
              {0, 0, omega});                     // yaw 回転 + 角速度
  engine.setColliders(cols);
  VkCommandBuffer cmd = /* begin */;
  engine.step(cmd, 1);
  /* submit */
}
```

examples (格子は `--lattice` で切替):

```sh
./build/lbm_cavity2d --n 128 --re 1000 --steps 20000 --out cavity2d
./build/lbm_cavity2d --lattice d2q13 --collision regularized --storage fp16
./build/lbm_cylinder2d --steps 20000 --out cylinder2d
./build/lbm_cavity3d --n 64 --lattice d3q15 --storage fp16 --out cavity3d
./build/lbm_moving_body --steps 2000 --out moving_body  # 移動球 + 回転箱 + Emitter (m/s 指定)
uv run tools/lbm_view.py cavity2d.vti --scalar vorticity
```

## 検証・ベンチ

- `vulkan_tests --test-case="LBM*"` (lavapipe 可): 全格子の平衡モーメント・
  質量保存・Taylor-Green スモーク、Poiseuille/Couette 解析解、Taylor-Green
  減衰 2D/3D、cavity vs Ghia et al. 1982、AA vs AB、sparse vs dense、
  domain decomposition vs 単一 (AA/AB)、FP16 (native/packed) vs FP32、Zou-He +
  固体力、高 Re 安定性 (LES 有無)、不正組み合わせの棄却、bytes/cell、
  移動する球 Collider (AA/AB・FP16/FP32・sparse・decomposition)、
  回転する箱 Collider、Collider プリミティブ全種 + メッシュ SDF、
  Emitter 流入 (全形状・center_vel・step_count・放射速度)、単位変換、
  AA 分解 vs 単一 (周期・壁・固体・Zou-He・Collider・Emitter・多速度・
  FP16 native/packed・分割バッファ・wall_lean)、ホスト chunk
  ストリーミングの結果不変 (4 KiB chunk 強制)。
- `lbm_validate --out lbm_validation.md`: 検証数値レポート生成。
- `lbm_bench --out lbm_benchmark.csv [--quick]`: 代表格子
  (D2Q9/D3Q15/D3Q19/D3Q27) × AA/AB × FP32/FP16 の Vulkan MLUPS 計測
  (中央値) と全格子 bytes/cell 表。lavapipe の数値は実 GPU 性能ではない。

## 未実装・未検証

- 実 GPU / Windows / macOS (MoltenVK) での実行・MLUPS は未検証
  (開発環境は lavapipe のみ)。FP16 packed フォールバックの実 GPU 性能も未検証。
- multi-GPU domain decomposition は未実装 (単一 GPU タイル分割のみ)。
- 熱・多相・自由表面、AMR/grid refinement、曲面補間 bounce-back
  (Bouzidi 等)、immersed boundary、checkpoint 保存/再開は未実装。
- 多速度格子の Zou-He、多速度格子の壁位置精度、D3Q33 重みの文献標準化は未対応。
- 統合調査レポート (高速化・大規模化手法のサーベイ) は素材ノート段階で未統合。
- Emitter のスカラー注入 (density/temperature/fuel/expansion) と
  noise/breakup/setValue、Collider の反発・摩擦・自動積分 (位置・姿勢の
  時間発展) は未対応。Collider の壁はセル中心 SDF 判定の階段近似で、
  曲面補間 bounce-back ではない。
