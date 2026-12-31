# Lattice Boltzmann method (LBM) in nebula

等温単相・弱圧縮性流れ向けの格子ボルツマン法ソルバー。**物理演算は全て
Vulkan compute** (`shaders/lbm/*.comp`) で行い、CPU solver / OpenMP は持たない。
ホスト側に残るのは初期条件・境界マスクの構築とアップロード、dispatch 制御、
readback、VTK/CSV 書き出しだけ。初期人口 (平衡分布) の構築も GPU の
`lbm_init.comp` で行う。可視化は PyVista (`examples/lbm_view.py`) 経路に加え、場全体を readback
しない GPU レンダリング (後述、既定 off) を持つ。

## 構成 (既存 core / Pyro の作法)

| 部品 | 場所 | 役割 |
|---|---|---|
| 格子表・設定 enum | `src/engine/lbm/LBMLattice.{h,cpp}` | 速度ベクトル・重み・cs^2・制約メタデータ。物理演算は持たない |
| push constants | `src/engine/lbm/LBMSimPC.h` | 252 bytes (共通範囲 `sizeof(SimPC)`=252) |
| GPU エンジン | `src/engine/lbm/LBMEngine.{h,cpp}` | `EngineBase` 直系。設定は Pyro 流に `config` へ直接書く |
| VTK/CSV 出力 | `src/engine/lbm/LBMOutput.{h,cpp}` | `.vti` (appended binary) + 統計 CSV |
| シェーダー | `shaders/lbm/lbm_step.comp` / `lbm_zouhe.comp` / `lbm_macroscopic.comp` / `lbm_init.comp` / `lbm_halo.comp` / `lbm_reduce.comp` / `lbm_collider.comp` / `lbm_emit.comp` / `lbm_voxelize.comp` / `lbm_render.comp` / `lbm_common.glsl` / `lbm_lattice.glsl` | fused collide-stream / Zou-He 補正 / 巨視量再計算 / 初期化 / halo exchange / 固体力 reduction / Collider flags 再構築 / Emitter 速度注入 / STL ボクセル化 / GPU レンダリング |
| examples | `examples/lbm_cavity2d.cpp` / `lbm_cylinder2d.cpp` / `lbm_cavity3d.cpp` / `lbm_moving_body.cpp` / `lbm_render.cpp` | headless (HeadlessCtx + argparse)、`.vti`+`.csv` 出力 (render は PNG) |
| テスト | `tests/test_lbm.cpp` (`vulkan_tests` 内、doctest) | 解析解・文献値・自己一致 |
| 可視化 | `examples/lbm_view.py` | PyVista で `.vti` を描画 |

バッファは `AttributeBuffer` の bindless descriptor に登録し、dispatch は
`local_size_x=256`、pass ごとに compute barrier を入れる既存作法に沿う。
格子・衝突演算子・streaming・格納・LES・sparse・固体力は shader macro
(define) でコンパイル時切替し、ホスト `Config` (enum) → define 集合 →
pipeline variant キャッシュという `ComputePipeline::init` の ShaderDefines
作法で対応付ける。Q・方向・重み・対向方向は GLSL 側で macro により静的に
決まるためループは展開できる。step 以外のカーネル (macro/init/halo/
zouHe/reduce/collider/emit/render) は衝突モデル・LES・sponge・wall_lean
の define を外してコンパイルする (生成 SPIR-V はバイト一致し、結果は
変わらない。shaderc コンパイルと pipeline 生成の variant 数を減らす)。
pipeline 生成はデバイス共有の `VkPipelineCache`
(`ComputePipeline::pipelineCacheFor`) を通すため、同一 SPIR-V の
pipeline を作り直してもドライバ側の再コンパイルを避けられる
(デバイス破棄前に所有者が `releasePipelineCache` を呼ぶ)。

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
- 衝突: BGK (既定) / TRT (Lambda = 3/16) / regularized (非平衡部を
  応力テンソルから 2 次 Hermite 射影で再構成、Latt & Chopard 2006) /
  recursive regularized (RR、既定 off の高 Re 向け追加モデル。3 次
  Hermite 係数を再帰関係 `a3_abc = u_a Pi_bc + u_b Pi_ca + u_c Pi_ab` で
  与えて加える、Malaspinas 2015)。regularized / RR は 4 次等方性の
  ある格子のみ (無い格子は理由付きエラー)。RR の 3 次モーメント厳密
  再現には 6 次等方性が要るため D2Q9/D3Q19 等では aliasing を含む近似。
  Smagorinsky LES (実効 tau を局所増加) オプションは全衝突モデルと併用可。
  到達 Re/tau の実測は下記「高 Re 衝突モデルと到達 Re/tau」。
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
  (brick リスト dispatch。非活性マスク対応。確保量は密のまま)。
  確保量自体を減らす真の疎確保は sparse blocks
  (`config.sparseBlockSize`。「メモリ量」節参照)。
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

### 高 Re 衝突モデルと到達 Re/tau (Phase 3、2026-12-27 実測)

掃引に使ったツールはリポジトリに含めていない。以下は全て lavapipe 小格子での**実測値**
(理論値・推定値ではない)。安定判定は「全 step 有限かつ max|u| が代表
速度の 3 倍未満かつ質量ドリフト < 1%」(円柱は Zou-He 入口/出口のため
質量ドリフトは判定に使わず参考値)。発散時は 250 step 刻みの確認で
打ち切り、到達 step 数を併記する。格子解像度が粗い条件の境界であり、
解像度を上げれば到達 Re は変わる (未検証)。

cavity (D2Q9、64x64、u_lid=0.1、4000 step、FP32、LES 無し):

| Re | tau | BGK | TRT | regularized | RR |
|---:|---:|---|---|---|---|
| 1000 | 0.5192 | 安定 | 安定 | 安定 | 安定 |
| 2000 | 0.5096 | 発散 (500) | 発散 (2250) | 発散 (1000) | **安定** (max\|u\|=0.143、質量ドリフト 7.3e-4) |
| 3000 | 0.5064 | 発散 (500) | 発散 (750) | 発散 (750) | 発散 (2000) |
| 5000 | 0.50384 | 発散 (500) | 発散 (750) | 発散 (1000) | 発散 (500) |
| 10000 | 0.50192 | 発散 (500) | 発散 (500) | 発散 (500) | 発散 (500) |

cavity 同条件 + Smagorinsky LES (Cs=0.1): Re=3000/5000/10000
(tau=0.5064/0.50384/0.50192) は 4 モデルとも安定。Re=20000
(tau=0.50096) は regularized / RR が安定 (max|u|=0.104 / 0.151)、
BGK は有限だが max|u|=0.315 で判定外、TRT は 3500 step で発散。

Taylor-Green (D2Q9、64x64 周期、u0=0.04、1000 step、LES 無し):
tau=0.51〜0.5005 (Re=u0/(nu k)=122〜2445) は 4 モデルとも安定で
質量ドリフト < 1.5e-5。KE 減衰率の理論比は tau=0.51 で 1.02〜1.03、
tau=0.501 で BGK/regularized/RR が約 1.25、TRT が 1.54、tau=0.5005 で
BGK 1.43 / regularized・RR 1.50 / TRT 2.38 と、tau→0.5 では減衰が
理論より速くなる (数値散逸。安定でも精度は落ちる)。

円柱 (D2Q9、192x96、D=16、u_in=0.05、Zou-He 入口/出口、4000 step):
LES 無し Re=100 (tau=0.524) は BGK/TRT/RR が安定 (後半平均 Cd=
1.06/1.35/0.87)、regularized は 1750 step で発散。Re=1000
(tau=0.5024) は 4 モデルとも 250 step 以内に発散。LES 有りでは
Re=1000 は BGK のみ安定判定内 (Cd=0.61)、regularized/RR は有限だが
max|u|=0.36/0.27 で判定外。Re=5000 (tau=0.50048) は LES 有りでも
3 モデルとも有限だが判定外 (max|u|=0.17〜0.39)。

FP16 vs FP32 (実測、native half 経路): cavity Re=1000 は regularized /
RR とも FP16 でも安定で KE 差は +0.2% / +2.6%。Re=2000 RR は FP16 でも
安定だが max|u| が 0.143 (FP32) → 0.249 (FP16)、KE 差 +6.0% と
境界近傍では差が広がる。TG tau=0.505/0.501 は FP16 でも安定で
KE 減衰率の理論比差 < 0.004、質量ドリフトは FP32 の約 7.5e-6 に対し
FP16 で約 3e-5。

判断: 既存 3 モデル + LES では cavity LES 無し到達 Re=1000 (N=64) が
上限で、regularized は円柱 Re=100 でも発散する不足があったため、
RR を既定 off で追加した。RR は cavity LES 無し到達 Re を 2000 へ、
円柱 Re=100 を安定化し、LES 有り cavity Re=20000 でも安定。ただし
円柱高 Re (LES 有り Re=1000 以上) では BGK+LES の方が判定内に収まる
場合があり、RR が全条件で優位なわけではない。cumulant / entropic /
MRT は未実装 (RR で不足が残る円柱高 Re は、境界条件側の
regularized BC や解像度の影響と切り分けが未了)。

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

flags 再構築の評価は判定に必要な分だけに絞ってある (結果は従来評価と
壁面のみ印 0x40 の有無を除き一致。印は lean slow path の近傍 flag
読み省略用で物理結果は同じ): SDF は法線を計算しない専用式
(メッシュ SDF は勾配の追加サンプルなし)、包囲球の下限距離が
「近傍距離」(近傍セルの符号判定では 0) を超えるプリミティブは
評価を省略、線速度・角速度は内部だった最小 SDF の分だけ読む、
内部セル印・壁面のみ印は静的 flags の印を引き継ぎ
(Collider が近傍距離より遠いセルでは近傍判定を省略。印の無いセルは
Collider が固体を増やすだけなので印が付くことはない)、壁速度は
固体セルだけに書く (流体・ghost・非活性の値は step が読まず、
固体→流体の埋め直しが読む直前値は固体時点の書き込みが残る)。
従来評価との A/B は `LBM_BENCH_COLLIDER_LEGACY` で切り替える。

形状と壁速度場が前ステップと変わらない集合では flags 再構築 pass
自体を省略する。同一プリミティブの再指定、球・平面・カプセルの
姿勢フィールド変更、軸まわりに回る円柱 (Taylor-Couette の内筒、
ファンの hub) の姿勢更新が該当し、結果は再構築した場合と一致する
(円柱軸の一致判定だけ 1e-6 の許容差を持つ。SDF の変化は
半径 x 1e-6 程度)。角速度・線速度・位置・形状が変われば再構築する。
固体マスク・初期場の変更や単位 (`cellSize` / `dt` / `origin`)・
`config.solidVelocity` の変更でも再構築に戻る。実行・省略回数は
`colliderPassStats()`、A/B は `LBM_BENCH_NO_COLLIDER_SKIP`。
羽根のような回転箱は形状が変わるため省略されず、毎ステップ
再構築する。その場合も dispatch は変わったプリミティブごとの
小さい AABB 箱 (前ステップ分との和集合 + 余白) に限られ、形状・
壁速度場が不変な物体 (hub 円柱など) の領域は dispatch しない
(静止分と動く分の分離。箱の重なりでは同じ値を複数回書く)。
プリミティブ数が減った場合 (除去) は従来の和集合 1 箱に戻る。
A/B は `LBM_BENCH_COLLIDER_UNION_BOX`。

Collider の形状は周期境界で折り返されない (境界をまたぐ物体は周期像を
追加で登録する)。流体に戻ったセルの埋め直しは質量・運動量を保存しない。
メッシュ SDF の `softBand` は未対応 (指定するとエラー)。

追加メモリは Collider 有効時のみタイルごとに baseFlags (flags と同量) +
壁速度 12 B/内部セル + プリミティブ配列で、`memoryReport()` の auxiliary
に別掲する。Emitter / Collider を使わない場合は pass 自体が無く、
step カーネルも define 無しでコンパイルされるため結果・速度は変わらない。

### pass 内訳・セル種別の計測 (計測専用、既定 off)

動く物体がある場合の速度内訳 (Collider pass と step 本体のどちらが
支配的か、slow セル比率はいくつか) を測る手段:

- `computeFlagStats()`: flags の担当セル種別 (fast 流体 / 壁面のみ流体 /
  slow 流体 / 固体 / ghost / 非活性) を GPU
  (`shaders/lbm/lbm_flagstats.comp`、workgroup 部分和 + ホスト合計) で
  数える同期実行。Collider 有効時は直近ステップの再構築結果を数える。
  部分和バッファ (ceil(cells/256)*24 bytes) は初回確保・常駐で
  `memoryReport()` の auxiliary に計上する。
- `profilePasses = true` + `gpuTimestampPeriodNs` 設定:
  `step()` 記録に pass 境界 (Collider / Emitter / step 本体+周期 halo /
  halo exchange / Zou-He+固体力) の GPU タイムスタンプを入れ、
  `lastPassTimings()` で合計 [ms] と計測ステップ数を読む
  (submit 完了までブロックする。1 コマンドバッファへ複数回記録した
  場合は最後の記録分のみ。最大 682 ステップ分)。
  キューファミリの `timestampValidBits` が 0 のデバイスでは設定しないこと。

どちらも使わない限り確保・dispatch・記録とも無く、既定構成の結果・
速度は変わらない。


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
slow_list が有効な構成 (既定は AA + FP16、sparse / decomposition 時は
無効) では slow セルリストの確保容量 4 B/cell が auxiliary に加わる
(理論値の表は分布関数+flags のみ。Collider 併用時は補助バッファ
(4 + ceil(cells/256)) * 4 bytes がさらに加わる)。

### sparse blocks (真の疎確保、既定 off)

既存 sparse brick (`config.brickSize`) は dispatch 省略のみで、分布関数・
flags の確保量は密格子のまま (brick リスト分だけ増える)。
`config.sparseBlockSize` (2 の冪、4/8/16/32) は真の疎確保で、内部格子
(halo 込み) を一辺 `sparseBlockSize` のブロックに割り、流体セルの近傍
ボックス (Chebyshev 距離 = 格子の最大速度。AA 奇相の反射スロット・halo・
Zou-He ghost を含む) と交わるブロックだけに分布関数を確保する。
シェーダーは define `LBM_SPARSE_BLOCKS` で切り替え、全カーネルの分布関数
アクセスが集約されている `lbm_common.glsl` の `lbmDistAddr` が行テーブル
(非活性は `0xffffffff`) を引いて圧縮添字へ変換する。内部 x 寸法は
ブロック一辺の倍数へパディングされ、圧縮添字は
`table[internalIdx >> log2(B)] + (internalIdx & (B-1))` で除算なしに
求まる (表は `4/B` B/cell)。
非活性ブロックの人口は静止平衡 `w_i` を暗黙値とし、読みは `w_i`、書きは
省略する (密格子でも流体に接しないスロットは初期値 `w_i` のまま読まれない
ため、結果は密格子と一致する。FP16 でも格納ビット列が同じスロットに
置かれるだけ)。flags は 1 B/cell のまま密に持つ。

確保量 (理論): 活性ブロック比率を `a`、ブロック一辺を `B` とすると
分布関数は密の約 `a` 倍 + 行テーブル `4/B` B/cell (B=8 で 0.5)。
D3Q19 AA FP16 では公称セルあたり
`38 * (圧縮セル数/公称セル数) + 1 (flags) + 4/B` B/cell になる。
ただし圧縮セル数はブロック単位に切り上がるため、流体比率が高く
ブロック端の無駄が大きい場合は密より増えることもある
(`memoryReport()` / `sparseBlockStats()` で実確保量を確認すること。
薄い流体領域では小さい `B` が有利)。
dispatch 数自体は減らないため、疎な領域では `brickSize` (dispatch 省略)
との併用が推奨。slow_list は容量 4 B/cell の密リストを持つため疎確保時は
無効化される。

制約: domain decomposition・Collider とは併用不可 (理由付きエラー。
Collider は flags が毎ステップ変わり、新たに現れる流体セルが確保済み
ブロック内にあることを静的ブロック表で保証できないため)。
固体・非活性マスクは `init()` 前に設定すること (init 後のマスク変更は
確保容量内の場合だけ追従し、超える場合は理由付きエラー)。
全セル流体に近いケースでは削減できず、ブロック端の切り上げで少し増える。
Collider が使えないため回転ファンや Taylor-Couette には適用できない。
補助バッファの疎化は未実装。

RTX 3060、D3Q19 FP16 256^3 (周期 x、体積力、200 step)。MLUPS は公称セル
基準。「密」は `sparseBlockSize=0, brickSize=0`、「密+brick」は
`brickSize=8`、「疎」は `sparseBlockSize=8, brickSize=8`:

| ケース (流体率) | streaming | 密 | 密+brick | 疎 | 分布 B/cell 密 → 疎 |
|---|---|---:|---:|---:|---:|
| sphere (37%) | AA | 5748 | 3260 | 2951 | 38.9 → 17.1 |
| half (49%) | AA | 6485 | 3319 | 2630 | 38.9 → 21.3 |
| full (100%) | AA | 3688 | 1705 | 1312 | 38.9 → 41.7 |
| sphere (37%) | AB | 4631 | 4609 | 5195 | 77.8 → 34.2 |
| half (49%) | AB | 6657 | 5064 | 4852 | 77.8 → 42.7 |
| full (100%) | AB | 3818 | 2557 | 2413 | 77.8 → 83.4 |

密との人口最大差 (128^3、51 step) は FP16 で 1.5e-5、FP32 で 0。
AA では slow_list が無効になるため、速度は既定の密構成の半分前後まで
下がる。メモリが足りないときに使う opt-in の機能。

計測は `examples/lbm_sparse_bench.cpp`:

```bash
./build/lbm_sparse_bench --case sphere --grid 256 --sparse-block 8 --brick 8
./build/lbm_sparse_bench --case sphere --grid 256 --sparse-block 0
./build/lbm_sparse_bench --case half --grid 256 --sparse-block 4 --brick 8 --check-steps 20
```

合格基準の目安: `--check-steps` の人口最大差が FP16 で 1e-4 未満
(FP32 は 1e-6 未満)、`distribution MiB` が活性ブロック比率どおりに
減ること、MLUPS (公称) が密+brick 省略比で大きく落ちないこと
(間接参照の表引きが人口アクセスごとに加わるため、流体セル基準の
MLUPS は密より低下しうる。実 GPU 実測で判定する)。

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
| 衝突 | BGK/TRT/regularized/RR + LES | SRT 中心 + LES 等 |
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
BGK、20 step × 3 回の中央値 (計測に使った専用ベンチは削除済み)。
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
- 壁・固体 slow path の lean 化 (既定): 近傍添字を定数オフセット +
  周期巻き戻し補正で求め、「壁面のみ slow」印 (0x40) のセルでは
  近傍 flag 読みを省く。実 GPU 実測 (RTX 3060、256^3) で cavity
  AA_FP16 1442→1977、AB_FP16 2489→3607 MLUPS 等の改善により
  既定化した。残存低下の切り分け variant (force_packed_fp16 等) と
  判定基準は `src/engine/lbm/LBMEngine.h` の `benchDefines` の説明を
  参照 (分岐なし書き込み variant は実 GPU で効果が無く削除済み)。
- slow_list (AA + FP16 のみ既定): fast セルは全領域 dispatch
  (slow path がコンパイル時に消えたカーネル)、slow セルはセル
  リスト分だけ別 dispatch する。実 GPU 実測 (RTX 3060、256^3、
  ユーザー計測) で cavity AA_FP16 +69% / zouhe AA_FP16 +34% だが
  AB では -7〜8% のため、既定有効は AA + FP16 に限定し、他構成の
  define 集合・結果・速度は不変。sparse (brick リスト dispatch と
  担当セル集合が二重になる)・domain decomposition (タイルごとの
  リスト・halo 担当が未実装) 時は従来の単一 dispatch に
  フォールバックする。Collider 併用時は flags が毎ステップ変わる
  ため、リストを毎ステップ GPU 構築する (`lbm_slowlist.comp` の
  count/prefix/scatter + indirect dispatch。flags 読み 2 回分と
  slow セル分のリスト書きが追加コスト。workgroup 内の順序は
  atomic 到着順で変わりうるが、書き込み先スロットがセルごとに
  一意なため結果は順序によらない)。init 後に Collider を有効化
  した場合も GPU 構築経路へ切り替わり、clearColliders() 後も
  そのまま flags に対応するリストを作る。リストバッファは全セル分
  4 B/cell を上限に確保し (実使用は slow 比率分。256^3・slow 2.3%
  で約 1.5 MB)、`memoryReport()` の auxiliary に計上する。
  分布関数+flags の理論値 (D3Q19 AA FP16 で 39 B/cell) は不変だが、
  実確保量はこの分だけ増える。切り分けは `LBM_BENCH_NO_SLOW_LIST`
  (従来経路) / `LBM_BENCH_SLOW_LIST` (他構成でも強制。
  フォールバック条件との併用は理由付きエラー)。有効状態は
  `slowListActive()`、ホスト構築リストの slow セル数は
  `slowCellCount()` (Collider 併用時は 0。比率は
  `computeFlagStats()` で測る)。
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
uv run examples/lbm_view.py cavity2d.vti --scalar vorticity
```

## GPU レンダリング (Phase 3、既定 off)

場全体を readback せず、巨視量バッファ (macro、vec4/cell) を compute
shader (`shaders/lbm/lbm_render.comp`) でレイマーチングして画像バッファ
(RGBA8、4 B/pixel) へ描き、画像だけを読み戻す。方式と固体描画の有無
(`params.drawSolids` → `LBM_RENDER_DRAW_SOLIDS`) は define 切替で、
実行時分岐は持たない (drawSolids=false の variant は固体判定の読み
自体を持たない)。呼ばない限り pipeline・画像バッファとも確保されず、
既定構成の結果・速度は変わらない。`.vti` + PyVista 経路は従来どおり残る。

| 方式 | define | 内容 |
|---|---|---|
| 速度体積描画 | `LBM_RENDER_VOLUME` | `s = clamp((|u-uRef|-speedMin)/(speedMax-speedMin))` を色 (青→赤) と不透明度 `1-exp(-opacity*s^2*step)` に写像し前方合成。固体は不透明として打ち切る |
| Q 値等値面 | `LBM_RENDER_QISO` | `Q = 0.5*(||Omega||^2-||S||^2)` の等値面をマーチング + 二分法で求め、法線 `-grad Q` で拡散+鏡面シェーディング、色は速度偏差。Q はプリパス (`LBM_RENDER_QFIELD`) でセルごとに速度勾配の中心差分 (h=1) から計算して Q バッファへ書き、レイマーチングは trilinear 補間する。三角形化 (marching cubes) はしない |

サンプリングはセル中心基準の trilinear 補間で、周期軸は巻き戻し、
非周期軸はクランプする。固体・非活性セルは macro の `rho=0` で判定する
(Collider 固体も含む)。固体近傍では固体セルの速度 0 が補間に混ざる
階段近似で、固体の法線は持たない (奥行き陰影のみ)。分割バッファ時も
macro・画像ともチャンク経路で動き、非分割と画像がビット一致する
(テストで確認)。画像バッファは最大解像度分を確保して再利用し、拡大時は
旧バッファが bindless スロットを占有したまま残るため、最初に最大解像度で
呼ぶこと。

```cpp
LBMRenderParams params;          // src/engine/lbm/LBMLattice.h
params.width = 640; params.height = 400;
params.mode = LBMRenderMode::QIso;   // または Volume
params.qThreshold = 2e-5;
params.referenceVelocity = {0.06, 0, 0};
params.speedMax = 0.08;
auto result = engine.writeRenderPNG("qiso.png", params);
// result.renderMs: 定常コスト (描画 dispatch + 画像 readback) の
// 壁時計 [ms]。初回だけの pipeline 生成・バッファ確保と macro
// 再計算は含まず、内訳は result.timing (pipelineMs / bufferMs /
// macroMs / dispatchMs / readbackMs、GPU タイムスタンプ設定時は
// gpuQFieldMs / gpuMarchMs) に入る。result.rgba でも受け取れる
// (renderImage)。初回の生成を先に済ませる場合は
// engine.prepareRenderPipelines(params.mode, params.drawSolids)
```

カメラは右手系 Z-up・格子座標で、`azimuthDeg` (+x から +y へ)・
`elevationDeg` (xy 平面から +z へ)・`distance` (0=自動)・`fovYDeg`・
`target` (既定ドメイン中心) で指定する。

```sh
./build/lbm_render --steps 1200 --out lbm_render   # 球まわり流れ、両方式 PNG
./build/lbm_render --mode qiso --q-threshold 1e-5 --width 960 --height 600
# 各方式を --repeat 回 (既定 3) 描画し、初回 (pipeline 生成・確保込み) と
# 2 回目以降 (定常) の内訳を表示する。--prepare で生成を事前に済ませ、
# --no-solids で drawSolids=false variant を使う
```

追加メモリ (理論): macro バッファ 16 B/cell (出力時に既存経路でも確保
される分。レンダリング固有ではない) + 画像 4 B/pixel + readback 用
staging 4 B/pixel (再利用。描画と同じ submit で画像からコピーする)
(= `8*width*height/cells` B/cell。例: 640x400・96x48x48 セルで
0.093 B/cell) + QIso のみ Q 場 4 B/cell。分布関数・flags の確保量は
変わらない。

描画時間 metric (640x400、96x48x48 セル球まわり流れ、stepSize=0.5、
`lbm_render` 既定):

初回呼び出しは pipeline 生成 (shaderc 実行時コンパイル +
vkCreateComputePipelines。QIso は Q プリパス用と合わせて 2 本) と
バッファ確保、初回 dispatch のドライバ JIT を含むため、2 回目以降
(定常) より大きく遅くなりうる。RTX 3060 実測 (ユーザー提供) では
初回 Volume 44 ms / QIso 475 ms で、後述の定常推定 (数 ms) との差は
ほぼ初回コストとみられる (内訳は `result.timing` と example の
--repeat 表示で分離できる。生成を描画前に済ませたい場合は
`prepareRenderPipelines()`)。

| 方式 | lavapipe 実測 (定常、dispatch+readback) | 理論推定 (実 GPU 定常、未検証) |
|---|---:|---:|
| Volume | 約 1.6 s | 約 2-6 ms |
| QIso (Q プリパス含む) | 約 1.2-1.7 s | 約 1-5 ms |

lavapipe 実測は共有 CPU quota 下 (並行タスクあり) の相対値で実 GPU
性能ではない。理論推定の前提 (既定カメラで数え上げ): ドメイン箱に
当たる画素は 74,485 / 256,000 (29%)、弦長平均 37.5 セル、早期
打ち切りなしのマーチステップ総数は上限 5.70M (全画素平均 22.3)。
QIso の 1 ステップ読みは Q trilinear 8 ワード + 固体判定 1 ワード
= 9 ワード (36 B) で総読み上限は約 0.21 GB、帯域 360 GB/s
(RTX 3060) でも 0.6 ms 程度 (Q 場 0.88 MB + macro 3.5 MB は
L2 に概ね収まる)。Q プリパスは 221k セル × 19 ワード読み
+ 0.88 MB 書きで帯域換算 0.1 ms 未満。残りは dispatch・同期・
readback (画像 1.024 MB) の固定費と、レイ長・早期終了の
divergence による効率低下で、定常は数 ms 級と推定する。
実 GPU の定常値・初回内訳は未検証 (example の --repeat 表示で
再測できる)。

## 動く物体の高速化 (回転 Collider)

実測 (RTX 3060、D3Q19 FP16 BGK、ユーザー提供) では、動く物体が
ある場合に速度が大きく落ちていた:

| 条件 | AA | AB | Collider なし (AA) | 他実装 |
|---|---:|---:|---:|---:|
| Taylor-Couette 96x96x192 (回転内筒 + 外側静止壁) | 763 | 979 | 1623 | 5259 |
| 回転ファン 218x218x73 (hub + 羽根 8 枚) | 822 | 1044 | 1913 | 3342 |
| 回転ファン 436x436x146 | 1189 | 1470 | 2633 | 3579 |

単位 MLUPS。分布関数 traffic は AA/AB とも読み書き 76 B/cell
(D3Q19 FP16) なので、帯域換算の実効帯域は AA で 58 / 62 / 90 GB/s
(ピーク 360 GB/s の 16 / 17 / 25%)、Collider なしでも
123 / 145 / 200 GB/s (34 / 40 / 56%) で、空箱周期 AA FP16 の
3602 MLUPS (274 GB/s、76%) には届かない。内訳計測
(`profilePasses` / `computeFlagStats()`、lavapipe 縮小格子の相対値)
では Collider flags 再構築 pass が全体の半分以上を占め、step 本体も
slow セル比率の上昇と slow_list 無効化で劣化していた。

対策 (いずれも既定設定の結果は変えない。円柱軸の許容差分のみ例外):

1. flags 再構築の軽量化: 法線なし SDF、包囲球棄却、静的印の引き継ぎ、
   壁速度の固体セルのみ書き (上記 Collider 節)。
   旧評価の traffic は AABB 内で約 27 B/cell (baseFlags / prevFlags /
   prevWallVel 読み + wallVel / flags 書き) + 近傍 flag 読み 19 回 +
   プリミティブ全読みで、帯域より命令数・分岐が支配的だったとみる
   (推定)。A/B は `LBM_BENCH_COLLIDER_LEGACY`。
2. 形状不変集合の再構築省略: Taylor-Couette の内筒やファンの hub の
   ような軸まわり回転円柱だけの集合では pass 自体が消える。
   A/B は `LBM_BENCH_NO_COLLIDER_SKIP`、`colliderPassStats()` で確認。
3. Collider 併用 slow_list (AA + FP16 既定): リストを毎ステップ
   GPU 構築 (flags 読み 2 回 + slow 分のリスト書き。traffic 換算で
   約 2 + 4 x slow比率 B/cell、step 本体 76 B/cell の数 %) して
   indirect dispatch する。A/B は `LBM_BENCH_NO_SLOW_LIST`。

実 GPU 再測 (ビルド済み前提、1 コマンドずつ):

```sh
./build/lbm_moving_bench --case tc --streaming aa
./build/lbm_moving_bench --case fan --streaming aa
./build/lbm_moving_bench --case fan-xl --streaming aa
./build/lbm_moving_bench --case fan --streaming ab
# A/B 切り分け
./build/lbm_moving_bench --case tc --streaming aa --bench-defines LBM_BENCH_NO_COLLIDER_SKIP
./build/lbm_moving_bench --case fan --streaming aa --bench-defines LBM_BENCH_COLLIDER_LEGACY
./build/lbm_moving_bench --case fan --streaming aa --bench-defines LBM_BENCH_NO_SLOW_LIST
```

判定基準 (実測で採否を決める。推定は前提付きで、実測が優先):

- tc AA: collider pass が total の 2% 未満 (省略が効いている) かつ
  1400 MLUPS 以上 (従来 763、Collider なし 1623 への接近)。
- fan AA: 1100 MLUPS 以上 (従来 822)。fan-xl AA: 1600 以上 (1189)。
- fan AB: 1150 MLUPS 以上 (1044。slow_list は AB 既定 off のまま)。
- 個別採否: `LBM_BENCH_COLLIDER_LEGACY` との比較で collider pass が
  遅くなっていれば軽量化を、`LBM_BENCH_NO_SLOW_LIST` との比較で
  fan AA が 2% 以上遅くなっていれば Collider 併用 slow_list の
  既定有効化を、それぞれ差し戻す (patch は項目別に分離してある)。

### 適用後の実測 (RTX 3060、3 回の中央値、MLUPS)

姿勢を 10 ステップごとに更新 (TC は固定姿勢 + 角速度):

| 条件 | AA 前 → 後 | AB 前 → 後 |
|---|---:|---:|
| Taylor-Couette 96x96x192 | 762 → 2130 | 977 → 2038 |
| 回転ファン 218x218x73 | 821 → 2139 | 1045 → 2003 |
| 回転ファン 436x436x146 | 1186 → 2506 | 1467 → 2599 |

姿勢を毎ステップ更新すると省略が効かず、効果は小さい
(218: AA 799 → 1271、436: AA 1148 → 1685)。`lbm_moving_bench` では
tc AA は 1981 で基準 (1400) を満たすが、fan AA 577 / fan-xl AA 923 /
fan AB 587 は基準に届かず、fan の時間の約 75% が collider pass。
羽根のような動く物体の pass の軽量化が残課題。

羽根 (動く Box) がある場合の collider pass 軽量化 (いずれも既定
設定の結果は変えず、一致テスト付き。fan 218x218x73 の数え上げ
【理論】では従来 dispatch は和集合 AABB 2.31M セル = 全域の 66% で、
セルごとに 9 プリミティブ評価、表面帯セル (約 0.12M) は近傍
19 点 x 9 プリミティブの再評価が加わっていた):

4. 印確定の 2 パス化: 種別書き込み pass は一時印だけ付け、続く
   marks pass が近傍セルの種別 flag を読んで内部セル印 / 壁面のみ
   印を確定する。近傍 SDF 再評価 (帯セルで最大 171 回/セル) が
   近傍 flag 読み 19 回になる。A/B は
   `LBM_BENCH_COLLIDER_SINGLE_PASS`。
5. プリミティブ AABB 棄却: ホスト計算の AABB (collider バッファ
   末尾に 6 float/個) で cap より遠い物体を sqrt 無しで棄却する
   (羽根の包囲球体積 0.41M セルに対し AABB は平均 0.23M)。
   A/B は `LBM_BENCH_NO_PRIM_AABB`。
6. 変わったプリミティブごとの dispatch 箱 + 静止分の分離
   (上記 Collider 節)。fan の dispatch セル訪問は和集合箱の
   0.83 倍、fan-xl は 0.76 倍【理論、角度平均】。
   A/B は `LBM_BENCH_COLLIDER_UNION_BOX`。
7. プリミティブ配列の workgroup 共有キャッシュ: セルごとの
   bindless SSBO 読み (FP16 native では float 1 個 = uint16
   2 回読み + 結合) を workgroup 単位の一括読み (64 個分で
   7.7 KiB 共有メモリ) に置き換える。
   A/B は `LBM_BENCH_NO_SHARED_PRIMS`。

lavapipe 縮小格子 (fan scale 0.25) の相対値では collider pass が
163.6 ms/step から約 40〜48 ms/step になった (実測、共有 CPU
quota 下でばらつき大。実 GPU の採否は下記再測で決める)。
合格基準は従来どおり fan AA 1100 / fan-xl AA 1600 / fan AB
1150 MLUPS。再測は上記 4 コマンドに加え、個別 A/B:

```sh
./build/lbm_moving_bench --case fan --streaming aa --bench-defines LBM_BENCH_COLLIDER_SINGLE_PASS
./build/lbm_moving_bench --case fan --streaming aa --bench-defines LBM_BENCH_NO_PRIM_AABB
./build/lbm_moving_bench --case fan --streaming aa --bench-defines LBM_BENCH_COLLIDER_UNION_BOX
./build/lbm_moving_bench --case fan --streaming aa --bench-defines LBM_BENCH_NO_SHARED_PRIMS
./build/lbm_moving_bench --case fan-xl --streaming aa --bench-defines LBM_BENCH_COLLIDER_SINGLE_PASS,LBM_BENCH_NO_PRIM_AABB,LBM_BENCH_COLLIDER_UNION_BOX,LBM_BENCH_NO_SHARED_PRIMS
```

最後の 1 本は 4 対策を全て外した従来相当との比較用。個別に
遅くなる対策があれば、その patch だけ差し戻す。

未実装: N ステップごとの再ボクセル化 (結果が変わるため既定には
しない)、AB での slow_list (静的ケースの実測 -7〜8% のため既定
off のまま)、固体セルが多い場合の dispatch 省略
(Taylor-Couette の内筒内部など、step のスレッドは全領域
dispatch される)、前姿勢との差分セルだけの更新 (羽根の掃引
領域内でも種別が変わらないセルは多いが、差分判定自体に SDF
評価が要るため現方式では得にならないとみる)。

## Fast プリセット (静止壁の陰的 bounce-back)

`config.preset = LBMPreset::Fast` (既定は `Accurate` で、結果は従来どおり)。
動かない固体・壁だけに接するセルを内部セルと同じ経路で処理し、slow path は
動く壁と Zou-He 面の周りだけにする。固体側スロットに入った人口は次の往復で
戻るので、反射が 2 ステップ遅れる (FluidX3D の Esoteric-Pull の陰的
bounce-back と同じ性質)。AA streaming、`solidVelocity = 0`、
`computeSolidForce` / domain decomposition / sparse なしのときだけ効く。
面の壁速度がゼロかどうかは `init()` 時点で固定され、後から変えると `step()`
が例外を投げる。

RTX 3060、D3Q19 FP16 BGK (MLUPS、姿勢更新は FluidX3D と同じ間隔):

| 条件 | Accurate | Fast | FluidX3D |
|---|---:|---:|---:|
| Taylor-Couette 96x96x192 | 2482 | 3400 | 5281 |
| fan 218x218x73 | 2597 | 3351 | 3343 |
| fan 436x436x146 | 3069 | 3604 | 3487 |

精度 (Accurate / Fast / FluidX3D):

- Taylor-Couette 層流の解析解との相対 L2: 1.62% / 1.62% / 2.12%
- radial fan の後半時間平均場の FluidX3D との相対 L2: 19.2% / 18.4% / 0
- 周方向速度 u_θ/U (r = 60, 75, 90, 105): Fast は 0.450, 0.328, 0.292, 0.299、
  Accurate は 0.455, 0.329, 0.294, 0.300、FluidX3D は 0.464, 0.336, 0.298, 0.306

上の値は壁面の質量収支を直す前のもの。修正後は層流解析解との相対 L2 が
1.57% / 1.57%、u_θ/U (fan の初期速度に振幅 1e-4 のノイズを与えた 3 本の平均)
が Fast 0.456, 0.334, 0.300, 0.301、Accurate 0.456, 0.336, 0.295, 0.302、
FluidX3D 0.453, 0.332, 0.296, 0.306。u_θ/U は 1 本ごとに ±0.01 程度揺れる。

### 移動壁 bounce-back の質量収支

補正 `-(2/cs^2) w_i rho (e_i・u_wall)` に局所 rho を掛けると、階段状の曲面壁
では rho の偏りと e_i・u_wall の符号が相関して打ち消し合わず、質量が増え
続ける (修正前の TC は 40000 ステップで +14.5%)。AB・FP32・姿勢更新間隔・
固体→流体の refill は関係しない。壁へ渡す運動量は局所 rho のまま、
`(rho - 1)` ぶんの質量だけをそのセルの静止人口へ戻すことで、壁全体の質量の
出入りが定数密度の補正と同じ (閉じた壁面で総和 0) になる。
`rho` を単に定数 1 にする方式は、fan の u_θ/U が 1 本の計測で合格範囲を
下回った (ノイズ違いの比較はしていない)。

40000 ステップ (fan は 24000) の質量ドリフト (Accurate、修正前 → 後):
TC demo +14.6% → +1.36%、fan +1.03% → +0.46%、`lbm_tc_verify`
+3.96% → +0.74%。残りの大部分は FP16 格納の丸めで、同条件 4000 ステップの
実測は FP16 +0.09%、FP32 +0.008%。

それでも残るドリフトを消すには全域質量補正 `config.massCorrectionInterval` を使う。
間隔ごとに流体総質量を GPU reduction で測り、初期質量との比で全人口を
一様スケールして総質量を初期値へ戻す (速度場はスケールで変わらない)。
両プリセットとも既定は無効。Zou-He 境界・スポンジ・sparse brick・
domain decomposition・emitter との併用は理由付きエラー。
局所的に補正量を差し引く方式 (静止人口 f0 へ集中 / 重み w_i で配分) は
質量ドリフトこそ減るが境界近傍の密度を乱し、Taylor-Couette 解析解誤差が
悪化したため採らなかった (下の検証値)。
検証は `examples/lbm_tc_verify.cpp` (内筒回転 Collider + 外側静止マスク、
解析解 `u_theta(r) = U Ri/(Ro^2-Ri^2) (Ro^2/r - r)` と比較)。
lavapipe 実測 (muse.ai 側の計測値、48x48x16、Ri=16、Ro=22.08、U=0.08、tau=0.8、AA FP16、
3000 ステップ): 補正なし質量ドリフト +0.857%・解析解相対 L2 3.289%、
全域補正 (間隔 100) +0.027%・3.297% (u_theta/U プロファイルは小数 4 桁で
ほぼ一致)、Fast + 間隔 100 は +0.027%・3.293%。局所方式は +0.055% だが
L2 5.64% に悪化した。細かい格子 (96x96x8、6000 ステップ) でも
補正なし +0.632%・L2 1.842% に対し局所方式は +0.123%・L2 5.452%。
全域補正の traffic は間隔 100 で約 2.3 B/cell/step (理論、step 本体
76 B/cell の約 3%)。

壁面の質量収支を直した後の RTX 3060 実測 (`lbm_tc_verify` 96x96x192、40000
ステップ): 補正なし +0.740%・解析解 L2 1.813%、間隔 100 +0.0028%・1.852%、
Fast +0.738%・1.821%、Fast + 間隔 100 +0.0030%・1.858%。

以下は修正前の実測。RTX 3060 (同条件): 補正なしは
ドリフト +3.96%・解析解 L2 1.830%、間隔 100 は +0.0103%・1.852%、
Fast + 間隔 100 は +0.0099%・1.851%。
Fast プリセットで自動有効にする案は採らなかった。FluidX3D 比較の条件で
間隔 100 を足すと、質量ドリフトは TC +14.5% → -0.008%、fan +1.0% →
-0.006% に減り、層流解析解誤差 (1.62% → 1.43%) と fan 時間平均場の差
(FluidX3D 比 17.5%、Accurate 比 17.6%) は合格範囲に入るが、fan の
u_θ/U (r = 60) が 0.4747 となり合格範囲 0.450〜0.469 を外れるため。

## Zou-He 補正の境界スラブ dispatch

Zou-He 面の補正は境界の 1 層だけが対象なので、面ごとのスラブだけを
dispatch する (sparse brick / sparse blocks 併用時は全領域のまま)。角のセルは複数のスラブに
入るため、面の順に barrier を挟む。人口は全領域 dispatch とビット一致する
(`LBM_BENCH_ZOUHE_FULL` で切り替え、テストあり)。

RTX 3060、FP16、BGK、速度入口 + 圧力出口 (MLUPS、全領域 → スラブ):

| 格子 | AA | AB |
|---|---:|---:|
| D3Q19 192x128x128 | 1458 → 2725 | 1921 → 2918 |
| D2Q9 1024x512 | 3798 → 5169 | 4888 → 6107 |

## 初期化後の補助バッファの縮小

初期場バッファ (16 B/cell) は初期化が済むと最小サイズへ縮小し、再初期化で
戻す。slow セルリスト (4 B/cell) は Collider を使わない間は実際の slow セル数
まで縮小し、Collider を有効にすると上限容量へ戻す。

RTX 3060、D3Q19 FP16 256^3、全面壁 (memoryReport の確保量):

| 初期化 | 変更前 | 変更後 |
|---|---:|---:|
| 一様 | 702.7 MiB (43.9 B/cell) | 640.2 MiB (40.0 B/cell) |
| 初期場を指定 | 958.7 MiB (59.9 B/cell) | 640.2 MiB (40.0 B/cell) |

## 検証・ベンチ

- `vulkan_tests --test-case="LBM*"` (lavapipe 可): 全格子の平衡モーメント・
  質量保存・Taylor-Green スモーク、Poiseuille/Couette 解析解、Taylor-Green
  減衰 2D/3D、cavity vs Ghia et al. 1982、AA vs AB、sparse vs dense、
  domain decomposition vs 単一 (AA/AB)、FP16 (native/packed) vs FP32、Zou-He +
  固体力、高 Re 安定性 (LES 有無)、不正組み合わせの棄却、bytes/cell、
  移動する球 Collider (AA/AB・FP16/FP32・sparse・decomposition)、
  回転する箱 Collider、Collider プリミティブ全種 + メッシュ SDF、
  Emitter 流入 (全形状・center_vel・step_count・放射速度)、単位変換、
  GPU レンダリング (均一流で背景のみ・球後流の両方式・再描画ビット一致・
  分割バッファと画像一致・PNG ヘッダ・不正パラメータ棄却)、
  AA 分解 vs 単一 (周期・壁・固体・Zou-He・Collider・Emitter・多速度・
  FP16 native/packed・分割バッファ・wall_lean)、ホスト chunk
  ストリーミングの結果不変 (4 KiB chunk 強制)。
- `examples/lbm_*.cpp`: 実行時間から MLUPS を表示する。
- `examples/lbm_moving_bench.cpp`: 動く物体 (回転 Collider) の速度ベンチ。
  Taylor-Couette 96x96x192 (`--case tc`)、回転ファン 218x218x73
  (`--case fan`)、同 436x436x146 (`--case fan-xl`) を D3Q19 / BGK /
  FP16 で再現し、MLUPS・pass ごとの GPU 時間・flags 種別比率を表示する。
  姿勢はステップごとに更新して submit する (実測条件と同じ使い方。
  per-step 同期のホスト overhead を含む)。`--scale` で等方縮小
  (lavapipe の相対傾向用)、`--no-colliders` / `--skip-collider-pass` /
  `--static-pose` / `--bench-defines LBM_BENCH_*,...` (カンマ区切り) で切り分ける。
  `--outer-mask` (tc の外側静止マスク、固体約 65〜69%)、`--preset
  accurate/fast`、`--mass-correction N` もある。
- `examples/lbm_tc_verify.cpp`: Taylor-Couette の質量ドリフトと解析解誤差、
  u_theta/U 半径プロファイルを表示する検証用 (`--mass-correction` /
  `--preset fast` 切り替え)。

## macOS (Apple M2、MoltenVK)

- bindless 配列が Metal の buffer 上限 (31) を超えるため、
  `MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS=1` が要る (`VulkanContext` /
  `HeadlessCtx` が設定する)。
- **計測は電源の状態を揃える。** バッテリー駆動で低電力モードが有効だと、
  MLUPS が約半分になる。変更前後も FluidX3D も同じ状態で測ること。
- D3Q19 / FP16 / AA / BGK の MLUPS。FluidX3D (60db47c、OpenCL) は同じ機体。
  電源接続は 3 回の中央値、バッテリー (低電力モード) は 1 回。

| 条件 (電源接続) | 変更前 | 変更後 (1 dispatch、Mac の既定) | 2 dispatch | FluidX3D |
|---|---:|---:|---:|---:|
| 256^3 全面周期 (`lbm_cavity3d --periodic`) | 799 | 1022 | 1011 | 861 |
| 256^3 壁あり (`lbm_cavity3d`) | 764 | 1022 | 862 | 未測定 |
| Taylor-Couette 96x96x192 (`lbm_tc_verify`) | 600 | 738 | 689 | 478 (388〜526、ばらつき大) |
| 回転ファン 218x218x73、毎 step 姿勢更新 | 221 | 334 | 279 | 未測定 |

| 条件 (バッテリー、低電力) | 変更前 | 変更後 | FluidX3D |
|---|---:|---:|---:|
| 256^3 全面周期 | 422 | 569 | 565 |
| 256^3 壁あり | 408 | 527 | 未測定 |
| Taylor-Couette | 347 | 446 | 618 |
| 回転ファン | 195 | 264 | 未測定 |

- 効いた変更: AA の偶奇を別 pipeline にする、周期境界を step 内で折り返して
  halo コピー pass を無くす、寸法・周期・面の種類をコンパイル時定数にする。
- `LBMConfig::singleDispatch` は macOS で true、他は false (slow_list を使う)。
  `tau`・`lesCs`・体積力は実行中に変えられるよう push constant のまま
  (定数化しても速度差は出なかった)。
- fast math (MoltenVK 既定) では丸めが変わり、LBM の一致テスト 3 件が落ちる。
  `MVK_CONFIG_FAST_MATH_ENABLED=0` では LBM の 43 テストが全て通る。

## 未実装・未検証

- 実 GPU は RTX 3060 (Linux) と Apple M2 (macOS、下記) で確認している。
  Windows と FP16 packed フォールバックの実 GPU 性能は未検証。
- multi-GPU domain decomposition は未実装 (単一 GPU タイル分割のみ)。
- 熱・多相・自由表面、AMR/grid refinement、曲面補間 bounce-back
  (Bouzidi 等)、immersed boundary、checkpoint 保存/再開は未実装。
- 多速度格子の Zou-He、多速度格子の壁位置精度、D3Q33 重みの文献標準化は未対応。
- 統合調査レポート (高速化・大規模化手法のサーベイ) は素材ノート段階で未統合。
- Emitter のスカラー注入 (density/temperature/fuel/expansion) と
  noise/breakup/setValue、Collider の反発・摩擦・自動積分 (位置・姿勢の
  時間発展) は未対応。Collider の壁はセル中心 SDF 判定の階段近似で、
  曲面補間 bounce-back ではない。
