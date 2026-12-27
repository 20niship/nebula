# Lattice Boltzmann method (LBM) in nebula

等温単相・弱圧縮性流れ向けの格子ボルツマン法ソルバー。**物理演算は全て
Vulkan compute** (`shaders/lbm_*.comp`) で行い、CPU solver / OpenMP は持たない。
ホスト側に残るのは初期条件・境界マスクの構築とアップロード、dispatch 制御、
readback、VTK/CSV 書き出しだけ。初期人口 (平衡分布) の構築も GPU の
`lbm_init.comp` で行う。可視化レンダラは持たず、PyVista
(`tools/lbm_view.py`) に任せる。

## 構成 (既存 core / Pyro の作法)

| 部品 | 場所 | 役割 |
|---|---|---|
| 格子表・設定 enum | `src/core/LBMLattice.{h,cpp}` | 速度ベクトル・重み・cs^2・制約メタデータ。物理演算は持たない |
| push constants | `src/core/LBMSimPC.h` | 244 bytes (共通範囲 `sizeof(SimPC)`=252 以内) |
| GPU エンジン | `src/engine/LBMEngine.{h,cpp}` | `EngineBase` 直系。設定は Pyro 流に `config` へ直接書く |
| VTK/CSV 出力 | `src/engine/LBMOutput.{h,cpp}` | `.vti` (appended binary) + 統計 CSV |
| シェーダー | `shaders/lbm_step.comp` / `lbm_zouhe.comp` / `lbm_macroscopic.comp` / `lbm_init.comp` / `lbm_halo.comp` / `lbm_reduce.comp` / `lbm_common.glsl` / `lbm_lattice.glsl` | fused collide-stream / Zou-He 補正 / 巨視量再計算 / 初期化 / halo exchange / 固体力 reduction |
| examples | `examples/lbm_cavity2d.cpp` / `lbm_cylinder2d.cpp` / `lbm_cavity3d.cpp` | headless (HeadlessCtx + argparse)、`.vti`+`.csv` 出力 |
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
  拡散格子での Zou-He、AA + domain decomposition、sparse + decomposition)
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
  Zou-He の辺・角セルは対向人口が不定なため平衡近似 `w_i*rho` で代用する。
- sparse brick skip: 流体を含まない brick の dispatch を省略する
  (brick リスト dispatch。非活性マスク対応)。
- domain decomposition: 単一 GPU 上でタイルごとに別バッファを持ち、
  halo exchange カーネルで境界を跨いだ人口を転送する (AB push 型: 送り側 halo から受け側境界担当セルへ、方向スロット単位)。AB streaming のみ、
  sparse と併用不可。単一ドメインと一致することをテストで確認する。
  multi-GPU 実機は未検証。
- 固体力: 運動量交換による drag/lift をセルごとにスクラッチへ書き、
  GPU reduction (`lbm_reduce.comp`) で partial まで集計する
  (最終合計のみホスト。固体マスクへの反射のみで、壁面力は含まない)。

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

- 内部セル fast path: 全近傍がドメイン内の流体セルであるセルに
  flags 上位ビット (0x80) をホストで付け、`lbm_step.comp` では
  方向ごとの近傍 flag 読み・周期 wrap・座標→添字変換を省略して
  内部添字への定数オフセットだけで streaming する
  (FluidX3D の neighbors() 方式に相当)。境界・固体近傍セルは従来経路。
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
#include "engine/LBMEngine.h"
LBMEngine engine;
engine.config.lattice = lbm::Lattice::D3Q19;
engine.config.nx = engine.config.ny = engine.config.nz = 128;
engine.config.tau = 0.8;
engine.config.collision = lbm::Collision::TRT;
engine.config.streaming = lbm::Streaming::AA;
engine.config.storage = lbm::Storage::FP16;
engine.config.periodic = {false, false, false};
engine.config.faces[5].velocity = {0.08, 0, 0};  // +z 面 (lid) 移動壁
engine.setSolidSDF(sdf);                          // 任意 (負=固体内部)
engine.init(device, allocator, descriptorPool, cmdPool, queue, SHADER_DIR,
            ctx.supportsFp16Native);
VkCommandBuffer cmd = /* begin */;
engine.step(cmd, 1000);                           // submit は呼び出し側
engine.writeVTI("out.vti");                       // density/velocity/vorticity/speed/solid_mask
```

examples (格子は `--lattice` で切替):

```sh
./build/lbm_cavity2d --n 128 --re 1000 --steps 20000 --out cavity2d
./build/lbm_cavity2d --lattice d2q13 --collision regularized --storage fp16
./build/lbm_cylinder2d --steps 20000 --out cylinder2d
./build/lbm_cavity3d --n 64 --lattice d3q15 --storage fp16 --out cavity3d
uv run tools/lbm_view.py cavity2d.vti --scalar vorticity
```

## 検証・ベンチ

- `vulkan_tests --test-case="LBM*"` (lavapipe 可): 全格子の平衡モーメント・
  質量保存・Taylor-Green スモーク、Poiseuille/Couette 解析解、Taylor-Green
  減衰 2D/3D、cavity vs Ghia et al. 1982、AA vs AB、sparse vs dense、
  domain decomposition vs 単一、FP16 (native/packed) vs FP32、Zou-He +
  固体力、高 Re 安定性 (LES 有無)、不正組み合わせの棄却、bytes/cell。
- `lbm_validate --out docs/lbm_validation.md`: 検証数値レポート生成。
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
