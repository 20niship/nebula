#pragma once

// ── LBM 格子モデル定義 (ホスト側) ───────────────────────────────────────────
// 物理演算は全て Vulkan compute (shaders/lbm_*.comp) で行う。ここにあるのは
// 格子テーブル (速度ベクトル・重み・cs^2) と設定 enum のみで、時間発展の
// CPU 実装は持たない。GLSL 側テーブル (shaders/lbm/lbm_lattice.glsl) と同一内容を
// 保つこと (テスト "LBM lattice tables" が両者の一致をモーメントで検証する)。
//
// 格子一覧と出典:
//   D2Q5  : 拡散・熱用 (4次等方性なし)。w0=1/3, w_axis=1/6, cs^2=1/3
//   D2Q9  : Qian, d'Humières & Lallemand, Europhys. Lett. 17 (1992)
//   D2Q13 : Peng et al., Comput. Fluids 2019 (cs^2=2/5, 6次等方性の一部)
//   D2Q17 : Shan, Yuan & Chen, J. Fluid Mech. 550 (2006) 高次格子
//           (shell: (1,0),(1,1),(2,2),(3,0), cs^2≈0.37025, 6次モーメント厳密)
//   D2Q21 : Kim et al. (2008) / Meng & Zhang, JCP 2011 (cs^2=2/3)
//   D3Q7  : 拡散・熱用。w0=1/4, w_axis=1/8, cs^2=1/4
//   D3Q13 : d'Humières (face diagonal のみ)。w0=1/2, w=1/24, cs^2=1/3
//   D3Q15 : Qian et al. (1992)。w0=2/9, w_axis=1/9, w_corner=1/72
//   D3Q19 : d'Humières et al. (1994)
//   D3Q27 : 標準 (axis/edge/corner)
//   D3Q33 : Ricot et al., J. Comput. Phys. 228 (2009) の速度集合
//           (D3Q27 + (2,0,0) shell)。重みは cs^2=2/5 で質量・2次・4次
//           等方性と <ex^2 ey^2 ez^2>=cs^6 を満たす解を採用 (本実装の選択。
//           6次ガウスモーメント全成分は満たさない)
//   D3Q39 : Latt et al., Phil. Trans. R. Soc. A 378 (2020) の速度集合
//           (shell: (1,0,0),(1,1,1),(2,0,0),(2,2,0),(3,0,0), cs^2=2/3,
//           6次モーメント厳密)
//
// 座標系: nebula 全体は右手系 Z-up。LBM は格子単位系 (dx = dt = 1)。
// セル添字は x 最速の線形配置 index = x + nx*(y + ny*z)。
// 内部的には全周に halo 層 (厚さ = 格子の最大速度成分) を持ち、境界条件は
// halo セルの種別で表す (halfway bounce-back: 壁は流体セルと halo セルの中点。
// 多速度格子 (最大速度 > 1) では壁を跨ぐ人口も同じ反射で処理する近似になる)。

#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace nebula {

enum class LBMLattice {
  D2Q5, D2Q9, D2Q13, D2Q17, D2Q21,
  D3Q7, D3Q13, D3Q15, D3Q19, D3Q27, D3Q33, D3Q39,
};

enum class LBMCollision {
  BGK,         // 単一緩和時間 (SRT)
  TRT,         // two-relaxation-time (magic parameter Lambda = 3/16)
  Regularized, // 非平衡部を応力テンソルから再構成 (4次等方性のある格子のみ)
               // Latt & Chopard, Phys. Rev. E 74, 056705 (2006)
  RecursiveRegularized, // regularized に 3 次 Hermite 項を再帰関係
               // a3_abc = u_a Pi_bc + u_b Pi_ca + u_c Pi_ab で加えたもの
               // (既定 off の高 Re 向け追加モデル。4次等方性のある格子のみ。
               //  Malaspinas, arXiv:1505.06900 (2015) の recursive
               //  regularization。3 次モーメントの厳密再現には 6 次等方性が
               //  要るため D2Q9/D3Q19 等では aliasing を含む近似になる)
};

enum class LBMStreaming {
  AB, // two-grid (読み/書き 2 面、push 型 fused collide-stream)
  AA, // in-place 単一バッファ (AA pattern)
};

enum class LBMStorage {
  FP32, // 分布関数を float で格納
  FP16, // 分布関数を IEEE 754 half で格納 (演算は FP32)。
        // 格納値は偏差形 f_i - w_i (基準密度 1 の平衡定数部を引く)。
        // VK_KHR_16bit_storage が使えれば uint16_t 配列、無ければ
        // packHalf2x16 + atomic 半ワード更新にフォールバックする。
};

// 面の順序: 0=-x, 1=+x, 2=-y, 3=+y, 4=-z, 5=+z
enum class LBMFaceBC {
  Wall,          // halfway bounce-back (velocity が壁速度。移動壁はこれで表す)
  ZouHeVelocity, // Zou-He 速度入口 (velocity 指定、密度は解く)
  ZouHeDensity,  // Zou-He 圧力/密度出口 (density 指定、法線速度は解く)
};

struct LBMFaceConfig {
  LBMFaceBC type = LBMFaceBC::Wall;
  std::array<double, 3> velocity{0.0, 0.0, 0.0};
  double density = 1.0;
  // 出口反射抑制 sponge 層 (既定 off)。spongeWidth > 0 のとき、面から
  // spongeWidth セル以内の流体セルで人口を参照平衡分布
  // f^eq(density, velocity) へ毎ステップ緩和する (Zou-He 密度出口では
  // 法線速度成分だけ局所速度を保つ)。緩和率は面で spongeStrength、
  // 内側端へ二次プロファイルで 0 へ落とす。周期軸の面には設定できない。
  int spongeWidth = 0;
  double spongeStrength = 0.0; // [0, 1]。width > 0 なら正であること
};

// セル種別 (flags 1 byte/cell)
enum class LBMCellFlag : uint8_t {
  Fluid              = 0,
  Solid              = 1, // halfway bounce-back 固体 (形状マスク / SDF から生成)
  Inactive           = 2, // 非活性 (計算省略。近傍からは固体として見える)
  GhostWall          = 3, // halo 層: 壁面
  GhostZouHeVelocity = 4,
  GhostZouHeDensity  = 5,
};

struct LBMLatticeInfo {
  LBMLattice lattice = LBMLattice::D3Q19;
  const char* name = "D3Q19";
  int dim = 3;        // 空間次元
  int q   = 19;       // 速度数
  double cs2 = 1.0 / 3.0;
  int maxSpeed = 1;   // 速度成分の最大絶対値 (= halo 厚さ)
  bool isotropy4 = true;  // 4次モーメント等方性 (regularized / LES の前提)
  bool zouHeOk = true;    // Zou-He 境界が使えるか
  std::vector<std::array<int, 3>> e; // 方向ベクトル (q 個)
  std::vector<double> w;             // 重み
  std::vector<int> opp;              // 反対方向の添字
};

const LBMLatticeInfo& lbmLatticeInfo(LBMLattice lattice);
const char* lbmLatticeName(LBMLattice lattice);
// "d2q9" / "D3Q15" 等の文字列から格子を引く。未知なら false。
bool parseLBMLattice(const std::string& s, LBMLattice& out);

// ── 設定 ─────────────────────────────────────────────────────────────────────
// PyroEngine 流に、設定は init() 前に LBMEngine::config へ直接書き込む。
// 速度と精度のプリセット。
//  Accurate (既定): 固体・壁に接するセルは毎ステップ近傍を調べて即時の
//    halfway bounce-back をする。
//  Fast: 動かない固体・壁だけに接するセルは内部セルと同じ経路で処理し、
//    固体側スロットに値を 1 往復ぶん保持させる陰的な bounce-back にする
//    (反射が 2 ステップ遅れる)。動く壁・Zou-He 面・周期面をまたぐ固体の
//    周りは Accurate と同じ。AA streaming かつ solidVelocity = 0、
//    computeSolidForce / domain decomposition / sparse なしのときだけ効き、
//    それ以外は Accurate と同じになる。壁速度は init() 時点の値で判定する。
enum class LBMPreset { Accurate, Fast };

struct LBMConfig {
  LBMPreset preset = LBMPreset::Accurate;
  // true: step を 1 dispatch にする (slow_list を使わない)。M2 では全条件で
  // 2 dispatch 以上の速度だった。RTX 3060 では slow_list が大きく効いた記録が
  // あり未再測定のため、macOS 以外の既定は false。
#ifdef __APPLE__
  bool singleDispatch = true;
#else
  bool singleDispatch = false;
#endif
  LBMLattice lattice = LBMLattice::D3Q19;
  int nx = 64, ny = 64, nz = 64; // 2D 格子では nz=1 に正規化される

  LBMCollision collision = LBMCollision::BGK;
  LBMStreaming streaming = LBMStreaming::AA;
  LBMStorage storage     = LBMStorage::FP32;

  double tau = 0.8;    // 緩和時間。nu = cs^2 (tau - 1/2)
  bool les   = false;  // Smagorinsky LES
  double lesCs = 0.1;  // Smagorinsky 定数

  // Guo forcing の体積力密度 F (格子単位)。u = (sum e_i f_i + F/2)/rho
  std::array<double, 3> bodyForce{0.0, 0.0, 0.0};

  // 軸ごとの周期境界。true の軸では対応する 2 面の FaceConfig は無視される
  std::array<bool, 3> periodic{true, true, true};
  std::array<LBMFaceConfig, 6> faces{};

  // 固体セルの壁速度 (一様)
  std::array<double, 3> solidVelocity{0.0, 0.0, 0.0};

  // sparse brick: 一辺 brickSize の brick 単位で、流体を含まない brick の
  // dispatch を省略する。0 で無効 (全セル dispatch)。確保量は減らない
  // (分布関数・flags は密格子のまま、brick リスト分だけ増える)。
  int brickSize = 0;
  // 全域質量補正の間隔 [step]。0 で無効 (既定)。正の値では、その
  // 間隔ごとに流体総質量を GPU reduction で測り、初期質量との比で
  // 全人口を一様にスケールして総質量を初期値へ戻す (速度場は
  // スケールで変わらない)。移動壁の質量収支は step 側で釣り合わせているが、
  // FP16 格納の丸めで少しずつずれる (Taylor-Couette で 40000 ステップ
  // +0.74% 実測) ため、閉じたドメインでの長時間計算向け
  // (docs/LBM.md)。Zou-He 境界・スポンジ・sparse brick・
  // domain decomposition との併用は理由付きエラー (質量が正当に
  // 増減する / 対象セル集合が単一タイルで閉じないため)。
  // emitter との併用も理由付きエラー (注入した質量が打ち消される)。
  // Fast プリセットでも自動では有効にしない: fan の周方向速度 (r=60) が
  // 合格範囲を外れたため (docs/LBM.md)。
  int massCorrectionInterval = 0;
  // sparse blocks (真の疎確保): 一辺 sparseBlockSize (2 の冪、4/8/16/32)
  // のブロック単位で、流体セルとその近傍 (最大速度以内の
  // スロット) を含む
  // ブロックだけに分布関数を確保する。非活性ブロックの人口は静止平衡
  // w_i を暗黙値として読み書きを省略するため、密格子と結果が一致する
  // (FP16 でも格納ビット列が同じスロットに置かれるだけ)。flags は
  // 1 B/cell のまま密に持つ。0 で無効 (既定、従来と同一)。
  // 制約 (validateConfig / init / setColliders で理由付きエラー):
  //   - domain decomposition と併用不可 (タイルごとのブロック表が未実装)
  //   - Collider と併用不可 (flags が毎ステップ変わり、非活性ブロック
  //     内に新たに流体セルが現れる場合を静的ブロック表で保証できない)
  //   - 固体・非活性マスクは init() 前に設定すること。init() 後に
  //     マスクを変えて活性ブロック数が確保容量を超える場合はエラー
  //     (容量内ならブロック表を作り直して追従する)
  // brickSize (dispatch 省略) とは併用でき、疎な領域では併用が推奨
  // (確保量と dispatch 数の両方が減る)。slow_list は容量 4 B/cell の
  // 密リストを持つため sparse blocks 有効時は無効化される。
  int sparseBlockSize = 0;
  // domain decomposition: 各軸のタイル数 (1,1,1 で無効)。
  // 単一 GPU 上でタイルごとに別バッファを持ち、halo exchange カーネルで
  // 境界層を交換する。AA/AB 両対応、sparse とは併用不可 (brick リストが
  // 全体座標で構築されタイル境界を跨ぐ brick の所有が定まらないため)。
  std::array<int, 3> tiles{1, 1, 1};
  // 運動量交換による固体への力 (drag/lift) を GPU で集計する
  bool computeSolidForce = false;
  // 単一 SSBO の上限バイト数。0 = 自動 (約 4 GiB を閾値とし、超える論理
  // バッファがある場合だけ分割バッファ variant (LBM_SPLIT_BUFFERS) を使う。
  // チャンクは 2 の冪で最大 1 GiB)。正の値を指定すると、その値を超える
  // 論理バッファがある場合に分割し、物理バッファは全てその値以下になる
  // (チャンク = その値以下の最大の 2 の冪、最大 1 GiB)。小さい値を指定
  // すれば小格子でも分割経路を強制できる。デバイスの
  // maxStorageBufferRange / maxBufferSize が自動閾値より小さい場合は
  // 明示指定すること。64 未満は理由付きエラー。
  size_t maxBufferBytes = 0;
};

// ── 統計・メモリ見積り ───────────────────────────────────────────────────────
struct LBMStats {
  uint64_t step = 0;
  double mass = 0.0;
  double meanDensity = 0.0;
  double kineticEnergy = 0.0;
  double maxSpeed = 0.0;
  std::array<double, 3> momentum{0.0, 0.0, 0.0};
  bool finite = true;
};

// flags のセル種別集計 (担当セル全体、halo を含まない)。
// LBMEngine::computeFlagStats() が GPU で数える。流体は
// fastFluid (内部セル印 0x80) + wallOnlyFluid (壁面のみ印 0x40) +
// slowFluid (それ以外の流体) の排他分類で、合計は公称セル数に一致する。
// slow 比率 = (wallOnlyFluid + slowFluid) / cells。
struct LBMFlagStats {
  uint64_t cells         = 0;
  uint64_t fastFluid     = 0;
  uint64_t wallOnlyFluid = 0;
  uint64_t slowFluid     = 0;
  uint64_t solid         = 0;
  uint64_t ghost         = 0; // 担当セルには通常現れない (halo 側の種別)
  uint64_t inactive      = 0;
  uint64_t fluid() const { return fastFluid + wallOnlyFluid + slowFluid; }
  uint64_t slow() const { return wallOnlyFluid + slowFluid; }
};

// step() 内 pass ごとの GPU 時間 (LBMEngine::profilePasses 有効時のみ)。
// 値は直近の step() 記録で計測できたステップ分の合計 [ms] で、
// steps がそのステップ数 (1 ステップあたりは割り算で求める)。
// collider は flags 再構築、emitter は注入、step は周期 halo コピーを
// 含む本体、halo は domain decomposition の halo exchange、
// boundary は Zou-He 補正 + 固体力 reduction。計測無効・取得失敗時は
// steps=0 で全て 0。
struct LBMPassTimings {
  uint64_t steps    = 0;
  double colliderMs = 0.0;
  double emitterMs  = 0.0;
  double stepMs     = 0.0;
  double haloMs     = 0.0;
  double boundaryMs = 0.0;
  double totalMs() const {
    return colliderMs + emitterMs + stepMs + haloMs + boundaryMs;
  }
};

struct LBMMemoryReport {
  size_t cells = 0;              // 公称セル数 (halo を含まない)
  size_t internalCells = 0;      // halo 込み確保セル数 (全タイル合計)
  size_t distributionBytes = 0;  // 分布関数バッファ合計
  size_t flagBytes = 0;          // flags (1 B/cell、halo 込み)
  size_t auxiliaryBytes = 0;     // macro / brick リスト / 力集計など
  size_t totalBytes = 0;
  double bytesPerCell = 0.0;          // 理論値 (halo 固定費を除く)
  double allocatedBytesPerCell = 0.0; // 実確保量 / 公称セル数
  // sparse blocks (config.sparseBlockSize > 0 のときのみ非ゼロ)。
  // compactCells は分布関数を確保したセル数 (活性ブロック数 x
  // ブロック内セル数。確保容量が活性分より大きい場合は容量側)。
  size_t sparseTotalBlocks  = 0;
  size_t sparseActiveBlocks = 0;
  size_t sparseCompactCells = 0;
  std::string describe() const;
};

// ── GPU レンダリング (Phase 3、既定 off) ────────────────────────────────────
// 場全体を readback せず、巨視量 (macro) バッファを GPU 上でレイマーチング
// して画像バッファへ描き、画像だけを読み戻す (shaders/lbm/lbm_render.comp)。
// 方式は shader define (LBM_RENDER_VOLUME / LBM_RENDER_QISO) で切り替える。
enum class LBMRenderMode {
  Volume, // 速度体積描画: |u - referenceVelocity| を不透明度・色に写像し
          // 前方合成 (front-to-back) する
  QIso,   // Q 値等値面: Q = 0.5*(||Omega||^2 - ||S||^2) の等値面を
          // レイマーチング + 二分法で求め、法線シェーディングする
          // (marching cubes のような三角形化はしない)
};

struct LBMRenderParams {
  int width  = 512;
  int height = 384;
  LBMRenderMode mode = LBMRenderMode::QIso;
  // カメラ (右手系 Z-up、格子座標)。target はドメイン中心が既定
  // (targetSet=false)。distance <= 0 ならドメイン対角から自動決定。
  // azimuth は +x 軸から +y 方向へ、elevation は xy 平面から +z 方向へ。
  double azimuthDeg   = -35.0;
  double elevationDeg = 22.0;
  double distance     = 0.0; // [cells]
  double fovYDeg      = 40.0;
  std::array<double, 3> target{0.0, 0.0, 0.0};
  bool targetSet = false;
  int maxSteps   = 1024;  // レイあたり最大マーチステップ数
  double stepSize = 0.5;  // マーチ刻み [cells]
  // QIso: 等値面の Q 閾値 [格子単位 1/step^2]。正であること
  double qThreshold = 1.0e-5;
  // Volume: s = clamp((|u-uRef| - speedMin) / (speedMax - speedMin)) を
  // 色と不透明度 (alpha = 1 - exp(-opacity * s^2 * stepSize)) に写像する
  std::array<double, 3> referenceVelocity{0.0, 0.0, 0.0};
  double speedMin = 0.0;
  double speedMax = 0.08;
  double opacity  = 0.35; // [1/cell]
  // 固体セル (macro の rho=0) の描画色と背景色 (線形 RGB 0..1)
  std::array<double, 3> solidColor{0.55, 0.55, 0.58};
  std::array<double, 3> background{0.05, 0.07, 0.10};
  // 固体を描くか。shader define (LBM_RENDER_DRAW_SOLIDS) の variant
  // 切替で、false の variant は固体判定の読み自体を持たない。
  bool drawSolids = true;
};

// renderImage() 1 回分の内訳 [ms]。初回だけかかる pipeline 生成
// (shaderc 実行時コンパイル + vkCreateComputePipelines。QIso は
// Q プリパス用と合わせて 2 本) とバッファ確保を、毎回かかる
// macro 再計算・描画 dispatch・readback から分けて数える。
// 2 回目以降は pipelineMs / bufferMs がほぼ 0 になる。
struct LBMRenderTiming {
  double pipelineMs = 0.0; // pipeline 生成 (生成済みなら 0)
  double bufferMs   = 0.0; // 画像 / Q 場 / macro / staging バッファ確保
  double macroMs    = 0.0; // 巨視量再計算 dispatch + 同期 (ホスト壁時計)
  double dispatchMs = 0.0; // 描画 dispatch (QIso は Q プリパス含む) +
                           // 画像コピー + 同期 (ホスト壁時計、1 submit)
  double readbackMs = 0.0; // staging からホスト配列へのコピー
  double totalMs    = 0.0; // renderImage() 全体
  // GPU タイムスタンプによる内訳 (LBMEngine::gpuTimestampPeriodNs を
  // 設定したときだけ有効、未設定・取得失敗時は -1)。
  double gpuQFieldMs = -1.0; // Q プリパス (Volume では -1)
  double gpuMarchMs  = -1.0; // レイマーチング dispatch
  bool pipelineCreated = false; // この呼び出しで pipeline を生成したか
  bool bufferAllocated = false; // この呼び出しでバッファを確保したか
};

struct LBMRenderResult {
  int width  = 0;
  int height = 0;
  std::vector<uint8_t> rgba; // width*height*4、行優先 (上行が先)
  // 定常コストの目安: 描画 dispatch (QIso は Q 場プリパス含む) +
  // 画像 readback の壁時計時間 [ms] (= timing.dispatchMs +
  // timing.readbackMs)。初回だけの pipeline 生成・バッファ確保と
  // macro 再計算は含まない (内訳は timing)。同期実行のため submit・
  // 完了待ち・転送を含む実測値。
  double renderMs = 0.0;
  LBMRenderTiming timing;
  size_t imageBytes = 0; // GPU 画像バッファ確保量 [bytes] (4 B/pixel)
  size_t qFieldBytes = 0; // Q 場バッファ確保量 [bytes] (QIso のみ 4 B/cell)
};

// 理論 bytes/cell (分布関数 + flags 1B。rho/u は常駐しない)
inline double lbmTheoreticalBytesPerCell(LBMLattice lattice, LBMStreaming streaming, LBMStorage storage) {
  const int q = lbmLatticeInfo(lattice).q;
  const double perPop = (storage == LBMStorage::FP16) ? 2.0 : 4.0;
  const double nbuf   = (streaming == LBMStreaming::AB) ? 2.0 : 1.0;
  return nbuf * q * perPop + 1.0;
}

} // namespace nebula
