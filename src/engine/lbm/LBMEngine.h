#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <glm/glm.hpp>
#include <vk_mem_alloc.h>
#include <vulkan/vulkan.h>

#include "core/Collider.h"
#include "core/Emitter.h"
#include "engine/lbm/LBMLattice.h"
#include "engine/lbm/LBMSimPC.h"
#include "core/ComputePipeline.h"
#include "engine/EngineBase.h"

namespace nebula {

// ── LBM (格子ボルツマン法) Vulkan compute エンジン ──────────────────────────
// 物理演算 (衝突・streaming・境界補正・初期人口構築・halo exchange・固体力
// reduction・巨視量計算) は全て Vulkan compute (shaders/lbm_*.comp) で行う。
// ホスト側に残るのは初期条件・境界マスクの構築とアップロード、dispatch 制御、
// readback、VTK/CSV 書き出しだけ。CPU solver / OpenMP は持たない。
//
// 格子 (D2Q5..D2Q21 / D3Q7..D3Q39)・衝突演算子 (BGK/TRT/regularized)・
// streaming (AA/AB)・格納 (FP32/FP16)・LES・sparse・固体力は shader macro
// (define) でコンパイル時切替する。ホスト Config (enum) → define 集合 →
// pipeline variant キャッシュ、という既存 nebula の作法 (ComputePipeline の
// ShaderDefines) に沿う。
//
// バッファは AttributeBuffer の bindless descriptor に登録する。分布関数は
// SoA 配置、flags は 1 byte/cell。巨視量 (rho, u) は常駐させず出力時に
// lbm_macroscopic.comp で再計算するため、D3Q19 + AA + FP16 で理論
// 39 bytes/cell (分布関数 38 + flags 1)。FP16 は偏差形 f_i - w_i を half で
// 格納し演算は FP32。VK_KHR_16bit_storage が使えれば uint16_t 配列
// (init の fp16NativeSupported)、無ければ packHalf2x16 方向ペア詰め +
// atomic 半ワード更新にフォールバックする (奇数 Q では確保量が増える)。
//
// sparse blocks (config.sparseBlockSize > 0、既定 off) は真の疎確保で、
// 流体とその近傍スロットを含むブロックだけに分布関数を確保する (LBM_SPARSE_BLOCKS。
// 非活性ブロックの人口は静止平衡 w_i を暗黙値として lbm_common.glsl の
// lbmDistAddr が読み書きを省略する)。既存 sparse brick (brickSize) は
// dispatch 省略のみで確保量が減らない点が異なる。両者は併用できる。
// decomposition / Collider とは併用不可 (理由は LBMLattice.h)。
//
// domain decomposition は単一 GPU 上のタイル分割 + halo exchange カーネル
// (AA/AB 両対応、sparse と併用不可)。AA は相依存の 2 種 exchange を使う:
// 偶相後に隣接タイル担当セルの opp スロットを halo へ入れる pre-exchange
// (Zou-He の前)、奇相後に halo へ書かれた人口を担当セルへ戻す
// post-exchange (AB と同型)。交換スロット数は 2 ステップで AB 分解と同数
// (面セルあたり平均 q_face/step。docs/LBM.md 参照)。multi-GPU 実機は未検証。
//
// 分割バッファ (Phase 2 項目1): 論理バッファが単一 SSBO 上限
// (config.maxBufferBytes、0=自動で約 4 GiB) を超える場合だけ
// LBM_SPLIT_BUFFERS variant を使い、分布関数は plane ごと、flags・
// macro・初期場・wallVel・baseFlags・固体力スクラッチ等のセル数比例
// バッファは線形に、2 の冪バイト数 (最大 1 GiB) のチャンクへ割る。
// pc.*Idx は先頭チャンクの bindless index で、チャンクは連続スロットに
// 置く。既定構成 (分割なし) は define 集合・結果・速度とも従来どおり。
// 上限の詳細は docs/LBM.md の上限表を参照。
//
// Force システムは使わない: LBM の体積力は分布関数の衝突項 (Guo forcing) に
// 入るためシェーダー注入方式と合わない。体積力は config.bodyForce で与える。
//
// 単位: 内部計算は格子単位 (dx = dt = 1)。cellSize [m]・dt [s]・origin [m]
// を与えると、Emitter / Collider は他のエンジンと同じく m と s で指定でき、
// 格子単位への変換はエンジン内で行う。セル (x,y,z) の中心は
// origin + (x+0.5, y+0.5, z+0.5) * cellSize [m] (右手系 Z-up)。
// 速度換算は u_lattice = u_phys [m/s] * dt / cellSize、粘性は
// nu_lattice = nu_phys [m^2/s] * dt / cellSize^2。
// config 側の量 (tau、faces の速度、bodyForce、solidVelocity、初期速度) は
// 従来どおり格子単位。物理量から決めたい場合は変換ヘルパーを使うこと。
class LBMEngine : public EngineBase {
public:
  // 設定は init() 前に直接書き換える (PyroEngine 流)。
  LBMConfig config;

  // ── Phase 1 原因切り分けベンチ専用 (既定では何もしない) ──────────────────
  // benchDefines: step 等の全 LBM シェーダーへ追加する define。
  //   "LBM_BENCH_NO_FLAGS" のような名前、または "LBM_WORKGROUP=128" 形式。
  //   許可するのは LBM_BENCH_* と LBM_WORKGROUP のみ (それ以外は init で
  //   理由付きエラー)。空のとき既定構成と完全に同じ define 集合になる。
  // benchSkip*Pass: Collider / Emitter を有効化したまま pass の dispatch
  //   だけを止め、pass 自体のコストと step 側の読み (壁速度等) を分離する。
  //   物理結果は正しくなくなるためベンチ以外では使わないこと。
  // 追加切り分け define (いずれも既定 off):
  //   LBM_BENCH_FLAGS_READ_ALL_FAST / LBM_BENCH_FLAGS_CONST_SLOW_KEPT
  //   LBM_BENCH_SPLIT_PIPELINE: fast/slow を別 pipeline・別 dispatch に
  //     分ける試作 (結果は base と一致する。全領域を 2 回 dispatch し、
  //     各カーネルは担当外セルを flags 読み後に return する)。
  //     AA + FP16 では既定の slow_list が優先されるため、split 自体の
  //     効果を測る場合は LBM_BENCH_NO_SLOW_LIST を併用すること
  //   LBM_BENCH_COLLIDER_FULL: Collider flags 再構築 pass を全領域
  //     dispatch に戻す (既定は物体 AABB だけ dispatch。結果は一致する。
  //     平面・メッシュ SDF・周期境界を跨ぐ物体・domain decomposition
  //     時は既定でも全領域 dispatch に戻る)
  //   LBM_BENCH_NO_PERIODIC_FAST: 周期境界の端セルを fast path に
  //     入れない従来動作に戻す (Phase 1 修正の効果切り分け用)
  //   壁・固体 slow path の lean 化 (オフセット添字化 + 「壁面のみ
  //     slow」印 0x40 で近傍 flag 読み省略) は実 GPU 実測 (cavity
  //     AA_FP16 +37% / AB_FP16 +45% 等、他ケース低下なし) により
  //     既定動作になった。周期軸寸法が格子最大速度未満の極小
  //     ドメインでは自動で従来 slow path に戻る。
  //   LBM_BENCH_NO_WALL_LEAN: lean 化を止めて従来 slow path に戻す
  //     (効果切り分け用。結果は既定と一致する)
  //   LBM_BENCH_WALL_LEAN: 旧名。既定化後は付けても既定と同一
  // slow_list (fast セルは全領域 dispatch、slow セルは slow セル
  // リストだけを別 dispatch する) は実 GPU 実測
  // (RTX 3060、256^3: cavity AA_FP16 +69% / zouhe AA_FP16 +34%、
  // AB では -7〜8%) により AA + FP16 のみ既定有効になった
  // (slowListActive() 参照)。sparse / decomposition 時は従来の
  // 単一 dispatch にフォールバックする (理由は同関数のコメント)。
  // Collider 併用時は flags が毎ステップ変わるため、リストを毎
  // ステップ GPU 構築する (lbm_slowlist.comp の count/prefix/scatter
  // + indirect dispatch)。リストバッファは全セル分 (4 B/cell) を
  // 上限に確保し memoryReport() の auxiliary に計上する
  // (実使用は slow 比率分。Collider 併用時は補助バッファ
  // (4 + ceil(cells/256)) * 4 bytes が加わる)。
  //   LBM_BENCH_NO_SLOW_LIST: 既定の slow_list を止めて従来経路に
  //     戻す (効果切り分け・A/B 計測用。結果は既定と一致する)
  //   LBM_BENCH_SLOW_LIST: AA + FP16 以外の構成でも強制有効化する
  //     (再計測用。sparse / decomposition 併用はフォールバックせず
  //     理由付きエラー。NO_SLOW_LIST との同時指定もエラー。
  //     Collider 併用は GPU リスト構築で対応する)
  //   LBM_BENCH_FORCE_PACKED_FP16: FP16 native 対応デバイスでも
  //     packed (方向ペア詰め + atomic) 経路を強制する切り分け用
  //   LBM_BENCH_NO_COLLIDER_SKIP: 形状・壁速度が変わらない Collider
  //     集合での flags 再構築省略 (下記 setColliders 参照) を止める
  //     (A/B 計測用。結果は円柱軸の許容差分を除き一致する)
  //   LBM_BENCH_COLLIDER_LEGACY: Collider flags 再構築を従来評価
  //     (法線込み SDF・全近傍判定・壁速度の全セル書き) に戻す
  //     (既定の軽量化との A/B 計測用。結果は壁面のみ印の有無を除き
  //     一致する)
  std::vector<std::string> benchDefines;
  bool benchSkipColliderPass = false;
  bool benchSkipEmitterPass  = false;

  // ホスト側転送・ストリーミングの固定 chunk バイト数 (Phase 2 項目3)。
  // 初期場評価・flags 構築・macro/readPopulations readback・writeVTI・
  // 統計集計はセル数比例のホスト配列を持たず、この chunk 単位で処理する
  // (作業バッファ最大 1 chunk + staging 最大 1 chunk)。固体・非活性
  // マスクの常駐は 2 bit/cell (0.25 B/cell) にビット詰めする。API が
  // 全体配列を返す出力 (rho/velocity、readPopulations) 自体は呼び出し側
  // の要求として残る。16 未満は理由付きエラー、64 MiB 超は 64 MiB に
  // 丸める。削減前後の式は docs/LBM.md 参照。
  size_t hostTransferChunkBytes = size_t(16) << 20;
  float cellSize = 1.0f;       // セルサイズ [m]
  float dt       = 1.0f;       // 1 ステップの物理時間 [s]
  glm::vec3 origin{0.0f};      // ドメイン最小角の世界座標 [m]

  // ── 単位変換ヘルパー ────────────────────────────────────────────────────
  glm::vec3 cellCenterWorld(glm::ivec3 cell) const {
    return origin + (glm::vec3(cell) + 0.5f) * cellSize;
  }
  glm::vec3 latticeVelocity(glm::vec3 velocityPhys) const { // [m/s] → 格子単位
    return velocityPhys * (dt / cellSize);
  }
  glm::vec3 physicalVelocity(glm::vec3 velocityLattice) const { // 格子単位 → [m/s]
    return velocityLattice * (cellSize / dt);
  }
  // 物理粘性 [m^2/s] から tau を決めて config.tau に入れる
  void setViscosityPhysical(double nuPhys);
  double viscosityPhysical() const; // 現在の tau に対応する物理粘性 [m^2/s]

  // fp16NativeSupported: デバイスで storageBuffer16BitAccess を有効化できたか
  // (HeadlessCtx::supportsFp16Native / VulkanContext::supportsFp16Native)。
  // false の場合 FP16 格納は packHalf2x16 フォールバックになる。
  void init(VkDevice device, VmaAllocator allocator, VkDescriptorPool descriptorPool,
            VkCommandPool cmdPool, VkQueue queue, const std::string& shaderDir,
            bool fp16NativeSupported = false);
  void cleanup();

  // 設定の妥当性検査。不正な組み合わせ (4次等方性の無い格子での
  // regularized/LES、多速度格子での Zou-He、sparse + decomposition 等) は
  // 理由付きで std::runtime_error を投げる。init() が内部で呼ぶ。
  static void validateConfig(const LBMConfig& cfg);

  // 固体マスク (公称セル数、非ゼロ=固体)。init() の前後どちらでも呼べる
  // (init() 後に呼ぶと flags と初期人口を作り直してステップ数を 0 に戻す)
  void setSolidMask(const std::vector<uint8_t>& mask);
  // SDF (負=固体内部) から固体マスクを生成する
  void setSolidSDF(const std::vector<float>& sdf);
  // 非活性マスク (非ゼロ=非活性。近傍からは固体として見え、計算を省略する)
  void setInactiveMask(const std::vector<uint8_t>& mask);
  // ── STL / メッシュの GPU ボクセル化 (Phase 3 項目2、init() 後に呼ぶ) ──────
  // 三角形群 (loadSTL() で読める) から LocalMeshSDF を GPU compute
  // (lbm_voxelize.comp、全三角形への最近傍距離 + 内外符号) で焼く。
  // グリッド規約・符号判定は CPU 版 bakeLocalMeshSDF と同一。
  // 返り値を uploadColliderMeshSDF() へ渡せば、移動・回転は既存の
  // メッシュ SDF Collider (setColliders) が担う。
  LocalMeshSDF bakeMeshSDFOnGPU(const std::vector<MeshTriangle>& tris,
                                uint32_t res = 48, float marginCells = 2.0f);
  // 三角形群を姿勢変換して LBM 格子セル中心でボクセル化し、固体マスクに
  // する (非活性マスクは保持)。flags と初期人口を作り直してステップ数を
  // 0 に戻す (setSolidMask と同じ)。
  void setSolidMaskFromTriangles(
      const std::vector<MeshTriangle>& tris,
      glm::vec3 translation = glm::vec3(0.0f),
      glm::quat rotation    = glm::quat(1.0f, 0.0f, 0.0f, 0.0f));

  // 初期化 (平衡分布への変換は GPU の lbm_init.comp で行う)。init() 前に呼ぶと
  // init 時に反映され、init() 後に呼ぶとその場で再初期化してステップ数を戻す。
  void initializeUniform(double rho = 1.0, std::array<double, 3> u = {0.0, 0.0, 0.0});
  void initializeField(
      const std::function<void(int, int, int, double& rho, std::array<double, 3>& u)>& fn);

  // ── Emitter (PyroEngine と同じ書き方) ───────────────────────────────────
  // 形状 (AABB/SPHERE/ELLIPSE/RING/ELLIPSOID) 内の流体セルの速度を
  // inflowVelocity [m/s] + radialSpeed [m/s] (放射方向、Ring は水平外向き)
  // へ velRate [1/s] で寄せる (lbm_emit.comp、非平衡部は保存)。
  // center / extent は m、center_vel [m/s] で中心が移動し、step_count は
  // Pyro と同じ意味 (-1: 最初の 1 ステップのみ、0: 無限、>0: 指定回数)。
  // densityRate / temperature / fuelRate / expansion (スカラー注入・発散源)
  // と noise / breakup / setValue は LBM では未対応で、指定されると
  // 理由付きで std::runtime_error を投げる (addEmitter 時と step 記録時)。
  void addEmitter(std::shared_ptr<Emitter> emitter);
  void clearEmitters();

  // ── Collider (ParticleGridEngine と同じ書き方) ──────────────────────────
  // 平面・球・箱・円柱・カプセル・メッシュ SDF の移動・回転に対応する。
  // 位置・姿勢は setColliders() で与え (エンジンは自動積分しない。動かす
  // 場合は毎ステップ呼び直す)、線速度・角速度は壁速度 v + omega x r として
  // bounce-back 補正に効く。flags (内部セル印 0x80 を含む) は
  // lbm_collider.comp が GPU で毎ステップ作り直し、固体から流体に戻った
  // セルは直前の壁速度の平衡分布 (rho=1) で埋め直す。
  // AA/AB・FP32/FP16・sparse・domain decomposition の全組み合わせで動く。
  // 反発・摩擦係数は bounce-back (no-slip) では使わない。最大 64 個。
  // 空の ColliderSet を渡すと静的 flags へ戻す (clearColliders() と同じ)。
  // 形状と壁速度場が前ステップと変わらない集合 (同一プリミティブの
  // 再指定、球の姿勢変更、軸まわりに回る円柱の姿勢更新など) では
  // flags 再構築 pass を省略する (結果は再構築した場合と一致する。
  // 円柱軸の一致判定だけ 1e-6 の許容差を持つ)。省略の可否は
  // colliderPassStats() で確認できる。
  void setColliders(const ColliderSet& cols);
  void clearColliders();
  // Collider flags 再構築 pass の (実行回数, 省略回数)。init() 以降の
  // 累計で、cleanup() で戻る。benchSkipColliderPass 中は数えない。
  std::pair<uint64_t, uint64_t> colliderPassStats() const {
    return {colliderPassRecorded_, colliderPassSkipped_};
  }
  // メッシュ SDF を bindless バッファへアップロードし、その index を返す
  // (ParticleGridEngine::uploadColliderMeshSDF と同じ。init() 後に呼ぶ)。
  // 返り値を ColliderSet::addMeshSDF の sdfBufIdx に渡す。
  uint32_t uploadColliderMeshSDF(const LocalMeshSDF& grid);

  // nSteps 分をコマンドバッファに記録する (submit は呼び出し側)。
  // Emitter / Collider の pass はステップごとに記録される。Collider の
  // 位置・姿勢は記録した全ステップで同じ (動かす場合はステップごとに
  // setColliders() し直して step() を分けて記録すること)。
  void step(VkCommandBuffer cmd, int nSteps = 1);
  uint64_t stepCount() const { return step_; }
  size_t cells() const {
    return static_cast<size_t>(config.nx) * static_cast<size_t>(config.ny) *
           static_cast<size_t>(config.nz);
  }
  double viscosity() const {
    return lbmLatticeInfo(config.lattice).cs2 * (config.tau - 0.5);
  }
  bool fp16Native() const { return fp16Native_; }

  // 巨視量を GPU で再計算して読み戻す (同期実行)。macro バッファは初回に確保され、
  // 以後は常駐する (16 bytes/cell 追加。memoryReport() の auxiliary に別掲)。
  // step() を記録したコマンドバッファは先に submit 済みであること。
  void computeMacroscopicAndReadback(std::vector<float>& rho, std::vector<float>& velocityXYZ);
  // 現在の衝突前人口を取り出す (Q×公称セル数、SoA。固体・非活性セルは 0)。検証用
  void readPopulations(std::vector<float>& out);
  // 統計 (macro readback からホストで集計。物理演算ではない)
  LBMStats computeStats();
  // flags のセル種別集計 (fast / wall-only / slow 流体・固体・ghost・
  // 非活性の担当セル数)。GPU (lbm_flagstats.comp) で workgroup 部分和を
  // 数えて読み戻す同期実行。Collider 有効時は直近ステップの flags
  // 再構築結果を数える (step 前は静的 flags)。部分和バッファは初回に
  // 確保され以後常駐する (ceil(cells/256)*24 bytes、memoryReport() の
  // auxiliary に計上。bindless 予算を超える場合は理由付きエラー)。
  // 呼ばない限り確保・dispatch とも無く、既定構成の結果・速度は変わらない。
  LBMFlagStats computeFlagStats();
  // step() 内 pass ごとの GPU タイムスタンプ計測 (既定 off)。
  // gpuTimestampPeriodNs (描画計測と共用) を設定したうえで true にすると、
  // step() の記録に pass 境界のタイムスタンプを入れる。結果は
  // lastPassTimings() で読む。off のとき記録内容は従来と同一。
  bool profilePasses = false;
  // 直近の step() 記録分の pass 時間合計。コマンドバッファの submit
  // 完了を待って読み取る (未完了なら完了までブロックする)。
  // profilePasses が off / gpuTimestampPeriodNs 未設定 / 取得失敗時は
  // steps=0 を返す。1 つのコマンドバッファへ step() を複数回記録した
  // 場合は最後の記録分だけが残る。
  LBMPassTimings lastPassTimings();
  // 直近ステップの固体力 (config.computeSolidForce 有効時のみ)。
  // step() のコマンドバッファを submit して完了を待った後に呼ぶこと。
  std::array<double, 3> solidForce();
  // .vti 出力 (密度・速度・渦度・固体マスク。可視化は PyVista)。
  // spacing <= 0 なら cellSize [m] を使い、速度は物理速度 [m/s] で書き出す
  // (原点はセル中心位置に合わせる)。spacing を明示した場合は格子間隔だけが
  // 変わり、速度は cellSize / dt で換算する。solid_mask には Collider も含む。
  void writeVTI(const std::string& path, double spacing = 0.0);

  // ── GPU レンダリング (Phase 3、既定 off) ────────────────────────────────
  // 場全体を readback せず、巨視量バッファを GPU 上でレイマーチングして
  // 画像バッファへ描き、画像 (RGBA8) だけを読み戻す
  // (shaders/lbm/lbm_render.comp)。方式は define 切替:
  //   LBMRenderMode::Volume = 速度体積描画 (|u-uRef| の前方合成)
  //   LBMRenderMode::QIso   = Q 値等値面 (マーチング + 二分法、法線シェーディング)
  // 固体描画の有無 (params.drawSolids) も define variant
  // (LBM_RENDER_DRAW_SOLIDS) で切り替える。
  // 呼ばない限り pipeline・画像バッファとも確保されず、既定構成の結果・
  // 速度は変わらない。追加メモリは macro バッファ (16 B/cell、出力時に
  // 既存経路でも確保される) + 画像 4 B/pixel + readback 用 staging
  // 4 B/pixel (再利用、拡大時のみ再確保) (+ QIso のみ Q 場
  // 4 B/cell。Q はプリパスでセルごとに計算し、レイマーチングは
  // trilinear 補間する)。
  // 初回呼び出しは pipeline 生成 (shaderc 実行時コンパイル + ドライバ
  // JIT。QIso は Q プリパス用と合わせて 2 本) とバッファ確保を含むため
  // 2 回目以降より大きく遅くなりうる。内訳は結果の timing に分けて
  // 入る (renderMs は定常分のみ)。生成を先に済ませたい場合は
  // prepareRenderPipelines() を呼ぶこと。
  // step() を記録したコマンドバッファは先に submit 済みであること。
  LBMRenderResult renderImage(const LBMRenderParams& params);
  // renderImage() して PNG へ書く。LBMRenderResult (時間・確保量) を返す。
  LBMRenderResult writeRenderPNG(const std::string& path,
                                   const LBMRenderParams& params);
  // 指定方式 (+ drawSolids variant) の描画 pipeline を先に生成する
  // (QIso は Q プリパス用も)。初回 renderImage() から生成コストを
  // 外すための任意の事前準備で、呼ばなくても結果は同じ。生成に
  // かかった壁時計時間 [ms] を返す (生成済みならほぼ 0)。
  double prepareRenderPipelines(LBMRenderMode mode, bool drawSolids = true);
  // GPU タイムスタンプ計測用。VkPhysicalDeviceLimits::timestampPeriod
  // [ns] を設定すると renderImage() が Q プリパス / レイマーチングの
  // GPU 時間を timing.gpuQFieldMs / gpuMarchMs に入れる (0 = 無効、
  // 既定。ParticleGridEngine::gpuTimestampPeriodNs と同じ作法。
  // キューファミリの timestampValidBits が 0 のデバイスでは
  // 設定しないこと)。
  float gpuTimestampPeriodNs = 0.0f;

  LBMMemoryReport memoryReport() const;
  // sparse brick の (総数, 活性数)。brickSize=0 のときは (0,0)
  std::pair<int, int> brickStats() const {
    return {totalBricks_, activeBrickCount_};
  }
  // sparse blocks (真の疎確保) の (総ブロック数, 活性ブロック数,
  // 確保した圧縮セル数)。sparseBlockSize=0 のときは (0,0,0)。
  // 圧縮セル数は確保容量基準 (init 後のマスク変更で活性が減っても
  // 容量は戻らない)。分布関数の実確保量は memoryReport() を参照。
  struct LBMSparseBlockStats {
    size_t totalBlocks  = 0;
    size_t activeBlocks = 0;
    size_t compactCells = 0;
  };
  LBMSparseBlockStats sparseBlockStats() const {
    return {sparseTotalBlocks_, sparseActiveBlocks_, sparseCompactCells_};
  }
  // 分布関数バッファ。分割バッファ時は先頭チャンク (plane 0 の先頭) のみを
  // 返す (全体は複数 SSBO に分かれるため単一 VkBuffer では表せない)。
  // sparse blocks 時は圧縮レイアウト (plane stride = 圧縮セル数) の
  // バッファを返す。
  VkBuffer getDistBuffer() const;
  // slow_list (slow セルだけ別 dispatch) が現在有効か。既定は
  // AA + FP16 のみ有効で、sparse / decomposition 時は従来経路に
  // フォールバックする。Collider 併用時も有効で、リストは毎ステップ
  // GPU 構築する。bench define での強制 on/off は benchDefines の
  // 説明を参照。
  bool slowListActive() const;
  // ホスト構築リストの slow セル数 (Collider 無効時のみ。Collider
  // 併用時はリストが GPU 上にありホストは数を持たないため 0。
  // その場合の slow 比率は computeFlagStats() で測る)
  uint32_t slowCellCount() const {
    return (slowListActive() && !collidersEnabled_) ? slowListCount_ : 0;
  }
  // 分割バッファ variant が有効か / チャンクバイト数 (分割なしは 0)
  bool splitBuffers() const { return split_; }
  size_t chunkBytes() const { return split_ ? chunkBytes_ : 0; }

  VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
  VkDescriptorSet descriptorSet             = VK_NULL_HANDLE;

  // Force システムは LBM では使わない (上記コメント参照)
  void addForce(std::shared_ptr<Force>) = delete;
  void removeForce(const std::shared_ptr<Force>&) = delete;
  void setForces(std::vector<std::shared_ptr<Force>>) = delete;
  void clearForces() = delete;

protected:
  ComputePipeline& forceTargetPipeline() override;
  const char* forceShaderName() const override { return "lbm/lbm_step.comp"; }

private:
  struct Tile {
    std::array<int, 3> origin{0, 0, 0};   // 担当領域の全体座標原点
    std::array<int, 3> size{0, 0, 0};     // 担当セル数
    std::array<int, 3> internal{0, 0, 0}; // halo 込み内部寸法
    size_t internalCells = 0;
    uint32_t distIdx[2]  = {0, 0}; // 先頭チャンクの bindless index
    uint32_t flagsIdx    = 0;
    std::string distName[2];
    std::string flagsName;
    // チャンク名一覧 (分割なしは要素 1 個で distName/flagsName と同じ。
    // 分割時の分布関数は plane-major 順、flags は線形順)
    std::vector<std::string> distChunkNames[2];
    std::vector<std::string> flagsChunkNames;
    size_t distBytes  = 0; // 1 バッファ分
    size_t flagsBytes = 0;
    // Collider 用 (setColliders() で有効化されたときだけ確保する)
    uint32_t baseFlagsIdx = 0; // 静的 flags の写し (再構築の土台)
    uint32_t wallVelIdx   = 0; // セルごとの壁速度 (格子単位 vec3×内部セル数)
    std::string baseFlagsName;
    std::string wallVelName;
    std::vector<std::string> baseFlagsChunkNames;
    std::vector<std::string> wallVelChunkNames;
    size_t wallVelBytes = 0;
  };
  struct PipelineSet {
    ComputePipeline step;
    ComputePipeline stepFast; // slow_list 既定 / split_pipeline 時のみ
    ComputePipeline stepSlow; // 同上 (slow_list 時はリスト dispatch)
    ComputePipeline zouHe;
    ComputePipeline macro;
    ComputePipeline macroSlab; // 区間ごとの巨視量計算 (遅延生成)
    bool macroSlabLoaded = false;
    ComputePipeline init;
    ComputePipeline halo;    // post-exchange (AB 毎ステップ / AA 奇相後)
    ComputePipeline haloPre; // AA 偶相後の pre-exchange (LBM_HALO_AA_PRE)
    ComputePipeline periodicHaloPre;  // 周期端 fast path 用 (AA 奇相の前)
    ComputePipeline periodicHaloPost; // 周期端 fast path 用 (step の後)
    ComputePipeline reduce;
    ComputePipeline collider;   // LBM_COLLIDERS variant のみ
    ComputePipeline colliderAABB; // 物体 AABB dispatch 版 (既定)
    ComputePipeline colliderMarks;     // 印確定 pass (全領域版)
    ComputePipeline colliderMarksAABB; // 印確定 pass (AABB 版)
    ComputePipeline flagStats;  // flags 種別集計 (遅延生成、計測専用)
    bool flagStatsLoaded = false;
    // Collider 併用 slow リスト GPU 構築 (count/prefix/scatter、遅延生成)
    ComputePipeline slowList[3];
    bool slowListLoaded[3] = {};
    // 全域質量補正 (reduce/finalize/scale、遅延生成)
    ComputePipeline mass[3];
    bool massLoaded[3] = {};
    // GPU レンダリング (遅延生成、既定 off)。添字は
    // [方式 (0=Volume, 1=QIso)][drawSolids (0/1)]
    ComputePipeline render[2][2];
    ComputePipeline renderQField; // Q 場プリパス (QIso 用、遅延生成)
    bool renderLoaded[2][2] = {};
    bool renderQFieldLoaded = false;
    ComputePipeline emit[5];    // EmitterShape ごと (遅延生成)
    bool emitLoaded[5] = {};
  };

  std::map<std::string, PipelineSet> pipelineCache_; // define 集合 → variant
  std::string variantKey_;
  std::vector<Tile> tiles_;
  int cur_ = 0; // AB: 現在バッファ (0/1)。AA では常に 0
  uint64_t step_       = 0;
  bool initialized_    = false;
  bool hasZouHe_       = false;
  bool hasSponge_      = false;
  bool decomposed_     = false;
  bool fp16Native_     = false;
  // 分割バッファ計画 (init() で確定。cleanup() で戻す)
  bool split_          = false;
  size_t chunkBytes_   = 0; // 2 の冪、最大 1 GiB
  int chunkLog2_       = 0;
  size_t splitThreshold_ = 0; // 単一バッファ上限 (自動時は約 4 GiB)
  std::string shaderDir_;

  // 固体・非活性マスクは 2 bit/cell にビット詰めして常駐する
  // (bit0=固体、bit1=非活性、4 セル/byte = 0.25 B/cell)
  std::vector<uint8_t> maskBits_;
  size_t maskCells_ = 0; // maskBits_ が対応する公称セル数
  bool solidAt(size_t idx) const {
    return (maskBits_[idx >> 2] >> ((idx & 3) * 2)) & 1u;
  }
  bool inactiveAt(size_t idx) const {
    return (maskBits_[idx >> 2] >> ((idx & 3) * 2 + 1)) & 1u;
  }
  void ensureMaskBits(); // maskCells_ != cells() なら 0 で作り直す
  std::function<void(int, int, int, double&, std::array<double, 3>&)> initialField_;
  double uniformRho_ = 1.0;
  std::array<double, 3> uniformU_{0.0, 0.0, 0.0};

  // 補助バッファ (bindless index 0 は有効値のため has* で確保有無を持つ)
  bool hasMacro_ = false, hasInitField_ = false, hasBrickList_ = false;
  bool hasForceScratch_ = false, hasForcePartials_ = false;
  bool hasSlowList_ = false; // slow_list 有効時に確保 (容量 4 B/cell)
  uint32_t slowListIdx_ = 0;
  uint32_t slowListCount_ = 0;
  size_t slowListBytes_ = 0;
  std::vector<std::string> slowListChunkNames_;
  // Collider 併用 slow_list の補助バッファ (indirect 引数 + 総数 +
  // workgroup offset。Collider バッファ確保時に slow_list 有効なら確保)
  bool hasSlowAux_ = false;
  uint32_t slowAuxIdx_ = 0;
  size_t slowAuxBytes_ = 0;
  std::vector<std::string> slowAuxChunkNames_;
  // 全域質量補正用 (有効時に init で確保。目標質量 + alpha + partial)
  bool hasMassAux_ = false;
  uint32_t massAuxIdx_ = 0;
  size_t massAuxBytes_ = 0;
  std::vector<std::string> massAuxChunkNames_;
  bool massTargetCaptured_ = false;
  bool hasRenderImage_ = false, hasRenderQField_ = false;
  uint32_t macroIdx_ = 0, initFieldIdx_ = 0, brickListIdx_ = 0;
  uint32_t forceScratchIdx_ = 0, forcePartialsIdx_ = 0;
  uint32_t renderImageIdx_ = 0, renderQFieldIdx_ = 0;
  std::vector<std::string> macroChunkNames_, initFieldChunkNames_, brickListChunkNames_;
  std::vector<std::string> forceScratchChunkNames_, forcePartialsChunkNames_;
  std::vector<std::string> colliderChunkNames_, renderImageChunkNames_;
  std::vector<std::string> renderQFieldChunkNames_;
  size_t macroBytes_ = 0, initFieldBytes_ = 0, brickListBytes_ = 0;
  size_t renderImageBytes_ = 0;   // 現在の画像バッファ確保量 (容量)
  size_t renderImageTotalBytes_ = 0; // 拡大時に旧バッファも残るため累計
  int renderImageAllocations_ = 0;
  size_t renderImageChunksTotal_ = 0; // bindless 予算検査用 (旧バッファ含む)
  size_t renderQFieldBytes_ = 0;
  // 画像 readback 用 staging (host-visible、再利用。描画と同じ
  // コマンドバッファで画像バッファからコピーし、別 submit・別確保を
  // しない。拡大時は旧 staging を破棄して作り直す)
  VkBuffer renderStaging_          = VK_NULL_HANDLE;
  VmaAllocation renderStagingAlloc_ = VK_NULL_HANDLE;
  void* renderStagingMapped_       = nullptr;
  size_t renderStagingBytes_       = 0;
  VkQueryPool renderTimestampPool_ = VK_NULL_HANDLE; // 遅延生成
  // flags 種別集計の部分和バッファ (遅延確保)
  bool hasFlagStats_ = false;
  uint32_t flagStatsIdx_ = 0;
  size_t flagStatsBytes_ = 0;
  std::vector<std::string> flagStatsChunkNames_;
  // pass タイムスタンプ計測 (profilePasses 有効時のみ使う遅延生成 pool)
  VkQueryPool passTimestampPool_ = VK_NULL_HANDLE;
  uint32_t passStampCount_       = 0; // 直近 step() 記録のスタンプ数
  uint32_t passProfiledSteps_    = 0; // そのうち計測できたステップ数
  size_t forceScratchBytes_ = 0, forcePartialsBytes_ = 0;
  int totalBricks_ = 0;
  int activeBrickCount_ = 0; // 活性 brick 数 (リスト自体は常駐させない)
  // sparse blocks (真の疎確保)。sparseBlockTable_ は内部格子 (halo 込み、
  // x は一辺の倍数へパディング) を一辺 sparseBlockSize で割った
  // ブロックごとの圧縮添字先頭 (非活性は 0xffffffff) のホスト側表で、
  // readPopulations の逆引きに使う。GPU へは行テーブルへ展開して
  // 常駐させる (4/sparseBlockSize B/cell)。
  bool hasSparseBlocks_ = false;
  uint32_t sparseBlockIdx_ = 0;
  size_t sparseBlockBytes_ = 0;
  std::vector<std::string> sparseBlockChunkNames_;
  std::vector<uint32_t> sparseBlockTable_;
  std::array<size_t, 3> sparseBlockGrid_{0, 0, 0}; // 軸ごとのブロック数
  size_t sparseTotalBlocks_  = 0;
  size_t sparseActiveBlocks_ = 0;
  size_t sparseCompactCells_ = 0; // 確保容量 (活性ブロック上限 x ブロック内セル数)

  // Emitter / Collider
  std::vector<std::shared_ptr<Emitter>> emitters_;
  std::vector<int> emitterStepsDone_;
  std::vector<ColliderPrimitive> pendingColliders_;
  // 直前に recordColliders() したコライダー集合 (Collider AABB dispatch の
  // 前ステップ分との和集合用)
  std::vector<ColliderPrimitive> prevRecordedColliders_;
  bool collidersEnabled_ = false; // 一度でも setColliders() された (空でも flags 復元のため pass を回す)
  bool collidersDirty_   = false; // pendingColliders_ のアップロード待ち
  // flags 再構築省略の状態: 現在の flags が prevRecordedColliders_ の
  // 再構築結果と一致し、単位・静的固体速度も記録時点から変わって
  // いないときに省略できる。flags を作り直す経路 (uploadFlagsAndInitial、
  // Collider バッファ確保) で無効化する。
  bool colliderFlagsValid_ = false;
  // GPU 構築の slow リストが現在の flags に対応しているか (Collider 併用時)
  bool slowListValid_ = false;
  uint64_t colliderPassRecorded_ = 0;
  uint64_t colliderPassSkipped_  = 0;
  float colliderCellSize_ = 0.0f;
  float colliderDt_       = 0.0f;
  glm::vec3 colliderOrigin_{0.0f};
  std::array<double, 3> colliderSolidVel_{0.0, 0.0, 0.0};
  bool hasColliderBuffers_ = false;
  uint32_t colliderIdx_    = 0;
  size_t colliderBytes_    = 0;
  uint32_t nextMeshSDFId_  = 0;
  size_t meshSDFBytes_     = 0;
  size_t meshSDFChunks_    = 0; // アップロード済みメッシュ SDF の bindless 本数

  PipelineSet& pipelines();
  ShaderDefines baseDefines() const;
  // step 以外のカーネル (macro/init/halo/zouHe/reduce/collider/emit/
  // render) 用 define。衝突モデル・LES・sponge・wall_lean は step
  // カーネル (と lbm_common.glsl の lbmCollide/lbmSpongeDamp) だけが
  // 使うため外す。外しても生成 SPIR-V はバイト一致する (未使用関数は
  // 落ちる) ので結果は変わらず、shaderc コンパイルと pipeline 生成の
  // variant 数だけが減る (テストの初期化時間短縮)。
  ShaderDefines auxDefines() const;
  bool hasBenchDefine(const char* name) const;
  void createPipelines();
  void validateUnits() const;
  void validateEmitter(const Emitter& e) const;
  void ensureColliderBuffers(); // init 後でも呼べる (baseFlags は現 flags の写し)
  // bindless 本数 (48) の予算検査。extraChunks はこれから追加する分、
  // withColliders は Collider バッファ分を含めるか。
  void checkBufferBudget(size_t extraChunks, bool withColliders) const;
  void checkColliderBufferFit() const; // wallVel 等が単一上限・添字上限に収まるか
  ComputePipeline& emitPipeline(EmitterShape shape);
  ComputePipeline& flagStatsPipeline();
  ComputePipeline& slowListPipeline(int kind); // 0=count 1=prefix 2=scatter
  void recordSlowListCompaction(VkCommandBuffer cmd, uint32_t parity);
  ComputePipeline& massPipeline(int kind); // 0=reduce 1=finalize 2=scale
  // 質量測定 (+ 目標保存 or スケール) を記録する。capture=true は初回
  void recordMassCorrection(VkCommandBuffer cmd, uint32_t parity,
                            bool capture);
  uint32_t workgroupSize() const;
  // 線形チャンク化する補助バッファの bindless 本数 (予算検査用)
  size_t auxChunkCount(size_t bytes) const;
  // pass 計測用タイムスタンプを 1 個記録する (計測無効時は no-op)。
  // step() の中でのみ使う。容量を超えた分は記録しない。
  void recordPassStamp(VkCommandBuffer cmd);
  void recordColliders(VkCommandBuffer cmd, uint32_t parity);
  void recordEmitters(VkCommandBuffer cmd, uint32_t parity);
  detail::LBMSimPC buildPC(const Tile& tile, uint32_t totalCells, uint32_t parity) const;
  void dispatch(VkCommandBuffer cmd, ComputePipeline& k, const detail::LBMSimPC& pc, uint32_t count);
  void dispatchGroups(VkCommandBuffer cmd, ComputePipeline& k, const detail::LBMSimPC& pc,
                      uint32_t groups);
  void computeBarrier(VkCommandBuffer cmd);
  void recordHaloExchange(VkCommandBuffer cmd, bool aaPre);
  // 周期境界の端セルを fast path で処理するための halo コピー
  // (単一タイルのみ。decomposition 時は halo exchange が担う)
  bool periodicFastAxis(int axis) const;
  bool wallLeanEnabled() const; // lean slow path を使うか (既定 on)
  bool implicitWallsEnabled() const; // LBMPreset::Fast の陰的 bounce-back が効くか
  uint32_t staticFaceMask() const;   // 速度 0 の Wall 面 (bit = 面番号)
  uint32_t flagStaticFaces_ = 0;     // flags を作ったときの staticFaceMask()
  void recordPeriodicHalo(VkCommandBuffer cmd, uint32_t parity, bool pre);
  void uploadFlagsAndInitial();
  // 現在の固体・非活性マスクから sparse blocks のブロック表を構築する
  // (流体セルの近傍ボックスと交わるブロック。周期軸は巻き戻し先の
  // スロットも活性化する)。戻り値は活性ブロック数。表は
  // sparseBlockTable_ に入り、GPU へのアップロードは呼び出し側が行う。
  size_t buildSparseBlockTable();
  // ブロック表 (sparseBlockTable_) をシェーダーが引く行テーブルへ展開して
  // アップロードする (lbm_common.glsl の LBM_SPARSE_BLOCKS 参照)
  void uploadSparseRowTable();
  // 補助バッファ確保 (分割時は線形チャンク化し、先頭チャンク index を返す。
  // chunkNames に全チャンク名が入る。分割なしは要素 1 個)
  uint32_t addAuxBuffer(const std::string& name, size_t bytes, size_t& actualBytes,
                        std::vector<std::string>& chunkNames);
  // 確保済みの補助バッファを bytes へ伸縮する (bindless slot とチャンク数は
  // 保持。縮小で VRAM を返し、拡大で戻す)。同期実行。
  void resizeAuxBuffer(const std::vector<std::string>& chunkNames, size_t bytes,
                       size_t& actualBytes);
  // チャンク列への upload / readback / fill / copy (分割なしは従来どおり単一)
  void uploadChunked(const std::vector<std::string>& chunkNames, const void* data,
                     size_t bytes);
  void readChunked(const std::vector<std::string>& chunkNames, void* dst, size_t bytes) const;
  void fillChunked(VkCommandBuffer cmd, const std::vector<std::string>& chunkNames) const;
  void copyChunked(VkCommandBuffer cmd, const std::vector<std::string>& srcNames,
                   const std::vector<std::string>& dstNames, size_t bytes) const;
  void recordUploadChunked(VkCommandBuffer cmd, const std::vector<std::string>& chunkNames,
                           const void* data, size_t bytes);
  void ensureMacroBuffer();
  void releaseMacroBuffer();
  void forEachMacroBlock(const std::function<void(size_t, const float*, size_t)>& fn);
  // 遅延生成。created が非 null なら、この呼び出しで生成したかを入れる
  ComputePipeline& renderPipeline(LBMRenderMode mode, bool drawSolids,
                                  bool* created = nullptr);
  ComputePipeline& renderQFieldPipeline(bool* created = nullptr);
  void ensureRenderImageBuffer(size_t bytes);
  void ensureRenderQFieldBuffer();
  void ensureRenderStaging(size_t bytes);
  // 固定 chunk 転送 (staging は最大 1 chunk。セル数比例に確保しない)
  size_t transferChunkBytes() const;
  void uploadBufferRange(VkBuffer dst, size_t dstOffset, const void* src,
                         size_t bytes) const;
  void downloadBufferRange(VkBuffer src, size_t srcOffset, void* dst,
                           size_t bytes) const;
  // 論理バッファ (分割時は線形チャンク列) の区間 upload / download
  void uploadLogicalRange(const std::vector<std::string>& chunkNames,
                          size_t logicalOffset, const void* src, size_t bytes);
  void downloadLogicalRange(const std::vector<std::string>& chunkNames,
                            size_t logicalOffset, void* dst, size_t bytes) const;
  void readBufferToCPU(VkBuffer src, void* dst, size_t bytes) const;
  // macro カーネルを実行し、結果を chunk ごとにコールバックへ渡す
  // (fn(先頭セル添字, vec4 配列 (u.xyz, rho), セル数))
  void runMacroKernel();
  // 三角形群の符号付き距離をグリッド点 (origin + (i+0.5)*cellSize) で
  // GPU 評価し、固定 chunk ごとにコールバックへ渡す
  void voxelizeTriangles(
      const std::vector<MeshTriangle>& tris, const std::array<int, 3>& dims,
      glm::vec3 gridOrigin, float gridCellSize,
      const std::function<void(size_t, const float*, size_t)>& fn);
  void streamMacroChunks(
      const std::function<void(size_t, const float*, size_t)>& fn);
  void runSync(const std::function<void(VkCommandBuffer)>& record);
};

} // namespace nebula
