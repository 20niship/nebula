#pragma once

#include <glm/glm.hpp>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>
#include <vk_mem_alloc.h>
#include <vulkan/vulkan.h>

#include "core/Domain.h"
#include "core/Emitter.h"
#include "core/Collider.h"
#include "core/ComputePipeline.h"
#include "engine/EngineBase.h"
#include "engine/mpm/MPMFeatures.h"
#include "engine/mpm/MPMSimPC.h"
#include "engine/mpm/MaterialParams.h"

namespace nebula {

// 粒子-格子転写 (P2G→グリッド更新→G2P) の共通基盤。MPM(F+構成則)と FLIP(圧力投影)は数理モデルが別物なので is-a にせず、共通部のみ持つ。
class ParticleGridEngine : public EngineBase {
public:
  // 各軸の実セル数は gridRes() (=domainSize/cellSize) から導出する。
  glm::vec3 domainSize{10.0f, 10.0f, 10.0f}; // ドメイン物理サイズ [m]
  float cellSize = 10.0f / 64.0f;            // 全軸共通のセルサイズ [m]

  // バッファ上限 (0 = 派生クラスの既定シード数。0 以外なら init() 時の自動シードは行わない)
  uint32_t maxParticles = 0;

  float rho0 = 1000.0f; // 基準密度 [kg/m^3] (既定マテリアルの密度)

  void init(VkDevice device, VmaAllocator allocator, VkDescriptorPool descriptorPool, VkCommandPool cmdPool, VkQueue queue, const std::string& shaderDir);
  void cleanup();

  void step(VkCommandBuffer cmd, float dt);
  void setFixedPointScale(float scale);

  uint32_t liveParticleCount() const { return nParticles_; }
  VkBuffer getPositionBuffer() const;
  VkBuffer getVelocityBuffer() const;
  // コライダーが今フレーム受け取った力積/トルク積(fixed-point, vec4×64, 未使用スロットは0)。CPU側でdt割りして反力[N]/[N・m]に変換する
  VkBuffer getColliderForceBuffer() const;
  VkBuffer getColliderTorqueBuffer() const;
  uint32_t colliderForceCount() const { return pc_.colliderCount; }
  // trueならmpm_grid_update.compのatomicAdd集計とstep()冒頭のゼロクリアdispatchを毎フレーム発行する。falseなら両方とも一切発行されずGPU負荷は増えない(既定false)。
  bool enableColliderForceFeedback = false;
  // true なら粒子が触れる格子ノードの AABB (アクティブ領域) だけをゼロクリア/グリッド更新する (結果は全セル処理と同一)。
  // FLIP は圧力投影 (classify/divergence/pressure/project) もこの領域だけを処理する (余白 activeBoxMargin = 1)。
  bool activeGridBox = true;
  // アクティブ領域を粒子が触れる節点の外側へ広げる節点数 (init() 前に設定)。FLIP の圧力投影は 1 つ外側の種類・圧力まで読むので 1。
  uint32_t activeBoxMargin = 0;
  // P2G の local_size_x (共有メモリタイル集約の粒度)。粒子の並びが空間的にまとまっているほどタイルが効く。
  // 小さいほどタイルが小さくて済むが、グループ数が増える。MPM(雪崩) は 64、FLIP は 256 が最速だった。init() 前に設定する
  uint32_t p2gGroupSize = 128;
  // G2P の共有メモリタイル (質量・速度・物理前速度で 32 B/ノード) のノード数。FLIP (NO_DEFORMATION) の G2P だけが使う。0 なら無効
  uint32_t g2pTileMax = 960;
  // true なら step() の先頭で粒子の処理順 (4x4x4 セルのブロック順) を作り、P2G/G2P はその順に処理する。
  // 同じブロックの粒子が連続して処理されるので、共有メモリタイルが小さく済みグローバル atomic が減る。
  // 粒子バッファは並べ替えないので粒子番号は変わらず、P2G は整数加算なので結果も変わらない。
  bool sortParticles = true;
  // true なら粒子の位置・速度のバッファ自体を、step() ごとに処理順 (空間ブロック順) へ並べ替える。P2G/G2P が連続したアドレスを読み書きするので速いが、
  // 粒子番号が step ごとに入れ替わる (位置と速度の対応は保たれる)。FLIP (canReorderParticles) のみ。init() 前に設定する
  bool reorderParticles = false;
  uint32_t reorderInterval = 1; // 何 step に 1 回並べ替えるか (間の step は処理順 (sortIdx) 経由のばらばらアクセスのまま)
  // 格子のセル配置: 0=自動 (Morton の確保が実セルの 2 倍を超えるなら線形)、1=常に線形、2=常に Morton
  int forceGridLayout = 0;

  // ── シェーダの機能フラグ (MPMFeatures.h) ────────────────────────────────
  // P2G/G2P/グリッド更新は、使う機能だけをコンパイルして速くする。使う機能は材料 (setMaterials)・コライダー (setColliders)・
  // エンジン設定 (solidMask / surfaceTension など) から自動で決まり、step() の先頭で、まだ入っていない機能が必要になっていたら
  // 3 つのパイプラインを作り直す (vkDeviceWaitIdle 付き、数百 ms)。自動判定は増える方向だけ (一度入れた機能は外さない)。
  // 作り直しは step() の先頭でしか起きないので、同じコマンドバッファに step() を複数回記録するときは、
  // 2 回目以降の間に材料やコライダーで新しい機能を有効にしないこと (記録済みのパイプラインが壊れる)。
  // 自動判定への上書き (いつでも変更可、次の step() で反映): featuresForceOn は常に有効に、featuresForceOff は常に無効にする (Off が優先)。
  // 例: NACC の材料があるが速度優先で破砕を切る -> featuresForceOff = MPMFeature::BREAK (その材料は壊れなくなる)。
  //     流体の J 補正を外す (従来の J のみ) -> featuresForceOff = MPMFeature::FLUID_J_CLAMP
  uint32_t featuresForceOn  = 0;
  uint32_t featuresForceOff = 0;
  // 実際にシェーダへコンパイル済みの機能 (MPMFeature のビット和)。init() 前は 0
  uint32_t activeFeatures() const { return activeFeatures_; }
  // 今の設定が必要とする機能 (自動判定 + 上書き)。step() が activeFeatures() と比較して作り直しを決める
  uint32_t requiredFeatures() const;

  // GPU タイムスタンプでパスごとの時間を測る (性能解析用。既定 false = 追加のコマンドなし)。true にすると step() が各パスの境目に
  // タイムスタンプを書く。step() を記録して submit が完了した後に gpuPassTimesMs() で読む (直近の step() 分)。
  // gpuTimestampPeriodNs は VkPhysicalDeviceLimits::timestampPeriod。パスの並びは gpuPassNames()。
  bool enableGpuTimestamps       = false;
  float gpuTimestampPeriodNs     = 1.0f;
  static const char* const* gpuPassNames(); // {"sort","bounds","zero","p2g","grid","g2p+after","div","pressure","project"}
  static constexpr int kGpuPasses = 11; // 0..5 は共通 (5 は G2P 後の afterG2P 全体)、6..8 は projectGrid 内 (FLIP) の内訳、9 は G2P、10 は FLIP の泡生成
  std::vector<double> gpuPassTimesMs() const; // kGpuPasses 個。直近の step() の全サブステップ合計

  float restitution   = 0.3f;
  float wall_friction = 0.0f;
  int numSubsteps     = 20;
  // 転写モード: 0=PIC (散逸大), -1=APIC (散逸小; MPM のみ), (0,1]=FLIP ブレンド (1=純 FLIP)
  float flip_ratio = 0.0f;

  void setMaterials(const std::vector<MaterialParams>& mats);
  // 各パーティクルの vel.w に floatBitsToUint(matIds[i]) をセットする (初期化直後(vel=0)にのみ呼ぶこと)
  void setParticleMaterialIds(const std::vector<uint32_t>& matIds);

  // ── 解析コライダー ───────────────────────────────────────────────────
  void setColliders(const ColliderSet& cols);
  void clearAnalyticColliders();
  // メッシュSDFコライダー: OBJを読みローカルSDFを焼いてbindlessバッファへアップロード、そのindexを返す。
  uint32_t loadColliderMesh(const std::string& objPath, LocalMeshSDF& gridOut, uint32_t res = 48, float scale = 1.0f);
  uint32_t uploadColliderMeshSDF(const LocalMeshSDF& grid);

  // Emitter::particleType を material id として解釈する
  void addEmitter(std::shared_ptr<Emitter> emitter);
  void clearEmitters();
  virtual bool canReorderParticles() const { return false; } // 位置と速度の 2 本だけが粒子ごとのバッファなら true
  virtual void resetParticles(); // ライブ粒子数を 0 にリセット (バッファは再生成しない)

  // pos.w = 粒子体積 Vp, vel.w = floatBitsToUint(material_id)。maxParticles まで追加
  void appendParticles(const std::vector<glm::vec4>& pos, const std::vector<glm::vec4>& vel);

  VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
  VkDescriptorSet descriptorSet             = VK_NULL_HANDLE;
  uint32_t posIdx                           = 0;
  uint32_t velIdx                           = 0;

protected:
  ComputePipeline& forceTargetPipeline() override { return kGridUpdate_; }
  const char* forceShaderName() const override { return "mpm/mpm_grid_update.comp"; }

  // maxParticles==0 のときのシード粒子数。0 を返す派生は maxParticles の明示指定が必須
  virtual uint32_t defaultSeedCount(const glm::uvec3& /*gridRes*/) const { return 0; }
  // 粒子ごとの追加属性バッファ (F/B 等) の確保と pc_ へのインデックス/既定値設定 (P/v/grid 確保後に呼ばれる)
  virtual void allocParticleExtras(uint32_t /*N*/, const glm::uvec3& /*gridRes*/) {}
  // 既定マテリアル (slot 0)。呼び出し時点で rho0 メンバは有効
  virtual MaterialParams defaultMaterial() const;
  // init() 末尾: シード粒子 (nParticles_>0) の投入や派生パイプラインの生成
  virtual void onInitParticles(const std::string& /*shaderDir*/) {}
  // 新規粒子 [first, first+count) の追加属性を初期化 (P/v は基底がアップロード済み)
  virtual void initNewParticleExtras(uint32_t /*first*/, uint32_t /*count*/) {}
  // P2G/G2P/grid_update に注入する #define (FIXED_POINT_SCALE は setFixedPointScale が別途追加)
  virtual std::vector<std::pair<std::string, std::string>> shaderDefines() const { return {}; }
  // 派生エンジンの設定から決まる機能フラグ (solidMask / surfaceTension など)。材料とコライダーからの判定は基底が行う
  virtual uint32_t configFeatures() const { return 0; }
  // 派生エンジンのシェーダが対応する機能 (これ以外のビットは立てない)
  virtual uint32_t supportedFeatures() const { return MPMFeature::kAll; }
  // buildPC() で毎フレーム変わりうる派生固有の値を pc に書き込む
  virtual void fillPC(detail::MPMSimPC& /*pc*/) const {}
  // GridUpdate の後・G2P の前 (圧力投影など)
  virtual void projectGrid(VkCommandBuffer /*cmd*/, const detail::MPMSimPC& /*pc*/) {}
  // G2P の後 (二次粒子など)
  virtual void afterG2P(VkCommandBuffer /*cmd*/, const detail::MPMSimPC& /*pc*/) {}
  virtual void cleanupDerived() {}
  // Emitter::particleVolume 未指定時の粒子体積
  virtual float defaultParticleVolume() const { return cellSize * cellSize * cellSize; }

  void uploadNewParticles_(const glm::vec4* pos, const glm::vec4* vel, uint32_t count, uint32_t first);
  detail::MPMSimPC buildPC(float subDt) const;
  // groupSize: シェーダの local_size_x (既定 256)
  void dispatchMPM(VkCommandBuffer cmd, ComputePipeline& k, const detail::MPMSimPC& pc, uint32_t count, uint32_t groupSize = 256u);
  void computeBarrier(VkCommandBuffer cmd);
  void bindMPM_(VkCommandBuffer cmd, ComputePipeline& k, const detail::MPMSimPC& pc);
  // アクティブ領域 (activeBox) を記録した後の indirect dispatch 用: compute 書き込み -> DRAW_INDIRECT 読み取り
  void indirectBarrier(VkCommandBuffer cmd);
  void dispatchMPMIndirect(VkCommandBuffer cmd, ComputePipeline& k, const detail::MPMSimPC& pc);
  // NEBULA_TRACY時のみ有効: submit+queueWaitIdleしてZoneScopedN区間に実GPU時間を含める計測専用パス(通常ビルドではno-op)
  void syncGpuForProfiling(VkCommandBuffer cmd);
  // 直前のタイムスタンプからここまでの区間を pass に計上する (enableGpuTimestamps のときだけ)
  void gpuStamp(VkCommandBuffer cmd, int pass);

  // GPU 側状態の唯一の格納先
  detail::MPMSimPC pc_{};
  std::vector<ColliderPrimitive> pendingColliders_;

  uint32_t nParticles_   = 0; // ライブパーティクル数（dispatch ルーピング用）
  uint32_t maxParticles_ = 0; // バッファ確保数 (init() 時に確定)

  uint32_t nextMeshSDFId_ = 0; // メッシュSDF: アップロードごとに一意なバッファ名を振るためのカウンタ

  std::vector<std::pair<std::string, std::string>> userDefines_; // setFixedPointScale 等、利用者指定の define

  // extraForceDefines_ を組み立て直し (userDefines_ + P2G_WG + shaderDefines() + 機能フラグ)、P2G/G2P/グリッド更新を作り直す
  void buildShaderPipelines_(const std::string& shaderDir);
  void refreshFeatures_();
  VkCommandBuffer boundCmd_ = VK_NULL_HANDLE; // bindMPM_ のキャッシュ (step() ごとに無効化)
  detail::MPMSimPC boundPc_{};
  bool pcValid_ = false;
  VkBuffer activeBoxBuf_ = VK_NULL_HANDLE;
  VkQueryPool tsPool_ = VK_NULL_HANDLE;
  uint32_t tsCap_ = 0, tsUsed_ = 0;
  std::vector<uint8_t> tsPass_; // 各境目の直前のパス番号
  uint32_t activeFeatures_ = 0;
  bool pipelinesBuilt_ = false;
  uint32_t p2gTileMax_ = 2040, p2gTileBuilt_ = 0; // P2G の共有メモリタイルの大きさ (粒子の密度で決める)
  bool tileDecided_ = false;
  uint32_t autoFeatures_   = 0; // 自動判定の累積 (増える方向だけ)
  std::string shaderDir_;
  std::vector<MaterialParams> materialsCpu_; // 材料の CPU 側の写し (機能の判定用)
  bool softBandUsed_ = false;
  bool g2pColliderUsed_ = false;

  ComputePipeline kZeroGrid_;
  ComputePipeline kP2G_;
  ComputePipeline kGridUpdate_;
  ComputePipeline kG2P_;
  ComputePipeline kReorderGather_, kReorderApply_; // 粒子バッファの並べ替え (mpm_reorder_*.comp)
  uint32_t reorderStep_ = 0;
  uint32_t reorderPosIdx_ = 0, reorderVelIdx_ = 0;
  ComputePipeline kSortHist_, kSortScan_, kSortScatter_; // 粒子の処理順 (mpm_sort_*.comp)
  ComputePipeline kBounds_;       // 粒子が触れるノードの AABB (mpm_bounds.comp)
  ComputePipeline kBoundsFinish_; // AABB から範囲と indirect 引数を確定 (mpm_bounds_finish.comp)

private:
  std::vector<std::shared_ptr<Emitter>> emitters_;
  std::vector<int> emitterStepsDone_;
  std::mt19937 emitterRng_{12345};
  void emitFromEmitters(float dt);
};

} // namespace nebula
