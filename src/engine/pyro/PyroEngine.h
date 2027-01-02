#pragma once

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <map>
#include <string>
#include <vector>
#include <vk_mem_alloc.h>
#include <vulkan/vulkan.h>

#include "core/Domain.h"
#include "core/Emitter.h"
#include "engine/pyro/PyroConfig.h"
#include "engine/pyro/PyroSimPC.h"
#include "core/ComputePipeline.h"
#include "engine/EngineBase.h"

namespace nebula {

// Houdini Pyro 的なグリッド(オイラー)ソルバー。煙・火炎・爆発・粉塵。
// 設定は config (core/PyroConfig.h)、発生源は Emitter、力は Force。使う機能の組に合わせてシェーダーを #define 付きでコンパイルする。
class PyroEngine : public EngineBase {
public:
  // Pyro のバッファは線形配置 (x 最速, 添字 = x + nx*(y + ny*z))。確保セル数 = nx*ny*nz で穴が無く、軸あたり 1024 の上限も無い。
  glm::vec3 domainSize{10.0f, 10.0f, 10.0f}; // ドメイン物理サイズ [m]
  float cellSize = 10.0f / 64.0f;            // 全軸共通のセルサイズ [m]
  PyroConfig config;

  glm::uvec3 gridRes() const { return detail::gridRes(domainSize, cellSize); } // 各軸の実セル数 (nx,ny,nz)。2^n不要
  uint32_t totalCells() const { return detail::linearCells(gridRes()); }  // GPU バッファ確保数/dispatch 数 (= nx*ny*nz)
  uint32_t cellIndex(uint32_t x, uint32_t y, uint32_t z) const { return detail::linearIndex(gridRes(), x, y, z); }
  uint32_t nGroups() const { return detail::nGroups(totalCells()); }

  void init(VkDevice device, VmaAllocator allocator, VkDescriptorPool descriptorPool, VkCommandPool cmdPool, VkQueue queue, const std::string& shaderDir);
  void cleanup();

  // dt を config.substeps 回に分けて進める
  void step(VkCommandBuffer cmd, float dt);

#ifdef NEBULA_GPU_PROFILING
  // ── GPUパス単位プロファイリング(診断用) ──────────────────────────────
  void enableGpuProfiling(VkPhysicalDevice physicalDevice);
  void printGpuProfile();
  // 直近の step() の pass 別時間 [ms] (ラベルごとの合計と dispatch 回数)。呼び出し側で submit 済みであること。
  struct GpuPassTime {
    std::string label;
    double ms;
    int count;
  };
  std::vector<GpuPassTime> gpuProfilePasses();
#endif

  // ── 障害物 SDF (任意形状、MeshSDF.h で構築) ──────
  // 線形順 (x 最速) に並んだ float SDF 配列 (totalCells() 要素)。負値=障害物内部。
  void setColliderSDF(const std::vector<float>& linearSDF);
  void clearCollider();

  // ── 移動する剛体コライダー (任意の位置・姿勢・線速度・角速度。回転する車の風洞、動く物体など) ──────────
  // 剛体の状態。角速度は剛体原点まわり、すべて世界座標系。表面の速さは v = linearVelocity + angularVelocity x (p - position)。
  struct RigidBodyState {
    glm::vec3 position{0.0f};
    glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f}; // 剛体ローカル -> 世界
    glm::vec3 linearVelocity{0.0f};
    glm::vec3 angularVelocity{0.0f};
  };
  // localSDF: 剛体ローカル座標の SDF (節点値, x 最速の線形配置 res.x*res.y*res.z, 各軸 1..1023)。節点 (i,j,k) の位置は localMin + (i,j,k)*localCell (剛体ローカル座標)。
  // step() は毎サブステップ colliderSDF をこの SDF から現在の姿勢で焼き直し (GPU)、障害物 BC と発散に壁面速度を課す。地面 (最下段セル) も固体になる。
  // autoAdvance=true: 一定の線速度・角速度で状態を積分する (位置 += v dt、姿勢 = exp(ω dt) * 姿勢)。false: 呼び出し側が毎ステップ setColliderState() で与える (任意の運動)。
  void setMovingCollider(const std::vector<float>& localSDF, glm::uvec3 res, float localCell, glm::vec3 localMin, const RigidBodyState& initial, bool autoAdvance = true);
  void setColliderState(const RigidBodyState& s) { body_ = s; }
  const RigidBodyState& colliderState() const { return body_; }
  VkBuffer getColliderSDFBuffer() const { return hasCollider() ? attrBuf_.getBuffer("colliderSDF") : VK_NULL_HANDLE; }
  bool hasCollider() const { return hasCollider_; }

  // ── 複数 Emitter (連続的な density/temperature/fuel/velocity 注入) ──────
  void addEmitter(std::shared_ptr<Emitter> emitter);
  void clearEmitters();

  // 風・乱流・旋回などは addForce() で登録する。浮力は init() で登録済み (向きと係数は buoyancyForce() を直接変える)。
  // setForces()/clearForces() で外すと浮力も無くなる。
  const std::shared_ptr<BuoyancyForce>& buoyancyForce() const { return buoyancy_; }

  // ── 読み取り (テスト/ダンプ用)。config.scalars=false のときスカラー場は VK_NULL_HANDLE ──────
  VkBuffer getDensityBuffer() const { return scalarBuffer(densityName_[cur_]); }
  VkBuffer getTemperatureBuffer() const { return scalarBuffer(temperatureName_[cur_]); }
  VkBuffer getFuelBuffer() const { return scalarBuffer(fuelName_[cur_]); }
  VkBuffer getFlameBuffer() const { return scalarBuffer("flame"); }
  VkBuffer getVelocityBuffer() const { return attrBuf_.getBuffer(velName_[cur_]); }
  // 描画・出力用のスカラー場。config.upres=2 のときは 2 倍解像度 (配置は gridRes()*2 の線形順)、それ以外は上の場そのもの。
  // sparseUpres on のとき高解像度場は疎表現 (brick pool) しか無いので、これらは例外を投げる。
  // 密場が要る場合は materializeOutput()、疎表現を直接読む場合は sparseUpresInfo() を使うこと。
  uint32_t outputScale() const { return locked_.upres == 2 ? 2u : 1u; }
  VkBuffer getOutputDensityBuffer() const;
  VkBuffer getOutputTemperatureBuffer() const;
  VkBuffer getOutputFlameBuffer() const;

  // ── 疎 upres (config.sparseUpres) ─────────────────────────────────────
  // brick は高解像度格子で 8^3 セル (粗格子 4^3)。pool の配置は
  // slot*512 + (x&7) + 8*((y&7) + 8*(z&7))。brickMap は brickRes の線形順で
  // 値は slot、未確保は 0xFFFFFFFF。brickList は slot -> brick 添字。
  // 現在の高解像度場 (密度・温度・炎) は pool* の A 側に入っている。
  struct SparseUpresInfo {
    bool enabled = false;
    glm::uvec3 brickRes{0};     // brick 格子の解像度 (= ceil(gridRes()/4))
    uint32_t brickSize = 8;     // 高解像度セル単位
    uint32_t totalBricks = 0;
    uint32_t capacityBricks = 0; // 確保した slot 数
    VkBuffer brickMap = VK_NULL_HANDLE;
    VkBuffer brickList = VK_NULL_HANDLE;
    VkBuffer stats = VK_NULL_HANDLE; // uint32 x12: needed, active, overflow, prevActive, freeSlots, capacity, total, 使用中 slot の上端, indirect 引数 x3, 0
    VkBuffer poolDensity = VK_NULL_HANDLE, poolTemperature = VK_NULL_HANDLE, poolFlame = VK_NULL_HANDLE;
    uint64_t allocatedBytes = 0;       // 疎表現の実確保量 (pool 6 本 + map/list/scan 等)
    uint64_t materializeBytes = 0;     // materializeOutput() の密バッファ確保量 (未確保なら 0)
  };
  SparseUpresInfo sparseUpresInfo() const;
  struct SparseUpresStats {
    uint32_t neededBricks = 0;   // 直近の upres で必要だった brick 数
    uint32_t activeBricks = 0;   // 実際に確保された brick 数
    uint32_t overflowBricks = 0; // 容量超過で落とした brick 数 (0 でなければ結果は密と異なる)
  };
  // GPU から stats を同期読み戻しする。step() を submit して完了を待った後に呼ぶこと。
  SparseUpresStats sparseUpresStats() const;
  struct OutputBuffers {
    VkBuffer density = VK_NULL_HANDLE, temperature = VK_NULL_HANDLE, flame = VK_NULL_HANDLE;
  };
  // 高解像度場を密バッファ (gridRes()*2 の線形順、欠落 brick は 0) へ展開する dispatch を積む。
  // sparse off では従来の密場そのものを返し dispatch は積まない。
  // sparse on では密バッファを初回に遅延確保して保持する (192 B/cell ぶん増えるので、
  // メモリ削減が目的の場合は疎表現を直接読むこと)。cmd の submit 完了後に読める。
  OutputBuffers materializeOutput(VkCommandBuffer cmd);
  // 圧力・発散 (色優先レイアウト: shaders/pyro/pyro_common.glsl の pyroRBIndex。テスト・デバッグ用)
  VkBuffer getPressureBuffer() const { return attrBuf_.getBuffer("pres"); }
  VkBuffer getDivergenceBuffer() const { return attrBuf_.getBuffer("div"); }

  // ── ボクセルダンプ (.pvox) ───────────────────────────────────────────────
  // density/temperature/fuel/flame/velocity/sdf を GPU→CPU readback し、線形
  // (x + y*nx + z*nx*ny) に並べ替えてから独自バイナリ形式で書き出す。
  // sdf チャンネルは障害物未設定時、全セル背景値 (1e6, 障害物なし) で埋める。
  void dumpFrame(const std::string& path, float simTime) const;

  VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
  VkDescriptorSet descriptorSet             = VK_NULL_HANDLE;

protected:
  ComputePipeline& forceTargetPipeline() override { return kForces_; }
  const char* forceShaderName() const override { return "pyro/pyro_forces.comp"; }

private:
  struct MGLevel {
    glm::uvec3 res;
    uint32_t offset;
  };

  // ダブルバッファ (A/B): cur_ が現在値、1-cur_ が移流の書き込み先。MacCormack は作業用 C と入れ替えるので添字と名前を配列で持つ
  uint32_t velIdx_[2] = {}, densityIdx_[2] = {}, temperatureIdx_[2] = {}, fuelIdx_[2] = {};
  uint32_t velC_ = 0, densityC_ = 0, temperatureC_ = 0, fuelC_ = 0;
  const char* velName_[2]         = {"velA", "velB"};
  const char* densityName_[2]     = {"densA", "densB"};
  const char* temperatureName_[2] = {"tempA", "tempB"};
  const char* fuelName_[2]        = {"fuelA", "fuelB"};
  const char *velCName_ = "velC", *densityCName_ = "densC", *temperatureCName_ = "tempC", *fuelCName_ = "fuelC";
  int cur_ = 0;

  uint32_t flameIdx_ = 0, pressureIdx_ = 0, divergenceIdx_ = 0, curlIdx_ = 0, expIdx_ = 0, noiseIdx_ = 0;
  uint32_t mgPIdx_ = 0, mgRhsIdx_ = 0, mgSolidIdx_ = 0;
  uint32_t hiDens_[2] = {}, hiTemp_[2] = {}, hiFlame_[2] = {}, lowD_ = 0, lowT_ = 0, lowF_ = 0, upresMask_ = 0;
  // 疎 upres: brickMap は 2 面 (前回 A の配置 / 今回確保する配置) を交互に使う。
  // 保持される brick は slot が変わらないので A のコピーは要らない。
  uint32_t hiBrickMap_[2] = {}, hiBrickList_ = 0, hiBrickNeeded_ = 0, hiBrickScan_ = 0;
  uint32_t hiBrickFreeScan_ = 0, hiBrickFreeList_ = 0, hiBrickStats_ = 0, hiBrickBlockSums_ = 0;
  uint32_t hiDense_[3] = {}; // materializeOutput() の遅延確保 (密度・温度・炎)
  glm::uvec3 brickRes_{0};
  uint32_t brickCount_ = 0, brickCapacity_ = 0, blockSumsCount_ = 0;
  int hiMapPrev_ = 0; // hiBrickMap_ のうち現在の A の配置を持つ側
  std::vector<MGLevel> mgLevels_; // [0] は fine (offset 未使用)

  // 障害物
  uint32_t colliderSDFIdx_ = 0, rotSdfIdx_ = 0, rotResPacked_ = 0, solidMaskIdx_ = 0;
  float rotCell_ = 0.0f;
  glm::vec3 rotMin_{0.0f};
  bool hasCollider_ = false, moving_ = false, solidDirty_ = false;
  RigidBodyState body_;
  bool bodyAutoAdvance_ = false;

  std::vector<std::shared_ptr<Emitter>> emitters_;
  std::vector<int> emitterStepsDone_;
  std::shared_ptr<BuoyancyForce> buoyancy_;

  PyroConfig locked_; // init() 時点の config (バッファを決める項目は変えられない)
  std::string shaderDir_;
  std::map<std::string, ComputePipeline> pipelines_; // キー = ソース名 + define
  ComputePipeline kForces_;                          // Force から生成 (EngineBase が作り直す)
  float time_     = 0.0f;
  float upresDt_  = 0.0f; // まだ高解像度場に反映していない時間
  int upresCount_ = 0;

  VkBuffer scalarBuffer(const char* name) const { return locked_.scalars ? attrBuf_.getBuffer(name) : VK_NULL_HANDLE; }
  void checkConfig() const;
  void updateForceDefines();
  ComputePipeline& pipeline(const char* source, const ShaderDefines& defines = {});
  ShaderDefines solidDefines() const; // COLLIDER / MOVING_COLLIDER
  void subStep(VkCommandBuffer cmd, float dt);
  void emit(VkCommandBuffer cmd, const detail::PyroSimPC& pc, float dt);
  void coarsenSolid(VkCommandBuffer cmd);
  void solvePressure(VkCommandBuffer cmd, const detail::PyroSimPC& pc);
  void post(VkCommandBuffer cmd, const detail::PyroSimPC& pc);
  void upres(VkCommandBuffer cmd, float dt);
  void allocateSparseBricks(VkCommandBuffer cmd); // hiMask から brick を決定的に確保する
  void dispatchScan(VkCommandBuffer cmd, uint32_t bufIdx, uint32_t n, const char* label); // inclusive prefix sum
  detail::PyroSimPC buildPC(float dt) const;
  void dispatch(VkCommandBuffer cmd, ComputePipeline& k, const void* pc, uint32_t pcSize, glm::uvec3 groups, const char* label,
                VkBuffer indirect = VK_NULL_HANDLE, VkDeviceSize indirectOffset = 0);
  void dispatchGrid(VkCommandBuffer cmd, ComputePipeline& k, const detail::PyroSimPC& pc, const char* label);
  void dispatchGrid3D(VkCommandBuffer cmd, ComputePipeline& k, const void* pc, uint32_t pcSize, const char* label); // local (32,2,4) の 3D dispatch 用
  // step() 内の冗長 bind 省略用 (step() の先頭でリセットする。全 pipeline が同じ bindless layout)
  ComputePipeline* lastPipeline_ = nullptr;
  bool descBound_                = false;
  void computeBarrier(VkCommandBuffer cmd);
  // 近傍セルを読む in-place パス (combustion の mixing / post の radEscape) 用に、
  // 現在の場を反対側バッファ (次の移流で上書きされる側) へコピーしてスナップショットを作る。
  // 同一 dispatch 内で他スレッドが書いた近傍値を読む競合 (実行ごとに結果が変わる) を避けるため。
  void copySnapshot(VkCommandBuffer cmd, const char* srcName, const char* dstName);

  // ステージングバッファ経由の GPU→CPU 同期読み戻し (dumpFrame 専用)
  void readBufferToCPU(VkBuffer src, void* dst, size_t bytes) const;

#ifdef NEBULA_GPU_PROFILING
  // プロファイリング用
  VkQueryPool profPool_ = VK_NULL_HANDLE;
  bool profEnabled_     = false;
  double profTsPeriodNs_ = 1.0;
  static constexpr uint32_t kProfMaxQueries = 8192; // multigrid の粗レベル反復まで含めると 1 step で数百 dispatch になる
  std::vector<std::string> profLabels_;
  uint32_t profQueryIndex_ = 0;
#endif
};

} // namespace nebula
