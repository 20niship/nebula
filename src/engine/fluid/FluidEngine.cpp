#include <glm/gtc/packing.hpp>
#include "engine/fluid/FluidEngine.h"
#include "engine/fluid/BoundaryParticles.h"
#include "core/Profiling.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <cstdlib>
#include <glm/glm.hpp>
#include <random>
#include <stdexcept>
#include <vector>

namespace nebula {

// ── バリアヘルパー ───────────────────────────────────────────────────────────

void FluidEngine::computeBarrier(VkCommandBuffer cmd) {
  VkMemoryBarrier b{};
  b.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
}


// ── 初期化 ────────────────────────────────────────────────────────────────────

void FluidEngine::init(VkDevice device, VmaAllocator allocator, VkDescriptorPool descriptorPool, VkCommandPool cmdPool, VkQueue queue, const std::string& shaderDir, const FluidConfig& cfg) {
  cfg_ = cfg;

  // h/d 比に対応した静止密度を自動設定（呼び出し側で上書き可能）
  // rho0 = cfg_.computeRestDensity();

  // pc_ の既定値 (呼び出し側は init() 後に pc_.xxx を直接上書きすればよい)
  pc_.cfmEpsilon       = 3000.0f; // CFM 緩和 ε (式11)。元のハードコード値
  pc_.scorrK           = 0.001f;  // 人工圧力 k (式13; 0=無効)
  pc_.vorticityEpsilon = 0.1f;    // 渦度閉じ込め ε (式16)
  pc_.linearDamping    = 0.02f;   // 速度減衰 [1/s]。元のハードコード値
  pc_.smokeDamping     = 0.5f;    // 煙の速度減衰係数 [1/s] (typeFlag==4)
  pc_.restitution      = 0.1f;    // ※PBF流体では未使用（衝突は位置投影のみ）
  pc_.friction         = 0.05f;   // ※PBF流体では未使用

  if(cfg_.maxNeighbors == 0 || cfg_.maxNeighbors > 255) throw std::invalid_argument("FluidConfig::maxNeighbors must be in 1..255");
  initEngineBase(device, allocator, descriptorPool, cmdPool, queue);

  const uint32_t N_GROUPS = (cfg_.totalCells() + 255u) / 256u;

  fluidCapacity_          = cfg_.initialCapacityHint > 0 ? cfg_.initialCapacityHint : cfg_.fluidCount();
  const uint32_t totalCap = totalBufferCapacity();

  const VkDeviceSize vec4ElemSize    = cfg_.halfVec4 ? sizeof(uint32_t) * 2 : sizeof(glm::vec4);
  const VkDeviceSize vec4ElemSizeVel = (cfg_.halfVec4 || cfg_.halfVec4Vel) ? sizeof(uint32_t) * 2 : sizeof(glm::vec4);
  pc_.posIdx      = attrBuf_.addAttribute("P", vec4ElemSize, totalCap);       // P.w = invMass
  pc_.velIdx      = attrBuf_.addAttribute("v", vec4ElemSizeVel, totalCap);    // v.w = life
  pc_.predPIdx    = attrBuf_.addAttribute("predP", vec4ElemSize, totalCap);
  pc_.invMassIdx  = pc_.posIdx; // task2: invMassはP.wに統合。既存シェーダーのpc.invMassIdx参照を維持
  pc_.typeFlagIdx = attrBuf_.addAttribute("typeFlag", sizeof(uint32_t), totalCap);
  pc_.cellCountIdx  = attrBuf_.addAttribute("cellCnt", sizeof(uint32_t), cfg_.totalCells());
  pc_.cellOffsetIdx = attrBuf_.addAttribute("cellOff", sizeof(uint32_t), cfg_.totalCells() + N_GROUPS);
  pc_.sortedIdxIdx  = attrBuf_.addAttribute("sorted", sizeof(uint32_t), totalCap);
  pc_.densityIdx    = attrBuf_.addAttribute("density", sizeof(float), totalCap);
  pc_.lambdaPbfIdx  = attrBuf_.addAttribute("lambdaPbf", sizeof(float), totalCap);
  pc_.omegaIdx      = attrBuf_.addAttribute("omega", vec4ElemSizeVel, totalCap);
  pc_.nbrListIdx    = attrBuf_.addAttribute("nbrList", sizeof(uint32_t) * cfg_.maxNeighbors, totalCap); // issue #87 perf実験
  pc_.predPSortedIdx     = attrBuf_.addAttribute("predPSorted", vec4ElemSize, totalCap); // issue #87 perf実験
  pc_.predPNeighborIdx  = attrBuf_.addAttribute("predPSortedOut", vec4ElemSize, totalCap); // delta_p 近傍読み競合対策のダブルバッファ反対側
  pc_.densitySortedIdx   = attrBuf_.addAttribute("densitySorted", sizeof(float), totalCap);
  pc_.lambdaPbfSortedIdx = attrBuf_.addAttribute("lambdaPbfSorted", sizeof(float), totalCap);
  pc_.invSortedIdxIdx    = attrBuf_.addAttribute("invSortedIdx", sizeof(uint32_t), totalCap);
  pc_.posSortedIdx = attrBuf_.addAttribute("posSorted", vec4ElemSize, totalCap); // issue #87 perf実験 続き
  pc_.velSortedIdx = attrBuf_.addAttribute("velSorted", vec4ElemSizeVel, totalCap);
  // lifeIdx_廃止: lifeはv.wに格納 (task2)
  emitterIdxIdx_  = attrBuf_.addAttribute("emitterIdx", sizeof(uint32_t), totalCap);
  pc_.absorberBufIdx = attrBuf_.addAttribute("absorbers", sizeof(float), MAX_ABSORBERS * 8u);

  // foamParams は maxDiffuseParticles==0 でも常に確保し setFoamParams() を常時安全に呼べるようにする
  pc_.foamParamsIdx = attrBuf_.addAttribute("foamParams", sizeof(float), sizeof(FoamParams) / sizeof(float));
  if(cfg_.maxDiffuseParticles > 0) {
    pc_.foamPosIdx  = attrBuf_.addAttribute("foamPos", vec4ElemSize, cfg_.maxDiffuseParticles);    // foamPos.w=残り寿命(既存)
    pc_.foamVelIdx  = attrBuf_.addAttribute("foamVel", vec4ElemSize, cfg_.maxDiffuseParticles);    // foamVel.w=初期寿命(既存)
    pc_.foamKindIdx = attrBuf_.addAttribute("foamKind", sizeof(uint32_t), cfg_.maxDiffuseParticles + 1u); // 末尾1要素=生成カーソル

    // 全スロットを 死(kind=0) + 生成カーソル=0 で zero-init する。
    std::vector<uint32_t> zeroKind(cfg_.maxDiffuseParticles + 1u, 0u);
    attrBuf_.upload("foamKind", zeroKind.data(), sizeof(uint32_t) * zeroKind.size(), cmdPool, queue);
  }

  // 未使用スロットは typeFlag=6 (TYPE_FLAG_UNUSED) で初期化。0 は XPBD の「砂」に予約済みのため使用不可。
  if(cfg_.max_boundary > 0) {
    std::vector<glm::vec4> zeroVec(cfg_.max_boundary, glm::vec4(0.0f));
    std::vector<uint32_t> zeroFlags(cfg_.max_boundary, 6u);
    attrBuf_.uploadVec4("P", zeroVec.data(), cfg_.max_boundary, cmdPool, queue, cfg_.halfVec4);
    attrBuf_.uploadVec4("predP", zeroVec.data(), cfg_.max_boundary, cmdPool, queue, cfg_.halfVec4);
    attrBuf_.upload("typeFlag", zeroFlags.data(), sizeof(uint32_t) * cfg_.max_boundary, cmdPool, queue);
  }

  nFluid_ = 0;
  emitters_.clear();
  emitterStepsDone_.clear();

  // forceTargetPipeline(predict_sdf)へのdefine注入。initForces()より前に設定必須。
  if(cfg_.halfVec4) {
    extraForceDefines_ = {{"HALF_VEC4", "1"}, {"HALF_VEC4_V", "1"}};
  } else if(cfg_.halfVec4Vel) {
    extraForceDefines_ = {{"HALF_VEC4_V", "1"}};
  } else {
    extraForceDefines_.clear();
  }
  // predict_sdf.comp の速度制限マクロ (コライダー存在時のみ効く)
  extraForceDefines_.emplace_back("LIMIT_VEL", cfg_.limitVel ? "1" : "0");
  extraForceDefines_.emplace_back("LIMIT_VEL_CFL", std::to_string(cfg_.limitVelCfl));

  initForces();

  // Morton 定数はドメインごとに異なるため静的 SPV に焼けず、実行時コンパイルで #define 注入する。
  const detail::AdaptiveMortonParams morton = detail::computeAdaptiveMortonParams(cfg_.gridRes());
  std::vector<std::pair<std::string, std::string>> mortonDefines = {
      {"ADAPTIVE_MASK", std::to_string(morton.mask) + "u"},
      {"ADAPTIVE_COMMON_BITS", std::to_string(morton.commonBits) + "u"},
      {"ADAPTIVE_SHIFT_X", std::to_string(morton.shiftX) + "u"},
      {"ADAPTIVE_SHIFT_Y", std::to_string(morton.shiftY) + "u"},
      {"ADAPTIVE_SHIFT_Z", std::to_string(morton.shiftZ) + "u"},
  };
  if(cfg_.halfVec4) {
    mortonDefines.emplace_back("HALF_VEC4", "1");
    mortonDefines.emplace_back("HALF_VEC4_V", "1");
  } else if(cfg_.halfVec4Vel) {
    mortonDefines.emplace_back("HALF_VEC4_V", "1");
  }
  mortonDefines.emplace_back("MAX_NBR", std::to_string(cfg_.maxNeighbors) + "u"); // issue #87 perf実験
  // ソート済みバッファ共有shaderをFluidEngine以外(PBFHarness等)が呼ぶとbindless index 0を破壊するため、FluidEngineのみ注入
  mortonDefines.emplace_back("NBR_SORTED_BUFFERS", "1");
  mortonDefines.emplace_back("NBR_WG", std::to_string(kScanWG));
  auto loadAdaptive = [&](ComputePipeline& k, const std::string& name) {
    k.init(device, attrBuf_.descriptorSetLayout, shaderDir + "/" + name + ".spv", mortonDefines);
  };
  // sdf_collision_velocity/absorb/lifetime もハーフフロート対応のため loadAdaptive 経由でコンパイル
  loadAdaptive(kSdfVelocity_, "pbd/sdf_collision_velocity.comp"); // issue #66: kSdfCollision_+kUpdateVelocity_ 統合
  loadAdaptive(kAbsorb_, "fluid/fluid_absorb.comp");
  loadAdaptive(kLifetime_, "fluid/fluid_lifetime.comp");
  loadAdaptive(kHashCount_, "pbd/hash_count.comp");
  loadAdaptive(kHashSort_, "pbd/hash_sort.comp");
  loadAdaptive(kPbfDensity_, "fluid/pbf_density.comp");
  loadAdaptive(kPbfDensityCached_, "fluid/pbf_density_cached.comp");
  loadAdaptive(kPbfDeltaP_, "fluid/pbf_delta_p.comp");
  loadAdaptive(kPbfViscosity_, "fluid/pbf_viscosity.comp");
  loadAdaptive(kVorticityOmega_, "fluid/pbf_vorticity_omega.comp");
  loadAdaptive(kVorticityForce_, "fluid/pbf_vorticity_force.comp");
  loadAdaptive(kFoamGenerate_, "fluid/pbf_foam_generate.comp");
  loadAdaptive(kFoamAdvect_, "fluid/pbf_foam_advect.comp");

  auto load = [&](ComputePipeline& k, const char* name) { k.init(device, attrBuf_.descriptorSetLayout, shaderDir + "/" + name + ".spv"); };
  load(kHashScanLocal_, "pbd/hash_scan_local.comp");
  load(kHashScanGlobal_, "pbd/hash_scan_global.comp");
  load(kHashAddBase_, "pbd/hash_add_base.comp");
  load(kZeroCells_, "pbd/zero_cells.comp");

  descriptorSetLayout = attrBuf_.descriptorSetLayout;
  descriptorSet       = attrBuf_.descriptorSet;
}

VkBuffer FluidEngine::getPositionBuffer() const { return attrBuf_.getBuffer("P"); }
VkBuffer FluidEngine::getFoamPositionBuffer() const { return attrBuf_.getBuffer("foamPos"); }
VkBuffer FluidEngine::getFoamVelocityBuffer() const { return attrBuf_.getBuffer("foamVel"); }
VkBuffer FluidEngine::getFoamKindBuffer() const { return attrBuf_.getBuffer("foamKind"); }
VkBuffer FluidEngine::getTypeFlagBuffer() const { return attrBuf_.getBuffer("typeFlag"); }
VkBuffer FluidEngine::getLifeBuffer() const { return attrBuf_.getBuffer("v"); } // task2: life は v.w に統合
VkBuffer FluidEngine::getEmitterIndexBuffer() const { return attrBuf_.getBuffer("emitterIdx"); }

// ── 境界粒子ロード ────────────────────────────────────────────────────────────

void FluidEngine::loadBoundary(const std::string& objPath, float spacing, float scale, glm::vec3 offset, bool yup_to_zup) {
  BoundaryMesh mesh = generate_particles_from_mesh_surface(objPath, spacing, scale, offset, yup_to_zup);

  if(mesh.particles.empty()) return;

  uint32_t n = static_cast<uint32_t>(std::min(mesh.particles.size(), size_t(cfg_.max_boundary)));

  std::vector<glm::vec4> ptsFixed(mesh.particles.begin(), mesh.particles.begin() + n);
  for(auto& p : ptsFixed) p.w = 0.0f;
  attrBuf_.uploadVec4("P", ptsFixed.data(), n, cmdPool_, queue_, cfg_.halfVec4);
  attrBuf_.uploadVec4("predP", ptsFixed.data(), n, cmdPool_, queue_, cfg_.halfVec4);

  std::vector<glm::vec4> zeroVel(n, glm::vec4(0.0f, 0.0f, 0.0f, -1.0f));
  attrBuf_.uploadVec4("v", zeroVel.data(), n, cmdPool_, queue_, cfg_.halfVec4 || cfg_.halfVec4Vel);

  std::vector<uint32_t> flags(n, 3u);
  attrBuf_.upload("typeFlag", flags.data(), sizeof(uint32_t) * n, cmdPool_, queue_);

  releaseBoundarySlots_(n, nBoundary);
  nBoundary         = n;
  boundaryTriVerts_ = std::move(mesh.triVerts);
}

void FluidEngine::loadBoundaryParticles(const std::vector<glm::vec4>& pts) {
  if(pts.empty()) return;

  uint32_t n = static_cast<uint32_t>(std::min(pts.size(), size_t(cfg_.max_boundary)));

  std::vector<glm::vec4> ptsFixed(pts.begin(), pts.begin() + n);
  for(auto& p : ptsFixed) p.w = 0.0f;
  attrBuf_.uploadVec4("P", ptsFixed.data(), n, cmdPool_, queue_, cfg_.halfVec4);
  attrBuf_.uploadVec4("predP", ptsFixed.data(), n, cmdPool_, queue_, cfg_.halfVec4);

  std::vector<glm::vec4> zeroVel(n, glm::vec4(0.0f, 0.0f, 0.0f, -1.0f));
  attrBuf_.uploadVec4("v", zeroVel.data(), n, cmdPool_, queue_, cfg_.halfVec4 || cfg_.halfVec4Vel);

  std::vector<uint32_t> flags(n, 3u);
  attrBuf_.upload("typeFlag", flags.data(), sizeof(uint32_t) * n, cmdPool_, queue_);

  releaseBoundarySlots_(n, nBoundary);
  nBoundary = n;
}

void FluidEngine::clearBoundary() {
  releaseBoundarySlots_(0, nBoundary);
  nBoundary = 0;
  boundaryTriVerts_.clear();
}

void FluidEngine::releaseBoundarySlots_(uint32_t first, uint32_t last) {
  if(last <= first || device_ == VK_NULL_HANDLE) return;
  const std::vector<uint32_t> unused(last - first, 6u); // TYPE_FLAG_UNUSED
  attrBuf_.uploadAt("typeFlag", unused.data(), unused.size() * sizeof(uint32_t), VkDeviceSize(first) * sizeof(uint32_t), cmdPool_, queue_);
}

// ── 吸収ポート登録 ────────────────────────────────────────────────────────────

void FluidEngine::setAbsorbers(const std::vector<AbsorberDesc>& absorbers) {
  uint32_t n      = static_cast<uint32_t>(std::min(absorbers.size(), size_t(MAX_ABSORBERS)));
  pc_.absorberCount = n;
  if(n == 0) return;
  static_assert(sizeof(AbsorberDesc) == 8 * sizeof(float), "AbsorberDesc must be 8 floats");
  attrBuf_.upload("absorbers", absorbers.data(), n * sizeof(AbsorberDesc), cmdPool_, queue_);
}

// ── 泡パラメータ登録 (issue #47) ───────────────────────────────────────────────

void FluidEngine::setFoamParams(const FoamParams& params) {
  static_assert(sizeof(FoamParams) == 18 * sizeof(float), "FoamParams must be 18 floats");
  attrBuf_.upload("foamParams", &params, sizeof(FoamParams), cmdPool_, queue_);
}

void FluidEngine::debugSetFoamSlot(uint32_t slot, glm::vec4 pos, glm::vec4 vel, uint32_t kind) {
  attrBuf_.uploadVec4At("foamPos", pos, slot, cmdPool_, queue_, cfg_.halfVec4);
  attrBuf_.uploadVec4At("foamVel", vel, slot, cmdPool_, queue_, cfg_.halfVec4);
  attrBuf_.uploadAt("foamKind", &kind, sizeof(uint32_t), slot * sizeof(uint32_t), cmdPool_, queue_);
}

// ── Emitter 管理 ─────────────────────────────────────────────────────────────

void FluidEngine::addEmitter(std::shared_ptr<Emitter> emitter) {
  emitters_.push_back(std::move(emitter));
  emitterStepsDone_.push_back(0);
}

void FluidEngine::clearEmitters() {
  emitters_.clear();
  emitterStepsDone_.clear();
}

void FluidEngine::emitFromEmitters(float dt) {
  // 寿命付きEmitterが1つでもあればlifetimeパスを有効化(毎フレーム再計算しUIでの実行時変更にも追従)。
  lifetimeEnabled_ = std::any_of(emitters_.begin(), emitters_.end(), [](const auto& e) { return e && e->lifetime > 0.0f; });

  reclaimDeadSlots_(); // 寿命切れスロットを空きへ回収し、以降の放出で再利用する
  for(size_t i = 0; i < emitters_.size(); ++i) {
    Emitter& emitter = *emitters_[i];
    int& done        = emitterStepsDone_[i];

    bool shouldEmit = false;
    if(emitter.step_count == -1)
      shouldEmit = (done == 0);
    else if(emitter.step_count == 0)
      shouldEmit = true;
    else
      shouldEmit = (done < emitter.step_count);

    if(!shouldEmit) continue;

    int nNew = emitter.particles_per_step;
    if(nNew <= 0) {
      done++;
      continue;
    }

    // 空きスロット(freeSlots_)で足りない分だけ末尾を伸ばす。先に必要容量を確保し batch 中の再確保を避ける。
    const uint32_t appendNeed = (uint32_t)nNew > freeSlots_.size() ? (uint32_t)nNew - (uint32_t)freeSlots_.size() : 0u;
    if(nFluid_ + appendNeed > fluidCapacity_) growFluidCapacity(nFluid_ + appendNeed);
    if(slotDeath_.size() < fluidCapacity_) {
      slotDeath_.resize(fluidCapacity_, std::numeric_limits<float>::infinity());
      slotAlive_.resize(fluidCapacity_, 0u);
    }

    // 宛先スロットを確保(空きを優先し、無ければ末尾に追記)。連続runにまとまるようソートする。
    std::vector<uint32_t> dst;
    dst.reserve(nNew);
    for(int j = 0; j < nNew; ++j) {
      if(!freeSlots_.empty()) {
        dst.push_back(freeSlots_.back());
        freeSlots_.pop_back();
      } else {
        dst.push_back(nFluid_++);
      }
    }
    std::sort(dst.begin(), dst.end());

    std::vector<glm::vec4> pos(nNew), vel(nNew);
    std::vector<uint32_t> flags(nNew, emitter.particleType);
    std::vector<uint32_t> eidx(nNew, (uint32_t)i);
    std::vector<uint32_t> absIdx(nNew);
    std::vector<float> life(nNew);
    for(int j = 0; j < nNew; ++j) {
      const glm::vec3 sp = emitter.sample(emitterRng_);
      life[j]            = emitter.sample_lifetime(emitterRng_); // <0=無限
      pos[j]             = glm::vec4(sp, 1.0f);                 // P.w=invMass=1(流体)
      vel[j]             = glm::vec4(emitter.sample_velocity(sp, emitterRng_), life[j]); // v.w=life (task2)
      absIdx[j]          = cfg_.max_boundary + dst[j];
    }

    attrBuf_.beginBatch(); // 5 本の転送を 1 回の submit・1 回の待機にまとめる
    attrBuf_.uploadVec4Scattered("P", pos, absIdx, cmdPool_, queue_, cfg_.halfVec4);
    attrBuf_.uploadVec4Scattered("predP", pos, absIdx, cmdPool_, queue_, cfg_.halfVec4);
    attrBuf_.uploadVec4Scattered("v", vel, absIdx, cmdPool_, queue_, cfg_.halfVec4 || cfg_.halfVec4Vel);
    attrBuf_.uploadScattered("typeFlag", flags.data(), sizeof(uint32_t), absIdx, cmdPool_, queue_);
    attrBuf_.uploadScattered("emitterIdx", eidx.data(), sizeof(uint32_t), absIdx, cmdPool_, queue_);
    attrBuf_.endBatch(cmdPool_, queue_);

    for(int j = 0; j < nNew; ++j) {
      const uint32_t s = dst[j];
      slotDeath_[s]    = life[j] < 0.0f ? std::numeric_limits<float>::infinity() : simTime_ + life[j];
      slotAlive_[s]    = 1u;
    }
    done++;

    // エミッタ中心を移動
    emitter.center += emitter.center_vel * dt;
  }
  simTime_ += dt;
}

// simTime_ 時点で寿命切れ(GPUで既に墓場送り済み)のスロットを空きへ回収する。slotAlive_=0で二重回収を防ぐ。
void FluidEngine::reclaimDeadSlots_() {
  const uint32_t n = std::min<uint32_t>(nFluid_, (uint32_t)slotAlive_.size());
  for(uint32_t i = 0; i < n; ++i) {
    if(slotAlive_[i] != 0u && slotDeath_[i] <= simTime_) {
      slotAlive_[i] = 0u;
      freeSlots_.push_back(i);
    }
  }
}

// ── 流体パーティクル容量の動的拡張 (Issue #13) ───────────────────────────────────

void FluidEngine::growFluidCapacity(uint32_t minRequired) {
  if(minRequired <= fluidCapacity_) return;
  fluidCapacity_ = std::max(minRequired, uint32_t(fluidCapacity_ * 3 / 2)); // 50%増しの余裕を持たせる

  uint32_t newTotal = totalBufferCapacity();
  // task2: "invMass" と "life" バッファは廃止 (P.w と v.w に統合済み)
  for(const char* name : {"P", "predP", "v"}) attrBuf_.resizeAttribute(name, newTotal, cmdPool_, queue_);
  attrBuf_.resizeAttribute("typeFlag", newTotal, cmdPool_, queue_);
  attrBuf_.resizeAttribute("sorted", newTotal, cmdPool_, queue_);
  attrBuf_.resizeAttribute("density", newTotal, cmdPool_, queue_);
  attrBuf_.resizeAttribute("lambdaPbf", newTotal, cmdPool_, queue_);
  attrBuf_.resizeAttribute("omega", newTotal, cmdPool_, queue_);
  attrBuf_.resizeAttribute("emitterIdx", newTotal, cmdPool_, queue_);
  attrBuf_.resizeAttribute("nbrList", newTotal, cmdPool_, queue_);
  attrBuf_.resizeAttribute("predPSorted", newTotal, cmdPool_, queue_);
  attrBuf_.resizeAttribute("predPSortedOut", newTotal, cmdPool_, queue_);
  attrBuf_.resizeAttribute("densitySorted", newTotal, cmdPool_, queue_);
  attrBuf_.resizeAttribute("lambdaPbfSorted", newTotal, cmdPool_, queue_);
  attrBuf_.resizeAttribute("invSortedIdx", newTotal, cmdPool_, queue_);
  attrBuf_.resizeAttribute("posSorted", newTotal, cmdPool_, queue_);
  attrBuf_.resizeAttribute("velSorted", newTotal, cmdPool_, queue_);
  slotDeath_.resize(fluidCapacity_, std::numeric_limits<float>::infinity());
  slotAlive_.resize(fluidCapacity_, 0u);
}

// ── 粒子リセット ─────────────────────────────────────────────────────────────

void FluidEngine::resetParticles() {
  if(device_ == VK_NULL_HANDLE) return;
  vkDeviceWaitIdle(device_);
  nFluid_ = 0;
  std::fill(emitterStepsDone_.begin(), emitterStepsDone_.end(), 0);
  emitterRng_.seed(12345);
  // スロット再利用状態もリセット(死亡予定/空き/累積時刻をクリア)。
  simTime_ = 0.0f;
  freeSlots_.clear();
  std::fill(slotAlive_.begin(), slotAlive_.end(), 0u);
  std::fill(slotDeath_.begin(), slotDeath_.end(), std::numeric_limits<float>::infinity());
}

// ── クリーンアップ ───────────────────────────────────────────────────────────

void FluidEngine::cleanup() {
  if(tsPool_ != VK_NULL_HANDLE) vkDestroyQueryPool(device_, tsPool_, nullptr), tsPool_ = VK_NULL_HANDLE;
  cleanupKinematicBoundaryStaging();
  kPredictSdf_.cleanup();
  kSdfVelocity_.cleanup();
  kHashCount_.cleanup();
  kHashScanLocal_.cleanup();
  kHashScanGlobal_.cleanup();
  kHashAddBase_.cleanup();
  kHashSort_.cleanup();
  kPbfDensity_.cleanup();
  kPbfDensityCached_.cleanup();
  kPbfDeltaP_.cleanup();
  kPbfViscosity_.cleanup();
  kZeroCells_.cleanup();
  kVorticityOmega_.cleanup();
  kVorticityForce_.cleanup();
  kAbsorb_.cleanup();
  kFoamGenerate_.cleanup();
  kFoamAdvect_.cleanup();
  kLifetime_.cleanup();
  cleanupEngineBase();
  nBoundary = nFluid_ = 0;
  boundaryTriVerts_.clear();
  freeSlots_.clear();
  slotAlive_.clear();
  slotDeath_.clear();
  simTime_ = 0.0f;
  device_  = VK_NULL_HANDLE;
}

// ── TC8: kinematic 境界粒子 staging ────────────────────────────────────────────

void FluidEngine::initKinematicBoundaryStaging(uint32_t maxBoundaryCount) {
  if(maxBoundaryCount == 0) return;
  kinStagingMaxCount_ = maxBoundaryCount;

  VkBufferCreateInfo bufInfo{};
  bufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufInfo.size  = maxBoundaryCount * sizeof(glm::vec4) * 2; // 前半: pos, 後半: vel
  bufInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

  VmaAllocationCreateInfo allocInfo{};
  allocInfo.usage = VMA_MEMORY_USAGE_CPU_TO_GPU;
  allocInfo.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT;

  for(uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; ++i) {
    VmaAllocationInfo info{};
    vmaCreateBuffer(allocator_, &bufInfo, &allocInfo, &kinStagingBuf_[i], &kinStagingAlloc_[i], &info);
    kinStagingMapped_[i] = info.pMappedData;
  }
}

void FluidEngine::recordKinematicBoundaryUpdate(VkCommandBuffer cmd, uint32_t frameIndex, uint32_t boundaryOffset, uint32_t count, const glm::vec4* positions, const glm::vec4* velocities) {
  if(kinStagingMaxCount_ == 0 || count == 0) return;
  uint32_t fi = frameIndex % MAX_CONCURRENT_FRAMES;

  // positions → staging 前半, velocities → staging 後半。halfVec4 / halfVec4Vel のバッファへは packHalf2x16 の 8 byte で詰める
  const bool halfPos       = cfg_.halfVec4;
  const bool halfVel       = cfg_.halfVec4 || cfg_.halfVec4Vel;
  const VkDeviceSize posEl = halfPos ? sizeof(uint32_t) * 2 : sizeof(glm::vec4);
  const VkDeviceSize velEl = halfVel ? sizeof(uint32_t) * 2 : sizeof(glm::vec4);
  char* staging            = static_cast<char*>(kinStagingMapped_[fi]);
  auto pack                = [](char* dst, const glm::vec4* src, uint32_t n, bool half) {
    if(!half) {
      memcpy(dst, src, n * sizeof(glm::vec4));
      return;
    }
    for(uint32_t i = 0; i < n; i++) {
      const uint32_t w[2] = {glm::packHalf2x16(glm::vec2(src[i].x, src[i].y)), glm::packHalf2x16(glm::vec2(src[i].z, src[i].w))};
      memcpy(dst + i * sizeof(w), w, sizeof(w));
    }
  };
  const VkDeviceSize posBytes = count * posEl;
  const VkDeviceSize velBytes = count * velEl;
  pack(staging, positions, count, halfPos);
  pack(staging + posBytes, velocities, count, halfVel);
  vmaFlushAllocation(allocator_, kinStagingAlloc_[fi], 0, posBytes + velBytes);

  // P バッファへコピー
  VkBufferCopy cpPos{};
  cpPos.srcOffset = 0;
  cpPos.dstOffset = boundaryOffset * posEl;
  cpPos.size      = posBytes;
  vkCmdCopyBuffer(cmd, kinStagingBuf_[fi], attrBuf_.getBuffer("P"), 1, &cpPos);

  // predP バッファへコピー（PBF density が predPIdx を読む）
  vkCmdCopyBuffer(cmd, kinStagingBuf_[fi], attrBuf_.getBuffer("predP"), 1, &cpPos);

  // v バッファへコピー（XSPH が velIdx を読む）
  VkBufferCopy cpVel{};
  cpVel.srcOffset = posBytes;
  cpVel.dstOffset = boundaryOffset * velEl;
  cpVel.size      = velBytes;
  vkCmdCopyBuffer(cmd, kinStagingBuf_[fi], attrBuf_.getBuffer("v"), 1, &cpVel);

  // compute シェーダーが読む前に TRANSFER_WRITE → SHADER_READ バリア
  VkMemoryBarrier bar{};
  bar.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &bar, 0, nullptr, 0, nullptr);
}

void FluidEngine::cleanupKinematicBoundaryStaging() {
  if(kinStagingMaxCount_ == 0) return;
  for(uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; ++i) {
    if(kinStagingBuf_[i] != VK_NULL_HANDLE) {
      vmaDestroyBuffer(allocator_, kinStagingBuf_[i], kinStagingAlloc_[i]);
      kinStagingBuf_[i]    = VK_NULL_HANDLE;
      kinStagingMapped_[i] = nullptr;
    }
  }
  kinStagingMaxCount_ = 0;
}

// ── 1フレームのシミュレーション ───────────────────────────────────────────────

void FluidEngine::beginStamps(VkCommandBuffer cmd) {
  tsNames_.clear();
  if(!enableGpuTimestamps) return;
  if(tsPool_ == VK_NULL_HANDLE) {
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType  = VK_QUERY_TYPE_TIMESTAMP;
    qi.queryCount = kTsMax;
    vkCreateQueryPool(device_, &qi, nullptr, &tsPool_);
  }
  vkCmdResetQueryPool(cmd, tsPool_, 0, kTsMax);
  vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, tsPool_, 0);
}

void FluidEngine::stamp(VkCommandBuffer cmd, const char* name) {
  if(!enableGpuTimestamps || tsNames_.size() + 1 >= kTsMax) return;
  tsNames_.push_back(name);
  vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, tsPool_, uint32_t(tsNames_.size()));
}

std::vector<std::pair<std::string, double>> FluidEngine::gpuPassTimesMs() const {
  std::vector<std::pair<std::string, double>> out;
  if(tsPool_ == VK_NULL_HANDLE || tsNames_.empty()) return out;
  std::vector<uint64_t> t(tsNames_.size() + 1);
  vkGetQueryPoolResults(device_, tsPool_, 0, uint32_t(t.size()), t.size() * 8, t.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
  for(size_t i = 0; i < tsNames_.size(); i++) {
    double ms = double(t[i + 1] - t[i]) * gpuTimestampPeriodNs * 1e-6;
    auto it   = std::find_if(out.begin(), out.end(), [&](auto& e) { return e.first == tsNames_[i]; });
    if(it == out.end()) out.emplace_back(tsNames_[i], ms);
    else it->second += ms;
  }
  return out;
}

void FluidEngine::step(VkCommandBuffer cmd, float dt) {
  ZoneScoped;
  FrameMark;
  // emitFromEmitters() はコマンドバッファ記録前に呼ぶこと。バッファ再確保で古いハンドルが残るとクラッシュする。
  if(nFluid_ == 0 && nBoundary == 0) return;

  auto ds = attrBuf_.descriptorSet;

  uploadForces(cmd, dt);
  beginStamps(cmd);

  float subDt     = dt / float(std::max(1, numSubsteps));
  uint32_t totalN = cfg_.max_boundary + nFluid_;

  for(int sub = 0; sub < numSubsteps; ++sub) {
    detail::SimPC& pc = pc_; // バッファindex類はinit()/setAbsorbers()等でpc_に設定済み。ここでは毎substep変わりうる値のみ更新する。
    pc.particleCount     = totalN;
    pc.hashCells         = cfg_.totalCells();
    pc.stretchEdgesIdx   = 0;
    pc.lambdasIdx        = 0;
    pc.dt                = subDt;
    pc.cellSize          = cfg_.cellSize;
    pc.gridRes           = cfg_.gridRes();
    pc.worldMin          = glm::vec3(0.0f);
    pc.worldMax          = cfg_.domainSize;
    pc.particleRadius    = cfg_.cellSize * 0.5f;
    pc.forceBufIdx       = forcesIdx_;
    pc.couplingForceIdx  = 0;
    pc.clothVertexCount  = 0; // 流体では未使用（布頂点数ではない）
    pc.edgeCount         = nBoundary + nFluid_; // ソート順dispatch(density/deltaP/viscosity)用: ハッシュ後の有効スロット総数(境界+流体)
    pc.batchEdgeStart    = 0;
    pc.batchEdgeEnd      = 0;
    pc.stretchCompliance = rho0;
    pc.bendCompliance    = viscosityC;
    pc.forceCount        = (uint32_t)forces_.size();
    pc.fluidStart        = cfg_.max_boundary;
    pc.maxDiffuseParticles = cfg_.maxDiffuseParticles;
    // 残りのPBF/煙パラメータはpc_に直接設定済みの値をそのまま使う(呼び出し側がpc_.xxxを書き換える)。

    // ① Predict + SDF 壁衝突 (1 dispatch; 境界は invMass==0 固定なので nFluid_ のみ)
    {
      ZoneScopedN("PredictSdf");
      kPredictSdf_.dispatch(cmd, ds, pc, nFluid_); stamp(cmd, "PredictSdf");
    }
    // predP と cellCount は書き込み先が異なるためバリア不要 (MoltenVK encoder switch 削減)

    // ② 空間ハッシュ構築 (compute ゼロクリアで blit エンコーダー遷移を排除)
    {
      ZoneScopedN("ZeroCells");
      kZeroCells_.dispatch(cmd, ds, pc, cfg_.totalCells()); stamp(cmd, "ZeroCells");
    }
    computeBarrier(cmd); // kHashCount_ が cellCount を読むため必要

    {
      ZoneScopedN("HashCount");
      kHashCount_.dispatch(cmd, ds, pc, totalN); stamp(cmd, "HashCount");
    }
    computeBarrier(cmd);

    {
      ZoneScopedN("HashScanLocal");
      kHashScanLocal_.dispatch(cmd, ds, pc, cfg_.totalCells()); stamp(cmd, "HashScanLocal");
    }
    computeBarrier(cmd);

    {
      // Pass 2b-1: グループサムの prefix scan（1 workgroup × 1024 threads）
      ZoneScopedN("HashScanGlobal");
      kHashScanGlobal_.dispatchRaw(cmd, ds, &pc, sizeof(detail::SimPC), 1); stamp(cmd, "HashScanGlobal");
    }
    computeBarrier(cmd); // exclusive prefix を書き戻してから kHashAddBase_ が読む

    // Pass 2b-2: ベース加算を 1024 wg × 256 threads で並列化（旧: 1 wg × 1024 threads × 256 sequential writes）
    {
      ZoneScopedN("HashAddBase");
      kHashAddBase_.dispatch(cmd, ds, pc, cfg_.totalCells()); stamp(cmd, "HashAddBase");
    }
    computeBarrier(cmd);

    {
      ZoneScopedN("HashSort");
      kHashSort_.dispatch(cmd, ds, pc, totalN); stamp(cmd, "HashSort");
    }
    computeBarrier(cmd);

    // ④ PBF 不圧縮ソルバー × pbfIterations
    // 近傍走査の dispatch 数。1 次元の上限 (Vulkan の保証値 65535) を超えるぶんは y 方向に積む
    const uint32_t scanGroups = (nBoundary + nFluid_ + kScanWG - 1) / kScanWG;
    const uint32_t scanY      = (scanGroups + 65534u) / 65535u;
    const uint32_t scanX      = scanY == 0u ? 0u : (scanGroups + scanY - 1u) / scanY;
    for(int iter = 0; iter < pbfIterations; ++iter) {
      {
        ZoneScopedN("PbfDensity");
        // 初回のみ27セル走査してnbrListを作り、2回目以降はそのリストを再利用する。dispatchはソート済みスロット順(有効スロット総数)
        (iter == 0 ? kPbfDensity_ : kPbfDensityCached_).dispatchRaw(cmd, ds, &pc, sizeof(detail::SimPC), scanX, scanY); stamp(cmd, iter == 0 ? "PbfDensity" : "PbfDensityCached");
      }
      computeBarrier(cmd);
      {
        ZoneScopedN("PbfDeltaP");
        kPbfDeltaP_.dispatchRaw(cmd, ds, &pc, sizeof(detail::SimPC), scanX, scanY); stamp(cmd, "PbfDeltaP");
      }
      computeBarrier(cmd);
      // delta_p は近傍を predPSortedIdx から読み、自分の補正後位置を predPNeighborIdx へ
      // 書く (in-place 書きだと近傍スレッドの書き込み前/後で結果が実行ごとに変わる)。
      // 次反復の density が補正後位置を読めるよう読み/書きを入れ替える。hash_sort が
      // 両バッファへ初期値を書くため、substep 開始時点でどちらが読み側でもよい。
      std::swap(pc.predPSortedIdx, pc.predPNeighborIdx);
    }

    // ⑤+⑥ SDF 再適用 + 速度更新 (1 dispatch; 境界固定のため nFluid_ のみ)
    {
      ZoneScopedN("SdfVelocity");
      kSdfVelocity_.dispatch(cmd, ds, pc, nFluid_); stamp(cmd, "SdfVelocity");
    }
    computeBarrier(cmd);

    // ⑦ 渦度閉じ込め (式15-16; ON/OFF 切替可能)
    if(vorticityEnabled) {
      {
        ZoneScopedN("VorticityOmega");
        kVorticityOmega_.dispatch(cmd, ds, pc, nFluid_); stamp(cmd, "VorticityOmega");
      }
      computeBarrier(cmd);
      {
        ZoneScopedN("VorticityForce");
        kVorticityForce_.dispatch(cmd, ds, pc, nFluid_); stamp(cmd, "VorticityForce");
      }
      computeBarrier(cmd);
    }

    // ⑧ XSPH 粘性 (1 回のみ; 境界粒子は typeFlag チェックで除外)
    {
      ZoneScopedN("PbfViscosity");
      if(viscosityC > 0.0f) kPbfViscosity_.dispatchRaw(cmd, ds, &pc, sizeof(detail::SimPC), scanX, scanY), stamp(cmd, "PbfViscosity"); // viscosityC==0は無変化なのでパスごと省略
    }

    // ⑨ 吸収パス（pc.absorberCount==0 のとき完全スキップ）
    if(pc.absorberCount > 0) {
      computeBarrier(cmd);
      ZoneScopedN("Absorb");
      kAbsorb_.dispatch(cmd, ds, pc, nFluid_); stamp(cmd, "Absorb");
    }

    // ⑩ 泡 (foamEnabled==false または maxDiffuseParticles==0 のとき完全スキップ)
    if(foamEnabled && cfg_.maxDiffuseParticles > 0) {
      computeBarrier(cmd); // kFoamGenerate_ が直前の viscosity/absorb 更新後の pos/vel/density を読む
      {
        ZoneScopedN("FoamGenerate");
        kFoamGenerate_.dispatch(cmd, ds, pc, nFluid_); stamp(cmd, "FoamGenerate");
      }
      computeBarrier(cmd); // kFoamAdvect_ が kFoamGenerate_ の書き込んだ foam スロットを読む
      ZoneScopedN("FoamAdvect");
      kFoamAdvect_.dispatch(cmd, ds, pc, cfg_.maxDiffuseParticles); stamp(cmd, "FoamAdvect");
    }

    // ⑪ 寿命パス (life は v.w; 寿命切れを墓場送り)
    if(lifetimeEnabled_ && nFluid_ > 0) {
      computeBarrier(cmd);
      ZoneScopedN("Lifetime");
      kLifetime_.dispatch(cmd, ds, pc, nFluid_); stamp(cmd, "Lifetime");
    }

    // 次の substep がある場合のみバリアが必要（次の kPredictSdf_ が vel/pos を読む）
    if(sub < numSubsteps - 1) {
      computeBarrier(cmd);
    }
  }
}

} // namespace nebula
