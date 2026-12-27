#include "engine/mpm/ParticleGridEngine.h"
#include "core/Profiling.h"
#include "engine/fluid/BoundaryParticles.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <glm/glm.hpp>
#include <random>
#include <stdexcept>
#include <vector>

namespace nebula {

void ParticleGridEngine::syncGpuForProfiling(VkCommandBuffer cmd) {
#ifdef NEBULA_TRACY
  vkEndCommandBuffer(cmd);
  VkSubmitInfo si{};
  si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers    = &cmd;
  vkQueueSubmit(queue_, 1, &si, VK_NULL_HANDLE);
  vkQueueWaitIdle(queue_);
  vkResetCommandBuffer(cmd, 0);
  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cmd, &bi);
  boundCmd_ = VK_NULL_HANDLE; // 開き直すとディスクリプタセットと push constant は消える
#else
  (void)cmd;
#endif
}

void ParticleGridEngine::computeBarrier(VkCommandBuffer cmd) {
  VkMemoryBarrier b{};
  b.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
}

void ParticleGridEngine::indirectBarrier(VkCommandBuffer cmd) {
  VkMemoryBarrier b{};
  b.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
}

// activeBox の語 [16..18] (VkDispatchIndirectCommand) でグループ数を決める
// パイプラインのバインド + (変わったときだけ) ディスクリプタセットと push constant。全パイプラインは同じセットレイアウト・push constant 範囲で
// 作ってあるので、互換でありパイプラインを替えてもセットと push constant は保たれる。コマンド数を減らして CPU の記録時間を縮める
// (step() の先頭で cmd を覚え直す。解放した cmd が同じハンドルで返ることがあるので、step() をまたいでは使わない)
void ParticleGridEngine::bindMPM_(VkCommandBuffer cmd, ComputePipeline& k, const detail::MPMSimPC& pc) {
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipeline);
  if(boundCmd_ != cmd) {
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipelineLayout, 0, 1, &attrBuf_.descriptorSet, 0, nullptr);
    boundCmd_  = cmd;
    pcValid_   = false;
  }
  if(!pcValid_ || std::memcmp(&boundPc_, &pc, sizeof(detail::MPMSimPC)) != 0) {
    vkCmdPushConstants(cmd, k.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(detail::MPMSimPC), &pc);
    boundPc_ = pc;
    pcValid_ = true;
  }
}

void ParticleGridEngine::dispatchMPMIndirect(VkCommandBuffer cmd, ComputePipeline& k, const detail::MPMSimPC& pc) {
  bindMPM_(cmd, k, pc);
  vkCmdDispatchIndirect(cmd, activeBoxBuf_, 16 * sizeof(uint32_t));
}

void ParticleGridEngine::dispatchMPM(VkCommandBuffer cmd, ComputePipeline& k, const detail::MPMSimPC& pc, uint32_t count, uint32_t groupSize) {
  bindMPM_(cmd, k, pc);
  uint32_t groups = (count + groupSize - 1u) / groupSize;
  vkCmdDispatch(cmd, groups, 1, 1);
}

void ParticleGridEngine::setFixedPointScale(float scale) {
  if(!std::isfinite(scale) || scale <= 0.0f)
    throw std::invalid_argument("fixed-point scale must be finite and positive");
  if(device_ != VK_NULL_HANDLE)
    throw std::runtime_error("fixed-point scale must be set before init()");
  userDefines_.erase(std::remove_if(userDefines_.begin(), userDefines_.end(), [](const auto& d) { return d.first == "FIXED_POINT_SCALE"; }), userDefines_.end());
  userDefines_.push_back({"FIXED_POINT_SCALE", std::to_string(scale)});
}

MaterialParams ParticleGridEngine::defaultMaterial() const {
  MaterialParams m{};
  m.rho0 = rho0;
  return m;
}

namespace {
ShaderDefines featureDefines(uint32_t f) {
  static const char* names[] = {"MPM_FEAT_TWO_PHASE", "MPM_FEAT_CONCENTRATION", "MPM_FEAT_NACC", "MPM_FEAT_BREAK", "MPM_FEAT_SURFACE_TENSION",
                                "MPM_FEAT_SOFTBAND", "MPM_FEAT_FLUID_DENSITY_ONLY", "MPM_FEAT_MAT_FLIP", "MPM_FEAT_MAT_SETTLE", "MPM_FLUID_J_CLAMP", "MPM_FEAT_G2P_COLLIDER", "MPM_MODEL_ELASTIC", "MPM_MODEL_VON_MISES", "MPM_MODEL_DP", "MPM_MODEL_MUD", "MPM_MODEL_FLUID"};
  ShaderDefines d;
  for(int i = 0; i < 9; i++)
    if(f & (1u << i)) d.emplace_back(names[i], "1");
  for(int i = 11; i < 16; i++) d.emplace_back(names[i], (f & (1u << i)) ? "1" : "0"); // 材料モデルは使わないものを 0 に
  // 既定で有効 (シェーダ側の既定も 1) の 2 つは、外すときだけ明示する
  if(!(f & MPMFeature::FLUID_J_CLAMP)) d.emplace_back("MPM_FLUID_J_CLAMP", "0");
  d.emplace_back("MPM_FEAT_G2P_COLLIDER", (f & MPMFeature::G2P_COLLIDER) ? "1" : "0");
  return d;
}
} // namespace

// ── 初期化 ────────────────────────────────────────────────────────────────

void ParticleGridEngine::init(VkDevice device, VmaAllocator allocator, VkDescriptorPool descriptorPool, VkCommandPool cmdPool, VkQueue queue, const std::string& shaderDir) {
  initEngineBase(device, allocator, descriptorPool, cmdPool, queue);

  const glm::uvec3 gr = detail::gridRes(domainSize, cellSize);
  // セル配置: Morton は軸長が 2^n に揃わないと立方体 (最大軸の次の 2 のべき乗の 3 乗) まで確保・走査する。
  // それが実セルの 2 倍を超えるなら線形配置 (nx*ny*nz) にする。2 のべき乗の立方体は Morton のまま (P2G/G2P の局所性が良い)。
  const uint32_t cubeCells = detail::hashCellsCube(gr);
  const uint32_t linCells  = gr.x * gr.y * gr.z;
  const bool linearGrid    = forceGridLayout == 1 || (forceGridLayout == 0 && cubeCells > 2u * linCells);
  const uint32_t NC        = linearGrid ? linCells : cubeCells;

  // maxParticles を明示指定した場合は自動シードを行わない (appendParticles/emitter で後から追加する用途)
  const uint32_t seedCount = maxParticles > 0 ? 0 : defaultSeedCount(gr);
  maxParticles_            = maxParticles > 0 ? maxParticles : seedCount;
  if(maxParticles_ == 0) throw std::invalid_argument("maxParticles must be set");
  nParticles_      = seedCount;
  const uint32_t N = maxParticles_;

  posIdx          = attrBuf_.addAttribute("P", sizeof(glm::vec4), N);
  velIdx          = attrBuf_.addAttribute("v", sizeof(glm::vec4), N);
  pc_.posIdx      = posIdx;
  pc_.velIdx      = velIdx;
  pc_.g2pColliders = 0;

  // gridMom は 2 × NC を確保: [0, NC) = v_new, [NC, 2*NC) = v_old (FLIP 用)
  pc_.gridMomIdx  = attrBuf_.addAttribute("gridMom", sizeof(glm::vec4), NC * 2);
  pc_.gridMassIdx = attrBuf_.addAttribute("gridMass", sizeof(float), NC);
  pc_.hashCells   = NC;
  pc_.gridLinear  = linearGrid ? 1u : 0u;
  pc_.gridRes     = gr;
  pc_.cellSize    = cellSize;
  pc_.worldMax    = domainSize; // ドメイン下限は常に原点固定 (worldMin は廃止)
  pc_.rho0        = rho0;
  pc_.p0_mcc      = 0.0f;
  pc_.xi_hard     = 0.0f;

  {
    std::vector<MaterialParams> mats(1, defaultMaterial());
    pc_.materialsIdx  = attrBuf_.addAttribute("materials", sizeof(MaterialParams), 16);
    pc_.materialCount = 1;
    attrBuf_.upload("materials", mats.data(), sizeof(MaterialParams), cmdPool_, queue_);
  }

  // 解析コライダー SSBO: 最大64個のプリミティブを事前確保 (colliderCount == 0 で無効)
  pc_.colliderIdx       = attrBuf_.addAttribute("colliders", sizeof(ColliderPrimitive), 64);
  pc_.colliderCount     = 0;
  pc_.colliderForceIdx  = attrBuf_.addAttribute("colliderForce", sizeof(glm::vec4), 64);
  pc_.colliderTorqueIdx = attrBuf_.addAttribute("colliderTorque", sizeof(glm::vec4), 64);

  allocParticleExtras(N, gr);

  pc_.boxIdx = 0;
  if(activeGridBox) {
    // [0..2]=最小ノード (0xFFFFFFFF), [3..5]=最大ノード (0) の初期値。以降は mpm_bounds_finish.comp が毎サブステップ初期値に戻す
    pc_.boxIdx = attrBuf_.addAttribute("activeBox", sizeof(uint32_t), 32);
    uint32_t init[32] = {};
    for(int i = 0; i < 3; ++i) init[i] = 0xFFFFFFFFu;
    init[6] = activeBoxMargin;
    attrBuf_.upload("activeBox", init, sizeof(init), cmdPool_, queue_);
  }

  pc_.sortIdx = pc_.sortBuckets = pc_.sortCap = 0;
  if(sortParticles) {
    // 粒子の処理順 (4x4x4 セルのブロック順)。[0,B)=ブロックの粒子数/開始位置, 続く 3·cap = 粒子のブロック/順位/処理順
    const uint32_t B = ((gr.x + 3u) / 4u) * ((gr.y + 3u) / 4u) * ((gr.z + 3u) / 4u);
    pc_.sortBuckets  = B;
    pc_.sortCap      = maxParticles_;
    pc_.sortIdx      = attrBuf_.addAttribute("pSort", sizeof(uint32_t), B + 3u * maxParticles_);
    if(reorderParticles && canReorderParticles()) {
      reorderPosIdx_ = attrBuf_.addAttribute("reorderP", sizeof(glm::vec4), maxParticles_);
      reorderVelIdx_ = attrBuf_.addAttribute("reorderV", sizeof(glm::vec4), maxParticles_);
    }
  }

  shaderDir_ = shaderDir;
  materialsCpu_.assign(1, defaultMaterial());
  // P2G/G2P/グリッド更新のコンパイルは最初の step() まで遅らせる (init の後に setMaterials / setColliders / addForce で
  // 使う機能が決まるので、ここでコンパイルすると初回の step() で作り直しになり、数百 ms を 2 回払う)
  activeFeatures_    = 0;
  pipelinesBuilt_    = false;
  deferForceRebuild_ = true;
  initForces();

  auto load = [&](ComputePipeline& k, const char* name) { k.init(device, attrBuf_.descriptorSetLayout, shaderDir + "/" + name + ".spv"); };
  load(kZeroGrid_, "mpm/mpm_zero_grid.comp");
  if(sortParticles) {
    load(kSortHist_, "mpm/mpm_sort_hist.comp");
    load(kSortScan_, "mpm/mpm_sort_scan.comp");
    load(kSortScatter_, "mpm/mpm_sort_scatter.comp");
    if(reorderPosIdx_ != 0) {
      load(kReorderGather_, "mpm/mpm_reorder_gather.comp");
      load(kReorderApply_, "mpm/mpm_reorder_apply.comp");
    }
  }
  if(activeGridBox) {
    load(kBounds_, "mpm/mpm_bounds.comp");
    load(kBoundsFinish_, "mpm/mpm_bounds_finish.comp");
  }

  descriptorSetLayout = attrBuf_.descriptorSetLayout;
  descriptorSet       = attrBuf_.descriptorSet;

  onInitParticles(shaderDir);
}

void ParticleGridEngine::cleanup() {
  cleanupDerived();
  for(auto* k : {&kZeroGrid_, &kP2G_, &kGridUpdate_, &kG2P_}) k->cleanup();
  if(pc_.sortIdx != 0) {
    kSortHist_.cleanup();
    kSortScan_.cleanup();
    kSortScatter_.cleanup();
    if(reorderPosIdx_ != 0) {
      kReorderGather_.cleanup();
      kReorderApply_.cleanup();
    }
  }
  if(pc_.boxIdx != 0) {
    kBounds_.cleanup();
    kBoundsFinish_.cleanup();
  }
  if(tsPool_ != VK_NULL_HANDLE) vkDestroyQueryPool(device_, tsPool_, nullptr);
  tsPool_ = VK_NULL_HANDLE;
  tsCap_  = 0;
  cleanupEngineBase();
  // 同じインスタンスを再び init() できるように、前回のバッファ・判定結果を持ち越さない
  activeBoxBuf_  = VK_NULL_HANDLE;
  boundCmd_      = VK_NULL_HANDLE;
  pcValid_       = false;
  tileDecided_   = false;
  p2gTileMax_    = 2040;
  p2gTileBuilt_  = 0;
  autoFeatures_  = 0;
  softBandUsed_  = g2pColliderUsed_ = false;
  reorderStep_   = 0;
  reorderPosIdx_ = reorderVelIdx_ = 0;
  nextMeshSDFId_ = 0;
  pendingColliders_.clear();
  std::fill(emitterStepsDone_.begin(), emitterStepsDone_.end(), 0);
  emitterRng_.seed(12345);
  pc_     = {};
  device_ = VK_NULL_HANDLE;
}

VkBuffer ParticleGridEngine::getPositionBuffer() const { return attrBuf_.getBuffer("P"); }
VkBuffer ParticleGridEngine::getVelocityBuffer() const { return attrBuf_.getBuffer("v"); }
VkBuffer ParticleGridEngine::getColliderForceBuffer() const { return attrBuf_.getBuffer("colliderForce"); }
VkBuffer ParticleGridEngine::getColliderTorqueBuffer() const { return attrBuf_.getBuffer("colliderTorque"); }

// ── メッシュSDFコライダー ────────────────────────────────────────────────

uint32_t ParticleGridEngine::loadColliderMesh(const std::string& objPath, LocalMeshSDF& gridOut, uint32_t res, float scale) {
  BoundaryParticles bp;
  BoundaryMesh mesh = bp.loadOBJ(objPath, 1e6f, scale, glm::vec3(0.0f), false);

  std::vector<MeshTriangle> tris;
  tris.reserve(mesh.triVerts.size() / 3);
  for(size_t i = 0; i + 2 < mesh.triVerts.size(); i += 3) {
    MeshTriangle t;
    t.v[0] = mesh.triVerts[i];
    t.v[1] = mesh.triVerts[i + 1];
    t.v[2] = mesh.triVerts[i + 2];
    t.n    = glm::normalize(glm::cross(t.v[1] - t.v[0], t.v[2] - t.v[0]));
    tris.push_back(t);
  }

  gridOut = bakeLocalMeshSDF(tris, res);
  return uploadColliderMeshSDF(gridOut);
}

uint32_t ParticleGridEngine::uploadColliderMeshSDF(const LocalMeshSDF& grid) {
  std::string name = "meshSDF_" + std::to_string(nextMeshSDFId_++);
  uint32_t idx     = attrBuf_.addAttribute(name, sizeof(float), grid.data.size());
  attrBuf_.upload(name, grid.data.data(), grid.data.size() * sizeof(float), cmdPool_, queue_);
  return idx;
}

// ── 粒子追加 ─────────────────────────────────────────────────────────────

void ParticleGridEngine::uploadNewParticles_(const glm::vec4* pos, const glm::vec4* vel, uint32_t count, uint32_t first) {
  VkDeviceSize byteOff = VkDeviceSize(first) * sizeof(glm::vec4);
  attrBuf_.beginBatch(); // P/v/追加の属性を 1 回の submit にまとめる
  attrBuf_.uploadAt("P", pos, VkDeviceSize(count) * sizeof(glm::vec4), byteOff, cmdPool_, queue_);
  attrBuf_.uploadAt("v", vel, VkDeviceSize(count) * sizeof(glm::vec4), byteOff, cmdPool_, queue_);
  initNewParticleExtras(first, count);
  attrBuf_.endBatch(cmdPool_, queue_);
  // 最初にまとまった数の粒子が入ったとき、1 セルあたりの粒子数 (占有セルのみ) で P2G のタイルの大きさを決める。
  // 密 (>= 4 個/セル): 4 つ分のワークグループが同時に載る 1024、疎 (地形の上の薄い層など): タイルに収まらなくなるので 2040
  if(!tileDecided_ && count >= 4096u) {
    tileDecided_ = true;
    std::vector<uint32_t> keys(count);
    const float inv = 1.0f / cellSize;
    for(uint32_t i = 0; i < count; i++) {
      const glm::ivec3 c = glm::ivec3(glm::floor(glm::vec3(pos[i]) * inv));
      keys[i]            = (uint32_t(c.x) * 73856093u) ^ (uint32_t(c.y) * 19349663u) ^ (uint32_t(c.z) * 83492791u);
    }
    std::sort(keys.begin(), keys.end());
    const double occupied = double(std::unique(keys.begin(), keys.end()) - keys.begin());
    p2gTileMax_           = double(count) / std::max(occupied, 1.0) >= 4.0 ? 1024u : 2040u;
  }
}

void ParticleGridEngine::appendParticles(const std::vector<glm::vec4>& pos, const std::vector<glm::vec4>& vel) {
  const uint32_t nNew = std::min(uint32_t(pos.size()), maxParticles_ - nParticles_);
  if(nNew == 0) return;
  uploadNewParticles_(pos.data(), vel.data(), nNew, nParticles_);
  nParticles_ += nNew;
}

// ── マテリアルテーブル ────────────────────────────────────────────────────

// ── 機能フラグ ────────────────────────────────────────────────────────────


uint32_t ParticleGridEngine::requiredFeatures() const {
  uint32_t f = MPMFeature::kDefaultOn | autoFeatures_ | configFeatures();
  for(const MaterialParams& m : materialsCpu_) {
    switch(m.model) {
    case uint32_t(MaterialModel::VON_MISES): f |= MPMFeature::MODEL_VON_MISES; break;
    case uint32_t(MaterialModel::DRUCKER_PRAGER):
    case uint32_t(MaterialModel::GRANULAR_POWDER): f |= MPMFeature::MODEL_DP; break;
    case uint32_t(MaterialModel::VISCOPLASTIC_MUD): f |= MPMFeature::MODEL_MUD; break;
    case uint32_t(MaterialModel::FLUID): f |= MPMFeature::MODEL_FLUID; break;
    case uint32_t(MaterialModel::NACC): break;
    default: f |= MPMFeature::MODEL_ELASTIC; break; // ELASTIC と未知のモデル
    }
    if(m.model == uint32_t(MaterialModel::NACC)) f |= MPMFeature::NACC;
    if(m.breakMaterial > 0u) f |= MPMFeature::BREAK;
    if(m.model == uint32_t(MaterialModel::FLUID) && m.hardening > 0.0f) f |= MPMFeature::FLUID_DENSITY_ONLY;
    if(m.flipOverride > 0.0f) f |= MPMFeature::MAT_FLIP;
    if(m.settleSpeed != 0.0f) f |= MPMFeature::MAT_SETTLE;
  }
  if(softBandUsed_) f |= MPMFeature::SOFTBAND;
  if(g2pColliderUsed_) f |= MPMFeature::G2P_COLLIDER;
  if(f & MPMFeature::CONCENTRATION) f |= MPMFeature::TWO_PHASE; // 濃度は二相の格子を使う
  f |= featuresForceOn;
  f &= ~featuresForceOff;
  return f & supportedFeatures();
}

void ParticleGridEngine::refreshFeatures_() {
  // 自動判定の累積 (上書きは含めない): Off を外したときに元へ戻れるようにする
  const uint32_t savedOn = featuresForceOn, savedOff = featuresForceOff;
  featuresForceOn = featuresForceOff = 0;
  autoFeatures_ |= requiredFeatures();
  featuresForceOn  = savedOn;
  featuresForceOff = savedOff;
  const uint32_t req = requiredFeatures();
  if(!pipelinesBuilt_ || req != activeFeatures_ || p2gTileMax_ != p2gTileBuilt_) {
    if(pipelinesBuilt_) vkDeviceWaitIdle(device_); // 使用中のパイプラインを壊さない
    activeFeatures_ = req;
    buildShaderPipelines_(shaderDir_);
    pipelinesBuilt_ = true;
    forceShaderDirty_ = false; // buildShaderPipelines_ が grid_update も作った
  } else if(forceShaderDirty_) {
    vkDeviceWaitIdle(device_); // Force の変更 (addForce 等) の反映
    compileForceShaderIfDirty();
  }
}

void ParticleGridEngine::buildShaderPipelines_(const std::string& shaderDir) {
  extraForceDefines_ = userDefines_;
  extraForceDefines_.emplace_back("P2G_WG", std::to_string(p2gGroupSize));
  extraForceDefines_.emplace_back("P2G_TILE_MAX", std::to_string(p2gTileMax_) + "u");
  if(g2pTileMax > 0) extraForceDefines_.emplace_back("G2P_TILE_MAX", std::to_string(g2pTileMax)); // 0 なら G2P の共有メモリタイルを使わない
  p2gTileBuilt_ = p2gTileMax_;
  for(auto& d : shaderDefines()) extraForceDefines_.push_back(d);
  for(auto& d : featureDefines(activeFeatures_)) extraForceDefines_.push_back(d);
  retirePipeline(kP2G_);
  retirePipeline(kG2P_);
  kP2G_.init(device_, attrBuf_.descriptorSetLayout, shaderDir + "/mpm/mpm_p2g.comp.spv", extraForceDefines_);
  kG2P_.init(device_, attrBuf_.descriptorSetLayout, shaderDir + "/mpm/mpm_g2p.comp.spv", extraForceDefines_);
  forceShaderDirty_ = true;
  compileForceShaderIfDirty(); // grid_update (Force 込み)
}

void ParticleGridEngine::setMaterials(const std::vector<MaterialParams>& mats) {
  if(mats.empty()) return;
  materialsCpu_ = mats;
  pc_.materialCount = uint32_t(mats.size());
  attrBuf_.upload("materials", mats.data(), mats.size() * sizeof(MaterialParams), cmdPool_, queue_);
}

void ParticleGridEngine::setParticleMaterialIds(const std::vector<uint32_t>& matIds) {
  const uint32_t N = uint32_t(matIds.size());
  // vel バッファ全体を (0, 0, 0, floatBitsToUint(matId)) で上書き
  std::vector<glm::vec4> vel(N);
  for(uint32_t i = 0; i < N; i++) {
    float wf;
    std::memcpy(&wf, &matIds[i], sizeof(float));
    vel[i] = glm::vec4(0.0f, 0.0f, 0.0f, wf);
  }
  attrBuf_.upload("v", vel.data(), N * sizeof(glm::vec4), cmdPool_, queue_);
}

// ── 解析コライダー ────────────────────────────────────────────────────────

void ParticleGridEngine::setColliders(const ColliderSet& cols) {
  ZoneScoped;
  pc_.colliderCount = cols.count();
  pendingColliders_ = cols.data();
  // G2P は球・箱・メッシュ SDF だけを処理する。それらが並ぶ範囲だけを走査させる (平面ばかりのときは何も走査しない)
  {
    uint32_t lo = 0xFFFFu, hi = 0;
    for(uint32_t i = 0; i < uint32_t(pendingColliders_.size()); i++) {
      const uint32_t t = pendingColliders_[i].type;
      if(t == uint32_t(ColliderType::SPHERE) || t == uint32_t(ColliderType::BOX) || t == uint32_t(ColliderType::MESH_SDF)) {
        lo = std::min(lo, i);
        hi = i + 1;
      }
    }
    pc_.g2pColliders = 0x80000000u | (hi << 16) | (hi == 0 ? 0u : lo);
    if(hi > 0) g2pColliderUsed_ = true;
  }
  for(const ColliderPrimitive& c : pendingColliders_)
    if(c.type == uint32_t(ColliderType::MESH_SDF) && c.pad2 > 0.0f) softBandUsed_ = true;
}

void ParticleGridEngine::clearAnalyticColliders() {
  pc_.colliderCount = 0;
  pc_.g2pColliders  = 0;
  pendingColliders_.clear();
}

// ── Emitter ───────────────────────────────────────────────────────────────

void ParticleGridEngine::addEmitter(std::shared_ptr<Emitter> emitter) {
  emitters_.push_back(std::move(emitter));
  emitterStepsDone_.push_back(0);
}

void ParticleGridEngine::clearEmitters() {
  emitters_.clear();
  emitterStepsDone_.clear();
}

void ParticleGridEngine::resetParticles() {
  if(device_ == VK_NULL_HANDLE) return;
  vkDeviceWaitIdle(device_);
  nParticles_ = 0;
  std::fill(emitterStepsDone_.begin(), emitterStepsDone_.end(), 0);
  emitterRng_.seed(12345);
}

void ParticleGridEngine::emitFromEmitters(float dt) {
  if(emitters_.empty()) return;
  const uint32_t maxN = maxParticles_;

  for(size_t si = 0; si < emitters_.size(); si++) {
    Emitter& emitter = *emitters_[si];
    int& done        = emitterStepsDone_[si];

    bool shouldEmit = false;
    if(emitter.step_count == -1)
      shouldEmit = (done == 0);
    else if(emitter.step_count == 0)
      shouldEmit = true;
    else
      shouldEmit = (done < emitter.step_count);
    if(!shouldEmit) continue;

    int available = int(maxN) - int(nParticles_);
    int nNew      = std::min(emitter.particles_per_step, available);
    if(nNew <= 0) {
      done++;
      continue;
    }

    // material id を vel.w に格納するためビット再解釈
    uint32_t matId = emitter.particleType;
    float matIdF;
    std::memcpy(&matIdF, &matId, sizeof(float));

    const float Vp = emitter.particleVolume > 0.0f ? emitter.particleVolume : defaultParticleVolume();
    std::vector<glm::vec4> pos(nNew), vel(nNew);

    for(int j = 0; j < nNew; j++) pos[j] = glm::vec4(emitter.sample(emitterRng_), Vp);

    // 同じ格子セルの粒子を近くに配置し、P2G のアクセスを局所化する。
    if(nNew > 1024) {
      struct KeyedPosition { uint32_t key; glm::vec4 position; };
      const glm::uvec3 res = detail::gridRes(domainSize, cellSize);
      std::vector<KeyedPosition> keyed;
      keyed.reserve(nNew);
      for(const auto& p : pos) {
        const uint32_t x = uint32_t(std::clamp(int(p.x / cellSize), 0, int(res.x) - 1));
        const uint32_t y = uint32_t(std::clamp(int(p.y / cellSize), 0, int(res.y) - 1));
        const uint32_t z = uint32_t(std::clamp(int(p.z / cellSize), 0, int(res.z) - 1));
        keyed.push_back({(z * res.y + y) * res.x + x, p});
      }
      std::sort(keyed.begin(), keyed.end(), [](const auto& a, const auto& b) { return a.key < b.key; });
      for(int j = 0; j < nNew; ++j) pos[j] = keyed[j].position;
    }

    for(int j = 0; j < nNew; j++) vel[j] = glm::vec4(emitter.sample_velocity(glm::vec3(pos[j]), emitterRng_), matIdF);

    uploadNewParticles_(pos.data(), vel.data(), uint32_t(nNew), nParticles_);
    nParticles_ += uint32_t(nNew);
    done++;
    emitter.center += emitter.center_vel * dt;
  }
}

// ── Push Constants 構築 ───────────────────────────────────────────────────

// init() 時に確定済みの値は pc_ が保持しているため、ここでは毎フレーム変わりうる値だけを上書きする。
detail::MPMSimPC ParticleGridEngine::buildPC(float subDt) const {
  detail::MPMSimPC pc      = pc_;
  pc.particleCount = nParticles_;
  pc.dt            = subDt;
  pc.forceBufIdx   = forcesIdx_;
  pc.forceCount    = (uint32_t)forces_.size();
  pc.flip_ratio    = flip_ratio;
  pc.restitution   = restitution;
  pc.wall_friction = wall_friction;
  if(!enableColliderForceFeedback) {
    pc.colliderForceIdx  = 0;
    pc.colliderTorqueIdx = 0;
  }
  fillPC(pc);
  return pc;
}

// ── GPU タイムスタンプ ────────────────────────────────────────────────────

const char* const* ParticleGridEngine::gpuPassNames() {
  static const char* n[] = {"sort", "bounds", "zero", "p2g", "grid", "after", "div", "pressure", "project", "g2p", "foam_gen"};
  return n;
}

std::vector<double> ParticleGridEngine::gpuPassTimesMs() const {
  std::vector<double> ms(kGpuPasses, 0.0);
  if(tsPool_ == VK_NULL_HANDLE || tsUsed_ < 2) return ms;
  std::vector<uint64_t> t(tsUsed_);
  vkGetQueryPoolResults(device_, tsPool_, 0, tsUsed_, t.size() * 8, t.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
  for(uint32_t i = 1; i < tsUsed_; i++) ms[tsPass_[i]] += double(t[i] - t[i - 1]) * gpuTimestampPeriodNs * 1e-6;
  return ms;
}

void ParticleGridEngine::gpuStamp(VkCommandBuffer cmd, int pass) {
  if(!enableGpuTimestamps || tsUsed_ >= tsCap_) return;
  tsPass_[tsUsed_] = uint8_t(pass);
  vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, tsPool_, tsUsed_++);
}

// ── ステップ ──────────────────────────────────────────────────────────────

void ParticleGridEngine::step(VkCommandBuffer cmd, float dt) {
  ZoneScoped;
  FrameMark;
  {
    ZoneScopedN("EmitFromEmitters");
    emitFromEmitters(dt);
  }

  // 前ステップの計算が終わってから転送と次の計算を始める。
  VkMemoryBarrier stepBarrier{};
  stepBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  stepBarrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  stepBarrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       0, 1, &stepBarrier, 0, nullptr, 0, nullptr);

  if(device_ != VK_NULL_HANDLE) refreshFeatures_(); // 必要な機能が増えていればパイプラインを作り直す
  boundCmd_ = VK_NULL_HANDLE;
  if(pc_.boxIdx != 0 && activeBoxBuf_ == VK_NULL_HANDLE) activeBoxBuf_ = attrBuf_.getBuffer("activeBox");

  {
    ZoneScopedN("UploadForces");
    std::vector<ForceGPU> packed;
    packed.reserve(forces_.size());
    for(const auto& force : forces_) {
      force->advanceTime(dt);
      packed.push_back(force->pack());
    }
    const bool uploaded = !packed.empty() || !pendingColliders_.empty();
    if(!packed.empty())
      vkCmdUpdateBuffer(cmd, attrBuf_.getBuffer("forces"), 0, sizeof(ForceGPU) * packed.size(), packed.data());
    if(!pendingColliders_.empty()) {
      vkCmdUpdateBuffer(cmd, attrBuf_.getBuffer("colliders"), 0,
                        sizeof(ColliderPrimitive) * pendingColliders_.size(), pendingColliders_.data());
      pendingColliders_.clear();
    }
    if(uploaded) {
      VkMemoryBarrier b{};
      b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
      b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           0, 1, &b, 0, nullptr, 0, nullptr);
    }
  }

  // パスの境目にタイムスタンプを書く (enableGpuTimestamps のときだけ)
  tsUsed_ = 0;
  if(enableGpuTimestamps) {
    const uint32_t need = uint32_t(numSubsteps) * 12u + 8u;
    if(tsPool_ == VK_NULL_HANDLE || tsCap_ < need) {
      if(tsPool_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        vkDestroyQueryPool(device_, tsPool_, nullptr);
      }
      VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
      qi.queryType  = VK_QUERY_TYPE_TIMESTAMP;
      qi.queryCount = tsCap_ = need;
      vkCreateQueryPool(device_, &qi, nullptr, &tsPool_);
      tsPass_.assign(need, 0);
    }
    vkCmdResetQueryPool(cmd, tsPool_, 0, tsCap_);
  }
  auto ts = [&](int pass) { gpuStamp(cmd, pass); };
  ts(0);

  const uint32_t N  = nParticles_; // ライブパーティクル数
  const uint32_t NC = pc_.hashCells;
  float subDt       = dt / float(std::max(1, numSubsteps));

  // コライダー反力/反トルクは全サブステップ分を積算してから1回だけ読み戻すため、フレーム先頭で一度だけゼロクリアする(enableColliderForceFeedback=false時はdispatch自体を発行せずGPU負荷を増やさない)
  if(enableColliderForceFeedback) {
    ZoneScopedN("ZeroColliderForce");
    VkDeviceSize forceBytes = VkDeviceSize(64) * sizeof(glm::vec4);
    vkCmdFillBuffer(cmd, attrBuf_.getBuffer("colliderForce"), 0, forceBytes, 0u);
    vkCmdFillBuffer(cmd, attrBuf_.getBuffer("colliderTorque"), 0, forceBytes, 0u);
    VkMemoryBarrier b{};
    b.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
  }

  // 粒子の処理順 (空間ブロック順) を作る: 粒子数の集計 -> 前置和 -> 処理順の書き出し
  if(pc_.sortIdx != 0 && N > 0) {
    ZoneScopedN("SortParticles");
    detail::MPMSimPC spc = buildPC(subDt);
    vkCmdFillBuffer(cmd, attrBuf_.getBuffer("pSort"), 0, VkDeviceSize(pc_.sortBuckets) * sizeof(uint32_t), 0u);
    VkMemoryBarrier tb{};
    tb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    tb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    tb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &tb, 0, nullptr, 0, nullptr);
    dispatchMPM(cmd, kSortHist_, spc, N);
    computeBarrier(cmd);
    dispatchMPM(cmd, kSortScan_, spc, 1024u, 1024u);
    computeBarrier(cmd);
    dispatchMPM(cmd, kSortScatter_, spc, N);
    computeBarrier(cmd);
    if(reorderPosIdx_ != 0 && reorderStep_++ % std::max(1u, reorderInterval) == 0) {
      // 粒子のバッファを処理順に並べ替える (以後 P2G/G2P は連続アドレスを読み書きする)。処理順は恒等になる
      spc.F0Idx = reorderPosIdx_;
      spc.F1Idx = reorderVelIdx_;
      dispatchMPM(cmd, kReorderGather_, spc, N);
      computeBarrier(cmd);
      dispatchMPM(cmd, kReorderApply_, spc, N);
      computeBarrier(cmd);
    }
  }
  ts(0);

  for(int sub = 0; sub < numSubsteps; ++sub) {
    detail::MPMSimPC pc = buildPC(subDt);

    if(pc.boxIdx != 0) {
      // 粒子が触れるノードの AABB を求め、ゼロクリア/グリッド更新はその範囲だけを処理する
      ZoneScopedN("ActiveBox");
      dispatchMPM(cmd, kBounds_, pc, N);
      computeBarrier(cmd);
      dispatchMPM(cmd, kBoundsFinish_, pc, 1);
      indirectBarrier(cmd);
    }
    ts(1);
    {
      ZoneScopedN("ZeroGrid");
      if(pc.boxIdx != 0) dispatchMPMIndirect(cmd, kZeroGrid_, pc);
      else dispatchMPM(cmd, kZeroGrid_, pc, NC);
      computeBarrier(cmd);
      syncGpuForProfiling(cmd);
    }
    ts(2);

    // P2G (MLS-MPM: パーティクル並列scatter、固定小数点atomicAdd。空間ハッシュ不要)
    {
      ZoneScopedN("P2G");
      dispatchMPM(cmd, kP2G_, pc, N, p2gGroupSize);
      computeBarrier(cmd);
      syncGpuForProfiling(cmd);
    }
    ts(3);

    // グリッド速度更新 (正規化 + Force + 壁BC + コライダーBC)
    {
      ZoneScopedN("GridUpdate");
      if(pc.boxIdx != 0) dispatchMPMIndirect(cmd, kGridUpdate_, pc);
      else dispatchMPM(cmd, kGridUpdate_, pc, NC);
      computeBarrier(cmd);
      syncGpuForProfiling(cmd);
    }
    ts(4);

    {
      ZoneScopedN("ProjectGrid");
      projectGrid(cmd, pc);
    }

    {
      ZoneScopedN("G2P");
      dispatchMPM(cmd, kG2P_, pc, N);
      computeBarrier(cmd);
      syncGpuForProfiling(cmd);
    }
    ts(9);

    {
      ZoneScopedN("AfterG2P");
      afterG2P(cmd, pc);
    }
    ts(5);
  }
}

} // namespace nebula
