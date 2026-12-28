#include "PBFHarness.h"
#include "core/Domain.h"
#include "core/ForceShaderCompiler.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace nebula {

void PBFHarness::computeBarrier(VkCommandBuffer cmd) {
  VkMemoryBarrier b{};
  b.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
}

void PBFHarness::fillBarrier(VkCommandBuffer cmd, VkBuffer buf) {
  VkBufferMemoryBarrier b{};
  b.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
  b.srcAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.dstAccessMask       = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.buffer              = buf;
  b.offset              = 0;
  b.size                = VK_WHOLE_SIZE;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
}

void PBFHarness::copySnapshot(VkCommandBuffer cmd, const char* srcName, const char* dstName, VkDeviceSize bytes) {
  auto barrier = [&](VkPipelineStageFlags srcStage, VkAccessFlags srcAccess, VkPipelineStageFlags dstStage, VkAccessFlags dstAccess) {
    VkMemoryBarrier b{};
    b.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask = srcAccess;
    b.dstAccessMask = dstAccess;
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 1, &b, 0, nullptr, 0, nullptr);
  };
  // 直前の compute の書き込みを転送読みに、転送書き込みを次の compute 読みに見えるようにする
  barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
  VkBufferCopy region{};
  region.size = bytes;
  vkCmdCopyBuffer(cmd, attrBuf_.getBuffer(srcName), attrBuf_.getBuffer(dstName), 1, &region);
  barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
}

void PBFHarness::init(const HeadlessCtx& ctx, const Config& cfg, const std::string& shaderDir, const std::vector<glm::vec4>& initPos, const std::vector<glm::vec4>& initInvMass, const std::vector<glm::vec4>& boundaryPos) {
  ctx_               = &ctx;
  cfg_               = cfg;
  cfg_.boundaryCount = (uint32_t)boundaryPos.size();

  uint32_t totalN  = cfg_.N + cfg_.boundaryCount;
  nCells_          = cfg_.gridRes * cfg_.gridRes * cfg_.gridRes;
  uint32_t nGroups = (nCells_ + 255u) / 256u;

  attrBuf_.init(ctx.device, ctx.allocator, ctx.descriptorPool);

  posIdx_     = attrBuf_.addAttribute("P", sizeof(glm::vec4), totalN);
  velIdx_     = attrBuf_.addAttribute("v", sizeof(glm::vec4), totalN);
  predPIdx_   = attrBuf_.addAttribute("predP", sizeof(glm::vec4), totalN);
  invMIdx_    = attrBuf_.addAttribute("invMass", sizeof(glm::vec4), totalN);
  typeFIdx_   = attrBuf_.addAttribute("typeFlag", sizeof(uint32_t), totalN);
  cellCntIdx_ = attrBuf_.addAttribute("cellCnt", sizeof(uint32_t), nCells_);
  cellOffIdx_ = attrBuf_.addAttribute("cellOff", sizeof(uint32_t), nCells_ + nGroups);
  sortedIdx_  = attrBuf_.addAttribute("sorted", sizeof(uint32_t), totalN);
  densityIdx_   = attrBuf_.addAttribute("density", sizeof(float), totalN);
  lambdaIdx_    = attrBuf_.addAttribute("lambdaPbf", sizeof(float), totalN);
  predPNeighborIdx_ = attrBuf_.addAttribute("predPSnapshot", sizeof(glm::vec4), totalN);
  velSnapIdx_   = attrBuf_.addAttribute("velSnapshot", sizeof(glm::vec4), totalN);

  auto pool  = ctx.commandPool;
  auto queue = ctx.computeQueue;

  // Fluid particle positions
  attrBuf_.upload("P", initPos.data(), sizeof(glm::vec4) * cfg_.N, pool, queue);
  attrBuf_.upload("predP", initPos.data(), sizeof(glm::vec4) * cfg_.N, pool, queue);

  // Velocity: zero for all particles
  std::vector<glm::vec4> zeroVec(totalN, glm::vec4(0.0f));
  attrBuf_.upload("v", zeroVec.data(), sizeof(glm::vec4) * totalN, pool, queue);

  // invMass: fluid particles use initInvMass, boundary get 0
  std::vector<glm::vec4> fullInvM(totalN, glm::vec4(0.0f));
  for(uint32_t k = 0; k < cfg_.N; ++k) fullInvM[k] = initInvMass[k];
  attrBuf_.upload("invMass", fullInvM.data(), sizeof(glm::vec4) * totalN, pool, queue);

  // typeFlag: fluid=1, boundary=3
  std::vector<uint32_t> typeFlags(totalN, 1u);
  for(uint32_t k = cfg_.N; k < totalN; ++k) typeFlags[k] = 3u;
  attrBuf_.upload("typeFlag", typeFlags.data(), sizeof(uint32_t) * totalN, pool, queue);

  // Boundary particle positions
  if(!boundaryPos.empty()) {
    uint32_t nb = cfg_.boundaryCount;
    attrBuf_.uploadAt("P", boundaryPos.data(), sizeof(glm::vec4) * nb, cfg_.N * sizeof(glm::vec4), pool, queue);
    attrBuf_.uploadAt("predP", boundaryPos.data(), sizeof(glm::vec4) * nb, cfg_.N * sizeof(glm::vec4), pool, queue);
  }

  // Force (issue #30): cfg.gravity 互換の既定Forceを一度だけ登録する
  forcesIdx_ = attrBuf_.addAttribute("forces", sizeof(ForceGPU), 1);
  {
    auto legacyGravity = GravityForce::FromDirection({0.0f, 0.0f, 1.0f}, cfg.gravity); // Z-up
    forces_            = {legacyGravity};
    std::vector<ForceGPU> packed;
    for(const auto& f : forces_) packed.push_back(f->pack());
    attrBuf_.upload("forces", packed.data(), sizeof(ForceGPU) * packed.size(), pool, queue);
  }

  auto load = [&](ComputePipeline& k, const char* name) { k.init(ctx.device, attrBuf_.descriptorSetLayout, shaderDir + "/" + name); };
  {
    std::vector<uint32_t> spirv = ForceShaderCompiler::compile(forces_, "pbd/predict.comp");
    kPredict_.initFromSpirv(ctx.device, attrBuf_.descriptorSetLayout, spirv);
  }
  load(kSdf_, "pbd/sdf_collision.comp.spv");
  load(kScanLoc_, "pbd/hash_scan_local.comp.spv");
  load(kScanGlob_, "pbd/hash_scan_global.comp.spv");
  load(kAddBase_, "pbd/hash_add_base.comp.spv");
  load(kSdfVel_, "pbd/sdf_collision_velocity.comp.spv"); // 末尾のkSdf_+kUpdateVel_を統合

  // 空間ハッシュ近傍探索シェーダー (cellId()/mortonAxisTriples() 使用) はアダプティブ
  // (直方体)Morton定数をドメイン形状から算出し#defineで注入する必要があるため、
  // 実行時コンパイルする (FluidEngine::init() 等と同じ理由・同じパターン)。
  // このハーネスは常に立方体ドメイン (gridRes 一律) を想定している。
  const detail::AdaptiveMortonParams morton                            = detail::computeAdaptiveMortonParams(glm::uvec3(cfg_.gridRes));
  const std::vector<std::pair<std::string, std::string>> mortonDefines = {
    {"ADAPTIVE_MASK", std::to_string(morton.mask) + "u"},      {"ADAPTIVE_COMMON_BITS", std::to_string(morton.commonBits) + "u"}, {"ADAPTIVE_SHIFT_X", std::to_string(morton.shiftX) + "u"},
    {"ADAPTIVE_SHIFT_Y", std::to_string(morton.shiftY) + "u"}, {"ADAPTIVE_SHIFT_Z", std::to_string(morton.shiftZ) + "u"},
  };
  auto loadAdaptive = [&](ComputePipeline& k, const std::string& name) {
    k.init(ctx.device, attrBuf_.descriptorSetLayout, shaderDir + "/" + name + ".spv", mortonDefines);
  };
  loadAdaptive(kHashCnt_, "pbd/hash_count.comp");
  loadAdaptive(kSort_, "pbd/hash_sort.comp");
  loadAdaptive(kPbfDensity_, "fluid/pbf_density.comp");
  loadAdaptive(kPbfDeltaP_, "fluid/pbf_delta_p.comp");
  loadAdaptive(kPbfViscosity_, "fluid/pbf_viscosity.comp");
}

void PBFHarness::recordSubstep(VkCommandBuffer cmd, float subDt) {
  auto ds         = attrBuf_.descriptorSet;
  uint32_t totalN = cfg_.N + cfg_.boundaryCount;
  float h         = (cfg_.worldMax - cfg_.worldMin) / float(cfg_.gridRes);

  detail::SimPC pc{};
  pc.posIdx            = posIdx_;
  pc.velIdx            = velIdx_;
  pc.predPIdx          = predPIdx_;
  pc.invMassIdx        = invMIdx_;
  pc.typeFlagIdx       = typeFIdx_;
  pc.cellCountIdx      = cellCntIdx_;
  pc.cellOffsetIdx     = cellOffIdx_;
  pc.sortedIdxIdx      = sortedIdx_;
  pc.particleCount     = totalN;
  pc.hashCells         = nCells_;
  pc.stretchEdgesIdx   = 0;
  pc.lambdasIdx        = 0;
  pc.dt                = subDt;
  pc.cellSize          = h;
  pc.gridRes           = glm::uvec3(cfg_.gridRes);
  pc.worldMin          = glm::vec3(cfg_.worldMin);
  pc.worldMax          = glm::vec3(cfg_.worldMax);
  pc.restitution       = cfg_.restitution;
  pc.friction          = 0.05f;
  pc.particleRadius    = h * 0.5f;
  pc.forceBufIdx       = forcesIdx_;
  pc.couplingForceIdx  = 0;
  pc.clothVertexCount  = totalN;
  pc.edgeCount         = 0;
  pc.batchEdgeStart    = 0;
  pc.batchEdgeEnd      = 0;
  pc.stretchCompliance = cfg_.rho0;
  pc.bendCompliance    = cfg_.viscosityC;
  pc.forceCount        = (uint32_t)forces_.size();
  pc.densityIdx        = densityIdx_;
  pc.lambdaPbfIdx      = lambdaIdx_;
  pc.predPSortedIdx    = predPNeighborIdx_; // フォールバック: delta_p の近傍読み用 predP スナップショット
  pc.velSortedIdx      = velSnapIdx_;   // フォールバック: viscosity の近傍読み用 vel スナップショット
  pc.boundaryStart     = cfg_.N;
  pc.cfmEpsilon        = cfg_.cfmEpsilon;
  pc.surfaceTension    = cfg_.surfaceTension;

  // 1. Predict (boundary particles with invMass=0 get pinned: predP = P)
  kPredict_.dispatch(cmd, ds, pc, totalN);
  computeBarrier(cmd);

  // 2. SDF collision
  kSdf_.dispatch(cmd, ds, pc, totalN);
  computeBarrier(cmd);

  // 3. Spatial hash
  // 同じコマンドバッファ内の前のサブステップの fill / 読み書きが終わってから消す
  VkMemoryBarrier beforeFill{};
  beforeFill.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  beforeFill.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  beforeFill.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &beforeFill, 0, nullptr, 0, nullptr);
  vkCmdFillBuffer(cmd, attrBuf_.getBuffer("cellCnt"), 0, VK_WHOLE_SIZE, 0);
  fillBarrier(cmd, attrBuf_.getBuffer("cellCnt"));

  kHashCnt_.dispatch(cmd, ds, pc, totalN);
  computeBarrier(cmd);

  {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, kScanLoc_.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, kScanLoc_.pipelineLayout, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cmd, kScanLoc_.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(detail::SimPC), &pc);
    vkCmdDispatch(cmd, (nCells_ + 255u) / 256u, 1, 1);
  }
  computeBarrier(cmd);

  {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, kScanGlob_.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, kScanGlob_.pipelineLayout, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cmd, kScanGlob_.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(detail::SimPC), &pc);
    vkCmdDispatch(cmd, 1, 1, 1);
  }
  computeBarrier(cmd); // exclusive prefix を書き戻してから kAddBase_ が読む

  kAddBase_.dispatch(cmd, ds, pc, nCells_);
  computeBarrier(cmd);

  kSort_.dispatch(cmd, ds, pc, totalN);
  computeBarrier(cmd);

  // 4. PBF incompressibility solver x pbfIterations
  for(int iter = 0; iter < cfg_.pbfIterations; ++iter) {
    kPbfDensity_.dispatch(cmd, ds, pc, totalN);
    computeBarrier(cmd);
    // delta_p は近傍の predP を読みながら自分の predP を in-place で書くため、
    // パス前の predP をスナップショットへコピーし、近傍はそちらから読ませる
    copySnapshot(cmd, "predP", "predPSnapshot", sizeof(glm::vec4) * totalN);
    kPbfDeltaP_.dispatch(cmd, ds, pc, totalN);
    computeBarrier(cmd);
  }

  // 5+6. SDF re-apply + Velocity update (1ディスパッチに統合)
  kSdfVel_.dispatch(cmd, ds, pc, totalN);
  computeBarrier(cmd);

  // 7. XSPH viscosity (近傍 vel 読みが in-place 書きと競合しないようパス前スナップショットを取る)
  copySnapshot(cmd, "v", "velSnapshot", sizeof(glm::vec4) * totalN);
  kPbfViscosity_.dispatch(cmd, ds, pc, totalN);
  computeBarrier(cmd);
}

void PBFHarness::step(float dt) {
  float subDt         = dt / float(cfg_.numSubsteps);
  VkCommandBuffer cmd = ctx_->beginCmd();
  for(int s = 0; s < cfg_.numSubsteps; ++s) recordSubstep(cmd, subDt);
  ctx_->submitCmd(cmd);
}

glm::vec4 PBFHarness::readPos(uint32_t i) const {
  glm::vec4 r{};
  ctx_->readBuffer(attrBuf_.getBuffer("P"), i * sizeof(glm::vec4), &r, sizeof(r));
  return r;
}

glm::vec4 PBFHarness::readVel(uint32_t i) const {
  glm::vec4 r{};
  ctx_->readBuffer(attrBuf_.getBuffer("v"), i * sizeof(glm::vec4), &r, sizeof(r));
  return r;
}

float PBFHarness::readDensity(uint32_t i) const {
  float r = 0.0f;
  ctx_->readBuffer(attrBuf_.getBuffer("density"), i * sizeof(float), &r, sizeof(r));
  return r;
}

void PBFHarness::cleanup() {
  kPredict_.cleanup();
  kSdf_.cleanup();
  kHashCnt_.cleanup();
  kScanLoc_.cleanup();
  kScanGlob_.cleanup();
  kAddBase_.cleanup();
  kSort_.cleanup();
  kPbfDensity_.cleanup();
  kPbfDeltaP_.cleanup();
  kPbfViscosity_.cleanup();
  kSdfVel_.cleanup();
  attrBuf_.cleanup();
}

} // namespace nebula
