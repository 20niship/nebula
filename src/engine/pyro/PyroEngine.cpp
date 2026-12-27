#include "engine/pyro/PyroEngine.h"
#include "core/Profiling.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>

namespace nebula {

namespace {

constexpr uint32_t kNoiseN = 32; // shaders の curl noise の一辺 (32) と一致

// 周期境界の滑らかな乱数ポテンシャルの curl (発散 0)。RMS を 1 に正規化する。
std::vector<glm::vec4> makeCurlNoise() {
  constexpr uint32_t L = 8; // 制御点 (周期)
  std::mt19937 rng(20240229);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  std::vector<glm::vec3> ctrl(L * L * L);
  for(auto& c : ctrl) c = {u(rng), u(rng), u(rng)};
  auto psi = [&](int x, int y, int z) {
    const float s      = float(L) / float(kNoiseN);
    const glm::vec3 g  = glm::vec3(float((x + int(kNoiseN)) % int(kNoiseN)), float((y + int(kNoiseN)) % int(kNoiseN)), float((z + int(kNoiseN)) % int(kNoiseN))) * s;
    const glm::ivec3 i = glm::ivec3(glm::floor(g));
    glm::vec3 f        = g - glm::vec3(i);
    f                  = f * f * (3.0f - 2.0f * f);
    glm::vec3 acc(0.0f);
    for(int k = 0; k < 8; k++) {
      const glm::ivec3 o(k & 1, (k >> 1) & 1, (k >> 2) & 1);
      const glm::ivec3 n = (i + o) % int(L);
      const glm::vec3 w  = glm::mix(glm::vec3(1.0f) - f, f, glm::vec3(o));
      acc += ctrl[size_t(n.x + int(L) * (n.y + int(L) * n.z))] * (w.x * w.y * w.z);
    }
    return acc;
  };
  std::vector<glm::vec4> out(size_t(kNoiseN) * kNoiseN * kNoiseN);
  double sum = 0.0;
  for(int z = 0; z < int(kNoiseN); z++)
    for(int y = 0; y < int(kNoiseN); y++)
      for(int x = 0; x < int(kNoiseN); x++) {
        const glm::vec3 dx = psi(x + 1, y, z) - psi(x - 1, y, z), dy = psi(x, y + 1, z) - psi(x, y - 1, z), dz = psi(x, y, z + 1) - psi(x, y, z - 1);
        const glm::vec3 c(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x);
        out[size_t(x + int(kNoiseN) * (y + int(kNoiseN) * z))] = glm::vec4(c, 0.0f);
        sum += glm::dot(c, c);
      }
  const float inv = 1.0f / std::sqrt(float(sum / double(out.size())) + 1e-12f);
  for(auto& v : out) v *= inv;
  return out;
}

struct SourcePC {
  uint32_t velIdx, densIdx, tempIdx, fuelIdx, expIdx, pad0, pad1, pad2;
  glm::uvec4 res;
  glm::ivec4 offset;
  glm::uvec4 extent;
  glm::vec4 centerCell, sizeDt, values, velRadial, noiseParams, seedPad;
};
struct CombustPC {
  uint32_t densIdx, tempIdx, fuelIdx, flameIdx, expIdx, cells;
  float dt, burnRate, ignitionK, heatK, maxTempK, sootYield, expansion, flameGain, flameDecay, mixing;
  glm::uvec4 res;
  uint32_t fuelPrevIdx, pad0, pad1, pad2; // mixing の近傍読み用スナップショット (mixing=0 では未使用)
};
struct AdvectPC {
  uint32_t velA, velB, velC, densA, densB, densC, tempA, tempB, tempC, fuelA, fuelB, fuelC, cells;
  float dt, cellSize;
  uint32_t sdfIdx;
  glm::uvec4 res;
};
struct PostPC {
  uint32_t velIdx, densIdx, tempIdx, fuelIdx, densPrevIdx, sdfIdx, cells; // densPrevIdx: radEscape の近傍読み用スナップショット
  float dt;
  glm::uvec4 res;
  glm::vec4 cool, diss, sponge, rad;
};
struct UpresPC {
  uint32_t velIdx, densC, tempC, flameC, densA, tempA, flameA, densB, tempB, flameB, lowD, lowT, lowF, noiseIdx, pad0, maskIdx;
  glm::uvec4 res;
  glm::vec4 p0, p1;
};
struct MGPC {
  uint32_t presIdx, divIdx, sdfIdx, level, mgP, mgRhs, mgSolid, pad0, offF, offC, color, openMask;
  glm::uvec4 resF, resC;
  glm::vec4 params;
};

// pyro_mg_fused.comp 用。粗いレベル群 (最大 4 レベル、総セル数 <= 3072) を 1 dispatch で処理する
struct MGFusedPC {
  uint32_t mgP, mgRhs, mgSolid, openMask, nLevels, mgSmooth, mgCoarse, pad;
  glm::uvec4 res[4]; // xyz: 解像度, w: mgP/mgRhs/mgSolid 内のオフセット
  glm::vec4 openK;
};

uint32_t grp(uint32_t n, uint32_t local) { return (n + local - 1u) / local; }

glm::uvec3 grp3(glm::uvec3 r) { return {grp(r.x, 8), grp(r.y, 8), grp(r.z, 4)}; }

} // namespace

// ── バリア ────────────────────────────────────────────────────────────────

void PyroEngine::computeBarrier(VkCommandBuffer cmd) {
  VkMemoryBarrier b{};
  b.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
}

void PyroEngine::copySnapshot(VkCommandBuffer cmd, const char* srcName, const char* dstName) {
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
  region.size = VkDeviceSize(totalCells()) * sizeof(float);
  vkCmdCopyBuffer(cmd, attrBuf_.getBuffer(srcName), attrBuf_.getBuffer(dstName), 1, &region);
  barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
}

// ── パイプラインと dispatch ────────────────────────────────────────────────

ComputePipeline& PyroEngine::pipeline(const char* source, const ShaderDefines& defines) {
  std::string key = source;
  for(const auto& [name, value] : defines) key += ' ' + name + '=' + value;
  auto [it, added] = pipelines_.try_emplace(key);
  if(added) it->second.init(device_, attrBuf_.descriptorSetLayout, shaderDir_ + "/" + source + ".spv", defines); // define があれば実行時コンパイル
  return it->second;
}

ShaderDefines PyroEngine::solidDefines() const {
  ShaderDefines d;
  if(hasCollider_) d.push_back({"COLLIDER", "1"});
  if(moving_) d.push_back({"MOVING_COLLIDER", "1"});
  return d;
}

void PyroEngine::dispatch(VkCommandBuffer cmd, ComputePipeline& k, const void* pcData, uint32_t pcSize, glm::uvec3 groups, const char* label) {
#ifdef NEBULA_GPU_PROFILING
  const bool prof = profEnabled_ && profQueryIndex_ + 1 < kProfMaxQueries;
  if(prof) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, profPool_, profQueryIndex_);
#else
  (void)label;
#endif
  // 全 pipeline が同じ bindless descriptor layout なので、step() 内では
  // descriptor set の bind は最初の 1 回、pipeline の bind は切り替わるときだけでよい
  if(lastPipeline_ != &k) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipeline);
    lastPipeline_ = &k;
  }
  if(!descBound_) {
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipelineLayout, 0, 1, &attrBuf_.descriptorSet, 0, nullptr);
    descBound_ = true;
  }
  vkCmdPushConstants(cmd, k.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pcSize, pcData);
  vkCmdDispatch(cmd, groups.x, groups.y, groups.z);
  computeBarrier(cmd);
#ifdef NEBULA_GPU_PROFILING
  if(prof) {
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, profPool_, profQueryIndex_ + 1);
    profLabels_.push_back(label);
    profQueryIndex_ += 2;
  }
#endif
}

void PyroEngine::dispatchGrid(VkCommandBuffer cmd, ComputePipeline& k, const detail::PyroSimPC& pc, const char* label) {
  dispatch(cmd, k, &pc, sizeof(pc), {nGroups(), 1u, 1u}, label);
}

void PyroEngine::dispatchGrid3D(VkCommandBuffer cmd, ComputePipeline& k, const void* pc, uint32_t pcSize, const char* label) {
  const glm::uvec3 r = gridRes();
  dispatch(cmd, k, pc, pcSize, {(r.x + 31u) / 32u, (r.y + 1u) / 2u, (r.z + 3u) / 4u}, label);
}

// ── 初期化 ────────────────────────────────────────────────────────────────

void PyroEngine::checkConfig() const {
  if(config.combustion && !config.scalars) throw std::runtime_error("PyroEngine: combustion requires scalars");
  if(config.upres == 2 && !config.scalars) throw std::runtime_error("PyroEngine: upres requires scalars");
  if(config.upres != 1 && config.upres != 2) throw std::runtime_error("PyroEngine: upres must be 1 or 2");
}

void PyroEngine::init(VkDevice device, VmaAllocator allocator, VkDescriptorPool descriptorPool, VkCommandPool cmdPool, VkQueue queue, const std::string& shaderDir) {
  checkConfig();
  initEngineBase(device, allocator, descriptorPool, cmdPool, queue);
  locked_    = config;
  shaderDir_ = shaderDir;
  cur_       = 0;

  const uint32_t NC = totalCells();
  auto add = [&](const char* name, uint32_t elemSize, uint32_t count) { // 確保してゼロで埋める
    const uint32_t idx = attrBuf_.addAttribute(name, elemSize, count);
    const std::vector<uint8_t> zero(size_t(elemSize) * count, 0);
    attrBuf_.upload(name, zero.data(), zero.size(), cmdPool_, queue_);
    return idx;
  };
  for(int i = 0; i < 2; i++) velIdx_[i] = add(velName_[i], sizeof(glm::vec4), NC);
  if(locked_.macCormack) velC_ = add(velCName_, sizeof(glm::vec4), NC);
  if(locked_.scalars) {
    for(int i = 0; i < 2; i++) {
      densityIdx_[i]     = add(densityName_[i], sizeof(float), NC);
      temperatureIdx_[i] = add(temperatureName_[i], sizeof(float), NC);
      fuelIdx_[i]        = add(fuelName_[i], sizeof(float), NC);
    }
    flameIdx_ = add("flame", sizeof(float), NC);
    if(locked_.macCormack) {
      densityC_     = add(densityCName_, sizeof(float), NC);
      temperatureC_ = add(temperatureCName_, sizeof(float), NC);
      fuelC_        = add(fuelCName_, sizeof(float), NC);
    }
  }
  // 圧力・発散は赤黒の色ごとに連続した配列 (色優先レイアウト: shaders/pyro/pyro_common.glsl の pyroRBIndex)。行ごとに色あたり ceil(nx/2) 個
  const glm::uvec3 res = gridRes();
  const uint32_t NRB   = 2u * ((res.x + 1u) / 2u) * res.y * res.z;
  pressureIdx_         = add("pres", sizeof(float), NRB);
  divergenceIdx_       = add("div", sizeof(float), NRB);
  if(locked_.vorticity) curlIdx_ = add("curl", sizeof(glm::vec4), NC);
  if(locked_.expansion) expIdx_ = add("expansion", sizeof(float), NC);

  const std::vector<glm::vec4> noise = makeCurlNoise();
  noiseIdx_                          = attrBuf_.addAttribute("curlNoise", sizeof(glm::vec4), uint32_t(noise.size()));
  attrBuf_.upload("curlNoise", noise.data(), noise.size() * sizeof(glm::vec4), cmdPool_, queue_);

  mgLevels_.clear();
  if(locked_.multigrid) {
    mgLevels_.push_back({res, 0u});
    uint32_t coarseCells = 0;
    while(mgLevels_.size() < 7) {
      const glm::uvec3 r = (mgLevels_.back().res + 1u) / 2u;
      if(std::min({r.x, r.y, r.z}) < 4u) break;
      mgLevels_.push_back({r, coarseCells});
      coarseCells += r.x * r.y * r.z;
    }
    coarseCells = std::max(coarseCells, 1u);
    mgPIdx_     = add("mgP", sizeof(float), coarseCells);
    mgRhsIdx_   = add("mgRhs", sizeof(float), coarseCells);
    mgSolidIdx_ = add("mgSolid", sizeof(uint32_t), coarseCells);
  }
  if(locked_.upres == 2) {
    const uint32_t NH = NC * 8u;
    hiDens_[0] = add("hiDensA", sizeof(float), NH), hiDens_[1] = add("hiDensB", sizeof(float), NH);
    hiTemp_[0] = add("hiTempA", sizeof(float), NH), hiTemp_[1] = add("hiTempB", sizeof(float), NH);
    hiFlame_[0] = add("hiFlameA", sizeof(float), NH), hiFlame_[1] = add("hiFlameB", sizeof(float), NH);
    lowD_ = add("hiLowD", sizeof(float), NC), lowT_ = add("hiLowT", sizeof(float), NC), lowF_ = add("hiLowF", sizeof(float), NC);
    upresMask_ = add("hiMask", sizeof(float), NC);
  }

  buoyancy_          = std::make_shared<BuoyancyForce>();
  deferForceRebuild_ = true; // 力のシェーダーは最初の step() でまとめて 1 回コンパイルする
  initForces({buoyancy_});

  descriptorSetLayout = attrBuf_.descriptorSetLayout;
  descriptorSet       = attrBuf_.descriptorSet;
}

void PyroEngine::cleanup() {
  for(auto& [key, k] : pipelines_) k.cleanup();
  pipelines_.clear();
  kForces_.cleanup();
#ifdef NEBULA_GPU_PROFILING
  if(profPool_ != VK_NULL_HANDLE) vkDestroyQueryPool(device_, profPool_, nullptr);
#endif
  cleanupEngineBase();
  // 次の init() のために戻す
  colliderSDFIdx_ = rotSdfIdx_ = solidMaskIdx_ = 0;
  hasCollider_ = moving_ = solidDirty_ = false;
  extraForceDefines_.clear();
  time_ = upresDt_ = 0.0f;
  upresCount_      = 0;
  emitterStepsDone_.assign(emitters_.size(), 0);
}

// ── 障害物 SDF ────────────────────────────────────────────────────────────

void PyroEngine::setColliderSDF(const std::vector<float>& linearSDF) {
  if(linearSDF.size() != totalCells())
    throw std::runtime_error("PyroEngine::setColliderSDF: linearSDF size (" + std::to_string(linearSDF.size()) + ") must equal totalCells() (" + std::to_string(totalCells()) + ")");
  if(colliderSDFIdx_ == 0) colliderSDFIdx_ = attrBuf_.addAttribute("colliderSDF", sizeof(float), totalCells());
  if(solidMaskIdx_ == 0) { const glm::uvec3 r = gridRes(); solidMaskIdx_ = attrBuf_.addAttribute("solidMask", sizeof(uint32_t), 2u * ((r.x + 1u) / 2u) * r.y * r.z); }
  attrBuf_.upload("colliderSDF", linearSDF.data(), linearSDF.size() * sizeof(float), cmdPool_, queue_);
  hasCollider_ = true;
  solidDirty_  = true;
}

void PyroEngine::clearCollider() { hasCollider_ = moving_ = false; }

void PyroEngine::setMovingCollider(const std::vector<float>& localSDF, glm::uvec3 res, float localCell, glm::vec3 localMin, const RigidBodyState& initial, bool autoAdvance) {
  if(localSDF.size() != size_t(res.x) * res.y * res.z) throw std::runtime_error("PyroEngine::setMovingCollider: localSDF size must equal res.x*res.y*res.z");
  if(res.x == 0 || res.y == 0 || res.z == 0 || res.x > 1023 || res.y > 1023 || res.z > 1023) throw std::runtime_error("PyroEngine::setMovingCollider: local SDF resolution per axis must be 1..1023");
  if(colliderSDFIdx_ == 0) colliderSDFIdx_ = attrBuf_.addAttribute("colliderSDF", sizeof(float), totalCells());
  if(solidMaskIdx_ == 0) { const glm::uvec3 r = gridRes(); solidMaskIdx_ = attrBuf_.addAttribute("solidMask", sizeof(uint32_t), 2u * ((r.x + 1u) / 2u) * r.y * r.z); }
  rotSdfIdx_ = attrBuf_.addAttribute("rotSDF", sizeof(float), uint32_t(localSDF.size()));
  attrBuf_.upload("rotSDF", localSDF.data(), localSDF.size() * sizeof(float), cmdPool_, queue_);
  rotResPacked_    = res.x | (res.y << 10u) | (res.z << 20u);
  rotCell_         = localCell;
  rotMin_          = localMin;
  body_            = initial;
  bodyAutoAdvance_ = autoAdvance;
  hasCollider_ = moving_ = true;
}

// ── Emitter ───────────────────────────────────────────────────────────────

void PyroEngine::addEmitter(std::shared_ptr<Emitter> emitter) {
  emitters_.push_back(std::move(emitter));
  emitterStepsDone_.push_back(0);
}

void PyroEngine::clearEmitters() {
  emitters_.clear();
  emitterStepsDone_.clear();
}

// Emitter を 1 個ずつ、その周りのセルだけに適用する
void PyroEngine::emit(VkCommandBuffer cmd, const detail::PyroSimPC& pc, float dt) {
  const glm::uvec3 r = gridRes();
  for(size_t si = 0; si < emitters_.size(); si++) {
    Emitter& e = *emitters_[si];
    int& done  = emitterStepsDone_[si];
    if(e.step_count == -1 ? done != 0 : e.step_count > 0 && done >= e.step_count) continue;
    done++;
    const glm::vec3 center = e.center, size = e.extent();
    e.center += e.center_vel * dt;

    const bool scalarSource = e.densityRate != 0.0f || e.temperature != 0.0f || e.fuelRate != 0.0f;
    if(scalarSource && !locked_.scalars) throw std::runtime_error("PyroEngine: density/temperature/fuel emitter requires config.scalars");
    if(e.expansion != 0.0f && !locked_.expansion) throw std::runtime_error("PyroEngine: expanding emitter requires config.expansion");

    const EmitterShape shape = e.shape();
    glm::vec3 half           = shape == EmitterShape::RING ? glm::vec3(size.x + size.y, size.x + size.y, size.z) : size;
    half *= 1.2f * (1.0f + e.noise); // 凹凸とフォールオフの分の余白
    const glm::ivec3 lo = glm::max(glm::ivec3(glm::floor((center - half) / cellSize)), glm::ivec3(0));
    const glm::ivec3 hi = glm::min(glm::ivec3(glm::ceil((center + half) / cellSize)), glm::ivec3(r));
    if(hi.x <= lo.x || hi.y <= lo.y || hi.z <= lo.z) continue;

    ShaderDefines d{{"EMIT_SHAPE", std::to_string(uint32_t(shape))}};
    if(locked_.scalars) d.push_back({"SCALARS", "1"});
    if(e.setValue) d.push_back({"EMIT_SET", "1"});
    if(e.expansion != 0.0f) d.push_back({"EMIT_EXPANSION", "1"});
    if(e.velRate > 0.0f) d.push_back({"EMIT_VELOCITY", "1"});
    if(e.noise > 0.0f) d.push_back({"EMIT_NOISE", "1"});
    if(e.breakup > 0.0f) d.push_back({"EMIT_BREAKUP", "1"});

    SourcePC p{};
    p.velIdx = pc.velIdxA, p.densIdx = pc.densityIdxA, p.tempIdx = pc.temperatureIdxA, p.fuelIdx = pc.fuelIdxA, p.expIdx = expIdx_;
    p.res         = glm::uvec4(r, 0u);
    p.offset      = glm::ivec4(lo, 0);
    p.extent      = glm::uvec4(glm::uvec3(hi - lo), 0u);
    p.centerCell  = glm::vec4(center, cellSize);
    p.sizeDt      = glm::vec4(size, dt);
    p.values      = glm::vec4(e.densityRate, e.temperature, e.fuelRate, e.expansion);
    p.velRadial   = glm::vec4(e.inflowVelocity, e.radialSpeed);
    p.noiseParams = glm::vec4(e.velRate, e.noise, e.breakup, e.noiseScale);
    p.seedPad     = glm::vec4(e.seed, 0.0f, 0.0f, 0.0f);
    dispatch(cmd, pipeline("pyro/pyro_emit.comp", d), &p, sizeof(p), grp3(glm::uvec3(hi - lo)), "emit");
  }
}

// ── 圧力 ─────────────────────────────────────────────────────────────────

// 粗いセルは、子がすべて固体のときだけ固体 (薄い壁は粗レベルでは素通しになるが fine のスムージングで解消する)
void PyroEngine::coarsenSolid(VkCommandBuffer cmd) {
  ShaderDefines d = solidDefines();
  d.push_back({"MG_MODE", "0"});
  for(size_t l = 1; l < mgLevels_.size(); l++) {
    MGPC m{};
    m.sdfIdx = colliderSDFIdx_, m.mgSolid = mgSolidIdx_, m.level = uint32_t(l - 1);
    m.offF = mgLevels_[l - 1].offset, m.offC = mgLevels_[l].offset;
    m.resF = glm::uvec4(mgLevels_[l - 1].res, 0u), m.resC = glm::uvec4(mgLevels_[l].res, 0u);
    dispatch(cmd, pipeline("pyro/pyro_mg.comp", d), &m, sizeof(m), grp3(mgLevels_[l].res), "mg_solid");
  }
}

void PyroEngine::solvePressure(VkCommandBuffer cmd, const detail::PyroSimPC& pc) {
  const glm::uvec3 res  = gridRes();
  ComputePipeline& gs   = pipeline("pyro/pyro_pressure_gs.comp", solidDefines());
  // 1 色 = 全セルの半分。x 方向を 2 セル間隔で担当する 3D dispatch
  const glm::uvec3 gsGroups(((res.x + 1u) / 2u + 15u) / 16u, (res.y + 3u) / 4u, (res.z + 3u) / 4u);
  auto fineSmooth = [&](int sweeps) {
    for(int s = 0; s < sweeps; s++)
      for(uint32_t color = 0; color < 2; color++) {
        detail::PyroSimPC p = pc;
        p.gsColor   = color;
        dispatch(cmd, gs, &p, sizeof(p), gsGroups, "pressure_gs");
      }
  };
  const size_t nl = mgLevels_.size();
  if(nl < 2) {
    fineSmooth(config.pressureIters);
    return;
  }
  auto openK = [](size_t l) { return float(2u << l) / float((1u << l) + 1u); };
  // mode ごとの pipeline を先に解決する (dispatch ごとの文字列キー構築と map 検索を避ける)
  ComputePipeline* mgPipe[6] = {};
  for(int mode = 1; mode <= 5; mode++) {
    ShaderDefines d = solidDefines();
    d.push_back({"MG_MODE", std::to_string(mode)});
    mgPipe[mode] = &pipeline("pyro/pyro_mg.comp", d);
  }
  static const char* kMgLabels[6] = {"mg_solid", "mg_restrict_fine", "mg_smooth", "mg_restrict", "mg_prolong", "mg_prolong_fine"};
  auto mg                         = [&](int mode, size_t lf, size_t lc, uint32_t color) {
    MGPC m{};
    m.presIdx = pressureIdx_, m.divIdx = divergenceIdx_, m.sdfIdx = colliderSDFIdx_;
    m.mgP = mgPIdx_, m.mgRhs = mgRhsIdx_, m.mgSolid = mgSolidIdx_;
    m.offF = mgLevels_[lf].offset, m.offC = mgLevels_[lc].offset, m.color = color, m.openMask = config.openBoundaryMask;
    m.resF   = glm::uvec4(mgLevels_[lf].res, 0u);
    m.resC   = glm::uvec4(mgLevels_[lc].res, 0u);
    m.params = glm::vec4(openK(lf), cellSize * cellSize, openK(lc), 0.0f);
    glm::uvec3 r = mode == 1 || mode == 3 ? mgLevels_[lc].res : mgLevels_[lf].res;
    if(mode == 2) r.x = (r.x + 1u) / 2u;
    dispatch(cmd, *mgPipe[mode], &m, sizeof(m), grp3(r), kMgLabels[mode]);
  };
  auto coarseSmooth = [&](size_t l, int sweeps) {
    for(int s = 0; s < sweeps; s++)
      for(uint32_t color = 0; color < 2; color++) mg(2, l, l, color);
  };
  // 粗いレベル群はセル数が少なく dispatch の固定費が支配的なので、総セル数が
  // shared memory に収まる範囲 (最大 4 レベル) を 1 workgroup の融合 kernel で処理する。
  // 演算は pyro_mg.comp の mode 2/3/4 と同一で結果は変わらない。収まらなければ従来経路。
  size_t fusedFrom = nl; // 融合する最上位レベル (nl = 融合なし)
  {
    uint64_t cells = 0;
    for(size_t l = nl - 1; l >= 1 && nl - l <= 4; l--) {
      cells += uint64_t(mgLevels_[l].res.x) * mgLevels_[l].res.y * mgLevels_[l].res.z;
      if(cells > 1984) break; // pyro_mg_fused.comp の MAX_CELLS
      fusedFrom = l;
    }
  }
  ComputePipeline* fusedPipe = nullptr;
  if(fusedFrom < nl) {
    ShaderDefines d;
    if(hasCollider_) d.push_back({"COLLIDER", "1"});
    fusedPipe = &pipeline("pyro/pyro_mg_fused.comp", d);
  }
  auto fused = [&] {
    MGFusedPC f{};
    f.mgP = mgPIdx_, f.mgRhs = mgRhsIdx_, f.mgSolid = mgSolidIdx_, f.openMask = config.openBoundaryMask;
    f.nLevels  = uint32_t(nl - fusedFrom);
    f.mgSmooth = uint32_t(config.mgSmooth), f.mgCoarse = uint32_t(config.mgCoarse);
    for(size_t i = 0; i < f.nLevels; i++) {
      f.res[i]   = glm::uvec4(mgLevels_[fusedFrom + i].res, mgLevels_[fusedFrom + i].offset);
      f.openK[int(i)] = openK(fusedFrom + i);
    }
    dispatch(cmd, *fusedPipe, &f, sizeof(f), {1u, 1u, 1u}, "mg_fused");
  };
  for(int cycle = 0; cycle < config.mgCycles; cycle++) {
    fineSmooth(config.mgSmooth);
    mg(1, 0, 1, 0);
    if(fusedFrom < nl) {
      for(size_t l = 1; l < fusedFrom; l++) {
        coarseSmooth(l, config.mgSmooth);
        mg(3, l, l + 1, 0);
      }
      fused();
      for(size_t l = fusedFrom - 1; l >= 1; l--) {
        mg(4, l, l + 1, 0);
        coarseSmooth(l, config.mgSmooth);
      }
    } else {
      for(size_t l = 1; l + 1 < nl; l++) {
        coarseSmooth(l, config.mgSmooth);
        mg(3, l, l + 1, 0);
      }
      coarseSmooth(nl - 1, config.mgCoarse);
      for(size_t l = nl - 2; l >= 1; l--) {
        mg(4, l, l + 1, 0);
        coarseSmooth(l, config.mgSmooth);
      }
    }
    mg(5, 0, 1, 0);
    fineSmooth(config.mgSmooth);
  }
}

// ── 後処理と高解像度場 ────────────────────────────────────────────────────

void PyroEngine::post(VkCommandBuffer cmd, const detail::PyroSimPC& pc) {
  const PyroConfig& c = config;
  ShaderDefines d;
  if(c.groundBlock) d.push_back({"GROUND_BLOCK", "1"});
  if(locked_.scalars) {
    const bool cooling = c.cooling && c.coolingRate > 0.0f;
    if(cooling) d.push_back({"COOLING", "1"});
    if(cooling && c.radEscape) d.push_back({"RAD_ESCAPE", "1"});
    if(c.stratify) d.push_back({"STRATIFY", "1"});
    if(c.dissipation) d.push_back({"DISSIPATION", "1"});
    if(c.sponge && c.spongeCells > 0) d.push_back({"SPONGE", "1"});
    if(!d.empty() || hasCollider_) d.push_back({"SCALARS", "1"}); // 固体内の場は消す
  }
  if(d.empty()) return;
  if(hasCollider_) d.push_back({"COLLIDER", "1"});
  // RAD_ESCAPE は近傍の密度を読むが、このパス自体が密度を in-place で書くため、
  // そのままでは他スレッドの書き込み前/後のどちらを読むかで結果が実行ごとに変わる。
  // パス前の密度を反対側バッファ (次の移流で上書きされる) へコピーし、近傍はそちらから読む。
  const bool radEscape = locked_.scalars && c.cooling && c.coolingRate > 0.0f && c.radEscape;
  if(radEscape) copySnapshot(cmd, densityName_[cur_], densityName_[1 - cur_]);
  PostPC p{};
  p.velIdx = pc.velIdxA, p.densIdx = pc.densityIdxA, p.tempIdx = pc.temperatureIdxA, p.fuelIdx = pc.fuelIdxA;
  p.densPrevIdx = pc.densityIdxB;
  p.sdfIdx = colliderSDFIdx_, p.cells = pc.cells, p.dt = pc.dt;
  p.res    = glm::uvec4(pc.gridRes, 0u);
  p.cool   = glm::vec4(c.ambientK, c.coolingRate, c.coolingSoot, c.tempDiss);
  p.diss   = glm::vec4(c.densDiss, c.densDissCore, c.fuelDiss, c.spongeRate);
  p.sponge = glm::vec4(float(c.spongeCells), c.stratLapse, c.stratHeight, cellSize);
  p.rad    = glm::vec4(c.radOpacity, c.radLength, 0.0f, 0.0f);
  dispatch(cmd, pipeline("pyro/pyro_post.comp", d), &p, sizeof(p), {nGroups(), 1u, 1u}, "post");
}

void PyroEngine::upres(VkCommandBuffer cmd, float dt) {
  const glm::uvec3 r = gridRes();
  UpresPC p{velIdx_[cur_], densityIdx_[cur_], temperatureIdx_[cur_], flameIdx_, hiDens_[0], hiTemp_[0], hiFlame_[0], hiDens_[1], hiTemp_[1], hiFlame_[1], lowD_, lowT_, lowF_, noiseIdx_, 0u, upresMask_,
            glm::uvec4(r, 0u), glm::vec4(dt, cellSize, config.upresTurb, config.upresRate), glm::vec4(config.upresShell, config.radEscape ? config.radOpacity : 0.0f, config.radLength, time_)};
  static const char* kUpresLabels[4] = {"upres_advect", "upres_low", "upres_correct", "upres_mask"};
  for(int mode : {3, 0, 1, 2}) // 3: 物がある粗いセルの印
    dispatch(cmd, pipeline("pyro/pyro_upres.comp", {{"UPRES_MODE", std::to_string(mode)}}), &p, sizeof(p), grp3(mode == 1 || mode == 3 ? r : r * 2u), kUpresLabels[mode]);
}

// ── GPUパス単位プロファイリング ──────────────────────────────────────────
#ifdef NEBULA_GPU_PROFILING

void PyroEngine::enableGpuProfiling(VkPhysicalDevice physicalDevice) {
  VkPhysicalDeviceProperties props{};
  vkGetPhysicalDeviceProperties(physicalDevice, &props);
  profTsPeriodNs_ = props.limits.timestampPeriod;
  VkQueryPoolCreateInfo qpci{};
  qpci.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
  qpci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
  qpci.queryCount = kProfMaxQueries;
  vkCreateQueryPool(device_, &qpci, nullptr, &profPool_);
  profEnabled_ = true;
}

std::vector<PyroEngine::GpuPassTime> PyroEngine::gpuProfilePasses() {
  std::vector<GpuPassTime> out;
  if(!profEnabled_ || profLabels_.empty()) return out;
  uint32_t n = uint32_t(profLabels_.size()) * 2;
  std::vector<uint64_t> ts(n);
  vkGetQueryPoolResults(device_, profPool_, 0, n, ts.size() * sizeof(uint64_t), ts.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
  std::map<std::string, size_t> index;
  for(size_t i = 0; i < profLabels_.size(); i++) {
    double ms = double(ts[i * 2 + 1] - ts[i * 2]) * profTsPeriodNs_ / 1e6;
    auto [it, added] = index.try_emplace(profLabels_[i], out.size());
    if(added) out.push_back({profLabels_[i], 0.0, 0});
    out[it->second].ms += ms;
    out[it->second].count += 1;
  }
  std::sort(out.begin(), out.end(), [](const GpuPassTime& a, const GpuPassTime& b) { return a.ms > b.ms; });
  return out;
}

void PyroEngine::printGpuProfile() {
  const auto passes = gpuProfilePasses();
  if(passes.empty()) return;
  double total = 0.0;
  for(const auto& p : passes) total += p.ms;
  std::fprintf(stderr, "=== [PyroEngine GPU profile] total=%.4f ms ===\n", total);
  for(const auto& p : passes) {
    std::fprintf(stderr, "  %-26s %9.4f ms  (%5.1f%%, x%d)\n", p.label.c_str(), p.ms, p.ms / total * 100.0, p.count);
  }
}

#endif // NEBULA_GPU_PROFILING

// ── Push Constants 構築 ──────────────────────────────────────────────────

detail::PyroSimPC PyroEngine::buildPC(float dt) const {
  detail::PyroSimPC pc{};
  pc.velIdxA         = velIdx_[cur_];
  pc.velIdxB         = velIdx_[1 - cur_];
  pc.densityIdxA     = densityIdx_[cur_];
  pc.densityIdxB     = densityIdx_[1 - cur_];
  pc.temperatureIdxA = temperatureIdx_[cur_];
  pc.temperatureIdxB = temperatureIdx_[1 - cur_];
  pc.fuelIdxA        = fuelIdx_[cur_];
  pc.fuelIdxB        = fuelIdx_[1 - cur_];
  pc.flameIdx        = flameIdx_;
  pc.pressureIdxA    = pressureIdx_;
  pc.divergenceIdx   = divergenceIdx_;
  pc.colliderSDFIdx  = colliderSDFIdx_;
  pc.expIdx          = expIdx_;
  pc.noiseIdx        = noiseIdx_;
  pc.cells           = totalCells();
  pc.gridRes         = gridRes();
  pc.dt              = dt;
  pc.cellSize        = cellSize;
  pc.worldMin        = glm::vec3(0.0f);
  pc.curlIdx         = curlIdx_;
  pc.forceBufIdx     = forcesIdx_;
  pc.forceCount      = uint32_t(forces_.size());
  pc.openBoundaryMask = config.openBoundaryMask;
  pc.vorticityEps     = config.vorticityEps;
  pc.confinementMax   = config.confinementMax;
  pc.maxSpeed         = config.maxSpeed;
  const glm::quat q   = glm::normalize(body_.rotation);
  for(int k = 0; k < 3; k++) {
    pc.bodyPos[k]    = body_.position[k];
    pc.bodyLinVel[k] = body_.linearVelocity[k];
    pc.bodyAngVel[k] = body_.angularVelocity[k];
    pc.rotMin[k]     = rotMin_[k];
  }
  pc.bodyQuat[0]  = q.x;
  pc.bodyQuat[1]  = q.y;
  pc.bodyQuat[2]  = q.z;
  pc.bodyQuat[3]  = q.w;
  pc.rotSdfIdx    = rotSdfIdx_;
  pc.rotResPacked = rotResPacked_;
  pc.rotCell      = rotCell_;
  pc.solidMaskIdx = solidMaskIdx_;
  return pc;
}

// ── ステップ ──────────────────────────────────────────────────────────────

void PyroEngine::updateForceDefines() {
  ShaderDefines d{{"FORCE_NO_AFFECT_MASK", "1"}}; // グリッドセルに typeFlag は無い
  if(locked_.scalars) d.push_back({"SCALARS", "1"});
  if(locked_.vorticity && config.vorticityEps > 0.0f) d.push_back({"VORTICITY", "1"});
  if(config.maxSpeed > 0.0f) d.push_back({"MAX_SPEED", "1"});
  if(d != extraForceDefines_) {
    extraForceDefines_ = std::move(d);
    forceShaderDirty_  = true;
  }
  compileForceShaderIfDirty();
}

void PyroEngine::step(VkCommandBuffer cmd, float dt) {
  ZoneScoped;
  FrameMark;
  checkConfig();
  const PyroConfig &c = config, &l = locked_;
  if(c.scalars != l.scalars || c.vorticity != l.vorticity || c.expansion != l.expansion || c.macCormack != l.macCormack || c.multigrid != l.multigrid || c.upres != l.upres)
    throw std::runtime_error("PyroEngine: scalars / vorticity / expansion / macCormack / multigrid / upres cannot change after init()");
  updateForceDefines();
  lastPipeline_ = nullptr;
  descBound_    = false;

#ifdef NEBULA_GPU_PROFILING
  if(profEnabled_) {
    vkCmdResetQueryPool(cmd, profPool_, 0, kProfMaxQueries);
    profLabels_.clear();
  }
  profQueryIndex_ = 0;
#endif

  const int n = std::max(1, config.substeps);
  for(int s = 0; s < n; s++) {
    subStep(cmd, dt / float(n));
    if(locked_.upres != 2) continue;
    upresDt_ += dt / float(n);
    if(++upresCount_ >= config.upresEvery) {
      upres(cmd, upresDt_);
      upresDt_ = 0.0f, upresCount_ = 0;
    }
  }
}

void PyroEngine::subStep(VkCommandBuffer cmd, float dt) {
  time_ += dt;
  uploadForces(cmd, dt);
  detail::PyroSimPC pc            = buildPC(dt);
  const ShaderDefines solid = solidDefines();
  auto with = [](ShaderDefines d, const char* name, bool on) {
    if(on) d.push_back({name, "1"});
    return d;
  };

  // ⓪ 移動コライダー: colliderSDF を現在の姿勢で焼き直す。固体が変わったら粗い格子のフラグも作り直す
  if(moving_) dispatchGrid(cmd, pipeline("pyro/pyro_rotate_sdf.comp", solid), pc, "rotate_sdf");
  if(hasCollider_ && (moving_ || solidDirty_)) {
    coarsenSolid(cmd);
    dispatchGrid3D(cmd, pipeline("pyro/pyro_solid_mask.comp"), &pc, sizeof(pc), "solid_mask");
    solidDirty_ = false;
  }

  // ① 発生源
  emit(cmd, pc, dt);

  // ② 燃焼
  if(config.combustion && config.burnRate > 0.0f) {
    // mixing は ±2 近傍の燃料を読むが、このパス自体が燃料を in-place で書くため、
    // そのままでは他スレッドの書き込み前/後のどちらを読むかで結果が実行ごとに変わる。
    // パス前の燃料を反対側バッファ (この後の移流で上書きされる) へコピーし、近傍はそちらから読む。
    if(config.mixing > 0.0f) copySnapshot(cmd, fuelName_[cur_], fuelName_[1 - cur_]);
    CombustPC p{pc.densityIdxA, pc.temperatureIdxA, pc.fuelIdxA, flameIdx_, expIdx_, pc.cells, dt, config.burnRate, config.ignitionK, config.heatK, config.maxTempK, config.sootYield, config.expansionRate, config.flameGain, config.flameDecay, config.mixing, glm::uvec4(pc.gridRes, 0u), pc.fuelIdxB, 0u, 0u, 0u};
    const ShaderDefines d = with(with({}, "COMBUST_MIXING", config.mixing > 0.0f), "EXPANSION", locked_.expansion);
    dispatch(cmd, pipeline("pyro/pyro_combustion.comp", d), &p, sizeof(p), {nGroups(), 1u, 1u}, "combustion");
  }

  // ③ 力 (浮力・風・乱流など) と渦度閉じ込め
  if(locked_.vorticity && config.vorticityEps > 0.0f) dispatchGrid(cmd, pipeline("pyro/pyro_curl.comp"), pc, "curl");
  dispatchGrid(cmd, kForces_, pc, "forces");

  // ④ 圧力投影 (非圧縮化)
  if(hasCollider_) dispatchGrid(cmd, pipeline("pyro/pyro_obstacle_bc.comp", solid), pc, "obstacle_bc");
  dispatchGrid(cmd, pipeline("pyro/pyro_divergence.comp", with(solid, "EXPANSION", locked_.expansion)), pc, "divergence");
  solvePressure(cmd, pc);
  dispatchGrid(cmd, pipeline("pyro/pyro_project.comp", solid), pc, "project");
  if(hasCollider_) dispatchGrid(cmd, pipeline("pyro/pyro_obstacle_bc.comp", solid), pc, "obstacle_bc");

  // ⑤ 移流 (A→B)。MacCormack は補正結果を作業用 C に書いて B と入れ替える
  dispatchGrid3D(cmd, pipeline("pyro/pyro_advect.comp", with(solid, "SCALARS", locked_.scalars)), &pc, sizeof(pc), "advect");
  const int next = 1 - cur_;
  if(locked_.macCormack) {
    AdvectPC p{pc.velIdxA, pc.velIdxB, velC_, pc.densityIdxA, pc.densityIdxB, densityC_, pc.temperatureIdxA, pc.temperatureIdxB, temperatureC_,
               pc.fuelIdxA, pc.fuelIdxB, fuelC_, pc.cells, dt, cellSize, pc.colliderSDFIdx, glm::uvec4(pc.gridRes, 0u)};
    dispatchGrid3D(cmd, pipeline("pyro/pyro_maccormack.comp", with(solid, "SCALARS", locked_.scalars)), &p, sizeof(p), "maccormack");
    std::swap(velIdx_[next], velC_), std::swap(velName_[next], velCName_);
    std::swap(densityIdx_[next], densityC_), std::swap(densityName_[next], densityCName_);
    std::swap(temperatureIdx_[next], temperatureC_), std::swap(temperatureName_[next], temperatureCName_);
    std::swap(fuelIdx_[next], fuelC_), std::swap(fuelName_[next], fuelCName_);
  }
  cur_ = next;

  // ⑥ 冷却・減衰・境界
  pc = buildPC(dt); // 現在値の添字に更新
  post(cmd, pc);
  if(hasCollider_) dispatchGrid(cmd, pipeline("pyro/pyro_obstacle_bc.comp", solid), pc, "obstacle_bc");

  if(moving_ && bodyAutoAdvance_) { // 移動コライダーを一定の線速度・角速度で進める
    body_.position += body_.linearVelocity * dt;
    const float w = glm::length(body_.angularVelocity);
    if(w > 0.0f) body_.rotation = glm::normalize(glm::angleAxis(w * dt, body_.angularVelocity / w) * body_.rotation);
  }
}

// ── ボクセルダンプ ────────────────────────────────────────────────────────

void PyroEngine::readBufferToCPU(VkBuffer src, void* dst, size_t bytes) const {
  VkBufferCreateInfo bci{};
  bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bci.size  = VkDeviceSize(bytes);
  bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;

  VmaAllocationCreateInfo aci{};
  aci.usage = VMA_MEMORY_USAGE_GPU_TO_CPU;
  aci.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT;

  VkBuffer stageBuf;
  VmaAllocation stageAlloc;
  VmaAllocationInfo info;
  vmaCreateBuffer(allocator_, &bci, &aci, &stageBuf, &stageAlloc, &info);

  VkCommandBufferAllocateInfo ai{};
  ai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  ai.commandPool        = cmdPool_;
  ai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 1;
  VkCommandBuffer cmd;
  vkAllocateCommandBuffers(device_, &ai, &cmd);

  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cmd, &bi);

  VkBufferCopy region{0, 0, VkDeviceSize(bytes)};
  vkCmdCopyBuffer(cmd, src, stageBuf, 1, &region);

  vkEndCommandBuffer(cmd);
  VkSubmitInfo si{};
  si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers    = &cmd;
  vkQueueSubmit(queue_, 1, &si, VK_NULL_HANDLE);
  vkQueueWaitIdle(queue_);
  vkFreeCommandBuffers(device_, cmdPool_, 1, &cmd);

  std::memcpy(dst, info.pMappedData, bytes);
  vmaDestroyBuffer(allocator_, stageBuf, stageAlloc);
}

namespace {

// 線形配置の生データから xyz (components=3 は vec4 の w を捨てる) だけを詰め直す。
void appendChannelLinear(const std::vector<uint8_t>& raw, uint32_t components, std::vector<float>& out) {
  const float* src = reinterpret_cast<const float*>(raw.data());
  const size_t n   = raw.size() / (components == 1 ? sizeof(float) : sizeof(glm::vec4));
  out.resize(n * components);
  for(size_t i = 0; i < n; ++i)
    for(uint32_t k = 0; k < components; ++k) out[i * components + k] = src[i * (components == 1 ? 1u : 4u) + k];
}

} // namespace

void PyroEngine::dumpFrame(const std::string& path, float simTime) const {
  const glm::uvec3 realRes   = gridRes();
  const uint32_t cubeCells   = totalCells();
  const uint32_t realCellCnt = realRes.x * realRes.y * realRes.z;

  // sdf は障害物未設定 (hasCollider()==false) だと GPU バッファが存在しないため、
  // その場合のみ GPU 読み戻しをスキップし全セル背景値 (1e6 = 障害物なし) を書く。
  struct Channel {
    const char* name;
    uint32_t components;
    VkBuffer buf;
    bool present;
  };
  const Channel chans[] = {
    {"density", 1u, getDensityBuffer(), locked_.scalars},   {"temperature", 1u, getTemperatureBuffer(), locked_.scalars}, {"fuel", 1u, getFuelBuffer(), locked_.scalars},
    {"flame", 1u, getFlameBuffer(), locked_.scalars},       {"velocity", 3u, getVelocityBuffer(), true},                  {"sdf", 1u, getColliderSDFBuffer(), hasCollider()},
  };

  std::vector<std::vector<float>> linearData(std::size(chans));
  for(size_t i = 0; i < std::size(chans); ++i) {
    const auto& ch = chans[i];
    if(!ch.present) {
      linearData[i].assign(size_t(realCellCnt), std::strcmp(ch.name, "sdf") == 0 ? 1e6f : 0.0f);
      continue;
    }
    const VkDeviceSize elemBytes = ch.components == 1 ? sizeof(float) : sizeof(glm::vec4);
    std::vector<uint8_t> raw(size_t(cubeCells) * elemBytes);
    readBufferToCPU(ch.buf, raw.data(), raw.size());
    appendChannelLinear(raw, ch.components, linearData[i]);
  }

  std::ofstream f(path, std::ios::binary);
  if(!f) throw std::runtime_error("dumpFrame: failed to open " + path);

  f.write("PVX1", 4);
  f.write(reinterpret_cast<const char*>(&realRes.x), sizeof(uint32_t));
  f.write(reinterpret_cast<const char*>(&realRes.y), sizeof(uint32_t));
  f.write(reinterpret_cast<const char*>(&realRes.z), sizeof(uint32_t));
  float cs = cellSize; // 旧 worldSize(単一float)。直方体対応につき意味を cellSize に変更 (バイト数不変)
  f.write(reinterpret_cast<const char*>(&cs), sizeof(float));
  f.write(reinterpret_cast<const char*>(&simTime), sizeof(float));
  uint32_t numChannels = uint32_t(std::size(chans));
  f.write(reinterpret_cast<const char*>(&numChannels), sizeof(uint32_t));

  for(const auto& ch : chans) {
    char name[16] = {};
    std::strncpy(name, ch.name, sizeof(name) - 1);
    f.write(name, sizeof(name));
    f.write(reinterpret_cast<const char*>(&ch.components), sizeof(uint32_t));
  }
  for(const auto& data : linearData) f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size() * sizeof(float)));
}

} // namespace nebula
