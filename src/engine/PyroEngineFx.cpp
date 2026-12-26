// PyroEngine の拡張経路 (fx.enabled=true のときだけ使う)。従来の step() には手を入れない。
#include "PyroEngine.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>

namespace {

constexpr uint32_t kNoiseN = 32; // shaders/pyro_fx_force.comp の NN と一致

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
  uint32_t velIdx, densIdx, tempIdx, fuelIdx, expIdx, shape, setMode, pad0;
  glm::uvec4 res;
  glm::ivec4 offset;
  glm::uvec4 extent;
  glm::vec4 centerCell, sizeDt, values, velRadial, noiseParams, seedPad;
};
struct CombustPC {
  uint32_t densIdx, tempIdx, fuelIdx, flameIdx, expIdx, cells;
  float dt, burnRate, ignitionK, heatK, maxTempK, sootYield, expansion, flameGain, flameDecay, mixing;
  glm::uvec4 res;
};
struct ForcePC {
  uint32_t velIdx, densIdx, tempIdx, flameIdx, noiseIdx, cells;
  float dt, cellSize;
  glm::uvec4 res;
  glm::vec4 buoy, turb, wind, swirlC, swirlP, lift, extra;
  uint32_t curlIdx;
};
struct AdvectPC {
  uint32_t velA, velB, velC, densA, densB, densC, tempA, tempB, tempC, fuelA, fuelB, fuelC, cells;
  float dt, cellSize, pad;
  glm::uvec4 res;
};
struct PostPC {
  uint32_t velIdx, densIdx, tempIdx, fuelIdx, expIdx, sdfIdx, cells;
  float dt;
  glm::uvec4 res;
  glm::vec4 cool, diss, sponge, rad;
};
struct UpresPC {
  uint32_t velIdx, densC, tempC, flameC, densA, tempA, flameA, densB, tempB, flameB, lowD, lowT, lowF, noiseIdx, mode, maskIdx;
  glm::uvec4 res;
  glm::vec4 p0, p1;
};
struct MGPC {
  uint32_t presIdx, divIdx, sdfIdx, expIdx, mgP, mgRhs, mgSolid, mode, offF, offC, color, openMask;
  glm::uvec4 resF, resC;
  glm::vec4 params;
};

uint32_t grp(uint32_t n, uint32_t local) { return (n + local - 1u) / local; }

} // namespace

void PyroEngine::initFx(const std::string& shaderDir) {
  if(channels != kChAll) throw std::runtime_error("PyroEngine: fx requires all channels");
  const uint32_t NC = totalCells();

  velScratch_         = attrBuf_.addAttribute(velScratchName_, sizeof(glm::vec4), NC);
  densityScratch_     = attrBuf_.addAttribute(densityScratchName_, sizeof(float), NC);
  temperatureScratch_ = attrBuf_.addAttribute(temperatureScratchName_, sizeof(float), NC);
  fuelScratch_        = attrBuf_.addAttribute(fuelScratchName_, sizeof(float), NC);
  expIdx_             = attrBuf_.addAttribute("fxExpansion", sizeof(float), NC);

  mgLevels_.clear();
  mgLevels_.push_back({gridRes(), 0u});
  uint32_t coarseCells = 0;
  while(mgLevels_.size() < 7) {
    const glm::uvec3 r = (mgLevels_.back().res + 1u) / 2u;
    if(std::min({r.x, r.y, r.z}) < 4u) break;
    mgLevels_.push_back({r, coarseCells});
    coarseCells += r.x * r.y * r.z;
  }
  coarseCells = std::max(coarseCells, 1u);
  mgPIdx_     = attrBuf_.addAttribute("mgP", sizeof(float), coarseCells);
  mgRhsIdx_   = attrBuf_.addAttribute("mgRhs", sizeof(float), coarseCells);
  mgSolidIdx_ = attrBuf_.addAttribute("mgSolid", sizeof(uint32_t), coarseCells);

  const std::vector<glm::vec4> noise = makeCurlNoise();
  noiseIdx_                          = attrBuf_.addAttribute("fxNoise", sizeof(glm::vec4), uint32_t(noise.size()));
  attrBuf_.upload("fxNoise", noise.data(), noise.size() * sizeof(glm::vec4), cmdPool_, queue_);
  const std::vector<float> zero(std::max(NC, coarseCells) * 4u, 0.0f);
  attrBuf_.upload(velScratchName_, zero.data(), size_t(NC) * sizeof(glm::vec4), cmdPool_, queue_);
  for(const char* n : {densityScratchName_, temperatureScratchName_, fuelScratchName_, "fxExpansion"}) attrBuf_.upload(n, zero.data(), size_t(NC) * sizeof(float), cmdPool_, queue_);
  for(const char* n : {"mgP", "mgRhs", "mgSolid"}) attrBuf_.upload(n, zero.data(), size_t(coarseCells) * sizeof(float), cmdPool_, queue_);

  auto load = [&](ComputePipeline& k, const char* name) { k.init(device_, attrBuf_.descriptorSetLayout, shaderDir + "/" + name + ".spv"); };
  load(kFxSource_, "pyro_fx_source.comp");
  load(kFxCombust_, "pyro_fx_combust.comp");
  load(kFxForce_, "pyro_fx_force.comp");
  load(kFxAdvect_, "pyro_fx_advect.comp");
  load(kFxPost_, "pyro_fx_post.comp");
  load(kFxMG_, "pyro_fx_mg.comp");
  if(fx.upres == 2) initUpres(shaderDir);
}

void PyroEngine::initUpres(const std::string& shaderDir) {
  const uint32_t NC = totalCells(), NH = NC * 8u;
  const std::vector<float> zero(NH, 0.0f);
  auto add = [&](const char* name, uint32_t count) {
    const uint32_t idx = attrBuf_.addAttribute(name, sizeof(float), count);
    attrBuf_.upload(name, zero.data(), size_t(count) * sizeof(float), cmdPool_, queue_);
    return idx;
  };
  hiDens_[0] = add("hiDensA", NH), hiDens_[1] = add("hiDensB", NH);
  hiTemp_[0] = add("hiTempA", NH), hiTemp_[1] = add("hiTempB", NH);
  hiFlame_[0] = add("hiFlameA", NH), hiFlame_[1] = add("hiFlameB", NH);
  lowD_ = add("hiLowD", NC), lowT_ = add("hiLowT", NC), lowF_ = add("hiLowF", NC);
  upresMask_ = add("hiMask", NC);
  kFxUpres_.init(device_, attrBuf_.descriptorSetLayout, shaderDir + "/pyro_fx_upres.comp.spv");
}

void PyroEngine::stepUpres(VkCommandBuffer cmd, float dt) {
  const glm::uvec3 r = gridRes();
  UpresPC p{velIdx_[cur_], densityIdx_[cur_], temperatureIdx_[cur_], flameIdx_, hiDens_[0], hiTemp_[0], hiFlame_[0], hiDens_[1], hiTemp_[1], hiFlame_[1], lowD_, lowT_, lowF_, noiseIdx_, 0u, upresMask_,
            glm::uvec4(r, 0u), glm::vec4(dt, cellSize, fx.upresTurb, fx.upresRate), glm::vec4(fx.upresShell, fx.radOpacity, fx.radLength, fx.time)};
  for(uint32_t mode : {3u, 0u, 1u, 2u}) { // 3: 物がある粗いセルの印
    p.mode             = mode;
    const glm::uvec3 d = mode == 1u || mode == 3u ? r : r * 2u;
    dispatchFx(cmd, kFxUpres_, &p, sizeof(p), grp(d.x, 8), grp(d.y, 8), grp(d.z, 4));
  }
}

void PyroEngine::cleanupFx() {
  for(auto* k : {&kFxSource_, &kFxCombust_, &kFxForce_, &kFxAdvect_, &kFxPost_, &kFxMG_, &kFxUpres_}) k->cleanup();
}

void PyroEngine::uploadCoarseSolid(const std::vector<float>& linearSDF) {
  // 粗いセルは、子がすべて固体のときだけ固体 (薄い壁は粗レベルでは素通しになるが fine のスムージングで解消する)
  std::vector<uint32_t> flags;
  std::vector<uint8_t> prev(linearSDF.size());
  for(size_t i = 0; i < linearSDF.size(); i++) prev[i] = linearSDF[i] < 0.0f;
  for(size_t l = 1; l < mgLevels_.size(); l++) {
    const glm::uvec3 f = mgLevels_[l - 1].res, c = mgLevels_[l].res;
    std::vector<uint8_t> cur(size_t(c.x) * c.y * c.z, 1);
    for(uint32_t z = 0; z < f.z; z++)
      for(uint32_t y = 0; y < f.y; y++)
        for(uint32_t x = 0; x < f.x; x++)
          if(!prev[x + size_t(f.x) * (y + size_t(f.y) * z)]) cur[x / 2 + size_t(c.x) * (y / 2 + size_t(c.y) * (z / 2))] = 0;
    flags.insert(flags.end(), cur.begin(), cur.end());
    prev.swap(cur);
  }
  if(!flags.empty()) attrBuf_.upload("mgSolid", flags.data(), flags.size() * sizeof(uint32_t), cmdPool_, queue_);
}

void PyroEngine::dispatchFx(VkCommandBuffer cmd, ComputePipeline& k, const void* pcData, uint32_t pcSize, uint32_t gx, uint32_t gy, uint32_t gz) {
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipeline);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipelineLayout, 0, 1, &attrBuf_.descriptorSet, 0, nullptr);
  vkCmdPushConstants(cmd, k.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pcSize, pcData);
  vkCmdDispatch(cmd, gx, gy, gz);
  computeBarrier(cmd);
}

void PyroEngine::solvePressureMG(VkCommandBuffer cmd, const PyroSimPC& pc) {
  const size_t nl = mgLevels_.size();
  auto fineSmooth = [&](int sweeps) {
    for(int s = 0; s < sweeps; s++)
      for(uint32_t color = 0; color < 2; color++) {
        PyroSimPC p = pc;
        p.gsColor   = color;
        dispatchPressureGS(cmd, p);
        computeBarrier(cmd);
      }
  };
  if(nl < 2) {
    fineSmooth(numPressureIters);
    return;
  }
  auto openK = [](size_t l) { return float(2u << l) / float((1u << l) + 1u); };
  auto mg = [&](uint32_t mode, size_t lf, size_t lc, uint32_t color) {
    MGPC m{};
    m.presIdx = pressureIdx_, m.divIdx = divergenceIdx_, m.sdfIdx = colliderSDFIdx_, m.expIdx = expIdx_;
    m.mgP = mgPIdx_, m.mgRhs = mgRhsIdx_, m.mgSolid = mgSolidIdx_, m.mode = mode;
    m.offF = mgLevels_[lf].offset, m.offC = mgLevels_[lc].offset, m.color = color, m.openMask = pc.openBoundaryMask;
    m.resF   = glm::uvec4(mgLevels_[lf].res, 0u);
    m.resC   = glm::uvec4(mgLevels_[lc].res, 0u);
    m.params = glm::vec4(openK(lf), cellSize * cellSize, openK(lc), 0.0f);
    const bool overCoarse = mode == 1u || mode == 3u;
    glm::uvec3 r          = overCoarse ? mgLevels_[lc].res : mgLevels_[lf].res;
    if(mode == 2u) r.x = (r.x + 1u) / 2u;
    dispatchFx(cmd, kFxMG_, &m, sizeof(m), grp(r.x, 8), grp(r.y, 8), grp(r.z, 4));
  };
  auto coarseSmooth = [&](size_t l, int sweeps) {
    for(int s = 0; s < sweeps; s++)
      for(uint32_t color = 0; color < 2; color++) mg(2u, l, l, color);
  };
  for(int cycle = 0; cycle < fx.mgCycles; cycle++) {
    fineSmooth(fx.mgSmooth);
    mg(1u, 0, 1, 0);
    for(size_t l = 1; l + 1 < nl; l++) {
      coarseSmooth(l, fx.mgSmooth);
      mg(3u, l, l + 1, 0);
    }
    coarseSmooth(nl - 1, fx.mgCoarse);
    for(size_t l = nl - 2; l >= 1; l--) {
      mg(4u, l, l + 1, 0);
      coarseSmooth(l, fx.mgSmooth);
    }
    mg(5u, 0, 1, 0);
    fineSmooth(fx.mgSmooth);
  }
}

void PyroEngine::stepFx(VkCommandBuffer cmd, float dt) {
#ifdef NEBULA_GPU_PROFILING
  if(profEnabled_) {
    vkCmdResetQueryPool(cmd, profPool_, 0, kProfMaxQueries);
    profLabels_.clear();
  }
  profQueryIndex_ = 0;
#endif
  const int n = std::max(1, numSubsteps);
  for(int s = 0; s < n; s++) {
    stepFxSub(cmd, dt / float(n));
    if(hiDens_[0] == 0) continue;
    upresDt_ += dt / float(n);
    if(++upresCount_ >= fx.upresEvery) {
      stepUpres(cmd, upresDt_);
      upresDt_ = 0.0f, upresCount_ = 0;
    }
  }
}

void PyroEngine::stepFxSub(VkCommandBuffer cmd, float dt) {
  const glm::uvec3 r   = gridRes();
  const uint32_t cells = totalCells();
  const uint32_t g1    = nGroups();
  fx.time += dt;

  PyroSimPC pc          = buildPC(dt);
  pc.densityDissipation = 0.0f; // 減衰は pyro_fx_post で行う
  pc.tempDissipation    = 0.0f;
  pc.rotSdfIdx          = 0u;

  // ① 体積ソース (AABB ごとに dispatch)
  for(const PyroSource& s : fxSources) {
    glm::vec3 half;
    switch(s.shape) {
      case PyroSource::Sphere: half = glm::vec3(s.size.x); break;
      case PyroSource::Cylinder: half = {s.size.x, s.size.x, s.size.z}; break;
      case PyroSource::Ring: half = {s.size.x + s.size.y, s.size.x + s.size.y, s.size.z}; break;
      default: half = s.size; break;
    }
    half *= 1.2f * (1.0f + s.noise); // 凹凸とフォールオフの分の余白
    const glm::ivec3 lo = glm::max(glm::ivec3(glm::floor((s.center - half) / cellSize)), glm::ivec3(0));
    const glm::ivec3 hi = glm::min(glm::ivec3(glm::ceil((s.center + half) / cellSize)), glm::ivec3(r));
    if(hi.x <= lo.x || hi.y <= lo.y || hi.z <= lo.z) continue;
    SourcePC p{};
    p.velIdx = pc.velIdxA, p.densIdx = pc.densityIdxA, p.tempIdx = pc.temperatureIdxA, p.fuelIdx = pc.fuelIdxA, p.expIdx = expIdx_;
    p.shape = uint32_t(s.shape), p.setMode = s.set ? 1u : 0u;
    p.res         = glm::uvec4(r, 0u);
    p.offset      = glm::ivec4(lo, 0);
    p.extent      = glm::uvec4(glm::uvec3(hi - lo), 0u);
    p.centerCell  = glm::vec4(s.center, cellSize);
    p.sizeDt      = glm::vec4(s.size, dt);
    p.values      = glm::vec4(s.density, s.temperature, s.fuel, s.expansion);
    p.velRadial   = glm::vec4(s.velocity, s.radial);
    p.noiseParams = glm::vec4(s.velRate, s.noise, s.breakup, s.noiseScale);
    p.seedPad     = glm::vec4(s.seed, 0.0f, 0.0f, 0.0f);
    dispatchFx(cmd, kFxSource_, &p, sizeof(p), grp(p.extent.x, 8), grp(p.extent.y, 8), grp(p.extent.z, 4));
  }

  // ② 燃焼
  if(fx.burnRate > 0.0f) {
    CombustPC p{pc.densityIdxA, pc.temperatureIdxA, pc.fuelIdxA, flameIdx_, expIdx_, cells, dt, fx.burnRate, fx.ignitionK, fx.heatK, fx.maxTempK, fx.sootYield, fx.expansion, fx.flameGain, fx.flameDecay, fx.mixing, glm::uvec4(gridRes(), 0u)};
    dispatchFx(cmd, kFxCombust_, &p, sizeof(p), g1, 1, 1);
  }

  // ③ 浮力・乱流・風・旋回・渦度閉じ込め
  if(pc.vorticityEps > 0.0f) dispatchAndBarrier(cmd, kCurl_, pc, "curl");
  {
    ForcePC p{};
    p.velIdx = pc.velIdxA, p.densIdx = pc.densityIdxA, p.tempIdx = pc.temperatureIdxA, p.flameIdx = flameIdx_, p.noiseIdx = noiseIdx_, p.cells = cells;
    p.dt = dt, p.cellSize = cellSize;
    p.res    = glm::uvec4(r, 0u);
    p.buoy   = glm::vec4(fx.buoyancy, fx.buoyancySatK, fx.sootWeight, fx.time);
    p.turb   = glm::vec4(fx.turbulence, fx.turbScale, fx.turbEvolve, 0.0f);
    p.wind   = glm::vec4(fx.wind, fx.windRate);
    p.swirlC = glm::vec4(fx.swirlCenter, fx.swirl);
    p.swirlP = glm::vec4(fx.swirlRadius, fx.swirlHeight, fx.swirlInflow, fx.swirlUpdraft);
    p.lift   = glm::vec4(fx.lift, fx.liftHeight, fx.liftMaxVel, fx.swirlRate);
    p.extra  = glm::vec4(fx.windShear, pc.vorticityEps, fx.confinementMax, fx.maxSpeed);
    p.curlIdx = curlIdx_;
    dispatchFx(cmd, kFxForce_, &p, sizeof(p), g1, 1, 1);
  }
  // ④ 圧力投影 (発散源つき)
  dispatchAndBarrier(cmd, kObstacleBC_, pc, "obstacle_bc_pre");
  dispatchAndBarrier(cmd, kDivergence_, pc, "divergence");
  {
    MGPC m{};
    m.divIdx = divergenceIdx_, m.sdfIdx = colliderSDFIdx_, m.expIdx = expIdx_, m.mode = 0u;
    m.resF   = glm::uvec4(r, 0u);
    m.params = glm::vec4(1.0f, cellSize * cellSize, 1.0f, 0.0f);
    dispatchFx(cmd, kFxMG_, &m, sizeof(m), grp(r.x, 8), grp(r.y, 8), grp(r.z, 4));
  }
  if(fx.multigrid) {
    solvePressureMG(cmd, pc);
  } else {
    for(int sweep = 0; sweep < numPressureIters; sweep++)
      for(uint32_t color = 0; color < 2; color++) {
        PyroSimPC ppc = pc;
        ppc.gsColor   = color;
        dispatchAndBarrier(cmd, kPressureGS_, ppc, "pressure_gs");
      }
  }
  dispatchAndBarrier(cmd, kProject_, pc, "project");
  dispatchAndBarrier(cmd, kObstacleBC_, pc, "obstacle_bc_post_proj");

  // ⑤ 移流 (A→B)。MacCormack は補正結果を作業用 C に書いて B と入れ替える
  dispatchAndBarrier(cmd, kAdvect_, pc, "advect");
  const int next = 1 - cur_;
  if(fx.macCormack) {
    AdvectPC p{pc.velIdxA, pc.velIdxB, velScratch_, pc.densityIdxA, pc.densityIdxB, densityScratch_, pc.temperatureIdxA, pc.temperatureIdxB, temperatureScratch_,
               pc.fuelIdxA, pc.fuelIdxB, fuelScratch_, cells, dt, cellSize, 0.0f, glm::uvec4(r, 0u)};
    dispatchFx(cmd, kFxAdvect_, &p, sizeof(p), g1, 1, 1);
    std::swap(velIdx_[next], velScratch_), std::swap(velName_[next], velScratchName_);
    std::swap(densityIdx_[next], densityScratch_), std::swap(densityName_[next], densityScratchName_);
    std::swap(temperatureIdx_[next], temperatureScratch_), std::swap(temperatureName_[next], temperatureScratchName_);
    std::swap(fuelIdx_[next], fuelScratch_), std::swap(fuelName_[next], fuelScratchName_);
  }
  cur_ = next;

  // ⑥ 冷却・減衰・境界
  {
    PostPC p{};
    p.velIdx = velIdx_[cur_], p.densIdx = densityIdx_[cur_], p.tempIdx = temperatureIdx_[cur_], p.fuelIdx = fuelIdx_[cur_];
    p.expIdx = expIdx_, p.sdfIdx = colliderSDFIdx_, p.cells = cells, p.dt = dt;
    p.res    = glm::uvec4(r, 0u);
    p.cool   = glm::vec4(fx.ambientK, fx.cooling, fx.coolingSoot, fx.tempDiss);
    p.diss   = glm::vec4(fx.densDiss, fx.densDissCore, fx.fuelDiss, fx.spongeRate);
    p.sponge = glm::vec4(float(fx.spongeCells), fx.stratLapse, fx.stratHeight, cellSize);
    p.rad    = glm::vec4(fx.radOpacity, fx.radLength, 0.0f, 0.0f);
    dispatchFx(cmd, kFxPost_, &p, sizeof(p), g1, 1, 1);
  }
  PyroSimPC post = pc;
  post.velIdxA   = velIdx_[cur_];
  dispatchAndBarrier(cmd, kObstacleBC_, post, "obstacle_bc_post_advect");
}
