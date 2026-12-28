#include "engine/mpm/MPMEngine.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace nebula {

// F0-2: xyz = 変形勾配 F の列, w = 対角応力 (σ_xx / σ_yy / σ_zz)
// B0-2: xyz = APIC アフィン行列 B の列, w = 非対角応力 (σ_xy / σ_xz / σ_yz)
void MPMEngine::allocParticleExtras(uint32_t N, const glm::uvec3&) {
  if(solidMask != 0u) {
    // 固体側の格子と、引数 (mpm_common.glsl の PHASE_*)
    const uint32_t NC = pc_.hashCells;
    uint32_t words[16] = {};
    words[0]           = attrBuf_.addAttribute("solidMass", sizeof(float), NC);
    words[1]           = attrBuf_.addAttribute("solidMom", sizeof(glm::vec4), NC);
    words[2]           = solidMask;
    std::memcpy(&words[3], &dragTime, 4);
    std::memcpy(&words[4], &phaseFluidRho, 4);
    std::memcpy(&words[5], &phaseSolidRho, 4);
    concAlloc_ = dissolveRate > 0.0f || diffuseRate > 0.0f || settleRate > 0.0f;
    words[6]   = concAlloc_ ? attrBuf_.addAttribute("gridConc", sizeof(float), NC) : 0u;
    std::memcpy(&words[7], &dissolveRate, 4);
    std::memcpy(&words[8], &diffuseRate, 4);
    std::memcpy(&words[9], &settleRate, 4);
    std::memcpy(&words[10], &settleFloor, 4);
    words[11] = attrBuf_.addAttribute("gridVol", sizeof(float), NC);
    phaseIdx_ = attrBuf_.addAttribute("phase", sizeof(uint32_t), 16);
    attrBuf_.upload("phase", words, sizeof(words), cmdPool_, queue_);
  }
  pc_.F0Idx       = attrBuf_.addAttribute("F0", sizeof(glm::vec4), N);
  pc_.F1Idx       = attrBuf_.addAttribute("F1", sizeof(glm::vec4), N);
  pc_.F2Idx       = attrBuf_.addAttribute("F2", sizeof(glm::vec4), N);
  pc_.B0Idx       = attrBuf_.addAttribute("B0", sizeof(glm::vec4), N);
  pc_.B1Idx       = attrBuf_.addAttribute("B1", sizeof(glm::vec4), N);
  pc_.B2Idx       = attrBuf_.addAttribute("B2", sizeof(glm::vec4), N);
  pc_.alphaIdx    = attrBuf_.addAttribute("alpha", 2 * sizeof(float), N);
  pc_.mu_lame     = E / (2.0f * (1.0f + nu));
  pc_.lambda_lame = E * nu / ((1.0f + nu) * (1.0f - 2.0f * nu));
  if(separation > 0.0f) {
    // [0,H)=バケットの粒子数, [H,9H)=粒子番号 (1 バケット 8 個), 続く 4N = 移動量 (mpm_separate.comp と同じ並び)
    separateBuckets_ = 1024u;
    while(separateBuckets_ < N) separateBuckets_ <<= 1u;
    separateIdx_ = attrBuf_.addAttribute("separate", sizeof(uint32_t), separateBuckets_ * 9u + 4u * N);
  }
}

uint32_t MPMEngine::configFeatures() const {
  uint32_t f = 0;
  if(phaseIdx_ != 0u) f |= MPMFeature::TWO_PHASE;
  if(phaseIdx_ != 0u && concAlloc_) f |= MPMFeature::CONCENTRATION;
  if(surfaceTension > 0.0f) f |= MPMFeature::SURFACE_TENSION;
  return f;
}

void MPMEngine::setConcentration(const std::vector<float>& conc) {
  if(conc.empty()) return;
  std::vector<float> v(2 * conc.size(), 0.0f);
  for(size_t i = 0; i < conc.size(); i++) v[2 * i] = conc[i];
  attrBuf_.uploadAt("alpha", v.data(), VkDeviceSize(v.size()) * sizeof(float), 0, cmdPool_, queue_);
}

static const char* kStateNames[] = {"F0", "F1", "F2", "B0", "B1", "B2", "alpha"};
static VkDeviceSize stateStride(int k) { return k < 6 ? sizeof(glm::vec4) : 2 * sizeof(float); }

std::vector<std::pair<VkBuffer, VkDeviceSize>> MPMEngine::getStateBuffers() const {
  std::vector<std::pair<VkBuffer, VkDeviceSize>> out;
  for(int k = 0; k < 7; k++) out.emplace_back(attrBuf_.getBuffer(kStateNames[k]), stateStride(k));
  return out;
}

void MPMEngine::setState(const std::vector<std::vector<uint8_t>>& state) {
  for(int k = 0; k < 7 && k < int(state.size()); k++)
    if(!state[k].empty()) attrBuf_.uploadAt(kStateNames[k], state[k].data(), state[k].size(), 0, cmdPool_, queue_);
}

void MPMEngine::afterG2P(VkCommandBuffer cmd, const detail::MPMSimPC& pc) {
  if(separation <= 0.0f || nParticles_ == 0 || ++substepCount_ % uint32_t(std::max(1, separationInterval)) != 0) return;
  detail::MPMSimPC s         = pc;
  s.phaseIdx         = separateIdx_;
  s.sortIdx          = 0;
  s.sortBuckets      = solidMask;
  s.p0_mcc           = separation;
  s.plasticModel     = separationMask;
  s.colliderForceIdx = maxParticles_;
  for(uint32_t pass = 0; pass < 4; pass++) {
    s.forceCount = pass;
    dispatchMPM(cmd, kSeparate_, s, pass == 0 ? separateBuckets_ : nParticles_);
    computeBarrier(cmd);
  }
}

void MPMEngine::cleanupDerived() {
  if(separation > 0.0f) kSeparate_.cleanup();
  concAlloc_ = false;
  separateIdx_ = separateBuckets_ = phaseIdx_ = 0;
  substepCount_ = 0;
}

MaterialParams MPMEngine::defaultMaterial() const {
  MaterialParams m = presetJelly(E, nu, rho0);
  m.model          = 0; // ELASTIC をデフォルト
  m.M_friction     = M_friction;
  m.q_cohesion     = q_cohesion;
  m.q_max          = q_max;
  return m;
}

// maxParticles 未指定のとき、ドメイン中央付近に gridRes 解像度のブロックをシードする
void MPMEngine::onInitParticles(const std::string& shaderDir) {
  if(separation > 0.0f) kSeparate_.init(device_, attrBuf_.descriptorSetLayout, shaderDir + "/mpm/mpm_separate.comp.spv");
  if(nParticles_ == 0) return;
  const glm::uvec3 gr   = pc_.gridRes;
  const float blockFrac = 0.40f;
  const float minDomain = std::min({domainSize.x, domainSize.y, domainSize.z});
  const float sp        = minDomain * blockFrac / float(std::max({gr.x, gr.y, gr.z}));
  const float Vp        = sp * sp * sp;

  const float cx = domainSize.x * 0.5f;
  const float cy = domainSize.y * 0.5f;
  const float cz = domainSize.z * 0.70f; // 高さ (Z-up)

  const float halfX = sp * float(gr.x - 1) / 2.0f;
  const float halfY = sp * float(gr.y - 1) / 2.0f;
  const float halfZ = sp * float(gr.z - 1) / 2.0f;

  std::vector<glm::vec4> pos(nParticles_);
  std::vector<glm::vec4> vel(nParticles_, glm::vec4(0.0f));
  uint32_t idx = 0;
  for(uint32_t iz = 0; iz < gr.z; iz++)
    for(uint32_t iy = 0; iy < gr.y; iy++)
      for(uint32_t ix = 0; ix < gr.x; ix++, idx++)
        pos[idx] = glm::vec4(cx - halfX + ix * sp, cy - halfY + iy * sp, cz - halfZ + iz * sp, Vp);
  uploadNewParticles_(pos.data(), vel.data(), nParticles_, 0);
}

void MPMEngine::initNewParticleExtras(uint32_t first, uint32_t count) {
  const VkDeviceSize byteOff = VkDeviceSize(first) * sizeof(glm::vec4);
  auto up                    = [&](const char* name, const std::vector<glm::vec4>& v) {
    attrBuf_.uploadAt(name, v.data(), VkDeviceSize(count) * sizeof(glm::vec4), byteOff, cmdPool_, queue_);
  };
  up("F0", std::vector<glm::vec4>(count, glm::vec4(1, 0, 0, 0)));
  up("F1", std::vector<glm::vec4>(count, glm::vec4(0, 1, 0, 0)));
  up("F2", std::vector<glm::vec4>(count, glm::vec4(0, 0, 1, 0)));
  const std::vector<glm::vec4> zero(count, glm::vec4(0));
  up("B0", zero);
  up("B1", zero);
  up("B2", zero);
  const std::vector<float> alpha(2 * size_t(count), 0.0f);
  attrBuf_.uploadAt("alpha", alpha.data(), VkDeviceSize(count) * 2 * sizeof(float), VkDeviceSize(first) * 2 * sizeof(float), cmdPool_, queue_);
}

void MPMEngine::fillPC(detail::MPMSimPC& pc) const {
  pc.M_friction   = M_friction;
  pc.q_cohesion   = q_cohesion;
  pc.q_max        = q_max;
  pc.plasticModel = plasticModel;
  pc.phaseIdx     = phaseIdx_;
  pc.surfaceTension = surfaceTension;
}

} // namespace nebula
