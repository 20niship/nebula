#include "LBMEngine.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "LBMOutput.h"

namespace {

bool isFiniteVal(double v) { return std::isfinite(v); }
bool isFiniteVal3(const std::array<double, 3>& v) { return isFiniteVal(v[0]) && isFiniteVal(v[1]) && isFiniteVal(v[2]); }

void normalizeConfig(lbm::Config& cfg) {
  const lbm::LatticeInfo& info = lbm::latticeInfo(cfg.lattice);
  if(info.dim == 2) {
    cfg.nz          = 1;
    cfg.tiles[2]    = 1;
    cfg.periodic[2] = true;
  }
}

std::array<int, 3> haloVec(const lbm::LatticeInfo& info) {
  return {info.maxSpeed, info.maxSpeed, info.dim == 3 ? info.maxSpeed : 0};
}

// 軸方向のタイル分割 (原点, サイズ) を返す
std::vector<std::pair<int, int>> splitAxis(int n, int tiles) {
  std::vector<std::pair<int, int>> out;
  const int base = n / tiles, rem = n % tiles;
  int pos = 0;
  for(int t = 0; t < tiles; ++t) {
    const int size = base + (t < rem ? 1 : 0);
    out.push_back({pos, size});
    pos += size;
  }
  return out;
}

float decodeHalf(uint16_t h) {
  const uint32_t sign = (h >> 15) & 1u;
  const uint32_t exp  = (h >> 10) & 0x1fu;
  const uint32_t frac = h & 0x3ffu;
  float v;
  if(exp == 0) {
    v = std::ldexp(static_cast<float>(frac) / 1024.0f, -14);
  } else if(exp == 31) {
    v = frac ? std::numeric_limits<float>::quiet_NaN()
             : std::numeric_limits<float>::infinity();
  } else {
    v = std::ldexp(1.0f + static_cast<float>(frac) / 1024.0f, static_cast<int>(exp) - 15);
  }
  return sign ? -v : v;
}

// Collider プリミティブの世界座標 AABB [m]。平面 (無限) とメッシュ SDF
// (ローカル範囲がここでは分からない) は false (全領域 dispatch に戻す)。
bool colliderWorldAABB(const ColliderPrimitive& c, glm::vec3& mn, glm::vec3& mx) {
  const glm::vec3 pos(c.px, c.py, c.pz);
  switch(static_cast<ColliderType>(c.type)) {
    case ColliderType::SPHERE:
      mn = pos - glm::vec3(c.radius);
      mx = pos + glm::vec3(c.radius);
      return true;
    case ColliderType::CAPSULE: {
      const glm::vec3 end = pos + glm::vec3(c.nx, c.ny, c.nz);
      mn = glm::min(pos, end) - glm::vec3(c.radius);
      mx = glm::max(pos, end) + glm::vec3(c.radius);
      return true;
    }
    case ColliderType::BOX: {
      const glm::mat3 r = glm::mat3_cast(glm::quat(c.qw, c.qx, c.qy, c.qz));
      const glm::vec3 half(c.nx, c.ny, c.nz);
      glm::vec3 ext(0.0f);
      for(int row = 0; row < 3; ++row)
        for(int col = 0; col < 3; ++col) ext[row] += std::abs(r[col][row]) * half[col];
      mn = pos - ext;
      mx = pos + ext;
      return true;
    }
    case ColliderType::CYLINDER: {
      const glm::vec3 axis =
          glm::quat(c.qw, c.qx, c.qy, c.qz) * glm::vec3(0.0f, 0.0f, 1.0f);
      glm::vec3 ext(0.0f);
      for(int i = 0; i < 3; ++i)
        ext[i] = c.nz * std::abs(axis[i]) +
                 c.radius * std::sqrt(std::max(0.0f, 1.0f - axis[i] * axis[i]));
      mn = pos - ext;
      mx = pos + ext;
      return true;
    }
    default:
      return false; // PLANE / MESH_SDF
  }
}

const char* latticeDefine(lbm::Lattice lattice) {
  switch(lattice) {
    case lbm::Lattice::D2Q5: return "LBM_LATTICE_D2Q5";
    case lbm::Lattice::D2Q9: return "LBM_LATTICE_D2Q9";
    case lbm::Lattice::D2Q13: return "LBM_LATTICE_D2Q13";
    case lbm::Lattice::D2Q17: return "LBM_LATTICE_D2Q17";
    case lbm::Lattice::D2Q21: return "LBM_LATTICE_D2Q21";
    case lbm::Lattice::D3Q7: return "LBM_LATTICE_D3Q7";
    case lbm::Lattice::D3Q13: return "LBM_LATTICE_D3Q13";
    case lbm::Lattice::D3Q15: return "LBM_LATTICE_D3Q15";
    case lbm::Lattice::D3Q19: return "LBM_LATTICE_D3Q19";
    case lbm::Lattice::D3Q27: return "LBM_LATTICE_D3Q27";
    case lbm::Lattice::D3Q33: return "LBM_LATTICE_D3Q33";
    case lbm::Lattice::D3Q39: return "LBM_LATTICE_D3Q39";
  }
  return "LBM_LATTICE_D3Q19";
}

} // namespace

void LBMEngine::validateConfig(const lbm::Config& cfgIn) {
  lbm::Config cfg = cfgIn;
  normalizeConfig(cfg);
  const lbm::LatticeInfo& info = lbm::latticeInfo(cfg.lattice);
  const std::string name       = info.name;
  auto fail = [](const std::string& msg) { throw std::runtime_error("LBMEngine: " + msg); };

  if(cfg.nx < 1 || cfg.ny < 1 || cfg.nz < 1) fail("grid size must be positive");
  if(!isFiniteVal(cfg.tau) || cfg.tau <= 0.5) fail("tau must be finite and > 0.5");
  if(!isFiniteVal(cfg.lesCs) || cfg.lesCs < 0.0) fail("lesCs must be finite and >= 0");
  if(!isFiniteVal3(cfg.bodyForce)) fail("bodyForce must be finite");
  if(!isFiniteVal3(cfg.solidVelocity)) fail("solidVelocity must be finite");
  for(const auto& face : cfg.faces) {
    if(!isFiniteVal3(face.velocity)) fail("face velocity must be finite");
    if(face.type == lbm::FaceBC::ZouHeDensity && (!isFiniteVal(face.density) || face.density <= 0.0))
      fail("Zou-He density must be finite and > 0");
  }
  if(cfg.collision == lbm::Collision::Regularized && !info.isotropy4)
    fail(name + " lacks 4th-order isotropy; regularized collision is not valid "
                "(use BGK/TRT, or a lattice with 4th-order isotropy)");
  if(cfg.les && !info.isotropy4)
    fail(name + " lacks 4th-order isotropy; Smagorinsky LES stress estimate is not valid");
  for(int axis = 0; axis < info.dim; ++axis) {
    if(cfg.periodic[axis]) continue;
    for(int side = 0; side < 2; ++side) {
      if(cfg.faces[axis * 2 + side].type == lbm::FaceBC::Wall) continue;
      if(!info.zouHeOk)
        fail(name + " does not support Zou-He boundaries (diffusion lattice or "
                    "multi-speed lattice with max speed > 1; unknown populations "
                    "extend beyond one boundary layer). Use wall/periodic faces "
                    "or a max-speed-1 lattice (D2Q9/D3Q13/D3Q15/D3Q19/D3Q27)");
    }
  }
  if(cfg.brickSize < 0 || cfg.brickSize == 1) fail("brickSize must be 0 (disabled) or >= 2");
  const bool decomposed = cfg.tiles[0] > 1 || cfg.tiles[1] > 1 || cfg.tiles[2] > 1;
  if(cfg.brickSize > 0 && decomposed)
    fail("sparse brick skipping cannot be combined with domain decomposition");
  const int dims[3] = {cfg.nx, cfg.ny, cfg.nz};
  for(int axis = 0; axis < 3; ++axis) {
    if(cfg.tiles[axis] < 1) fail("tiles must be >= 1 on every axis");
    if(cfg.tiles[axis] > dims[axis]) fail("tiles exceed grid size on an axis");
    if(cfg.tiles[axis] > 1 && dims[axis] / cfg.tiles[axis] < info.maxSpeed)
      fail("tile size must be >= lattice max speed on decomposed axes "
           "(halo exchange covers one neighbour tile)");
  }
  if(decomposed && cfg.streaming == lbm::Streaming::AA)
    fail("domain decomposition requires AB streaming (AA slot ownership is "
         "phase-dependent across tile boundaries)");
  const size_t cells = static_cast<size_t>(cfg.nx) * cfg.ny * cfg.nz;
  if(cells > std::numeric_limits<uint32_t>::max() / 4)
    fail("grid too large for uint32 shader indexing");
  const auto hv = haloVec(info);
  for(const auto& sx : splitAxis(cfg.nx, cfg.tiles[0]))
    for(const auto& sy : splitAxis(cfg.ny, cfg.tiles[1]))
      for(const auto& sz : splitAxis(cfg.nz, cfg.tiles[2])) {
        const size_t internal = static_cast<size_t>(sx.second + 2 * hv[0]) *
                                static_cast<size_t>(sy.second + 2 * hv[1]) *
                                static_cast<size_t>(sz.second + 2 * hv[2]);
        const size_t planes =
            (cfg.storage == lbm::Storage::FP16) ? static_cast<size_t>((info.q + 1) / 2)
                                                : static_cast<size_t>(info.q);
        if(internal > std::numeric_limits<uint32_t>::max() / std::max<size_t>(planes, 1) ||
           internal > std::numeric_limits<uint32_t>::max() / static_cast<size_t>(info.q))
          fail("tile internal cell count too large for uint32 shader indexing");
      }
  const size_t nTiles = static_cast<size_t>(cfg.tiles[0]) * cfg.tiles[1] * cfg.tiles[2];
  const size_t perTile = (cfg.streaming == lbm::Streaming::AB) ? 3 : 2;
  size_t buffers = nTiles * perTile + 2; // + macro / init-field の遅延確保分
  if(cfg.brickSize > 0) buffers += 1;
  if(cfg.computeSolidForce) buffers += 2;
  if(buffers > MAX_BINDLESS_BUFFERS)
    fail("bindless buffer count would exceed MAX_BINDLESS_BUFFERS (" +
         std::to_string(MAX_BINDLESS_BUFFERS) +
         "); reduce tiles or disable auxiliary features");
}

ShaderDefines LBMEngine::baseDefines() const {
  ShaderDefines defines;
  defines.push_back({latticeDefine(config.lattice), "1"});
  switch(config.collision) {
    case lbm::Collision::BGK: defines.push_back({"LBM_COLLISION_BGK", "1"}); break;
    case lbm::Collision::TRT: defines.push_back({"LBM_COLLISION_TRT", "1"}); break;
    case lbm::Collision::Regularized:
      defines.push_back({"LBM_COLLISION_REGULARIZED", "1"});
      break;
  }
  defines.push_back({config.streaming == lbm::Streaming::AA ? "LBM_STREAMING_AA"
                                                            : "LBM_STREAMING_AB",
                     "1"});
  if(config.storage == lbm::Storage::FP16) {
    defines.push_back({"LBM_STORAGE_FP16", "1"});
    if(fp16Native_) defines.push_back({"LBM_FP16_NATIVE", "1"});
  } else {
    defines.push_back({"LBM_STORAGE_FP32", "1"});
  }
  if(config.les) defines.push_back({"LBM_LES", "1"});
  // Phase 1 切り分けベンチ専用 define (既定は空 = 従来どおり)
  for(const std::string& d : benchDefines) {
    const size_t eq = d.find('=');
    const std::string name = d.substr(0, eq);
    const std::string value = (eq == std::string::npos) ? "1" : d.substr(eq + 1);
    if(name.rfind("LBM_BENCH_", 0) != 0 && name != "LBM_WORKGROUP")
      throw std::runtime_error("LBMEngine::benchDefines: only LBM_BENCH_* and "
                               "LBM_WORKGROUP are allowed, got '" + name + "'");
    if(value.empty())
      throw std::runtime_error("LBMEngine::benchDefines: empty value in '" + d + "'");
    defines.push_back({name, value});
  }
  return defines;
}

bool LBMEngine::hasBenchDefine(const char* name) const {
  for(const std::string& d : benchDefines)
    if(d == name || d.rfind(std::string(name) + "=", 0) == 0) return true;
  return false;
}

LBMEngine::PipelineSet& LBMEngine::pipelines() { return pipelineCache_.at(variantKey_); }

ComputePipeline& LBMEngine::forceTargetPipeline() { return pipelines().step; }

void LBMEngine::createPipelines() {
  const ShaderDefines base = baseDefines();
  ShaderDefines stepDefines = base;
  if(config.brickSize > 0) stepDefines.push_back({"LBM_SPARSE", "1"});
  if(config.computeSolidForce) stepDefines.push_back({"LBM_SOLID_FORCE", "1"});
  if(collidersEnabled_) stepDefines.push_back({"LBM_COLLIDERS", "1"});

  std::string key;
  for(const auto& d : stepDefines) key += d.first + "=" + d.second + ";";
  variantKey_ = key;
  if(pipelineCache_.count(key)) return; // variant キャッシュ命中
  PipelineSet& set = pipelineCache_[key];
  auto load = [&](ComputePipeline& k, const char* file, const ShaderDefines& defines) {
    k.init(device_, attrBuf_.descriptorSetLayout, shaderDir_ + "/" + file + ".spv", defines);
  };
  load(set.step, "lbm_step.comp", stepDefines);
  if(hasBenchDefine("LBM_BENCH_SPLIT_PIPELINE")) {
    // Phase 1 追加切り分け: fast/slow を別 pipeline に分ける試作。
    ShaderDefines fastDefines = stepDefines;
    fastDefines.push_back({"LBM_BENCH_SPLIT_FAST", "1"});
    load(set.stepFast, "lbm_step.comp", fastDefines);
    ShaderDefines slowDefines = stepDefines;
    slowDefines.push_back({"LBM_BENCH_SPLIT_SLOW", "1"});
    load(set.stepSlow, "lbm_step.comp", slowDefines);
  }
  if(hasZouHe_) load(set.zouHe, "lbm_zouhe.comp", base);
  load(set.macro, "lbm_macroscopic.comp", base);
  load(set.init, "lbm_init.comp", base);
  if(decomposed_) load(set.halo, "lbm_halo.comp", base);
  if(!decomposed_) {
    ShaderDefines preDefines = base;
    preDefines.push_back({"LBM_PERIODIC_HALO_PRE", "1"});
    load(set.periodicHaloPre, "lbm_periodic_halo.comp", preDefines);
    ShaderDefines postDefines = base;
    postDefines.push_back({"LBM_PERIODIC_HALO_POST", "1"});
    load(set.periodicHaloPost, "lbm_periodic_halo.comp", postDefines);
  }
  if(config.computeSolidForce) load(set.reduce, "lbm_reduce.comp", base);
  if(collidersEnabled_) {
    // 既定は物体 AABB だけ dispatch する版 (Phase 1 実測で速度が戻り、
    // 結果は全領域版と一致)。全領域版はフォールバック用に併せて持つ
    // (AABB 版は箱 dispatch 前提のため、フォールバック時に使えない)。
    load(set.collider, "lbm_collider.comp", base);
    ShaderDefines aabbDefines = base;
    aabbDefines.push_back({"LBM_COLLIDER_AABB", "1"});
    load(set.colliderAABB, "lbm_collider.comp", aabbDefines);
  }
}

uint32_t LBMEngine::addAuxBuffer(const std::string& name, size_t bytes, size_t& actualBytes) {
  const VkDeviceSize elem = fp16Native_ ? 2 : 4;
  const uint32_t count    = static_cast<uint32_t>((bytes + elem - 1) / elem);
  actualBytes             = static_cast<size_t>(count) * elem;
  return attrBuf_.addAttribute(name, elem, count);
}

void LBMEngine::init(VkDevice device, VmaAllocator allocator, VkDescriptorPool descriptorPool,
                     VkCommandPool cmdPool, VkQueue queue, const std::string& shaderDir,
                     bool fp16NativeSupported) {
  normalizeConfig(config);
  validateConfig(config);
  validateUnits();
  for(const auto& e : emitters_) validateEmitter(*e);
  const lbm::LatticeInfo& info = lbm::latticeInfo(config.lattice);
  shaderDir_  = shaderDir;
  fp16Native_ = fp16NativeSupported && config.storage == lbm::Storage::FP16;
  decomposed_ = config.tiles[0] > 1 || config.tiles[1] > 1 || config.tiles[2] > 1;
  hasZouHe_   = false;
  for(int axis = 0; axis < info.dim; ++axis) {
    if(config.periodic[axis]) continue;
    if(config.faces[axis * 2].type != lbm::FaceBC::Wall ||
       config.faces[axis * 2 + 1].type != lbm::FaceBC::Wall)
      hasZouHe_ = true;
  }
  if(solidMask_.size() != cells()) solidMask_.assign(cells(), 0);
  if(inactiveMask_.size() != cells()) inactiveMask_.assign(cells(), 0);

  initEngineBase(device, allocator, descriptorPool, cmdPool, queue);

  const auto hv    = haloVec(info);
  const auto splitX = splitAxis(config.nx, config.tiles[0]);
  const auto splitY = splitAxis(config.ny, config.tiles[1]);
  const auto splitZ = splitAxis(config.nz, config.tiles[2]);
  tiles_.clear();
  int tileIndex = 0;
  for(const auto& sz : splitZ)
    for(const auto& sy : splitY)
      for(const auto& sx : splitX) {
        Tile tile;
        tile.origin   = {sx.first, sy.first, sz.first};
        tile.size     = {sx.second, sy.second, sz.second};
        tile.internal = {sx.second + 2 * hv[0], sy.second + 2 * hv[1], sz.second + 2 * hv[2]};
        tile.internalCells = static_cast<size_t>(tile.internal[0]) * tile.internal[1] *
                             tile.internal[2];
        const std::string suffix = "_t" + std::to_string(tileIndex++);
        VkDeviceSize elem;
        uint32_t count;
        if(config.storage == lbm::Storage::FP16 && fp16Native_) {
          elem  = 2;
          count = static_cast<uint32_t>(static_cast<size_t>(info.q) * tile.internalCells);
        } else if(config.storage == lbm::Storage::FP16) {
          elem  = 4;
          count = static_cast<uint32_t>(static_cast<size_t>((info.q + 1) / 2) *
                                        tile.internalCells);
        } else {
          elem  = 4;
          count = static_cast<uint32_t>(static_cast<size_t>(info.q) * tile.internalCells);
        }
        tile.distBytes   = static_cast<size_t>(elem) * count;
        tile.distName[0] = "lbmDistA" + suffix;
        tile.distIdx[0]  = attrBuf_.addAttribute(tile.distName[0], elem, count);
        if(config.streaming == lbm::Streaming::AB) {
          tile.distName[1] = "lbmDistB" + suffix;
          tile.distIdx[1]  = attrBuf_.addAttribute(tile.distName[1], elem, count);
        } else {
          tile.distName[1] = tile.distName[0];
          tile.distIdx[1]  = tile.distIdx[0];
        }
        const VkDeviceSize flagElem = fp16Native_ ? 2 : 4;
        const uint32_t flagCount =
            static_cast<uint32_t>((tile.internalCells + flagElem - 1) / flagElem);
        tile.flagsBytes = static_cast<size_t>(flagElem) * flagCount;
        tile.flagsName  = "lbmFlags" + suffix;
        tile.flagsIdx   = attrBuf_.addAttribute(tile.flagsName, flagElem, flagCount);
        tiles_.push_back(tile);
      }

  if(config.brickSize > 0) {
    const int bs = config.brickSize;
    totalBricks_ = ((config.nx + bs - 1) / bs) * ((config.ny + bs - 1) / bs) *
                   ((config.nz + bs - 1) / bs);
    brickListIdx_ = addAuxBuffer("lbmBrickList", static_cast<size_t>(totalBricks_) * 12,
                                 brickListBytes_);
    hasBrickList_ = true;
  }
  if(config.computeSolidForce) {
    forceScratchIdx_ =
        addAuxBuffer("lbmForceScratch", cells() * 12, forceScratchBytes_);
    hasForceScratch_ = true;
    const size_t partials = (cells() + 255) / 256;
    forcePartialsIdx_ =
        addAuxBuffer("lbmForcePartials", partials * 16, forcePartialsBytes_);
    hasForcePartials_ = true;
  }

  if(collidersEnabled_) ensureColliderBuffers();
  createPipelines();
  descriptorSetLayout = attrBuf_.descriptorSetLayout;
  descriptorSet       = attrBuf_.descriptorSet;
  initialized_        = true;
  uploadFlagsAndInitial();
}

void LBMEngine::cleanup() {
  for(auto& kv : pipelineCache_) {
    kv.second.step.cleanup();
    kv.second.stepFast.cleanup();
    kv.second.stepSlow.cleanup();
    kv.second.colliderAABB.cleanup();
    kv.second.zouHe.cleanup();
    kv.second.macro.cleanup();
    kv.second.init.cleanup();
    kv.second.halo.cleanup();
    kv.second.periodicHaloPre.cleanup();
    kv.second.periodicHaloPost.cleanup();
    kv.second.reduce.cleanup();
    kv.second.collider.cleanup();
    for(int i = 0; i < 5; ++i) kv.second.emit[i].cleanup();
  }
  pipelineCache_.clear();
  variantKey_.clear();
  cleanupEngineBase();
  tiles_.clear();
  initialized_ = false;
  hasMacro_ = hasInitField_ = hasBrickList_ = false;
  hasForceScratch_ = hasForcePartials_ = false;
  macroBytes_ = initFieldBytes_ = brickListBytes_ = 0;
  forceScratchBytes_ = forcePartialsBytes_ = 0;
  totalBricks_ = 0;
  activeBricks_.clear();
  prevRecordedColliders_.clear();
  hasColliderBuffers_ = false;
  colliderIdx_        = 0;
  colliderBytes_      = 0;
  nextMeshSDFId_      = 0;
  meshSDFBytes_       = 0;
  collidersDirty_     = collidersEnabled_;
  emitterStepsDone_.assign(emitters_.size(), 0);
  descriptorSetLayout = VK_NULL_HANDLE;
  descriptorSet       = VK_NULL_HANDLE;
}

void LBMEngine::setSolidMask(const std::vector<uint8_t>& mask) {
  normalizeConfig(config);
  if(mask.size() != cells()) throw std::runtime_error("LBMEngine::setSolidMask: size mismatch");
  solidMask_ = mask;
  if(initialized_) uploadFlagsAndInitial();
}

void LBMEngine::setSolidSDF(const std::vector<float>& sdf) {
  normalizeConfig(config);
  if(sdf.size() != cells()) throw std::runtime_error("LBMEngine::setSolidSDF: size mismatch");
  std::vector<uint8_t> mask(cells());
  for(size_t i = 0; i < cells(); ++i) mask[i] = (sdf[i] < 0.0f) ? 1 : 0;
  setSolidMask(mask);
}

void LBMEngine::setInactiveMask(const std::vector<uint8_t>& mask) {
  normalizeConfig(config);
  if(mask.size() != cells())
    throw std::runtime_error("LBMEngine::setInactiveMask: size mismatch");
  inactiveMask_ = mask;
  if(initialized_) uploadFlagsAndInitial();
}

void LBMEngine::initializeUniform(double rho, std::array<double, 3> u) {
  if(!isFiniteVal(rho) || rho <= 0.0 || !isFiniteVal3(u))
    throw std::runtime_error("LBMEngine::initializeUniform: rho must be > 0 and u finite");
  initialField_ = nullptr;
  uniformRho_   = rho;
  uniformU_     = u;
  if(initialized_) uploadFlagsAndInitial();
}

void LBMEngine::initializeField(
    const std::function<void(int, int, int, double& rho, std::array<double, 3>& u)>& fn) {
  initialField_ = fn;
  if(initialized_) uploadFlagsAndInitial();
}

void LBMEngine::runSync(const std::function<void(VkCommandBuffer)>& record) {
  VkCommandBufferAllocateInfo cai{};
  cai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cai.commandPool        = cmdPool_;
  cai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cai.commandBufferCount = 1;
  VkCommandBuffer cmd;
  vkAllocateCommandBuffers(device_, &cai, &cmd);
  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cmd, &begin);
  record(cmd);
  vkEndCommandBuffer(cmd);
  VkSubmitInfo submit{};
  submit.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit.commandBufferCount = 1;
  submit.pCommandBuffers    = &cmd;
  vkQueueSubmit(queue_, 1, &submit, VK_NULL_HANDLE);
  vkQueueWaitIdle(queue_);
  vkFreeCommandBuffers(device_, cmdPool_, 1, &cmd);
}

void LBMEngine::uploadFlagsAndInitial() {
  const lbm::LatticeInfo& info = lbm::latticeInfo(config.lattice);
  const auto hv                = haloVec(info);
  const int dims[3]            = {config.nx, config.ny, config.nz};
  auto nominalIndex = [&](int x, int y, int z) {
    return static_cast<size_t>(x) +
           static_cast<size_t>(config.nx) * (y + static_cast<size_t>(config.ny) * z);
  };

  // 初期場 (rho/u) はホストで構築してアップロードし、平衡分布への変換は
  // lbm_init.comp (GPU) で行う。値の検査もここで済ませる。
  std::vector<float> fieldData;
  if(initialField_) {
    fieldData.resize(cells() * 4);
    for(int z = 0; z < config.nz; ++z)
      for(int y = 0; y < config.ny; ++y)
        for(int x = 0; x < config.nx; ++x) {
          double rho = 1.0;
          std::array<double, 3> u{0.0, 0.0, 0.0};
          initialField_(x, y, z, rho, u);
          if(!isFiniteVal(rho) || rho <= 0.0 || !isFiniteVal3(u))
            throw std::runtime_error(
                "LBMEngine::initializeField: rho must be > 0 and u finite at every cell");
          const size_t base = nominalIndex(x, y, z) * 4;
          fieldData[base + 0] = static_cast<float>(u[0]);
          fieldData[base + 1] = static_cast<float>(u[1]);
          fieldData[base + 2] = static_cast<float>(u[2]);
          fieldData[base + 3] = static_cast<float>(rho);
        }
    if(!hasInitField_) {
      initFieldIdx_ = addAuxBuffer("lbmInitField", cells() * 16, initFieldBytes_);
      hasInitField_ = true;
    }
    attrBuf_.upload("lbmInitField", fieldData.data(), fieldData.size() * sizeof(float),
                    cmdPool_, queue_);
  }

  // flags 構築 (境界マスク構築であり物理演算ではない)
  for(const Tile& tile : tiles_) {
    std::vector<uint8_t> flags(tile.flagsBytes, 0);
    for(int iz = 0; iz < tile.internal[2]; ++iz)
      for(int iy = 0; iy < tile.internal[1]; ++iy)
        for(int ix = 0; ix < tile.internal[0]; ++ix) {
          const int local[3]  = {ix - hv[0], iy - hv[1], iz - hv[2]};
          const int global[3] = {tile.origin[0] + local[0], tile.origin[1] + local[1],
                                 tile.origin[2] + local[2]};
          uint8_t flag;
          int outsideNonPeriodic = 0;
          int outsideAxis = -1, outsideSide = 0;
          bool inside = true;
          for(int axis = 0; axis < 3; ++axis) {
            if(global[axis] >= 0 && global[axis] < dims[axis]) continue;
            inside = false;
            if(axis < info.dim && !config.periodic[axis]) {
              ++outsideNonPeriodic;
              outsideAxis = axis;
              outsideSide = global[axis] < 0 ? 0 : 1;
            }
          }
          if(inside) {
            const size_t nidx = nominalIndex(global[0], global[1], global[2]);
            flag = solidMask_[nidx] ? static_cast<uint8_t>(lbm::CellFlag::Solid)
                   : inactiveMask_[nidx]
                       ? static_cast<uint8_t>(lbm::CellFlag::Inactive)
                       : static_cast<uint8_t>(lbm::CellFlag::Fluid);
          } else if(outsideNonPeriodic == 1) {
            const auto type = config.faces[outsideAxis * 2 + outsideSide].type;
            flag = type == lbm::FaceBC::ZouHeVelocity
                       ? static_cast<uint8_t>(lbm::CellFlag::GhostZouHeVelocity)
                   : type == lbm::FaceBC::ZouHeDensity
                       ? static_cast<uint8_t>(lbm::CellFlag::GhostZouHeDensity)
                       : static_cast<uint8_t>(lbm::CellFlag::GhostWall);
          } else if(outsideNonPeriodic > 1) {
            flag = static_cast<uint8_t>(lbm::CellFlag::Solid); // 角・辺
          } else {
            int wrapped[3];
            for(int axis = 0; axis < 3; ++axis)
              wrapped[axis] = ((global[axis] % dims[axis]) + dims[axis]) % dims[axis];
            const size_t nidx = nominalIndex(wrapped[0], wrapped[1], wrapped[2]);
            flag = solidMask_[nidx] ? static_cast<uint8_t>(lbm::CellFlag::Solid)
                   : inactiveMask_[nidx]
                       ? static_cast<uint8_t>(lbm::CellFlag::Inactive)
                       : static_cast<uint8_t>(lbm::CellFlag::Fluid);
          }
          const size_t internalIdx =
              static_cast<size_t>(ix) +
              static_cast<size_t>(tile.internal[0]) *
                  (iy + static_cast<size_t>(tile.internal[1]) * iz);
          flags[internalIdx] = flag;
        }
    // 内部セル印 (0x80): 全近傍が流体セルである担当セルに付け、
    // lbm_step.comp の fast path (近傍 flag 読み・wrap 省略) を有効化する。
    // 近傍がタイル外でもドメイン内なら halo の flag で判定でき、AB の
    // halo ステージング書き込み先とも一致する。周期境界の外の近傍は
    // 巻き戻し先が流体なら fast に入れる (halo 層への読み書きは
    // lbm_periodic_halo.comp のコピー pass が反対側とつなぐ。AB の
    // decomposition 時は halo exchange が担う)。非周期面・固体・Zou-He
    // ghost が近傍にあるセルは従来どおり slow path。
    for(int lz = 0; lz < tile.size[2]; ++lz)
      for(int ly = 0; ly < tile.size[1]; ++ly)
        for(int lx = 0; lx < tile.size[0]; ++lx) {
          const int local[3]  = {lx, ly, lz};
          const size_t idx    = static_cast<size_t>(lx + hv[0]) +
                             static_cast<size_t>(tile.internal[0]) *
                                 ((ly + hv[1]) +
                                  static_cast<size_t>(tile.internal[1]) * (lz + hv[2]));
          if(flags[idx] != static_cast<uint8_t>(lbm::CellFlag::Fluid)) continue;
          bool fast = true;
          for(const auto& e : info.e) {
            const int ng[3] = {tile.origin[0] + local[0] + e[0],
                               tile.origin[1] + local[1] + e[1],
                               tile.origin[2] + local[2] + e[2]};
            for(int axis = 0; axis < 3; ++axis) {
              if(ng[axis] >= 0 && ng[axis] < dims[axis]) continue;
              if(!periodicFastAxis(axis)) fast = false;
            }
            if(!fast) break;
            const size_t nidx =
                static_cast<size_t>(lx + e[0] + hv[0]) +
                static_cast<size_t>(tile.internal[0]) *
                    ((ly + e[1] + hv[1]) +
                     static_cast<size_t>(tile.internal[1]) * (lz + e[2] + hv[2]));
            if((flags[nidx] & 0x7f) != static_cast<uint8_t>(lbm::CellFlag::Fluid)) {
              fast = false;
              break;
            }
          }
          if(fast) flags[idx] |= 0x80;
        }
    attrBuf_.upload(tile.flagsName, flags.data(), flags.size(), cmdPool_, queue_);
    if(hasColliderBuffers_)
      attrBuf_.upload(tile.baseFlagsName, flags.data(), flags.size(), cmdPool_, queue_);
  }
  emitterStepsDone_.assign(emitters_.size(), 0);

  // sparse brick 活性リスト
  activeBricks_.clear();
  if(config.brickSize > 0) {
    const int bs = config.brickSize;
    for(int bz = 0; bz < config.nz; bz += bs)
      for(int by = 0; by < config.ny; by += bs)
        for(int bx = 0; bx < config.nx; bx += bs) {
          bool active = false;
          for(int z = bz; z < std::min(bz + bs, config.nz) && !active; ++z)
            for(int y = by; y < std::min(by + bs, config.ny) && !active; ++y)
              for(int x = bx; x < std::min(bx + bs, config.nx); ++x) {
                const size_t nidx = nominalIndex(x, y, z);
                if(!solidMask_[nidx] && !inactiveMask_[nidx]) { active = true; break; }
              }
          if(active) activeBricks_.push_back({bx, by, bz});
        }
    if(!activeBricks_.empty()) {
      std::vector<int32_t> origins;
      origins.reserve(activeBricks_.size() * 3);
      for(const auto& b : activeBricks_) {
        origins.push_back(b[0]);
        origins.push_back(b[1]);
        origins.push_back(b[2]);
      }
      attrBuf_.upload("lbmBrickList", origins.data(), origins.size() * sizeof(int32_t),
                      cmdPool_, queue_);
    }
  }

  cur_  = 0;
  step_ = 0;
  runSync([&](VkCommandBuffer cmd) {
    for(const Tile& tile : tiles_) {
      LBMSimPC pc = buildPC(tile, static_cast<uint32_t>(tile.internalCells), 0);
      pc.distIdxA = tile.distIdx[0];
      pc.distIdxB = tile.distIdx[1];
      if(initialField_) {
        pc.macroIdx = initFieldIdx_;
        pc.modeFlags |= (1u << 16);
      } else {
        pc.faceParam[0] = static_cast<float>(uniformU_[0]);
        pc.faceParam[1] = static_cast<float>(uniformU_[1]);
        pc.faceParam[2] = static_cast<float>(uniformU_[2]);
        pc.faceParam[3] = static_cast<float>(uniformRho_);
      }
      dispatch(cmd, pipelines().init, pc, static_cast<uint32_t>(tile.internalCells));
    }
    computeBarrier(cmd);
    // AB push 型ではステップは担当セルだけを読むため、初期 halo exchange は不要
    // (境界を跨いだ人口はステップ後の halo exchange で転送する)。
    if(config.computeSolidForce) {
      vkCmdFillBuffer(cmd, attrBuf_.getBuffer("lbmForceScratch"), 0, VK_WHOLE_SIZE, 0);
      vkCmdFillBuffer(cmd, attrBuf_.getBuffer("lbmForcePartials"), 0, VK_WHOLE_SIZE, 0);
    }
    if(hasColliderBuffers_)
      for(const Tile& tile : tiles_)
        vkCmdFillBuffer(cmd, attrBuf_.getBuffer(tile.wallVelName), 0, VK_WHOLE_SIZE, 0);
  });
}

LBMSimPC LBMEngine::buildPC(const Tile& tile, uint32_t totalCells, uint32_t parity) const {
  const lbm::LatticeInfo& info = lbm::latticeInfo(config.lattice);
  LBMSimPC pc{};
  pc.distIdxA   = tile.distIdx[cur_];
  pc.distIdxB   = tile.distIdx[1 - cur_];
  pc.flagsIdx   = tile.flagsIdx;
  pc.macroIdx   = 0;
  pc.nx         = static_cast<uint32_t>(tile.size[0]);
  pc.ny         = static_cast<uint32_t>(tile.size[1]);
  pc.nz         = static_cast<uint32_t>(tile.size[2]);
  pc.totalCells = totalCells;
  pc.ix         = static_cast<uint32_t>(tile.internal[0]);
  pc.iy         = static_cast<uint32_t>(tile.internal[1]);
  pc.iz         = static_cast<uint32_t>(tile.internal[2]);
  pc.parity     = parity;
  pc.originX    = tile.origin[0];
  pc.originY    = tile.origin[1];
  pc.originZ    = tile.origin[2];
  pc.halo       = static_cast<uint32_t>(info.maxSpeed);
  pc.modeFlags  = (config.les ? 1u : 0u) | (decomposed_ ? 2u : 0u);
  for(int axis = 0; axis < 3; ++axis)
    if(config.periodic[axis]) pc.modeFlags |= (1u << (8 + axis));
  pc.tau   = static_cast<float>(config.tau);
  pc.lesCs = static_cast<float>(config.lesCs);
  pc.faceTypes = 0;
  for(int face = 0; face < 6; ++face) {
    uint32_t type = 0;
    if(config.faces[face].type == lbm::FaceBC::ZouHeVelocity) type = 1;
    else if(config.faces[face].type == lbm::FaceBC::ZouHeDensity) type = 2;
    pc.faceTypes |= (type << (face * 3));
    pc.faceParam[face * 4 + 0] = static_cast<float>(config.faces[face].velocity[0]);
    pc.faceParam[face * 4 + 1] = static_cast<float>(config.faces[face].velocity[1]);
    pc.faceParam[face * 4 + 2] = static_cast<float>(config.faces[face].velocity[2]);
    pc.faceParam[face * 4 + 3] = static_cast<float>(config.faces[face].density);
  }
  pc.forceX    = static_cast<float>(config.bodyForce[0]);
  pc.forceY    = static_cast<float>(config.bodyForce[1]);
  pc.forceZ    = static_cast<float>(config.bodyForce[2]);
  pc.solidVelX = static_cast<float>(config.solidVelocity[0]);
  pc.solidVelY = static_cast<float>(config.solidVelocity[1]);
  pc.solidVelZ = static_cast<float>(config.solidVelocity[2]);
  pc.auxIdx    = 0;
  pc.brickSize = static_cast<uint32_t>(std::max(config.brickSize, 0));
  pc.globalNx  = static_cast<uint32_t>(config.nx);
  pc.globalNy  = static_cast<uint32_t>(config.ny);
  pc.globalNz  = static_cast<uint32_t>(config.nz);
  pc.wallVelIdx  = tile.wallVelIdx;
  pc.colliderIdx = colliderIdx_;
  return pc;
}

void LBMEngine::computeBarrier(VkCommandBuffer cmd) {
  VkMemoryBarrier b{};
  b.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
}

void LBMEngine::dispatchGroups(VkCommandBuffer cmd, ComputePipeline& k, const LBMSimPC& pc,
                               uint32_t groups) {
  if(groups == 0) return;
  const uint32_t groupsX = std::min(groups, 65535u); // Vulkan の dispatch 上限回避
  const uint32_t groupsY = (groups + groupsX - 1) / groupsX;
  k.dispatchRaw(cmd, attrBuf_.descriptorSet, &pc, sizeof(LBMSimPC), groupsX, groupsY);
}

void LBMEngine::dispatch(VkCommandBuffer cmd, ComputePipeline& k, const LBMSimPC& pc,
                         uint32_t count) {
  // 既定は 256。LBM_WORKGROUP (Phase 1 ベンチ) 指定時のみ変わる。
  uint32_t wg = 256u;
  for(const std::string& d : benchDefines)
    if(d.rfind("LBM_WORKGROUP=", 0) == 0) wg = static_cast<uint32_t>(std::stoul(d.substr(14)));
  if(wg == 0) throw std::runtime_error("LBMEngine::benchDefines: LBM_WORKGROUP must be > 0");
  dispatchGroups(cmd, k, pc, (count + wg - 1u) / wg);
}

void LBMEngine::recordHaloExchange(VkCommandBuffer cmd) {
  const lbm::LatticeInfo& info = lbm::latticeInfo(config.lattice);
  const int h                  = info.maxSpeed;
  const int tileDims[3]        = {config.tiles[0], config.tiles[1], config.tiles[2]};
  auto tileAt = [&](int tx, int ty, int tz) -> const Tile& {
    return tiles_[static_cast<size_t>(tx) +
                  static_cast<size_t>(tileDims[0]) *
                      (ty + static_cast<size_t>(tileDims[1]) * tz)];
  };
  for(int tz = 0; tz < tileDims[2]; ++tz)
    for(int ty = 0; ty < tileDims[1]; ++ty)
      for(int tx = 0; tx < tileDims[0]; ++tx) {
        const Tile& dest = tileAt(tx, ty, tz);
        const int destCoord[3] = {tx, ty, tz};
        for(int oz = -1; oz <= 1; ++oz)
          for(int oy = -1; oy <= 1; ++oy)
            for(int ox = -1; ox <= 1; ++ox) {
              const int offset[3] = {ox, oy, oz};
              if(ox == 0 && oy == 0 && oz == 0) continue;
              if(info.dim == 2 && oz != 0) continue;
              int srcCoord[3];
              bool skip = false;
              for(int axis = 0; axis < 3; ++axis) {
                srcCoord[axis] = destCoord[axis] + offset[axis];
                if(srcCoord[axis] >= 0 && srcCoord[axis] < tileDims[axis]) continue;
                if(axis < info.dim && config.periodic[axis]) {
                  srcCoord[axis] =
                      ((srcCoord[axis] % tileDims[axis]) + tileDims[axis]) % tileDims[axis];
                } else {
                  skip = true;
                }
              }
              if(skip) continue;
              const Tile& src = tileAt(srcCoord[0], srcCoord[1], srcCoord[2]);
              // 受け側境界担当セルのスラブ (隣接タイルから人口を受け取る層)
              int slabOrigin[3], slabSize[3];
              for(int axis = 0; axis < 3; ++axis) {
                if(axis >= info.dim) {
                  slabOrigin[axis] = 0;
                  slabSize[axis]   = 1;
                } else if(offset[axis] < 0) {
                  slabOrigin[axis] = 0;
                  slabSize[axis]   = h;
                } else if(offset[axis] > 0) {
                  slabOrigin[axis] = dest.size[axis] - h;
                  slabSize[axis]   = h;
                } else {
                  slabOrigin[axis] = 0;
                  slabSize[axis]   = dest.size[axis];
                }
              }
              const uint32_t slabCells = static_cast<uint32_t>(slabSize[0]) *
                                         static_cast<uint32_t>(slabSize[1]) *
                                         static_cast<uint32_t>(slabSize[2]);
              LBMSimPC pc   = buildPC(dest, slabCells, 0);
              pc.distIdxA   = dest.distIdx[cur_];
              pc.distIdxB   = src.distIdx[cur_];
              pc.nx         = static_cast<uint32_t>(slabSize[0]);
              pc.ny         = static_cast<uint32_t>(slabSize[1]);
              pc.nz         = static_cast<uint32_t>(slabSize[2]);
              pc.auxIdx     = src.flagsIdx;
              pc.faceParam[0] = static_cast<float>(slabOrigin[0]);
              pc.faceParam[1] = static_cast<float>(slabOrigin[1]);
              pc.faceParam[2] = static_cast<float>(slabOrigin[2]);
              pc.faceParam[4] = static_cast<float>(dest.size[0]);
              pc.faceParam[5] = static_cast<float>(dest.size[1]);
              pc.faceParam[6] = static_cast<float>(dest.size[2]);
              pc.faceParam[8] = static_cast<float>(offset[0]);
              pc.faceParam[9] = static_cast<float>(offset[1]);
              pc.faceParam[10] = static_cast<float>(offset[2]);
              pc.srcIx      = static_cast<uint32_t>(src.internal[0]);
              pc.srcIy      = static_cast<uint32_t>(src.internal[1]);
              pc.srcIz      = static_cast<uint32_t>(src.internal[2]);
              pc.srcOriginX = src.origin[0];
              pc.srcOriginY = src.origin[1];
              pc.srcOriginZ = src.origin[2];
              dispatch(cmd, pipelines().halo, pc, slabCells);
            }
      }
}

bool LBMEngine::periodicFastAxis(int axis) const {
  // 周期端セルを fast path に入れてよい軸か。低側・高側の端層が重なる
  // 極小ドメインでは巻き戻しが一意でないため従来動作 (slow path) にする。
  const lbm::LatticeInfo& info = lbm::latticeInfo(config.lattice);
  if(axis >= info.dim || !config.periodic[axis]) return false;
  if(hasBenchDefine("LBM_BENCH_NO_PERIODIC_FAST")) return false;
  const int dims[3] = {config.nx, config.ny, config.nz};
  return dims[axis] > 2 * info.maxSpeed;
}

void LBMEngine::recordPeriodicHalo(VkCommandBuffer cmd, uint32_t parity, bool pre) {
  if(decomposed_ || tiles_.size() != 1) return; // decomposition は halo exchange が担う
  if(hasBenchDefine("LBM_BENCH_NO_FASTPATH")) return; // 全セル slow は直接書く
  const lbm::LatticeInfo& info = lbm::latticeInfo(config.lattice);
  const int ms = info.maxSpeed;
  const int dims[3] = {config.nx, config.ny, config.nz};
  bool any = false;
  for(int axis = 0; axis < info.dim; ++axis) any = any || periodicFastAxis(axis);
  if(!any) return;
  const Tile& tile = tiles_[0];
  const bool aa = (config.streaming == lbm::Streaming::AA);
  for(int axis = 0; axis < info.dim; ++axis) {
    if(!periodicFastAxis(axis)) continue;
    for(int side = 0; side < 2; ++side) {
      int slabOrigin[3] = {0, 0, 0};
      int slabSize[3] = {dims[0], dims[1], dims[2]};
      slabSize[axis] = ms;
      slabOrigin[axis] = (side == 0) ? 0 : dims[axis] - ms;
      const uint32_t count = static_cast<uint32_t>(slabSize[0]) *
                             static_cast<uint32_t>(slabSize[1]) *
                             static_cast<uint32_t>(slabSize[2]);
      LBMSimPC pc = buildPC(tile, count, parity);
      // AB の post コピーは step が書いた側 (swap 前の distIdxB) を読む
      pc.distIdxA = aa ? tile.distIdx[0] : tile.distIdx[1 - cur_];
      pc.nx = static_cast<uint32_t>(slabSize[0]);
      pc.ny = static_cast<uint32_t>(slabSize[1]);
      pc.nz = static_cast<uint32_t>(slabSize[2]);
      pc.faceParam[0] = static_cast<float>(slabOrigin[0]);
      pc.faceParam[1] = static_cast<float>(slabOrigin[1]);
      pc.faceParam[2] = static_cast<float>(slabOrigin[2]);
      pc.faceParam[4] = static_cast<float>(axis);
      pc.faceParam[5] = static_cast<float>(side);
      dispatch(cmd, pre ? pipelines().periodicHaloPre : pipelines().periodicHaloPost,
               pc, count);
    }
  }
  computeBarrier(cmd);
}

// ── 単位 ────────────────────────────────────────────────────────────────────

void LBMEngine::validateUnits() const {
  if(!std::isfinite(cellSize) || cellSize <= 0.0f)
    throw std::runtime_error("LBMEngine: cellSize must be finite and > 0 [m]");
  if(!std::isfinite(dt) || dt <= 0.0f)
    throw std::runtime_error("LBMEngine: dt must be finite and > 0 [s]");
  if(!std::isfinite(origin.x) || !std::isfinite(origin.y) || !std::isfinite(origin.z))
    throw std::runtime_error("LBMEngine: origin must be finite [m]");
}

void LBMEngine::setViscosityPhysical(double nuPhys) {
  validateUnits();
  if(!isFiniteVal(nuPhys) || nuPhys <= 0.0)
    throw std::runtime_error("LBMEngine::setViscosityPhysical: nu must be finite and > 0 [m^2/s]");
  const double nuLattice = nuPhys * dt / (static_cast<double>(cellSize) * cellSize);
  config.tau = 0.5 + nuLattice / lbm::latticeInfo(config.lattice).cs2;
}

double LBMEngine::viscosityPhysical() const {
  validateUnits();
  return viscosity() * static_cast<double>(cellSize) * cellSize / dt;
}

// ── Emitter ─────────────────────────────────────────────────────────────────

void LBMEngine::validateEmitter(const Emitter& e) const {
  auto fail = [](const std::string& msg) {
    throw std::runtime_error("LBMEngine: " + msg);
  };
  if(e.densityRate != 0.0f)
    fail("emitter densityRate is not supported (LBM is isothermal single-phase; "
         "density is solved, not injected). Use inflowVelocity/velRate for velocity inflow");
  if(e.temperature != 0.0f)
    fail("emitter temperature is not supported (LBM has no temperature field)");
  if(e.fuelRate != 0.0f)
    fail("emitter fuelRate is not supported (LBM has no fuel field)");
  if(e.expansion != 0.0f)
    fail("emitter expansion is not supported (LBM has no divergence source; "
         "use inflowVelocity/radialSpeed for outflow)");
  if(e.noise != 0.0f || e.breakup != 0.0f)
    fail("emitter noise/breakup is not supported in LBM (shape is analytic)");
  if(e.setValue)
    fail("emitter setValue is not supported in LBM (velocity is blended by velRate)");
  if(!std::isfinite(e.velRate) || e.velRate < 0.0f)
    fail("emitter velRate must be finite and >= 0 [1/s]");
  if(!std::isfinite(e.radialSpeed))
    fail("emitter radialSpeed must be finite [m/s]");
  const glm::vec3 extent = e.extent();
  if(!std::isfinite(e.center.x) || !std::isfinite(e.center.y) || !std::isfinite(e.center.z) ||
     !std::isfinite(e.center_vel.x) || !std::isfinite(e.center_vel.y) ||
     !std::isfinite(e.center_vel.z) || !std::isfinite(e.inflowVelocity.x) ||
     !std::isfinite(e.inflowVelocity.y) || !std::isfinite(e.inflowVelocity.z) ||
     !std::isfinite(extent.x) || !std::isfinite(extent.y) || !std::isfinite(extent.z))
    fail("emitter center/center_vel/inflowVelocity/extent must be finite");
  if(extent.x < 0.0f || extent.y < 0.0f || extent.z < 0.0f)
    fail("emitter extent must be >= 0 [m]");
}

void LBMEngine::addEmitter(std::shared_ptr<Emitter> emitter) {
  if(!emitter) throw std::runtime_error("LBMEngine::addEmitter: null emitter");
  validateUnits();
  validateEmitter(*emitter);
  emitters_.push_back(std::move(emitter));
  emitterStepsDone_.push_back(0);
}

void LBMEngine::clearEmitters() {
  emitters_.clear();
  emitterStepsDone_.clear();
}

ComputePipeline& LBMEngine::emitPipeline(EmitterShape shape) {
  PipelineSet& set = pipelines();
  const int idx    = static_cast<int>(shape);
  if(!set.emitLoaded[idx]) {
    ShaderDefines defines = baseDefines();
    defines.push_back({"LBM_EMIT_SHAPE", std::to_string(idx)});
    set.emit[idx].init(device_, attrBuf_.descriptorSetLayout,
                       shaderDir_ + "/lbm_emit.comp.spv", defines);
    set.emitLoaded[idx] = true;
  }
  return set.emit[idx];
}

void LBMEngine::recordEmitters(VkCommandBuffer cmd, uint32_t parity) {
  if(emitters_.empty()) return;
  validateUnits();
  const float velScale = dt / cellSize;
  bool dispatched      = false;
  for(size_t si = 0; si < emitters_.size(); ++si) {
    Emitter& e = *emitters_[si];
    int& done  = emitterStepsDone_[si];
    // PyroEngine と同じ step_count の意味 (-1: 最初の1回、0: 無限、>0: 指定回数)
    if(e.step_count == -1 ? done != 0 : e.step_count > 0 && done >= e.step_count) continue;
    validateEmitter(e);
    ++done;
    const glm::vec3 center = e.center;
    e.center += e.center_vel * dt; // Pyro と同じく今ステップは移動前の中心で注入
    if(e.velRate <= 0.0f) continue;

    const glm::vec3 extent = e.extent();
    glm::vec3 half = (e.shape() == EmitterShape::RING)
                         ? glm::vec3(extent.x + extent.y, extent.x + extent.y, extent.z)
                         : extent;
    half *= 1.15f; // フォールオフ (dn <= 1.15) の分
    const int dims[3] = {config.nx, config.ny, config.nz};
    int boxLo[3], boxHi[3]; // 全体セル座標 [lo, hi)
    for(int axis = 0; axis < 3; ++axis) {
      const float lo = (center[axis] - half[axis] - origin[axis]) / cellSize;
      const float hi = (center[axis] + half[axis] - origin[axis]) / cellSize;
      boxLo[axis] = std::max(0, static_cast<int>(std::floor(lo)) - 1);
      boxHi[axis] = std::min(dims[axis], static_cast<int>(std::ceil(hi)) + 1);
    }
    for(const Tile& tile : tiles_) {
      int lo[3], hi[3];
      bool empty = false;
      for(int axis = 0; axis < 3; ++axis) {
        lo[axis] = std::max(boxLo[axis], tile.origin[axis]);
        hi[axis] = std::min(boxHi[axis], tile.origin[axis] + tile.size[axis]);
        if(hi[axis] <= lo[axis]) empty = true;
      }
      if(empty) continue;
      const uint32_t boxCells = static_cast<uint32_t>(hi[0] - lo[0]) *
                                static_cast<uint32_t>(hi[1] - lo[1]) *
                                static_cast<uint32_t>(hi[2] - lo[2]);
      LBMSimPC pc = buildPC(tile, boxCells, parity);
      pc.faceParam[0] = center.x;
      pc.faceParam[1] = center.y;
      pc.faceParam[2] = center.z;
      pc.faceParam[3] = cellSize;
      pc.faceParam[4] = extent.x;
      pc.faceParam[5] = extent.y;
      pc.faceParam[6] = extent.z;
      pc.faceParam[7] = dt;
      const glm::vec3 inflowLat = e.inflowVelocity * velScale;
      pc.faceParam[8]  = inflowLat.x;
      pc.faceParam[9]  = inflowLat.y;
      pc.faceParam[10] = inflowLat.z;
      pc.faceParam[11] = e.radialSpeed * velScale;
      pc.faceParam[12] = origin.x;
      pc.faceParam[13] = origin.y;
      pc.faceParam[14] = origin.z;
      pc.faceParam[15] = e.velRate;
      pc.faceParam[16] = static_cast<float>(lo[0] - tile.origin[0]);
      pc.faceParam[17] = static_cast<float>(lo[1] - tile.origin[1]);
      pc.faceParam[18] = static_cast<float>(lo[2] - tile.origin[2]);
      pc.faceParam[20] = static_cast<float>(hi[0] - lo[0]);
      pc.faceParam[21] = static_cast<float>(hi[1] - lo[1]);
      pc.faceParam[22] = static_cast<float>(hi[2] - lo[2]);
      dispatch(cmd, emitPipeline(e.shape()), pc, boxCells);
      dispatched = true;
    }
  }
  if(dispatched) computeBarrier(cmd);
}

// ── Collider ────────────────────────────────────────────────────────────────

void LBMEngine::checkBufferBudget(size_t extraBuffers) const {
  const size_t nTiles = tiles_.empty()
                            ? static_cast<size_t>(config.tiles[0]) * config.tiles[1] *
                                  config.tiles[2]
                            : tiles_.size();
  const size_t perTile = (config.streaming == lbm::Streaming::AB) ? 3 : 2;
  size_t buffers       = nTiles * perTile + 2; // + macro / init-field の遅延確保分
  if(config.brickSize > 0) buffers += 1;
  if(config.computeSolidForce) buffers += 2;
  if(collidersEnabled_ || hasColliderBuffers_) buffers += 2 * nTiles + 1;
  buffers += nextMeshSDFId_;
  buffers += extraBuffers;
  if(buffers > MAX_BINDLESS_BUFFERS)
    throw std::runtime_error(
        "LBMEngine: bindless buffer count would exceed MAX_BINDLESS_BUFFERS (" +
        std::to_string(MAX_BINDLESS_BUFFERS) +
        "); reduce tiles or disable auxiliary features (colliders use 2 buffers "
        "per tile plus 1 primitive array)");
}

void LBMEngine::ensureColliderBuffers() {
  if(hasColliderBuffers_) return;
  checkBufferBudget(0);
  const bool copyFromCurrentFlags = initialized_;
  for(size_t ti = 0; ti < tiles_.size(); ++ti) {
    Tile& tile          = tiles_[ti];
    const std::string suffix = "_t" + std::to_string(ti);
    tile.baseFlagsName  = "lbmBaseFlags" + suffix;
    size_t actual       = 0;
    tile.baseFlagsIdx   = addAuxBuffer(tile.baseFlagsName, tile.flagsBytes, actual);
    tile.wallVelName    = "lbmWallVel" + suffix;
    tile.wallVelIdx     = addAuxBuffer(tile.wallVelName, tile.internalCells * 12,
                                       tile.wallVelBytes);
  }
  colliderIdx_ = addAuxBuffer("lbmColliders", 64 * sizeof(ColliderPrimitive),
                              colliderBytes_);
  hasColliderBuffers_ = true;
  if(copyFromCurrentFlags) {
    // init 後に初めて有効化された場合: 現在の flags は静的分だけなので、
    // そのまま baseFlags の土台にできる (GPU コピー)。
    runSync([&](VkCommandBuffer cmd) {
      for(const Tile& tile : tiles_) {
        VkBufferCopy region{0, 0, tile.flagsBytes};
        vkCmdCopyBuffer(cmd, attrBuf_.getBuffer(tile.flagsName),
                        attrBuf_.getBuffer(tile.baseFlagsName), 1, &region);
        vkCmdFillBuffer(cmd, attrBuf_.getBuffer(tile.wallVelName), 0, VK_WHOLE_SIZE, 0);
      }
    });
  }
}

void LBMEngine::setColliders(const ColliderSet& cols) {
  validateUnits();
  if(cols.count() > 64)
    throw std::runtime_error("LBMEngine::setColliders: at most 64 colliders are "
                             "supported (got " +
                             std::to_string(cols.count()) + ")");
  for(const ColliderPrimitive& c : cols.data()) {
    if(c.type > static_cast<uint32_t>(ColliderType::CYLINDER))
      throw std::runtime_error("LBMEngine::setColliders: unknown collider type " +
                               std::to_string(c.type));
    const float fields[] = {c.px, c.py, c.pz, c.nx, c.ny, c.nz, c.radius,
                            c.vx, c.vy, c.vz, c.restitution, c.friction,
                            c.qx, c.qy, c.qz, c.qw, c.wx, c.wy, c.wz};
    for(float v : fields)
      if(!std::isfinite(v))
        throw std::runtime_error("LBMEngine::setColliders: collider fields must be finite");
    const auto type = static_cast<ColliderType>(c.type);
    if((type == ColliderType::SPHERE || type == ColliderType::CAPSULE ||
        type == ColliderType::CYLINDER) &&
       c.radius < 0.0f)
      throw std::runtime_error("LBMEngine::setColliders: collider radius must be >= 0 [m]");
    if(type == ColliderType::BOX && (c.nx <= 0.0f || c.ny <= 0.0f || c.nz <= 0.0f))
      throw std::runtime_error("LBMEngine::setColliders: box half extents must be > 0 [m]");
    if(type == ColliderType::CYLINDER && c.nz < 0.0f)
      throw std::runtime_error("LBMEngine::setColliders: cylinder half height must be >= 0 [m]");
    if(type == ColliderType::PLANE && c.nx * c.nx + c.ny * c.ny + c.nz * c.nz <= 0.0f)
      throw std::runtime_error("LBMEngine::setColliders: plane normal must be nonzero");
    if(type == ColliderType::MESH_SDF && c.pad2 != 0.0f)
      throw std::runtime_error("LBMEngine::setColliders: mesh SDF softBand is not supported "
                               "(bounce-back uses the cell-center inside test only)");
    if(type == ColliderType::MESH_SDF && c.radius <= 0.0f)
      throw std::runtime_error("LBMEngine::setColliders: mesh SDF cellSize must be > 0 [m] "
                               "(upload the SDF with uploadColliderMeshSDF first)");
  }
  if(cols.empty() && !collidersEnabled_) {
    pendingColliders_.clear();
    return;
  }
  const bool firstEnable = !collidersEnabled_;
  collidersEnabled_      = true;
  pendingColliders_      = cols.data();
  collidersDirty_        = true;
  if(initialized_) {
    ensureColliderBuffers();
    if(firstEnable) createPipelines(); // LBM_COLLIDERS variant へ切り替える
  } else {
    checkBufferBudget(0);
  }
}

void LBMEngine::clearColliders() { setColliders(ColliderSet{}); }

uint32_t LBMEngine::uploadColliderMeshSDF(const LocalMeshSDF& grid) {
  if(!initialized_)
    throw std::runtime_error("LBMEngine::uploadColliderMeshSDF: call after init()");
  if(grid.res == 0 || grid.data.size() != static_cast<size_t>(grid.res) * grid.res * grid.res)
    throw std::runtime_error("LBMEngine::uploadColliderMeshSDF: data size must equal res^3");
  if(!std::isfinite(grid.cellSize) || grid.cellSize <= 0.0f)
    throw std::runtime_error("LBMEngine::uploadColliderMeshSDF: cellSize must be > 0 [m]");
  checkBufferBudget(1);
  const std::string name = "lbmMeshSDF_" + std::to_string(nextMeshSDFId_++);
  size_t actual          = 0;
  const uint32_t idx     = addAuxBuffer(name, grid.data.size() * sizeof(float), actual);
  meshSDFBytes_ += actual;
  attrBuf_.upload(name, grid.data.data(), grid.data.size() * sizeof(float), cmdPool_, queue_);
  return idx;
}

void LBMEngine::recordColliders(VkCommandBuffer cmd, uint32_t parity) {
  validateUnits();
  const uint32_t cellsPerWord = fp16Native_ ? 2u : 4u;

  // flags 再構築 pass は物体 AABB (今ステップ分と前ステップ分の和集合 +
  // 余白) だけ dispatch するのが既定 (Phase 1 実測で Collider 低下が
  // 解消し、結果は全領域版と一致)。和集合の外では flags・壁速度とも
  // 前ステップの値が全領域再構築の結果と一致する (余白は fast 判定の
  // 近傍距離 + セル中心の離散化分)。平面・メッシュ SDF・周期境界を
  // 跨ぐ物体・domain decomposition 時は全領域 dispatch に戻る
  // (結果はどちらも同じ)。LBM_BENCH_COLLIDER_FULL で全領域に固定できる。
  // 静的固体の壁速度 (solidVelocity) は全領域版だけが範囲外まで書くので、
  // 非 0 のときは全領域 dispatch にする
  const bool movingStaticSolid = config.solidVelocity[0] != 0.0 ||
                                 config.solidVelocity[1] != 0.0 ||
                                 config.solidVelocity[2] != 0.0;
  bool useAABB = !hasBenchDefine("LBM_BENCH_COLLIDER_FULL") && !decomposed_ &&
                 !movingStaticSolid && !pendingColliders_.empty();
  std::array<int, 3> boxLo{0, 0, 0}, boxHi{0, 0, 0}; // 全体セル座標 [lo, hi)
  if(useAABB) {
    glm::vec3 mn(1e30f), mx(-1e30f);
    for(const auto* set : {&pendingColliders_, &prevRecordedColliders_})
      for(const ColliderPrimitive& c : *set) {
        glm::vec3 cmn, cmx;
        if(!colliderWorldAABB(c, cmn, cmx)) useAABB = false;
        mn = glm::min(mn, cmn);
        mx = glm::max(mx, cmx);
      }
    if(useAABB) {
      const lbm::LatticeInfo& info = lbm::latticeInfo(config.lattice);
      const int margin = info.maxSpeed + 2;
      const int globalN[3] = {config.nx, config.ny, config.nz};
      for(int axis = 0; axis < 3; ++axis) {
        boxLo[axis] = static_cast<int>(std::floor((mn[axis] - origin[axis]) / cellSize)) -
                      margin;
        boxHi[axis] = static_cast<int>(std::ceil((mx[axis] - origin[axis]) / cellSize)) +
                      margin;
        if(axis < info.dim && config.periodic[axis] &&
           (boxLo[axis] < 0 || boxHi[axis] > globalN[axis]))
          useAABB = false; // 周期境界を跨ぐ物体は全領域に戻す
        boxLo[axis] = std::max(boxLo[axis], -info.maxSpeed);
        boxHi[axis] = std::min(boxHi[axis], globalN[axis] + info.maxSpeed);
      }
      if(info.dim == 2) { boxLo[2] = 0; boxHi[2] = 1; }
    }
  }

  // FP16 native の 2 セル詰めワード書きは内部添字の偶奇が x の偶奇と
  // 一致する場合 (ix 偶数) だけ使える
  if(useAABB && fp16Native_)
    for(const Tile& tile : tiles_)
      if(tile.internal[0] % 2 != 0) useAABB = false;

  const auto hv = haloVec(lbm::latticeInfo(config.lattice));
  for(const Tile& tile : tiles_) {
    LBMSimPC pc;
    uint32_t count;
    if(useAABB) {
      // タイル内部領域 (halo 込み全体座標) との交差を内部座標へ変換する
      std::array<int, 3> lo, hi;
      bool empty = false;
      for(int axis = 0; axis < 3; ++axis) {
        lo[axis] = std::max(boxLo[axis], tile.origin[axis] - hv[axis]) -
                   tile.origin[axis] + hv[axis];
        hi[axis] = std::min(boxHi[axis], tile.origin[axis] + tile.size[axis] + hv[axis]) -
                   tile.origin[axis] + hv[axis];
        if(hi[axis] <= lo[axis]) empty = true;
      }
      if(empty) continue;
      // FP16 native は 2 セル詰めワードを丸ごと書くため x 開始を偶数へ寄せる
      if(fp16Native_) lo[0] &= ~1;
      const uint32_t unitX = fp16Native_ ? 2u : 1u;
      const uint32_t countX =
          (static_cast<uint32_t>(hi[0] - lo[0]) + unitX - 1u) / unitX;
      count = countX * static_cast<uint32_t>(hi[1] - lo[1]) *
              static_cast<uint32_t>(hi[2] - lo[2]);
      pc = buildPC(tile, count, parity);
      pc.faceParam[5]  = static_cast<float>(lo[0]);
      pc.faceParam[6]  = static_cast<float>(lo[1]);
      pc.faceParam[7]  = static_cast<float>(lo[2]);
      pc.faceParam[8]  = static_cast<float>(countX);
      pc.faceParam[9]  = static_cast<float>(hi[1] - lo[1]);
      pc.faceParam[10] = static_cast<float>(hi[2] - lo[2]);
    }
    if(!useAABB) {
      count = static_cast<uint32_t>((tile.internalCells + cellsPerWord - 1) / cellsPerWord);
      pc    = buildPC(tile, count, parity);
    }
    pc.macroIdx     = tile.baseFlagsIdx;
    pc.brickSize    = static_cast<uint32_t>(pendingColliders_.size()); // コライダー数
    pc.faceParam[0] = origin.x;
    pc.faceParam[1] = origin.y;
    pc.faceParam[2] = origin.z;
    pc.faceParam[3] = cellSize;
    pc.faceParam[4] = dt / cellSize;
    dispatch(cmd, useAABB ? pipelines().colliderAABB : pipelines().collider, pc, count);
  }
  computeBarrier(cmd);
  prevRecordedColliders_ = pendingColliders_;
}

void LBMEngine::step(VkCommandBuffer cmd, int nSteps) {
  if(!initialized_) throw std::runtime_error("LBMEngine::step: not initialized");
  if(collidersEnabled_ && collidersDirty_ && !pendingColliders_.empty()) {
    recordUpload(cmd, "lbmColliders", pendingColliders_.data(),
                 sizeof(ColliderPrimitive) * pendingColliders_.size());
    collidersDirty_ = false;
  }
  const bool aa = (config.streaming == lbm::Streaming::AA);
  const lbm::LatticeInfo& info = lbm::latticeInfo(config.lattice);
  for(int s = 0; s < nSteps; ++s) {
    if(config.computeSolidForce) {
      vkCmdFillBuffer(cmd, attrBuf_.getBuffer("lbmForceScratch"), 0, VK_WHOLE_SIZE, 0);
      VkMemoryBarrier b{};
      b.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
      b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, nullptr, 0,
                           nullptr);
    }
    const uint32_t parity = aa ? static_cast<uint32_t>(step_ % 2) : 0u;
    if(collidersEnabled_ && !benchSkipColliderPass) recordColliders(cmd, parity);
    if(!benchSkipEmitterPass) recordEmitters(cmd, parity);
    // AA 奇相は周期端の fast セルが halo 層の opp スロットを読むため、
    // step 直前に反対側端セルからコピーしておく (AB / AA 偶相は不要)
    if(aa && parity == 1u) recordPeriodicHalo(cmd, parity, true);
    for(const Tile& tile : tiles_) {
      uint32_t count;
      if(config.brickSize > 0) {
        const uint32_t bs = static_cast<uint32_t>(config.brickSize);
        const uint32_t brickCells = (info.dim == 2) ? bs * bs : bs * bs * bs;
        count = static_cast<uint32_t>(activeBricks_.size()) * brickCells;
      } else {
        count = static_cast<uint32_t>(tile.size[0]) * static_cast<uint32_t>(tile.size[1]) *
                static_cast<uint32_t>(tile.size[2]);
      }
      LBMSimPC pc = buildPC(tile, count, parity);
      if(config.brickSize > 0) pc.auxIdx = brickListIdx_;
      if(config.computeSolidForce) pc.macroIdx = forceScratchIdx_;
      if(hasBenchDefine("LBM_BENCH_SPLIT_PIPELINE")) {
        // fast/slow 別 dispatch (試作)。書き込み先スロットは担当セルで
        // 一意に決まるため 2 dispatch 間に barrier は要らない。
        dispatch(cmd, pipelines().stepFast, pc, count);
        dispatch(cmd, pipelines().stepSlow, pc, count);
      } else {
        dispatch(cmd, pipelines().step, pc, count);
      }
    }
    computeBarrier(cmd);
    // 周期端の fast セルが halo 層へ書いた人口を受け側端セルへ戻す
    // (AB は毎ステップ、AA は奇相のみ。偶相は自セル書きで完結する)
    if(!aa || parity == 1u) recordPeriodicHalo(cmd, parity, false);
    if(!aa) cur_ = 1 - cur_;
    ++step_;
    if(hasZouHe_) {
      const uint32_t phase = aa ? static_cast<uint32_t>(step_ % 2) : 0u;
      for(const Tile& tile : tiles_) {
        const uint32_t count = static_cast<uint32_t>(tile.size[0]) *
                               static_cast<uint32_t>(tile.size[1]) *
                               static_cast<uint32_t>(tile.size[2]);
        dispatch(cmd, pipelines().zouHe, buildPC(tile, count, phase), count);
      }
      computeBarrier(cmd);
    }
    if(decomposed_) {
      recordHaloExchange(cmd);
      computeBarrier(cmd);
    }
    if(config.computeSolidForce) {
      const uint32_t groups = static_cast<uint32_t>((cells() + 255) / 256);
      LBMSimPC pc = buildPC(tiles_[0], static_cast<uint32_t>(cells()), 0);
      pc.macroIdx = forceScratchIdx_;
      pc.auxIdx   = forcePartialsIdx_;
      dispatchGroups(cmd, pipelines().reduce, pc, groups);
      computeBarrier(cmd);
    }
  }
}

void LBMEngine::readBufferToCPU(VkBuffer src, void* dst, size_t bytes) const {
  VkBuffer staging;
  VmaAllocation alloc;
  VkBufferCreateInfo bci{};
  bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bci.size        = bytes;
  bci.usage       = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VmaAllocationCreateInfo aci{};
  aci.usage = VMA_MEMORY_USAGE_GPU_TO_CPU;
  aci.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT;
  VmaAllocationInfo allocInfo{};
  if(vmaCreateBuffer(allocator_, &bci, &aci, &staging, &alloc, &allocInfo) != VK_SUCCESS)
    throw std::runtime_error("LBMEngine: staging buffer allocation failed");

  VkCommandBufferAllocateInfo cai{};
  cai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cai.commandPool        = cmdPool_;
  cai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cai.commandBufferCount = 1;
  VkCommandBuffer cmd;
  vkAllocateCommandBuffers(device_, &cai, &cmd);
  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cmd, &begin);
  VkBufferCopy region{0, 0, bytes};
  vkCmdCopyBuffer(cmd, src, staging, 1, &region);
  vkEndCommandBuffer(cmd);
  VkSubmitInfo submit{};
  submit.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit.commandBufferCount = 1;
  submit.pCommandBuffers    = &cmd;
  vkQueueSubmit(queue_, 1, &submit, VK_NULL_HANDLE);
  vkQueueWaitIdle(queue_);
  std::memcpy(dst, allocInfo.pMappedData, bytes);
  vkFreeCommandBuffers(device_, cmdPool_, 1, &cmd);
  vmaDestroyBuffer(allocator_, staging, alloc);
}

void LBMEngine::ensureMacroBuffer() {
  if(hasMacro_) return;
  macroIdx_ = addAuxBuffer("lbmMacro", cells() * 16, macroBytes_);
  hasMacro_ = true;
}

void LBMEngine::computeMacroscopicAndReadback(std::vector<float>& rho,
                                              std::vector<float>& velocityXYZ) {
  if(!initialized_) throw std::runtime_error("LBMEngine: not initialized");
  ensureMacroBuffer();
  const bool aa        = (config.streaming == lbm::Streaming::AA);
  const uint32_t phase = aa ? static_cast<uint32_t>(step_ % 2) : 0u;
  runSync([&](VkCommandBuffer cmd) {
    for(const Tile& tile : tiles_) {
      const uint32_t count = static_cast<uint32_t>(tile.size[0]) *
                             static_cast<uint32_t>(tile.size[1]) *
                             static_cast<uint32_t>(tile.size[2]);
      LBMSimPC pc = buildPC(tile, count, phase);
      pc.macroIdx = macroIdx_;
      dispatch(cmd, pipelines().macro, pc, count);
    }
  });
  std::vector<float> macro(cells() * 4);
  readBufferToCPU(attrBuf_.getBuffer("lbmMacro"), macro.data(), macro.size() * sizeof(float));
  rho.assign(cells(), 0.0f);
  velocityXYZ.assign(cells() * 3, 0.0f);
  for(size_t i = 0; i < cells(); ++i) {
    velocityXYZ[i * 3 + 0] = macro[i * 4 + 0];
    velocityXYZ[i * 3 + 1] = macro[i * 4 + 1];
    velocityXYZ[i * 3 + 2] = macro[i * 4 + 2];
    rho[i]                 = macro[i * 4 + 3];
  }
}

void LBMEngine::readPopulations(std::vector<float>& out) {
  if(!initialized_) throw std::runtime_error("LBMEngine: not initialized");
  const lbm::LatticeInfo& info = lbm::latticeInfo(config.lattice);
  const auto hv                = haloVec(info);
  out.assign(static_cast<size_t>(info.q) * cells(), 0.0f);
  const bool aaOdd = (config.streaming == lbm::Streaming::AA) && (step_ % 2 == 1);
  const int dims[3] = {config.nx, config.ny, config.nz};

  for(const Tile& tile : tiles_) {
    std::vector<uint8_t> raw(tile.distBytes);
    readBufferToCPU(attrBuf_.getBuffer(tile.distName[cur_]), raw.data(), raw.size());
    auto rawPop = [&](int dir, size_t internalIdx) -> float {
      if(config.storage == lbm::Storage::FP32) {
        float v;
        std::memcpy(&v, raw.data() + (static_cast<size_t>(dir) * tile.internalCells +
                                      internalIdx) * sizeof(float),
                    sizeof(float));
        return v;
      }
      uint16_t h;
      if(fp16Native_) {
        std::memcpy(&h, raw.data() + (static_cast<size_t>(dir) * tile.internalCells +
                                      internalIdx) * sizeof(uint16_t),
                    sizeof(uint16_t));
      } else {
        uint32_t word;
        std::memcpy(&word, raw.data() + (static_cast<size_t>(dir >> 1) * tile.internalCells +
                                         internalIdx) * sizeof(uint32_t),
                    sizeof(uint32_t));
        h = static_cast<uint16_t>((dir & 1) ? (word >> 16) : (word & 0xffffu));
      }
      return decodeHalf(h) + static_cast<float>(info.w[dir]);
    };
    auto internalIndex = [&](const std::array<int, 3>& local) {
      return static_cast<size_t>(local[0] + hv[0]) +
             static_cast<size_t>(tile.internal[0]) *
                 (static_cast<size_t>(local[1] + hv[1]) +
                  static_cast<size_t>(tile.internal[1]) *
                      static_cast<size_t>(local[2] + hv[2]));
    };
    for(int lz = 0; lz < tile.size[2]; ++lz)
      for(int ly = 0; ly < tile.size[1]; ++ly)
        for(int lx = 0; lx < tile.size[0]; ++lx) {
          const std::array<int, 3> global{tile.origin[0] + lx, tile.origin[1] + ly,
                                          tile.origin[2] + lz};
          const size_t nidx = static_cast<size_t>(global[0]) +
                              static_cast<size_t>(config.nx) *
                                  (global[1] + static_cast<size_t>(config.ny) * global[2]);
          if(solidMask_[nidx] || inactiveMask_[nidx]) continue;
          for(int i = 0; i < info.q; ++i) {
            int dir;
            std::array<int, 3> local;
            if(!aaOdd) {
              dir   = i;
              local = {lx, ly, lz};
            } else {
              dir = info.opp[i];
              std::array<int, 3> srcGlobal{global[0] - info.e[i][0],
                                           global[1] - info.e[i][1],
                                           global[2] - info.e[i][2]};
              if(!decomposed_) {
                for(int axis = 0; axis < 3; ++axis)
                  if(config.periodic[axis])
                    srcGlobal[axis] =
                        ((srcGlobal[axis] % dims[axis]) + dims[axis]) % dims[axis];
              }
              local = {srcGlobal[0] - tile.origin[0], srcGlobal[1] - tile.origin[1],
                       srcGlobal[2] - tile.origin[2]};
            }
            out[static_cast<size_t>(i) * cells() + nidx] =
                rawPop(dir, internalIndex(local));
          }
        }
  }
}

lbm::Stats LBMEngine::computeStats() {
  std::vector<float> rho, vel;
  computeMacroscopicAndReadback(rho, vel);
  lbm::Stats s;
  s.step = step_;
  size_t fluidCells = 0;
  for(size_t i = 0; i < cells(); ++i) {
    if(solidMask_[i] || inactiveMask_[i]) continue;
    if(collidersEnabled_ && rho[i] == 0.0f) continue; // Collider 固体セル
    ++fluidCells;
    const double r  = rho[i];
    const double ux = vel[i * 3 + 0], uy = vel[i * 3 + 1], uz = vel[i * 3 + 2];
    if(!isFiniteVal(r) || !isFiniteVal(ux) || !isFiniteVal(uy) || !isFiniteVal(uz)) s.finite = false;
    s.mass += r;
    s.kineticEnergy += 0.5 * r * (ux * ux + uy * uy + uz * uz);
    s.maxSpeed = std::max(s.maxSpeed, std::sqrt(ux * ux + uy * uy + uz * uz));
    s.momentum[0] += r * ux;
    s.momentum[1] += r * uy;
    s.momentum[2] += r * uz;
  }
  s.meanDensity = fluidCells ? s.mass / static_cast<double>(fluidCells) : 0.0;
  return s;
}

std::array<double, 3> LBMEngine::solidForce() {
  if(!config.computeSolidForce)
    throw std::runtime_error("LBMEngine::solidForce: config.computeSolidForce is false");
  if(!initialized_) throw std::runtime_error("LBMEngine: not initialized");
  const size_t partials = (cells() + 255) / 256;
  std::vector<float> data(partials * 4);
  readBufferToCPU(attrBuf_.getBuffer("lbmForcePartials"), data.data(),
                  data.size() * sizeof(float));
  std::array<double, 3> force{0.0, 0.0, 0.0};
  for(size_t i = 0; i < partials; ++i) {
    force[0] += data[i * 4 + 0];
    force[1] += data[i * 4 + 1];
    force[2] += data[i * 4 + 2];
  }
  return force;
}

void LBMEngine::writeVTI(const std::string& path, double spacing) {
  validateUnits();
  lbm::VtiField field;
  field.nx      = config.nx;
  field.ny      = config.ny;
  field.nz      = config.nz;
  field.spacing = spacing > 0.0 ? spacing : cellSize;
  field.origin  = {origin.x + 0.5 * field.spacing, origin.y + 0.5 * field.spacing,
                   origin.z + 0.5 * field.spacing};
  computeMacroscopicAndReadback(field.density, field.velocity);
  // 格子速度 → [m/s]。spacing は出力の格子間隔だけを変え、速度の値は変えない
  const double velScale = static_cast<double>(cellSize) / dt;
  for(float& v : field.velocity) v = static_cast<float>(v * velScale);
  field.solidMask = solidMask_;
  // Collider の固体セルは巨視量の密度が 0 になる
  if(collidersEnabled_)
    for(size_t i = 0; i < field.solidMask.size(); ++i)
      if(field.density[i] == 0.0f && !inactiveMask_[i]) field.solidMask[i] = 1;
  lbm::writeVTI(path, field);
}

VkBuffer LBMEngine::getDistBuffer() const {
  if(tiles_.empty()) return VK_NULL_HANDLE;
  return attrBuf_.getBuffer(tiles_[0].distName[cur_]);
}

lbm::MemoryReport LBMEngine::memoryReport() const {
  lbm::MemoryReport r;
  r.cells = cells();
  const int nbuf = (config.streaming == lbm::Streaming::AB) ? 2 : 1;
  for(const Tile& tile : tiles_) {
    r.internalCells += tile.internalCells;
    r.distributionBytes += static_cast<size_t>(nbuf) * tile.distBytes;
    r.flagBytes += tile.flagsBytes;
  }
  r.auxiliaryBytes = macroBytes_ + initFieldBytes_ + brickListBytes_ +
                     forceScratchBytes_ + forcePartialsBytes_ + colliderBytes_ +
                     meshSDFBytes_;
  if(hasColliderBuffers_)
    for(const Tile& tile : tiles_) r.auxiliaryBytes += tile.flagsBytes + tile.wallVelBytes;
  r.totalBytes   = r.distributionBytes + r.flagBytes + r.auxiliaryBytes;
  r.bytesPerCell = lbm::theoreticalBytesPerCell(config.lattice, config.streaming,
                                                config.storage);
  r.allocatedBytesPerCell =
      r.cells ? static_cast<double>(r.totalBytes) / static_cast<double>(r.cells) : 0.0;
  return r;
}
