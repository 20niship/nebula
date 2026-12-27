// PyroEngine の 1 step 時間・pass 別内訳・場のチェックサムを測るベンチ。
// demo_pyro の shot 群と demo_car_wind が使う機能の組み合わせを代表シナリオとして再現する。
// 出力はシナリオごとに JSON 1 行 (tools/pyro_perf_bench.py が集計する)。
//
//   pyro_bench [--scenario all|名前] [--scale 1.0] [--warmup 3] [--steps 7]
//              [--shader-dir DIR] [--list]
//
// --scale は格子解像度への係数 (物理ドメインは固定、セルサイズが変わる)。
// 既定 (scale=1) は実 GPU 向け。lavapipe では --scale 0.5 程度を使う。
// pass 別内訳は NEBULA_GPU_PROFILING=ON でビルドしたときだけ出る (timestamp query)。
#include "helpers/HeadlessCtx.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "engine/PyroEngine.h"

namespace {

struct Args {
  std::string scenario = "all";
  std::string shaderDir = SHADER_DIR;
  double scale = 1.0;
  int warmup = 3;
  int steps = 7;
  bool list = false;
};

struct Scenario {
  const char* name;
  glm::vec3 domain;   // [m]
  glm::uvec3 grid;    // scale=1 の格子
  float dt;
  int substeps = 1;
  // 機能の組み合わせ (PyroConfig へ写す)
  bool scalars = true, vorticity = true, combustion = true, expansion = true;
  bool macCormack = true, multigrid = true;
  int upres = 1, upresEvery = 1;
  int pressureIters = 40;
  float burnRate = 3.0f, mixing = 0.0f, vorticityEps = 6.0f;
  bool radEscape = false, stratify = false;
  bool obstacle = false;       // 静的 SDF (球+箱)
  bool movingCollider = false; // 回転する剛体 SDF (demo_car_wind 型)
  bool turbulence = false, wind = false;
  int emitters = 2;
};

// demo の機能構成を写した代表シナリオ。
//  explosion_mg_upres: ground_explosion_refloop / slowmo-petrol 型 (燃焼+MacCormack+MG+upres2+radEscape)
//  fire_mixing:        arff-fuel-fire 型 (mixing 燃焼+障害物+乱流/風+upres2、MacCormack off)
//  dust_noupres:       moab / cooling-towers 型 (燃焼なし+成層+障害物、upres なし)
//  gs_scalars:         multigrid off の Red-Black GS + スカラー一式
//  gs_car_wind:        demo_car_wind 型 (速度のみ+移動コライダー+GS 120 sweep)
const Scenario kScenarios[] = {
    {"explosion_mg_upres", {12, 12, 16}, {128, 128, 160}, 1.0f / 90.0f, 1, true, true, true, true, true, true, 2, 1, 40, 3.5f, 0.0f, 10.0f, true, false, false, false, true, false, 3},
    {"fire_mixing", {18, 12, 9}, {192, 128, 96}, 1.0f / 60.0f, 1, true, true, true, true, false, true, 2, 1, 40, 2.0f, 0.95f, 20.0f, false, false, true, false, true, true, 4},
    {"dust_noupres", {40, 40, 32}, {160, 160, 128}, 1.0f / 60.0f, 1, true, true, false, true, true, true, 1, 1, 40, 0.0f, 0.0f, 4.5f, false, true, true, false, true, false, 2},
    {"gs_scalars", {10, 10, 14}, {128, 128, 160}, 1.0f / 60.0f, 1, true, true, true, true, true, false, 1, 1, 40, 4.0f, 0.0f, 6.0f, false, false, true, false, false, false, 2},
    {"gs_car_wind", {12, 6, 3}, {256, 128, 64}, 1.0f / 120.0f, 1, false, false, false, false, false, false, 1, 1, 120, 0.0f, 0.0f, 0.0f, false, false, false, true, false, false, 1},
};

double median(std::vector<double> v) {
  if(v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

uint64_t fnv1a(const void* data, size_t bytes, uint64_t h = 1469598103934665603ull) {
  const auto* p = static_cast<const uint8_t*>(data);
  for(size_t i = 0; i < bytes; i++) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

struct FieldStat {
  uint64_t hash = 0;
  double sum = 0.0;
  double maxAbs = 0.0;
  size_t count = 0;
};

FieldStat readField(HeadlessCtx& ctx, VkBuffer buf, size_t floats) {
  FieldStat s;
  if(buf == VK_NULL_HANDLE || floats == 0) return s;
  std::vector<float> v(floats);
  ctx.readBuffer(buf, 0, v.data(), floats * sizeof(float));
  s.hash = fnv1a(v.data(), floats * sizeof(float));
  s.count = floats;
  for(float x : v) {
    s.sum += double(x);
    s.maxAbs = std::max(s.maxAbs, double(std::abs(x)));
  }
  return s;
}

std::vector<float> obstacleSDF(glm::uvec3 n, float cell) {
  std::vector<float> sdf(size_t(n.x) * n.y * n.z, 1e6f);
  const glm::vec3 c0 = glm::vec3(n) * cell * glm::vec3(0.5f, 0.5f, 0.25f);
  const float r = float(n.x) * cell * 0.16f;
  const glm::vec3 bc = glm::vec3(n) * cell * glm::vec3(0.72f, 0.3f, 0.18f);
  const glm::vec3 bh = glm::vec3(n) * cell * glm::vec3(0.10f, 0.18f, 0.18f);
  for(uint32_t z = 0; z < n.z; z++)
    for(uint32_t y = 0; y < n.y; y++)
      for(uint32_t x = 0; x < n.x; x++) {
        const glm::vec3 p = (glm::vec3(x, y, z) + 0.5f) * cell;
        float d = glm::length(p - c0) - r;
        const glm::vec3 q = glm::abs(p - bc) - bh;
        d = std::min(d, glm::length(glm::max(q, glm::vec3(0.0f))) + std::min(std::max(q.x, std::max(q.y, q.z)), 0.0f));
        sdf[x + size_t(n.x) * (y + size_t(n.y) * z)] = d;
      }
  return sdf;
}

int runScenario(HeadlessCtx& ctx, const Scenario& sc, const Args& args) {
  const glm::uvec3 grid = glm::max(glm::uvec3(8), glm::uvec3(glm::round(glm::vec3(sc.grid) * float(args.scale))));
  const float cell = sc.domain.x / float(grid.x);

  PyroEngine engine;
  engine.domainSize = glm::vec3(grid) * cell * (1.0f - 1e-6f);
  engine.cellSize = cell;
  PyroConfig& c = engine.config;
  c.scalars = sc.scalars;
  c.vorticity = sc.vorticity;
  c.combustion = sc.combustion;
  c.expansion = sc.expansion;
  c.macCormack = sc.macCormack;
  c.multigrid = sc.multigrid;
  c.upres = sc.upres;
  c.upresEvery = sc.upresEvery;
  c.substeps = sc.substeps;
  c.pressureIters = sc.pressureIters;
  c.burnRate = sc.burnRate;
  c.mixing = sc.mixing;
  c.vorticityEps = sc.vorticityEps;
  c.radEscape = sc.radEscape;
  c.radOpacity = sc.radEscape ? 14.0f : 0.0f;
  c.radLength = 0.35f;
  c.stratify = sc.stratify;
  c.stratLapse = sc.stratify ? 35.0f : 0.0f;
  c.stratHeight = sc.domain.z * 0.3f;
  c.groundBlock = !sc.movingCollider;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, args.shaderDir);
#ifdef NEBULA_GPU_PROFILING
  engine.enableGpuProfiling(ctx.physicalDevice);
#endif
  if(sc.turbulence) {
    auto f = std::make_shared<SmokeTurbulenceForce>();
    f->strength = 8.0f, f->scale = 0.8f, f->evolve = 1.0f;
    engine.addForce(f);
  }
  if(sc.wind) {
    auto f = std::make_shared<WindDragForce>();
    f->velocity = {0.5f, 0.0f, 0.0f}, f->rate = 0.5f;
    engine.addForce(f);
  }
  const glm::uvec3 n = engine.gridRes();
  if(sc.obstacle) engine.setColliderSDF(obstacleSDF(n, cell));
  if(sc.movingCollider) {
    // 車体らしい箱 SDF (ローカル節点)。位置・姿勢は step ごとに自動で進む。
    const glm::uvec3 rn{49, 25, 17};
    const float rc = cell * 2.0f;
    const glm::vec3 rmin = -glm::vec3(rn - 1u) * rc * 0.5f;
    std::vector<float> local(size_t(rn.x) * rn.y * rn.z);
    const glm::vec3 bh = glm::vec3(rn - 1u) * rc * glm::vec3(0.42f, 0.38f, 0.36f);
    for(uint32_t z = 0; z < rn.z; z++)
      for(uint32_t y = 0; y < rn.y; y++)
        for(uint32_t x = 0; x < rn.x; x++) {
          const glm::vec3 p = rmin + glm::vec3(x, y, z) * rc;
          const glm::vec3 q = glm::abs(p) - bh;
          local[x + size_t(rn.x) * (y + size_t(rn.y) * z)] =
              glm::length(glm::max(q, glm::vec3(0.0f))) + std::min(std::max(q.x, std::max(q.y, q.z)), 0.0f);
        }
    PyroEngine::RigidBodyState body;
    body.position = sc.domain * glm::vec3(0.4f, 0.5f, 0.35f);
    body.angularVelocity = {0.0f, 0.0f, 0.5f};
    engine.setMovingCollider(local, rn, rc, rmin, body, true);
  }
  for(int i = 0; i < sc.emitters; i++) {
    auto e = std::make_shared<SphereEmitter>();
    e->step_count = 0; // 無限
    e->center = sc.domain * glm::vec3(0.35f + 0.15f * float(i), 0.5f, 0.12f + 0.05f * float(i));
    e->radius = sc.domain.x * (0.05f + 0.02f * float(i));
    e->inflowVelocity = {sc.movingCollider ? 20.0f : 0.0f, 0.0f, sc.movingCollider ? 0.0f : 4.0f};
    e->radialSpeed = sc.movingCollider ? 0.0f : 2.0f;
    e->velRate = 6.0f;
    if(sc.scalars) {
      e->densityRate = 1.2f;
      e->fuelRate = sc.combustion ? 1.5f : 0.0f;
      e->temperature = 1200.0f;
      e->noise = 0.35f;
      e->breakup = 0.7f;
      e->noiseScale = 0.5f;
      e->seed = float(11 + i);
    }
    if(sc.expansion) e->expansion = 0.4f;
    engine.addEmitter(e);
  }

  auto oneStep = [&]() {
    const auto t0 = std::chrono::steady_clock::now();
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, sc.dt);
    ctx.submitCmd(cmd); // submit + wait
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  for(int i = 0; i < args.warmup; i++) oneStep();

  std::vector<double> stepMs;
  std::map<std::string, std::vector<double>> passMs;
  std::map<std::string, int> passCount;
  for(int i = 0; i < args.steps; i++) {
    stepMs.push_back(oneStep());
#ifdef NEBULA_GPU_PROFILING
    for(const auto& p : engine.gpuProfilePasses()) {
      passMs[p.label].push_back(p.ms);
      passCount[p.label] = p.count;
    }
#endif
  }

  const size_t NC = engine.totalCells();
  const size_t NRB = size_t(2) * ((n.x + 1) / 2) * n.y * n.z;
  const size_t NH = NC * size_t(engine.outputScale()) * engine.outputScale() * engine.outputScale();
  std::map<std::string, FieldStat> fields;
  fields["vel"] = readField(ctx, engine.getVelocityBuffer(), NC * 4);
  fields["pres"] = readField(ctx, engine.getPressureBuffer(), NRB);
  fields["div"] = readField(ctx, engine.getDivergenceBuffer(), NRB);
  if(sc.scalars) {
    fields["dens"] = readField(ctx, engine.getDensityBuffer(), NC);
    fields["temp"] = readField(ctx, engine.getTemperatureBuffer(), NC);
    fields["fuel"] = readField(ctx, engine.getFuelBuffer(), NC);
    fields["flame"] = readField(ctx, engine.getFlameBuffer(), NC);
    fields["outDens"] = readField(ctx, engine.getOutputDensityBuffer(), NH);
    fields["outTemp"] = readField(ctx, engine.getOutputTemperatureBuffer(), NH);
    fields["outFlame"] = readField(ctx, engine.getOutputFlameBuffer(), NH);
  }
  uint64_t allHash = 1469598103934665603ull;
  for(const auto& [name, s] : fields) allHash = fnv1a(&s.hash, sizeof(s.hash), allHash);

  std::printf("{\"scenario\":\"%s\",\"grid\":[%u,%u,%u],\"cells\":%zu,\"scale\":%.4g,\"dt\":%.6g,\"substeps\":%d,"
              "\"warmup\":%d,\"steps\":%d,\"ms_per_step_median\":%.4f,\"ms_per_step_min\":%.4f,\"ms_per_step_max\":%.4f,"
              "\"checksum\":\"%016llx\",\"passes\":{",
              sc.name, n.x, n.y, n.z, NC, args.scale, double(sc.dt), sc.substeps, args.warmup, args.steps,
              median(stepMs), *std::min_element(stepMs.begin(), stepMs.end()), *std::max_element(stepMs.begin(), stepMs.end()),
              (unsigned long long)allHash);
  bool first = true;
  double passTotal = 0.0;
  for(const auto& [label, v] : passMs) passTotal += median(v);
  for(const auto& [label, v] : passMs) {
    std::printf("%s\"%s\":{\"ms\":%.4f,\"count\":%d}", first ? "" : ",", label.c_str(), median(v), passCount[label]);
    first = false;
  }
  std::printf("},\"pass_total_ms\":%.4f,\"fields\":{", passTotal);
  first = true;
  for(const auto& [name, s] : fields) {
    std::printf("%s\"%s\":{\"hash\":\"%016llx\",\"sum\":%.9g,\"max\":%.9g,\"n\":%zu}", first ? "" : ",", name.c_str(),
                (unsigned long long)s.hash, s.sum, s.maxAbs, s.count);
    first = false;
  }
  std::printf("}}\n");
  std::fflush(stdout);
  engine.cleanup();
  return 0;
}

} // namespace

int main(int argc, char* argv[]) {
  Args args;
  for(int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    auto next = [&]() { return i + 1 < argc ? argv[++i] : ""; };
    if(a == "--scenario") args.scenario = next();
    else if(a == "--scale") args.scale = std::atof(next());
    else if(a == "--warmup") args.warmup = std::atoi(next());
    else if(a == "--steps") args.steps = std::atoi(next());
    else if(a == "--shader-dir") args.shaderDir = next();
    else if(a == "--list") args.list = true;
    else {
      std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
      return 2;
    }
  }
  if(args.list) {
    for(const auto& sc : kScenarios) std::printf("%s\n", sc.name);
    return 0;
  }
  try {
    HeadlessCtx ctx;
    ctx.init();
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.physicalDevice, &props);
    std::fprintf(stderr, "[pyro_bench] device=%s type=%d api=%u.%u.%u\n", props.deviceName, int(props.deviceType),
                 VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion));
    int rc = 0;
    bool found = false;
    for(const auto& sc : kScenarios) {
      if(args.scenario != "all" && args.scenario != sc.name) continue;
      found = true;
      rc |= runScenario(ctx, sc, args);
    }
    if(!found) {
      std::fprintf(stderr, "unknown scenario: %s\n", args.scenario.c_str());
      rc = 2;
    }
    ctx.cleanup();
    return rc;
  } catch(const std::exception& e) {
    std::fprintf(stderr, "Fatal: %s\n", e.what());
    return 1;
  }
}
