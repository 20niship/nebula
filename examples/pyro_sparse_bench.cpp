/**
 * pyro_sparse_bench — 疎 upres (sparseUpres) の A/B 計測。
 *
 * explosion_mg_upres 型シナリオ (MG + upres=2 + radEscape) を密 / 疎で実行し、
 * ms/step (warmup 後、step ごとに submit+wait、reps 中央値)、高解像度場の
 * 確保 B/cell、brick 統計、materialize した出力の checksum を 1 行 JSON で出す。
 * 容量が足りていれば (overflow=0) 密と疎の checksum は一致するはず。
 *
 * 例: ./pyro_sparse_bench --grid 128 --steps 20 --reps 3 --capacity 0.35
 *     VK_ICD_FILENAMES=.../lvp_icd.json ./pyro_sparse_bench --grid 64 --steps 5 (lavapipe)
 */
#include "engine/pyro/PyroEngine.h"
#include "helpers/HeadlessCtx.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace nebula;

static const std::string SHADER_DIR_STR = SHADER_DIR;

static uint64_t fnv1a(const void* data, size_t bytes) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h    = 1469598103934665603ull;
  for(size_t i = 0; i < bytes; i++) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

struct Result {
  double msPerStep = 0, firstMs = 0;
  uint64_t checksum = 0;
  double hiBytesPerCell = 0;
  PyroEngine::SparseUpresStats stats;
  uint32_t totalBricks = 0, capacityBricks = 0;
};

static Result run(HeadlessCtx& ctx, int grid, int warmup, int steps, int reps, bool sparse, float capacity, bool exact) {
  Result best;
  std::vector<double> times;
  for(int rep = 0; rep < reps; rep++) {
    PyroEngine engine;
    const glm::uvec3 g{uint32_t(grid), uint32_t(grid), uint32_t(grid * 5 / 4)};
    const float cell  = 12.0f / float(grid);
    engine.domainSize = glm::vec3(g) * cell * (1.0f - 1e-6f);
    engine.cellSize   = cell;
    PyroConfig& c     = engine.config;
    c.upres           = 2;
    c.sparseUpres     = sparse;
    c.upresExact      = exact;
    c.sparseUpresCapacity = capacity;
    c.radEscape       = true;
    c.radOpacity      = 14.0f;
    c.radLength       = 0.35f;
    c.vorticityEps    = 10.0f;
    engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADER_DIR_STR);
    auto turb       = std::make_shared<SmokeTurbulenceForce>();
    turb->strength = 8.0f, turb->scale = 0.8f, turb->evolve = 1.0f;
    engine.addForce(turb);
    for(int i = 0; i < 3; i++) {
      auto e              = std::make_shared<SphereEmitter>();
      e->step_count       = 0;
      e->center           = engine.domainSize * glm::vec3(0.35f + 0.15f * float(i), 0.5f, 0.12f + 0.05f * float(i));
      e->radius           = engine.domainSize.x * (0.05f + 0.02f * float(i));
      e->inflowVelocity   = {0.0f, 0.0f, 4.0f};
      e->radialSpeed      = 2.0f;
      e->velRate          = 6.0f;
      e->densityRate      = 1.2f;
      e->fuelRate         = 1.5f;
      e->temperature      = 1200.0f;
      e->noise            = 0.35f;
      e->breakup          = 0.7f;
      e->expansion        = 0.4f;
      engine.addEmitter(e);
    }
    auto stepOnce = [&]() {
      VkCommandBuffer cmd = ctx.beginCmd();
      engine.step(cmd, 1.0f / 90.0f);
      ctx.submitCmd(cmd); // submit + wait
    };
    const auto tFirst0 = std::chrono::steady_clock::now();
    stepOnce(); // 初回 (shader コンパイル込み) は分けて報告する
    const auto tFirst1 = std::chrono::steady_clock::now();
    for(int i = 1; i < warmup; i++) stepOnce();
    const auto t0 = std::chrono::steady_clock::now();
    for(int i = 0; i < steps; i++) stepOnce();
    const auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() / steps);
    if(rep == 0) {
      best.firstMs = std::chrono::duration<double, std::milli>(tFirst1 - tFirst0).count();
      const auto info = engine.sparseUpresInfo();
      best.totalBricks = info.totalBricks;
      best.capacityBricks = info.capacityBricks;
      best.hiBytesPerCell = sparse ? double(info.allocatedBytes) / double(engine.totalCells()) : 192.0;
      best.stats = engine.sparseUpresStats();
      VkCommandBuffer cmd = ctx.beginCmd();
      const auto buf      = engine.materializeOutput(cmd);
      ctx.submitCmd(cmd);
      const size_t NH = size_t(engine.totalCells()) * 8;
      uint64_t h = 1469598103934665603ull;
      for(VkBuffer b : {buf.density, buf.temperature, buf.flame}) {
        std::vector<float> v(NH);
        ctx.readBuffer(b, 0, v.data(), NH * sizeof(float));
        h ^= fnv1a(v.data(), NH * sizeof(float)) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
      }
      best.checksum = h;
    }
    engine.cleanup();
  }
  std::sort(times.begin(), times.end());
  best.msPerStep = times[times.size() / 2];
  return best;
}

int main(int argc, char** argv) {
  int grid = 128, warmup = 3, steps = 20, reps = 3;
  float capacity = 0.35f;
  bool exact     = true; // 0 にすると密は既定の丸め (疎との checksum は一致しない)
  std::string mode = "both";
  for(int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if(k == "--grid") grid = std::atoi(v.c_str());
    else if(k == "--warmup") warmup = std::atoi(v.c_str());
    else if(k == "--steps") steps = std::atoi(v.c_str());
    else if(k == "--reps") reps = std::atoi(v.c_str());
    else if(k == "--capacity") capacity = float(std::atof(v.c_str()));
    else if(k == "--mode") mode = v;
    else if(k == "--exact") exact = std::atoi(v.c_str()) != 0;
    else {
      std::fprintf(stderr, "unknown arg %s\n", k.c_str());
      return 2;
    }
  }
  HeadlessCtx ctx;
  ctx.init();
  auto print = [&](const char* name, const Result& r) {
    std::printf("{\"mode\":\"%s\",\"grid\":%d,\"ms_per_step\":%.3f,\"first_step_ms\":%.1f,"
                "\"hi_bytes_per_cell\":%.2f,\"checksum\":\"%016llx\","
                "\"bricks_needed\":%u,\"bricks_active\":%u,\"bricks_overflow\":%u,"
                "\"bricks_total\":%u,\"bricks_capacity\":%u}\n",
                name, grid, r.msPerStep, r.firstMs, r.hiBytesPerCell,
                (unsigned long long)r.checksum, r.stats.neededBricks, r.stats.activeBricks,
                r.stats.overflowBricks, r.totalBricks, r.capacityBricks);
    std::fflush(stdout);
  };
  if(mode == "both" || mode == "dense") print("dense", run(ctx, grid, warmup, steps, reps, false, capacity, exact));
  if(mode == "both" || mode == "sparse") print("sparse", run(ctx, grid, warmup, steps, reps, true, capacity, exact));
  ctx.cleanup();
  return 0;
}
