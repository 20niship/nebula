#pragma once
// LBM headless examples 共通部。物理演算は Vulkan (LBMEngine) のみで、
// .vti (VTK) + 統計 .csv を出力する。可視化は tools/lbm_view.py (PyVista)。
#include "engine/lbm/LBMEngine.h"
#include "engine/lbm/LBMOutput.h"
#include "helpers/HeadlessCtx.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace lbm_example {

inline const std::string SHADER_DIR_STR = SHADER_DIR;

inline lbm::Lattice parseLattice(const std::string& s, int expectedDim) {
  lbm::Lattice lattice;
  if(!lbm::parseLattice(s, lattice))
    throw std::runtime_error("unknown lattice: " + s +
                             " (D2Q5/D2Q9/D2Q13/D2Q17/D2Q21/D3Q7/D3Q13/D3Q15/"
                             "D3Q19/D3Q27/D3Q33/D3Q39)");
  if(lbm::latticeInfo(lattice).dim != expectedDim)
    throw std::runtime_error(s + " is not a " + std::to_string(expectedDim) + "D lattice");
  return lattice;
}
inline lbm::Collision parseCollision(const std::string& s) {
  if(s == "bgk" || s == "BGK") return lbm::Collision::BGK;
  if(s == "trt" || s == "TRT") return lbm::Collision::TRT;
  if(s == "regularized" || s == "reg") return lbm::Collision::Regularized;
  throw std::runtime_error("unknown collision: " + s + " (bgk/trt/regularized)");
}
inline lbm::Streaming parseStreaming(const std::string& s) {
  if(s == "aa" || s == "AA") return lbm::Streaming::AA;
  if(s == "ab" || s == "AB") return lbm::Streaming::AB;
  throw std::runtime_error("unknown streaming: " + s + " (aa/ab)");
}
inline lbm::Storage parseStorage(const std::string& s) {
  if(s == "fp32" || s == "FP32") return lbm::Storage::FP32;
  if(s == "fp16" || s == "FP16") return lbm::Storage::FP16;
  throw std::runtime_error("unknown storage: " + s + " (fp32/fp16)");
}
inline const char* collisionName(lbm::Collision c) {
  switch(c) {
    case lbm::Collision::BGK: return "BGK";
    case lbm::Collision::TRT: return "TRT";
    case lbm::Collision::Regularized: return "regularized";
  }
  return "?";
}

// Re と代表速度・代表長さから tau を決める: nu = U*L/Re, tau = nu/cs^2 + 1/2
inline double tauFromRe(lbm::Lattice lattice, double re, double uRef, double lRef) {
  const double nu = uRef * lRef / re;
  return nu / lbm::latticeInfo(lattice).cs2 + 0.5;
}

struct RunResult {
  lbm::Stats finalStats;
  std::array<double, 3> solidForce{0.0, 0.0, 0.0};
  lbm::MemoryReport memory;
  bool fp16Native = false;
};

inline RunResult run(const lbm::Config& cfg, const std::vector<uint8_t>& solidMask,
                     std::array<double, 3> initialU, int steps, int statsEvery,
                     const std::string& outPrefix) {
  HeadlessCtx ctx;
  ctx.init();
  LBMEngine engine;
  engine.config = cfg;
  if(!solidMask.empty()) engine.setSolidMask(solidMask);
  engine.initializeUniform(1.0, initialU);
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool,
              ctx.computeQueue, SHADER_DIR_STR, ctx.supportsFp16Native);

  const auto& info = lbm::latticeInfo(cfg.lattice);
  std::printf("%s %dx%dx%d (%zu cells) collision=%s streaming=%s storage=%s%s tau=%.4f "
              "nu=%.5f les=%d brick=%d tiles=%dx%dx%d\n",
              info.name, cfg.nx, cfg.ny, cfg.nz, engine.cells(),
              collisionName(cfg.collision),
              cfg.streaming == lbm::Streaming::AA ? "AA" : "AB",
              cfg.storage == lbm::Storage::FP16 ? "FP16" : "FP32",
              (cfg.storage == lbm::Storage::FP16 && engine.fp16Native()) ? "(native)"
              : (cfg.storage == lbm::Storage::FP16)                      ? "(packed)"
                                                                         : "",
              cfg.tau, engine.viscosity(), cfg.les ? 1 : 0, cfg.brickSize, cfg.tiles[0],
              cfg.tiles[1], cfg.tiles[2]);
  std::printf("memory: %s\n", engine.memoryReport().describe().c_str());

  lbm::StatsCsvWriter csv(outPrefix + ".csv");
  RunResult result;
  result.fp16Native = engine.fp16Native();
  int done = 0;
  while(done < steps) {
    const int chunk = std::min(statsEvery > 0 ? statsEvery : steps, steps - done);
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, chunk);
    ctx.submitCmd(cmd);
    done += chunk;
    result.finalStats = engine.computeStats();
    if(cfg.computeSolidForce) result.solidForce = engine.solidForce();
    csv.writeRow(result.finalStats, static_cast<double>(engine.stepCount()),
                 cfg.computeSolidForce ? &result.solidForce : nullptr);
    std::printf("step %6llu mass=%.4f max|u|=%.5f KE=%.6g finite=%d\n",
                static_cast<unsigned long long>(engine.stepCount()),
                result.finalStats.mass, result.finalStats.maxSpeed,
                result.finalStats.kineticEnergy, result.finalStats.finite ? 1 : 0);
    if(!result.finalStats.finite) throw std::runtime_error("simulation diverged (non-finite)");
  }
  engine.writeVTI(outPrefix + ".vti");
  result.memory = engine.memoryReport();
  std::printf("wrote %s.vti / %s.csv\n", outPrefix.c_str(), outPrefix.c_str());
  std::printf("memory(final): %s\n", result.memory.describe().c_str());
  engine.cleanup();
  ctx.cleanup();
  return result;
}

} // namespace lbm_example
