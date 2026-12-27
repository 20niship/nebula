#pragma once
// LBM headless examples 共通部。物理演算は Vulkan (LBMEngine) のみで、
// .vti (VTK) + 統計 .csv を出力する。可視化は examples/lbm_view.py (PyVista)。
#include "engine/lbm/LBMEngine.h"
#include "engine/lbm/LBMOutput.h"
#include "helpers/HeadlessCtx.h"

#include <chrono>
#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace nebula {

namespace detail {

inline const std::string SHADER_DIR_STR = SHADER_DIR;

inline LBMLattice parseLattice(const std::string& s, int expectedDim) {
  LBMLattice lattice;
  if(!parseLBMLattice(s, lattice))
    throw std::runtime_error("unknown lattice: " + s +
                             " (D2Q5/D2Q9/D2Q13/D2Q17/D2Q21/D3Q7/D3Q13/D3Q15/"
                             "D3Q19/D3Q27/D3Q33/D3Q39)");
  if(lbmLatticeInfo(lattice).dim != expectedDim)
    throw std::runtime_error(s + " is not a " + std::to_string(expectedDim) + "D lattice");
  return lattice;
}
inline LBMCollision parseCollision(const std::string& s) {
  if(s == "bgk" || s == "BGK") return LBMCollision::BGK;
  if(s == "trt" || s == "TRT") return LBMCollision::TRT;
  if(s == "regularized" || s == "reg") return LBMCollision::Regularized;
  if(s == "rr" || s == "recursive-regularized") return LBMCollision::RecursiveRegularized;
  throw std::runtime_error("unknown collision: " + s + " (bgk/trt/regularized/rr)");
}
inline LBMStreaming parseStreaming(const std::string& s) {
  if(s == "aa" || s == "AA") return LBMStreaming::AA;
  if(s == "ab" || s == "AB") return LBMStreaming::AB;
  throw std::runtime_error("unknown streaming: " + s + " (aa/ab)");
}
inline LBMStorage parseStorage(const std::string& s) {
  if(s == "fp32" || s == "FP32") return LBMStorage::FP32;
  if(s == "fp16" || s == "FP16") return LBMStorage::FP16;
  throw std::runtime_error("unknown storage: " + s + " (fp32/fp16)");
}
inline const char* collisionName(LBMCollision c) {
  switch(c) {
    case LBMCollision::BGK: return "BGK";
    case LBMCollision::TRT: return "TRT";
    case LBMCollision::Regularized: return "regularized";
    case LBMCollision::RecursiveRegularized: return "rr";
  }
  return "?";
}

// Re と代表速度・代表長さから tau を決める: nu = U*L/Re, tau = nu/cs^2 + 1/2
inline double tauFromRe(LBMLattice lattice, double re, double uRef, double lRef) {
  const double nu = uRef * lRef / re;
  return nu / lbmLatticeInfo(lattice).cs2 + 0.5;
}

struct RunResult {
  LBMStats finalStats;
  std::array<double, 3> solidForce{0.0, 0.0, 0.0};
  LBMMemoryReport memory;
  bool fp16Native = false;
};

inline RunResult run(const LBMConfig& cfg, const std::vector<uint8_t>& solidMask,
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

  const auto& info = lbmLatticeInfo(cfg.lattice);
  std::printf("%s %dx%dx%d (%zu cells) collision=%s streaming=%s storage=%s%s tau=%.4f "
              "nu=%.5f les=%d brick=%d tiles=%dx%dx%d\n",
              info.name, cfg.nx, cfg.ny, cfg.nz, engine.cells(),
              collisionName(cfg.collision),
              cfg.streaming == LBMStreaming::AA ? "AA" : "AB",
              cfg.storage == LBMStorage::FP16 ? "FP16" : "FP32",
              (cfg.storage == LBMStorage::FP16 && engine.fp16Native()) ? "(native)"
              : (cfg.storage == LBMStorage::FP16)                      ? "(packed)"
                                                                         : "",
              cfg.tau, engine.viscosity(), cfg.les ? 1 : 0, cfg.brickSize, cfg.tiles[0],
              cfg.tiles[1], cfg.tiles[2]);
  std::printf("memory: %s\n", engine.memoryReport().describe().c_str());

  LBMStatsCsvWriter csv(outPrefix + ".csv");
  RunResult result;
  result.fp16Native = engine.fp16Native();
  int done          = 0;
  double stepSeconds = 0.0; // step の実行時間 (統計の読み戻しと出力は含めない)
  while(done < steps) {
    const int chunk = std::min(statsEvery > 0 ? statsEvery : steps, steps - done);
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, chunk);
    const auto t0 = std::chrono::steady_clock::now();
    ctx.submitCmd(cmd);
    stepSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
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
  if(stepSeconds > 0.0) std::printf("performance: %.1f MLUPS\n", static_cast<double>(engine.cells()) * done / stepSeconds / 1e6);
  engine.writeVTI(outPrefix + ".vti");
  result.memory = engine.memoryReport();
  std::printf("wrote %s.vti / %s.csv\n", outPrefix.c_str(), outPrefix.c_str());
  std::printf("memory(final): %s\n", result.memory.describe().c_str());
  engine.cleanup();
  ctx.cleanup();
  return result;
}

} // namespace detail

} // namespace nebula
