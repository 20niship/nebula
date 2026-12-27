// lbm_bench: LBM Vulkan MLUPS ベンチマーク。
// 代表格子 (D2Q9/D3Q15/D3Q19/D3Q27) × AA/AB × FP32/FP16 を計測し、
// MLUPS と bytes/cell (理論値・実確保量) を CSV に出す。
// 注意: lavapipe (CPU ソフトウェア Vulkan) での数値は実 GPU 性能ではない。
#include "engine/lbm/LBMEngine.h"
#include "helpers/HeadlessCtx.h"
#include <argparse/argparse.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace nebula;

static const std::string SHADER_DIR_STR = SHADER_DIR;

struct Args : public argparse::Args {
  int& steps = kwarg("steps", "steps per rep (0=auto by grid size)").set_default(0);
  int& reps = kwarg("reps", "repetitions (median)").set_default(3);
  bool& quick = flag("quick", "smaller grids");
  std::string& out = kwarg("out", "CSV output path").set_default(std::string("lbm_benchmark.csv"));
  std::string& only = kwarg("only", "comma-separated lattice names to run (empty=all)").set_default(std::string(""));
};

int main(int argc, char* argv[]) {
  auto args = argparse::parse<Args>(argc, argv);
  try {
    HeadlessCtx ctx;
    ctx.init();
    std::printf("fp16NativeSupported=%d (lavapipe では CPU 実行。実 GPU 性能ではない)\n",
                ctx.supportsFp16Native ? 1 : 0);

    // 全格子 bytes/cell 理論値表
    std::printf("\n| lattice | Q | cs^2 | AA FP16 | AA FP32 | AB FP16 | AB FP32 |\n");
    std::printf("|---|---:|---:|---:|---:|---:|---:|\n");
    const LBMLattice all[] = {LBMLattice::D2Q5, LBMLattice::D2Q9, LBMLattice::D2Q13,
                                LBMLattice::D2Q17, LBMLattice::D2Q21, LBMLattice::D3Q7,
                                LBMLattice::D3Q13, LBMLattice::D3Q15, LBMLattice::D3Q19,
                                LBMLattice::D3Q27, LBMLattice::D3Q33, LBMLattice::D3Q39};
    for(LBMLattice lattice : all) {
      const auto& info = lbmLatticeInfo(lattice);
      std::printf("| %s | %d | %.6g | %.0f | %.0f | %.0f | %.0f |\n", info.name, info.q,
                  info.cs2,
                  lbmTheoreticalBytesPerCell(lattice, LBMStreaming::AA, LBMStorage::FP16),
                  lbmTheoreticalBytesPerCell(lattice, LBMStreaming::AA, LBMStorage::FP32),
                  lbmTheoreticalBytesPerCell(lattice, LBMStreaming::AB, LBMStorage::FP16),
                  lbmTheoreticalBytesPerCell(lattice, LBMStreaming::AB, LBMStorage::FP32));
    }
    std::printf("\n");

    std::ofstream csv(args.out);
    csv << "lattice,nx,ny,nz,cells,streaming,storage,fp16_native,collision,steps,reps,"
           "mlups,bytes_per_cell_theoretical,allocated_bytes_per_cell,total_bytes\n";

    struct Case { LBMLattice lattice; int n; };
    const std::vector<Case> cases = args.quick
        ? std::vector<Case>{{LBMLattice::D2Q9, 256}, {LBMLattice::D3Q15, 64},
                            {LBMLattice::D3Q19, 64}, {LBMLattice::D3Q27, 64}}
        : std::vector<Case>{{LBMLattice::D2Q9, 512}, {LBMLattice::D3Q15, 96},
                            {LBMLattice::D3Q19, 96}, {LBMLattice::D3Q27, 96}};
    for(const Case& c : cases) {
      const auto& info = lbmLatticeInfo(c.lattice);
      if(!args.only.empty() &&
         ("," + args.only + ",").find("," + std::string(info.name) + ",") == std::string::npos)
        continue;
      for(LBMStreaming streaming : {LBMStreaming::AA, LBMStreaming::AB}) {
        for(LBMStorage storage : {LBMStorage::FP32, LBMStorage::FP16}) {
          LBMConfig cfg;
          cfg.lattice = c.lattice;
          cfg.nx = cfg.ny = c.n;
          cfg.nz = info.dim == 3 ? c.n : 1;
          cfg.collision = LBMCollision::BGK;
          cfg.streaming = streaming;
          cfg.storage = storage;
          cfg.tau = 0.8;
          cfg.periodic = {true, true, true};
          LBMEngine engine;
          engine.config = cfg;
          engine.initializeUniform(1.0, {0.01, 0.0, 0.0});
          engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool,
                      ctx.computeQueue, SHADER_DIR_STR, ctx.supportsFp16Native);
          const auto mem = engine.memoryReport();
          const int steps = args.steps > 0 ? args.steps
                                           : std::max(10, static_cast<int>(20000000 / engine.cells()));
          // warmup
          {
            VkCommandBuffer cmd = ctx.beginCmd();
            engine.step(cmd, 3);
            ctx.submitCmd(cmd);
          }
          std::vector<double> mlups;
          for(int rep = 0; rep < args.reps; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            VkCommandBuffer cmd = ctx.beginCmd();
            engine.step(cmd, steps);
            ctx.submitCmd(cmd);
            const auto t1 = std::chrono::steady_clock::now();
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            mlups.push_back(static_cast<double>(engine.cells()) * steps / sec / 1e6);
          }
          std::sort(mlups.begin(), mlups.end());
          const double median = mlups[mlups.size() / 2];
          const char* streamingName = streaming == LBMStreaming::AA ? "AA" : "AB";
          const char* storageName = storage == LBMStorage::FP16 ? "FP16" : "FP32";
          std::printf("%s %dx%dx%d %s %s%s: %.2f MLUPS (steps=%d reps=%d) "
                      "bytes/cell theoretical=%.0f allocated=%.2f\n",
                      info.name, cfg.nx, cfg.ny, cfg.nz, streamingName, storageName,
                      (storage == LBMStorage::FP16 && engine.fp16Native()) ? "(native)"
                      : (storage == LBMStorage::FP16)                      ? "(packed)"
                                                                             : "",
                      median, steps, args.reps, mem.bytesPerCell, mem.allocatedBytesPerCell);
          csv << info.name << "," << cfg.nx << "," << cfg.ny << "," << cfg.nz << ","
              << engine.cells() << "," << streamingName << "," << storageName << ","
              << (engine.fp16Native() ? 1 : 0) << ",BGK," << steps << "," << args.reps << ","
              << median << "," << mem.bytesPerCell << "," << mem.allocatedBytesPerCell << ","
              << mem.totalBytes << "\n";
          csv.flush();
          engine.cleanup();
        }
      }
    }
    std::printf("wrote %s\n", args.out.c_str());
    ctx.cleanup();
  } catch(const std::exception& e) {
    std::fprintf(stderr, "Fatal: %s\n", e.what());
    return 1;
  }
  return 0;
}
