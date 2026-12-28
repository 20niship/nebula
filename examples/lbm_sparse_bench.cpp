// lbm_sparse_bench: sparse blocks (真の疎確保、config.sparseBlockSize) の
// メモリ・速度・密格子との一致誤差を測るベンチ。
//
// ケース (静的マスクのみ。Collider は疎確保と併用不可):
//   half   : 上半分 (z >= nz/2) が非活性。固体球 1 個を含む
//   sphere : 中心球の外側が非活性 (外部流れの遠方場を非活性化する代表)
//   full   : 全セル流体 (疎確保のオーバーヘッドだけを見る対照)
//
// 出力: memoryReport (分布関数・flags・補助の実確保量、B/cell)、
// 活性ブロック数、MLUPS (公称セル基準と流体セル基準)、--check-steps > 0
// なら密格子 (sparseBlockSize=0) を同じステップ数回して人口の最大差。
//
// 実 GPU での再測例 (ビルド済み前提):
//   ./build/lbm_sparse_bench --case sphere --grid 256 --sparse-block 8 --brick 8
//   ./build/lbm_sparse_bench --case sphere --grid 256 --sparse-block 0
//   ./build/lbm_sparse_bench --case half --grid 256 --sparse-block 4 --brick 8 --check-steps 20
// 判定基準は docs/LBM.md「sparse blocks (真の疎確保)」節を参照。
#include "LbmExampleCommon.h"
#include <argparse/argparse.hpp>
#include <chrono>
#include <cmath>

using namespace nebula;

struct Args : public argparse::Args {
  std::string& case_name = kwarg("case", "half / sphere / full").set_default(std::string("sphere"));
  int& grid = kwarg("grid", "cubic grid size").set_default(128);
  int& steps = kwarg("steps", "timed steps").set_default(100);
  int& warmup = kwarg("warmup", "warmup steps").set_default(10);
  int& sparse_block = kwarg("sparse-block", "sparseBlockSize (0=dense, 4/8/16/32)").set_default(8);
  int& brick = kwarg("brick", "brickSize dispatch skipping (0=off)").set_default(0);
  int& check_steps = kwarg("check-steps", "dense reference steps for max population diff (0=skip)").set_default(0);
  std::string& streaming = kwarg("streaming", "aa/ab").set_default(std::string("aa"));
  std::string& storage = kwarg("storage", "fp16/fp32").set_default(std::string("fp16"));
};

static void buildMasks(const std::string& caseName, int n,
                       std::vector<uint8_t>& solid,
                       std::vector<uint8_t>& inactive, size_t& fluidCells) {
  solid.assign(static_cast<size_t>(n) * n * n, 0);
  inactive.assign(static_cast<size_t>(n) * n * n, 0);
  fluidCells = 0;
  const double c = n * 0.5;
  for(int z = 0; z < n; ++z)
    for(int y = 0; y < n; ++y)
      for(int x = 0; x < n; ++x) {
        const size_t i = static_cast<size_t>(x) + n * (y + static_cast<size_t>(n) * z);
        const double dx = x - c, dy = y - c, dz = z - c;
        const double r2 = dx * dx + dy * dy + dz * dz;
        if(caseName == "half") {
          if(z >= n / 2) inactive[i] = 1;
          const double sx = x - n * 0.35, sy = y - c, sz = z - n * 0.25;
          if(sx * sx + sy * sy + sz * sz < (n * 0.12) * (n * 0.12)) solid[i] = 1;
        } else if(caseName == "sphere") {
          if(r2 > (n * 0.45) * (n * 0.45)) inactive[i] = 1;
          if(r2 < (n * 0.12) * (n * 0.12)) solid[i] = 1;
        } else if(caseName != "full") {
          throw std::runtime_error("unknown case: " + caseName + " (half/sphere/full)");
        }
        if(!solid[i] && !inactive[i]) ++fluidCells;
      }
}

struct RunResult {
  std::vector<float> pops;
  LBMMemoryReport mem;
  LBMEngine::LBMSparseBlockStats blocks;
  double seconds = 0.0;
  bool finite = false;
  double maxSpeed = 0.0;
};

static RunResult runCase(HeadlessCtx& ctx, const Args& args, int sparseBlock,
                         int brick, int warmup, int steps, bool readPops) {
  const int n = args.grid;
  std::vector<uint8_t> solid, inactive;
  size_t fluidCells = 0;
  buildMasks(args.case_name, n, solid, inactive, fluidCells);

  LBMConfig cfg;
  cfg.lattice = LBMLattice::D3Q19;
  cfg.nx = cfg.ny = cfg.nz = n;
  cfg.tau = 0.8;
  cfg.streaming = detail::parseStreaming(args.streaming);
  cfg.storage = detail::parseStorage(args.storage);
  cfg.periodic = {true, false, false};
  cfg.bodyForce = {1e-5, 0.0, 0.0};
  cfg.sparseBlockSize = sparseBlock;
  cfg.brickSize = brick;

  LBMEngine engine;
  engine.config = cfg;
  engine.setSolidMask(solid);
  engine.setInactiveMask(inactive);
  engine.initializeUniform(1.0, {0.03, 0.0, 0.0});
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool,
              ctx.computeQueue, detail::SHADER_DIR_STR, ctx.supportsFp16Native);
  auto runSteps = [&](int count) {
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, count);
    ctx.submitCmd(cmd);
  };
  runSteps(warmup);
  const auto t0 = std::chrono::steady_clock::now();
  runSteps(steps);
  RunResult r;
  r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  r.mem = engine.memoryReport();
  r.blocks = engine.sparseBlockStats();
  const LBMStats st = engine.computeStats();
  r.finite = st.finite;
  r.maxSpeed = st.maxSpeed;
  if(readPops) engine.readPopulations(r.pops);
  engine.cleanup();
  return r;
}

int main(int argc, char* argv[]) {
  auto args = argparse::parse<Args>(argc, argv);
  try {
    HeadlessCtx ctx;
    ctx.init();
    const int n = args.grid;
    std::vector<uint8_t> solid, inactive;
    size_t fluidCells = 0;
    buildMasks(args.case_name, n, solid, inactive, fluidCells);
    const size_t cells = static_cast<size_t>(n) * n * n;

    RunResult r = runCase(ctx, args, args.sparse_block, args.brick, args.warmup,
                          args.steps, false);
    const double mlups = static_cast<double>(cells) * args.steps / r.seconds / 1e6;
    const double mlupsFluid =
        static_cast<double>(fluidCells) * args.steps / r.seconds / 1e6;
    std::printf("case=%s grid=%d^3 cells=%zu fluid=%zu (%.1f%%) streaming=%s "
                "storage=%s sparseBlock=%d brick=%d steps=%d\n",
                args.case_name.c_str(), n, cells, fluidCells,
                100.0 * static_cast<double>(fluidCells) / static_cast<double>(cells),
                args.streaming.c_str(), args.storage.c_str(), args.sparse_block,
                args.brick, args.steps);
    std::printf("MLUPS=%.1f (nominal) %.1f (fluid cells) ms/step=%.4f "
                "finite=%d max|u|=%.5f\n",
                mlups, mlupsFluid, r.seconds * 1e3 / args.steps,
                r.finite ? 1 : 0, r.maxSpeed);
    std::printf("memory: %s\n", r.mem.describe().c_str());
    std::printf("distribution MiB=%.2f total MiB=%.2f allocated B/cell=%.2f "
                "distribution B/cell=%.2f\n",
                r.mem.distributionBytes / 1048576.0, r.mem.totalBytes / 1048576.0,
                r.mem.allocatedBytesPerCell,
                static_cast<double>(r.mem.distributionBytes) /
                    static_cast<double>(cells));

    if(args.check_steps > 0) {
      // 同じステップ数の密格子基準と人口を比較する (warmup 分も含めて
      // 両者同条件にするため、check 用に両方を回し直す)
      RunResult sparse = runCase(ctx, args, args.sparse_block, args.brick, 0,
                                 args.check_steps, true);
      RunResult dense = runCase(ctx, args, 0, 0, 0, args.check_steps, true);
      double maxDiff = 0.0;
      for(size_t i = 0; i < sparse.pops.size(); ++i)
        maxDiff = std::max(maxDiff, std::abs(static_cast<double>(sparse.pops[i] -
                                                                 dense.pops[i])));
      std::printf("check: steps=%d max population diff vs dense = %.3e "
                  "(dense distribution MiB=%.2f)\n",
                  args.check_steps, maxDiff,
                  dense.mem.distributionBytes / 1048576.0);
    }
    ctx.cleanup();
    if(!r.finite) return 1;
  } catch(const std::exception& e) {
    std::fprintf(stderr, "Fatal: %s\n", e.what());
    return 1;
  }
  return 0;
}
