// lbm_validate: LBM Vulkan 経路の検証レポート (Markdown) を生成する。
// 解析解・文献値・自己一致で検証し、数値をそのまま表に出す。
#include "engine/lbm/LBMEngine.h"
#include "helpers/HeadlessCtx.h"
#include <argparse/argparse.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

static const std::string SHADER_DIR_STR = SHADER_DIR;
static constexpr double PI = 3.14159265358979323846;

struct Args : public argparse::Args {
  std::string& out = kwarg("out", "Markdown output path").set_default(std::string("lbm_validation.md"));
  bool& quick = flag("quick", "smaller cavity run");
};

namespace {
struct Runner {
  HeadlessCtx ctx;
  Runner() { ctx.init(); }
  ~Runner() { ctx.cleanup(); }
  void initEngine(LBMEngine& e) {
    e.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue,
           SHADER_DIR_STR, ctx.supportsFp16Native);
  }
  void run(LBMEngine& e, int steps) {
    int done = 0;
    while(done < steps) {
      const int chunk = std::min(1000, steps - done);
      VkCommandBuffer cmd = ctx.beginCmd();
      e.step(cmd, chunk);
      ctx.submitCmd(cmd);
      done += chunk;
    }
  }
};
lbm::Config base(lbm::Lattice lattice, int nx, int ny, int nz) {
  lbm::Config cfg;
  cfg.lattice = lattice;
  cfg.nx = nx; cfg.ny = ny; cfg.nz = nz;
  cfg.tau = 0.8;
  cfg.periodic = {true, true, true};
  return cfg;
}
} // namespace

int main(int argc, char* argv[]) {
  auto args = argparse::parse<Args>(argc, argv);
  try {
    Runner r;
    std::ofstream out(args.out);
    out << "# LBM validation (Vulkan compute)\n\n";
    out << "生成: benchmarks/lbm_validate.cpp。物理演算は全て Vulkan compute "
           "(lavapipe 実行)。格子単位系 dx=dt=1、nu = cs^2 (tau - 1/2)。\n\n";
    out << "fp16NativeSupported=" << (r.ctx.supportsFp16Native ? "true" : "false") << "\n\n";

    out << "## 格子と bytes/cell 理論値\n\n";
    out << "| lattice | dim | Q | cs^2 | max speed | 4次等方性 | Zou-He | AA FP16 | AA FP32 | AB FP16 | AB FP32 |\n";
    out << "|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|\n";
    const lbm::Lattice all[] = {lbm::Lattice::D2Q5, lbm::Lattice::D2Q9, lbm::Lattice::D2Q13,
                                lbm::Lattice::D2Q17, lbm::Lattice::D2Q21, lbm::Lattice::D3Q7,
                                lbm::Lattice::D3Q13, lbm::Lattice::D3Q15, lbm::Lattice::D3Q19,
                                lbm::Lattice::D3Q27, lbm::Lattice::D3Q33, lbm::Lattice::D3Q39};
    for(lbm::Lattice lattice : all) {
      const auto& info = lbm::latticeInfo(lattice);
      out << "| " << info.name << " | " << info.dim << " | " << info.q << " | " << info.cs2
          << " | " << info.maxSpeed << " | " << (info.isotropy4 ? "yes" : "no") << " | "
          << (info.zouHeOk ? "yes" : "no") << " | "
          << lbm::theoreticalBytesPerCell(lattice, lbm::Streaming::AA, lbm::Storage::FP16)
          << " | " << lbm::theoreticalBytesPerCell(lattice, lbm::Streaming::AA, lbm::Storage::FP32)
          << " | " << lbm::theoreticalBytesPerCell(lattice, lbm::Streaming::AB, lbm::Storage::FP16)
          << " | " << lbm::theoreticalBytesPerCell(lattice, lbm::Streaming::AB, lbm::Storage::FP32)
          << " |\n";
    }

    out << "\n## Poiseuille (D2Q9, ny=32, tau=0.8, u_max=0.05)\n\n";
    out << "| collision | relative L2 error |\n|---|---:|\n";
    for(auto collision : {lbm::Collision::BGK, lbm::Collision::TRT, lbm::Collision::Regularized}) {
      const int nx = 8, ny = 32;
      const double nu = 0.1, uMax = 0.05;
      const double gx = 8.0 * nu * uMax / (ny * ny);
      lbm::Config cfg = base(lbm::Lattice::D2Q9, nx, ny, 1);
      cfg.collision = collision;
      cfg.periodic = {true, false, true};
      cfg.bodyForce = {gx, 0.0, 0.0};
      LBMEngine engine;
      engine.config = cfg;
      engine.initializeField([&](int, int y, int, double& rho, std::array<double, 3>& u) {
        const double Y = y + 0.5;
        rho = 1.0;
        u = {gx / (2.0 * nu) * Y * (ny - Y), 0.0, 0.0};
      });
      r.initEngine(engine);
      r.run(engine, 2000);
      std::vector<float> rho, vel;
      engine.computeMacroscopicAndReadback(rho, vel);
      double err2 = 0, ref2 = 0;
      for(int y = 0; y < ny; ++y) {
        const double Y = y + 0.5;
        const double exact = gx / (2.0 * nu) * Y * (ny - Y);
        const double u = vel[(0 + nx * y) * 3 + 0];
        err2 += (u - exact) * (u - exact);
        ref2 += exact * exact;
      }
      const char* name = collision == lbm::Collision::BGK ? "BGK"
                         : collision == lbm::Collision::TRT ? "TRT" : "regularized";
      out << "| " << name << " | " << std::sqrt(err2 / ref2) << " |\n";
      engine.cleanup();
    }

    out << "\n## Taylor-Green decay\n\n";
    out << "| case | measured KE decay rate | theory | relative error |\n|---|---:|---:|---:|\n";
    {
      const int n = 64;
      const double nu = 0.05;
      lbm::Config cfg = base(lbm::Lattice::D2Q9, n, n, 1);
      cfg.tau = nu * 3.0 + 0.5;
      LBMEngine engine;
      engine.config = cfg;
      engine.initializeField([&](int x, int y, int, double& rho, std::array<double, 3>& u) {
        const double kx = 2.0 * PI * x / n, ky = 2.0 * PI * y / n;
        rho = 1.0;
        u = {0.04 * std::sin(kx) * std::cos(ky), -0.04 * std::cos(kx) * std::sin(ky), 0.0};
      });
      r.initEngine(engine);
      const double ke0 = engine.computeStats().kineticEnergy;
      r.run(engine, 500);
      const double ke1 = engine.computeStats().kineticEnergy;
      const double k = 2.0 * PI / n;
      const double measured = -std::log(ke1 / ke0) / 500.0;
      const double theory = 4.0 * nu * k * k;
      out << "| D2Q9 N=64 | " << measured << " | " << theory << " | "
          << std::abs(measured - theory) / theory << " |\n";
      engine.cleanup();
    }
    {
      const int n = 32;
      const double nu = 1.0 / 30.0;
      lbm::Config cfg = base(lbm::Lattice::D3Q19, n, n, n);
      cfg.tau = nu * 3.0 + 0.5;
      LBMEngine engine;
      engine.config = cfg;
      engine.initializeField([&](int x, int y, int z, double& rho, std::array<double, 3>& u) {
        const double kx = 2.0 * PI * x / n, ky = 2.0 * PI * y / n, kz = 2.0 * PI * z / n;
        rho = 1.0;
        u = {0.04 * std::sin(kx) * std::cos(ky) * std::cos(kz),
             -0.04 * std::cos(kx) * std::sin(ky) * std::cos(kz), 0.0};
      });
      r.initEngine(engine);
      const double ke0 = engine.computeStats().kineticEnergy;
      r.run(engine, 200);
      const double ke1 = engine.computeStats().kineticEnergy;
      const double k = 2.0 * PI / n;
      const double measured = -std::log(ke1 / ke0) / 200.0;
      const double theory = 6.0 * nu * k * k;
      out << "| D3Q19 N=32 | " << measured << " | " << theory << " | "
          << std::abs(measured - theory) / theory << " |\n";
      engine.cleanup();
    }

    out << "\n## Lid-driven cavity vs Ghia et al. (1982), Re=100\n\n";
    {
      const int n = args.quick ? 64 : 96;
      const int steps = args.quick ? 12000 : 30000;
      const double uLid = 0.1, nu = uLid * n / 100.0;
      lbm::Config cfg = base(lbm::Lattice::D2Q9, n, n, 1);
      cfg.collision = lbm::Collision::TRT;
      cfg.tau = nu * 3.0 + 0.5;
      cfg.periodic = {false, false, true};
      cfg.faces[3].velocity = {uLid, 0.0, 0.0};
      LBMEngine engine;
      engine.config = cfg;
      r.initEngine(engine);
      r.run(engine, steps);
      std::vector<float> rho, vel;
      engine.computeMacroscopicAndReadback(rho, vel);
      const double ghiaY[] = {0.9766, 0.9531, 0.8516, 0.7344, 0.6172, 0.5,
                              0.4531, 0.2813, 0.1719, 0.1016, 0.0625};
      const double ghiaU[] = {0.84123, 0.68717, 0.23151, 0.00332, -0.13641, -0.20581,
                              -0.21090, -0.15662, -0.10150, -0.06434, -0.04192};
      double maxDiff = 0;
      out << "N=" << n << ", steps=" << steps << "\n\n";
      out << "| y | u/U (this) | u/U (Ghia) |\n|---:|---:|---:|\n";
      for(size_t i = 0; i < sizeof(ghiaY) / sizeof(double); ++i) {
        const int y = std::clamp(static_cast<int>(ghiaY[i] * n), 0, n - 1);
        const double u = vel[(n / 2 + n * y) * 3 + 0] / uLid;
        maxDiff = std::max(maxDiff, std::abs(u - ghiaU[i]));
        out << "| " << ghiaY[i] << " | " << u << " | " << ghiaU[i] << " |\n";
      }
      out << "\nmax centerline difference = " << maxDiff << "\n";
      engine.cleanup();
    }

    out << "\n## 自己一致・メモリ\n\n";
    {
      lbm::Config cfg = base(lbm::Lattice::D3Q19, 64, 64, 64);
      cfg.storage = lbm::Storage::FP16;
      LBMEngine engine;
      engine.config = cfg;
      r.initEngine(engine);
      const auto mem = engine.memoryReport();
      out << "- D3Q19 AA FP16" << (engine.fp16Native() ? " (native)" : " (packed)")
          << " 64^3: theoretical " << mem.bytesPerCell << " B/cell, allocated "
          << mem.allocatedBytesPerCell << " B/cell (halo込み), total " << mem.totalBytes
          << " bytes\n";
      out << "- FluidX3D 公称 D3Q19 FP16 は 55 B/cell (rho/u 常駐 16 B/cell を含む)。\n";
      engine.cleanup();
    }
    out << "- AA vs AB / sparse vs dense / domain decomposition vs single / FP16 vs FP32 / "
           "Zou-He / LES 安定性は tests/test_lbm.cpp で検証する。\n";
    std::printf("wrote %s\n", args.out.c_str());
  } catch(const std::exception& e) {
    std::fprintf(stderr, "Fatal: %s\n", e.what());
    return 1;
  }
  return 0;
}
