// LBM (格子ボルツマン法) Vulkan 経路テスト。
// 物理演算は全て LBMEngine の Vulkan compute で実行し、解析解・文献値・
// 自己一致 (AA vs AB、分解 vs 単一、sparse vs dense、FP16 vs FP32) で検証する。
// CPU solver との一致テストは持たない (CPU solver 自体が無い)。
#include "core/LBMLattice.h"
#include "engine/LBMEngine.h"
#include "helpers/HeadlessCtx.h"
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

static const std::string SHADERS = SHADER_DIR;
static constexpr double PI = 3.14159265358979323846;

namespace {

struct Harness {
  HeadlessCtx ctx;
  bool ctxReady = false;
  void initCtx() {
    if(!ctxReady) { ctx.init(); ctxReady = true; }
  }
  ~Harness() { if(ctxReady) ctx.cleanup(); }

  // エンジンを作って steps 実行し、巨視量を読み戻す
  void run(LBMEngine& engine, int steps) {
    initCtx();
    int done = 0;
    while(done < steps) {
      const int chunk = std::min(1000, steps - done);
      VkCommandBuffer cmd = ctx.beginCmd();
      engine.step(cmd, chunk);
      ctx.submitCmd(cmd);
      done += chunk;
    }
  }
  void initEngine(LBMEngine& engine, bool fp16Native = true) {
    initCtx();
    engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool,
                ctx.computeQueue, SHADERS, fp16Native && ctx.supportsFp16Native);
  }
};

lbm::Config baseConfig(lbm::Lattice lattice, int nx, int ny, int nz) {
  lbm::Config cfg;
  cfg.lattice = lattice;
  cfg.nx = nx; cfg.ny = ny; cfg.nz = nz;
  cfg.tau = 0.8;
  cfg.periodic = {true, true, true};
  return cfg;
}

double equilibrium(const lbm::LatticeInfo& info, int i, double rho,
                   const std::array<double, 3>& u) {
  const double eu = info.e[i][0] * u[0] + info.e[i][1] * u[1] + info.e[i][2] * u[2];
  const double u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
  return info.w[i] * rho * (1.0 + eu / info.cs2 +
                            eu * eu / (2.0 * info.cs2 * info.cs2) - u2 / (2.0 * info.cs2));
}

} // namespace

TEST_CASE("LBM lattice tables: equilibrium moments for all lattices") {
  const lbm::Lattice all[] = {lbm::Lattice::D2Q5, lbm::Lattice::D2Q9, lbm::Lattice::D2Q13,
                              lbm::Lattice::D2Q17, lbm::Lattice::D2Q21, lbm::Lattice::D3Q7,
                              lbm::Lattice::D3Q13, lbm::Lattice::D3Q15, lbm::Lattice::D3Q19,
                              lbm::Lattice::D3Q27, lbm::Lattice::D3Q33, lbm::Lattice::D3Q39};
  for(lbm::Lattice lattice : all) {
    const auto& info = lbm::latticeInfo(lattice);
    CAPTURE(std::string(info.name));
    CHECK(info.q == static_cast<int>(info.e.size()));
    double mass = 0.0;
    std::array<double, 3> mom{0, 0, 0};
    double mxx = 0, myy = 0, mzz = 0, mxy = 0, mxxyy = 0, mxxxx = 0;
    for(int i = 0; i < info.q; ++i) {
      mass += info.w[i];
      for(int a = 0; a < 3; ++a) mom[a] += info.w[i] * info.e[i][a];
      mxx += info.w[i] * info.e[i][0] * info.e[i][0];
      myy += info.w[i] * info.e[i][1] * info.e[i][1];
      mzz += info.w[i] * info.e[i][2] * info.e[i][2];
      mxy += info.w[i] * info.e[i][0] * info.e[i][1];
      mxxyy += info.w[i] * info.e[i][0] * info.e[i][0] * info.e[i][1] * info.e[i][1];
      const double ex2 = info.e[i][0] * info.e[i][0];
      mxxxx += info.w[i] * ex2 * ex2;
      const int o = info.opp[i];
      CHECK(info.e[o][0] == -info.e[i][0]);
      CHECK(info.e[o][1] == -info.e[i][1]);
      CHECK(info.e[o][2] == -info.e[i][2]);
      CHECK(info.w[i] > 0.0);
    }
    CHECK(std::abs(mass - 1.0) < 1e-12);
    for(int a = 0; a < 3; ++a) CHECK(std::abs(mom[a]) < 1e-12);
    CHECK(std::abs(mxx - info.cs2) < 1e-9);
    CHECK(std::abs(myy - info.cs2) < 1e-9);
    if(info.dim == 3) CHECK(std::abs(mzz - info.cs2) < 1e-9);
    CHECK(std::abs(mxy) < 1e-12);
    if(info.isotropy4) {
      CHECK(std::abs(mxxyy - info.cs2 * info.cs2) < 1e-9);
      CHECK(std::abs(mxxxx - 3.0 * info.cs2 * info.cs2) < 1e-9);
    } else {
      // D2Q5/D3Q7/D3Q13 は 4 次等方性を持たない (拡散用/制限付き) ことを固定する
      CHECK(std::abs(mxxyy - info.cs2 * info.cs2) > 1e-6);
    }
    // bytes/cell 理論値表 (全格子 × AA/AB × FP16/FP32)
    CHECK(lbm::theoreticalBytesPerCell(lattice, lbm::Streaming::AA, lbm::Storage::FP16) ==
          doctest::Approx(2.0 * info.q + 1.0));
    CHECK(lbm::theoreticalBytesPerCell(lattice, lbm::Streaming::AA, lbm::Storage::FP32) ==
          doctest::Approx(4.0 * info.q + 1.0));
    CHECK(lbm::theoreticalBytesPerCell(lattice, lbm::Streaming::AB, lbm::Storage::FP16) ==
          doctest::Approx(4.0 * info.q + 1.0));
    CHECK(lbm::theoreticalBytesPerCell(lattice, lbm::Streaming::AB, lbm::Storage::FP32) ==
          doctest::Approx(8.0 * info.q + 1.0));
  }
}

TEST_CASE("LBM invalid combinations are rejected with reasons") {
  auto cfg = baseConfig(lbm::Lattice::D2Q5, 32, 32, 1);
  cfg.collision = lbm::Collision::Regularized;
  CHECK_THROWS(LBMEngine::validateConfig(cfg));
  cfg = baseConfig(lbm::Lattice::D3Q7, 16, 16, 16);
  cfg.les = true;
  CHECK_THROWS(LBMEngine::validateConfig(cfg));
  cfg = baseConfig(lbm::Lattice::D3Q13, 16, 16, 16);
  cfg.collision = lbm::Collision::Regularized;
  CHECK_THROWS(LBMEngine::validateConfig(cfg));
  for(lbm::Lattice lattice : {lbm::Lattice::D2Q13, lbm::Lattice::D2Q17, lbm::Lattice::D2Q21,
                              lbm::Lattice::D3Q33, lbm::Lattice::D3Q39, lbm::Lattice::D2Q5,
                              lbm::Lattice::D3Q7}) {
    const auto& info = lbm::latticeInfo(lattice);
    cfg = baseConfig(lattice, 32, 32, info.dim == 3 ? 32 : 1);
    cfg.periodic = {false, true, true};
    cfg.faces[0].type = lbm::FaceBC::ZouHeVelocity;
    cfg.faces[0].velocity = {0.05, 0.0, 0.0};
    CAPTURE(std::string(info.name));
    CHECK_THROWS(LBMEngine::validateConfig(cfg));
  }
  cfg = baseConfig(lbm::Lattice::D2Q9, 64, 64, 1);
  cfg.tiles = {2, 2, 1}; // AA + decomposition
  CHECK_THROWS(LBMEngine::validateConfig(cfg));
  cfg.streaming = lbm::Streaming::AB;
  cfg.brickSize = 8; // sparse + decomposition
  CHECK_THROWS(LBMEngine::validateConfig(cfg));
  cfg.brickSize = 0;
  CHECK_NOTHROW(LBMEngine::validateConfig(cfg));
}

TEST_CASE("LBM all lattices: GPU equilibrium init, mass conservation, TG smoke") {
  Harness h;
  const lbm::Lattice all[] = {lbm::Lattice::D2Q5, lbm::Lattice::D2Q9, lbm::Lattice::D2Q13,
                              lbm::Lattice::D2Q17, lbm::Lattice::D2Q21, lbm::Lattice::D3Q7,
                              lbm::Lattice::D3Q13, lbm::Lattice::D3Q15, lbm::Lattice::D3Q19,
                              lbm::Lattice::D3Q27, lbm::Lattice::D3Q33, lbm::Lattice::D3Q39};
  for(lbm::Lattice lattice : all) {
    const auto& info = lbm::latticeInfo(lattice);
    CAPTURE(std::string(info.name));
    const int n = (info.dim == 2) ? 40 : 20;
    lbm::Config cfg = baseConfig(lattice, n, n, info.dim == 3 ? n : 1);
    cfg.tau = 0.5 + 0.05 / info.cs2; // 全格子で nu=0.05 に揃える
    LBMEngine engine;
    engine.config = cfg;
    const double u0 = 0.03;
    engine.initializeField([&](int x, int y, int z, double& rho, std::array<double, 3>& u) {
      const double kx = 2.0 * PI * x / n, ky = 2.0 * PI * y / n, kz = 2.0 * PI * z / n;
      rho = 1.0;
      if(info.dim == 2) {
        u = {u0 * std::sin(kx) * std::cos(ky), -u0 * std::cos(kx) * std::sin(ky), 0.0};
      } else {
        u = {u0 * std::sin(kx) * std::cos(ky) * std::cos(kz),
             -u0 * std::cos(kx) * std::sin(ky) * std::cos(kz), 0.0};
      }
    });
    h.initEngine(engine);
    // GPU 初期化カーネルが平衡分布を正しく構築しているか (ホスト表との一致)
    std::vector<float> pops;
    engine.readPopulations(pops);
    double maxDiff = 0.0;
    const int sampleCells[][3] = {{0, 0, 0}, {n / 4, n / 3, 0}, {n / 2, n / 2, info.dim == 3 ? n / 4 : 0}};
    for(const auto& sc : sampleCells) {
      const int x = sc[0], y = sc[1], z = sc[2];
      const double kx = 2.0 * PI * x / n, ky = 2.0 * PI * y / n, kz = 2.0 * PI * z / n;
      std::array<double, 3> u;
      if(info.dim == 2) u = {u0 * std::sin(kx) * std::cos(ky), -u0 * std::cos(kx) * std::sin(ky), 0.0};
      else u = {u0 * std::sin(kx) * std::cos(ky) * std::cos(kz),
                -u0 * std::cos(kx) * std::sin(ky) * std::cos(kz), 0.0};
      const size_t idx = static_cast<size_t>(x) + n * (y + static_cast<size_t>(cfg.ny) * z);
      for(int i = 0; i < info.q; ++i)
        maxDiff = std::max(maxDiff, std::abs(pops[static_cast<size_t>(i) * engine.cells() + idx] -
                                             equilibrium(info, i, 1.0, u)));
    }
    CHECK(maxDiff < 2e-6);
    const lbm::Stats s0 = engine.computeStats();
    h.run(engine, 40);
    const lbm::Stats s1 = engine.computeStats();
    CHECK(s1.finite);
    CHECK(std::abs(s1.mass - s0.mass) / s0.mass < 1e-5);
    CHECK(s1.kineticEnergy < s0.kineticEnergy);
    CHECK(s1.kineticEnergy > 0.05 * s0.kineticEnergy);
    engine.cleanup();
  }
}

TEST_CASE("LBM Poiseuille and Couette analytic profiles (D2Q9 TRT)") {
  Harness h;
  const int nx = 8, ny = 32;
  const double tau = 0.8, nu = (tau - 0.5) / 3.0;
  { // Poiseuille: 体積力駆動、放物線プロファイル
    lbm::Config cfg = baseConfig(lbm::Lattice::D2Q9, nx, ny, 1);
    cfg.collision = lbm::Collision::TRT;
    cfg.periodic = {true, false, true};
    const double uMax = 0.05;
    const double gx = 8.0 * nu * uMax / (ny * ny);
    cfg.bodyForce = {gx, 0.0, 0.0};
    LBMEngine engine;
    engine.config = cfg;
    engine.initializeField([&](int, int y, int, double& rho, std::array<double, 3>& u) {
      const double Y = y + 0.5;
      rho = 1.0;
      u = {gx / (2.0 * nu) * Y * (ny - Y), 0.0, 0.0};
    });
    h.initEngine(engine);
    h.run(engine, 2000);
    std::vector<float> rho, vel;
    engine.computeMacroscopicAndReadback(rho, vel);
    double err2 = 0.0, ref2 = 0.0;
    for(int y = 0; y < ny; ++y) {
      const double Y = y + 0.5;
      const double uExact = gx / (2.0 * nu) * Y * (ny - Y);
      const double u = vel[(0 + nx * y) * 3 + 0];
      err2 += (u - uExact) * (u - uExact);
      ref2 += uExact * uExact;
    }
    CHECK(std::sqrt(err2 / ref2) < 0.01);
    engine.cleanup();
  }
  { // Couette: 上壁移動、線形プロファイル
    lbm::Config cfg = baseConfig(lbm::Lattice::D2Q9, nx, ny, 1);
    cfg.collision = lbm::Collision::TRT;
    cfg.periodic = {true, false, true};
    cfg.faces[3].velocity = {0.05, 0.0, 0.0};
    LBMEngine engine;
    engine.config = cfg;
    engine.initializeField([&](int, int y, int, double& rho, std::array<double, 3>& u) {
      rho = 1.0;
      u = {0.05 * (y + 0.5) / ny, 0.0, 0.0};
    });
    h.initEngine(engine);
    h.run(engine, 2000);
    std::vector<float> rho, vel;
    engine.computeMacroscopicAndReadback(rho, vel);
    double maxErr = 0.0;
    for(int y = 0; y < ny; ++y) {
      const double uExact = 0.05 * (y + 0.5) / ny;
      maxErr = std::max(maxErr, std::abs(vel[(0 + nx * y) * 3 + 0] - uExact));
    }
    CHECK(maxErr < 1e-3);
    engine.cleanup();
  }
}

TEST_CASE("LBM Taylor-Green decay rate 2D and 3D") {
  Harness h;
  { // 2D D2Q9
    const int n = 64;
    const double nu = 0.05;
    lbm::Config cfg = baseConfig(lbm::Lattice::D2Q9, n, n, 1);
    cfg.tau = nu * 3.0 + 0.5;
    LBMEngine engine;
    engine.config = cfg;
    engine.initializeField([&](int x, int y, int, double& rho, std::array<double, 3>& u) {
      const double kx = 2.0 * PI * x / n, ky = 2.0 * PI * y / n;
      rho = 1.0;
      u = {0.04 * std::sin(kx) * std::cos(ky), -0.04 * std::cos(kx) * std::sin(ky), 0.0};
    });
    h.initEngine(engine);
    const double ke0 = engine.computeStats().kineticEnergy;
    const int steps = 500;
    h.run(engine, steps);
    const double ke1 = engine.computeStats().kineticEnergy;
    const double k = 2.0 * PI / n;
    const double measured = -std::log(ke1 / ke0) / steps;
    const double theory = 4.0 * nu * k * k; // KE 減衰率
    CHECK(std::abs(measured - theory) / theory < 0.05);
    engine.cleanup();
  }
  { // 3D D3Q19
    const int n = 32;
    const double nu = 1.0 / 30.0;
    lbm::Config cfg = baseConfig(lbm::Lattice::D3Q19, n, n, n);
    cfg.tau = nu * 3.0 + 0.5;
    LBMEngine engine;
    engine.config = cfg;
    engine.initializeField([&](int x, int y, int z, double& rho, std::array<double, 3>& u) {
      const double kx = 2.0 * PI * x / n, ky = 2.0 * PI * y / n, kz = 2.0 * PI * z / n;
      rho = 1.0;
      u = {0.04 * std::sin(kx) * std::cos(ky) * std::cos(kz),
           -0.04 * std::cos(kx) * std::sin(ky) * std::cos(kz), 0.0};
    });
    h.initEngine(engine);
    const double ke0 = engine.computeStats().kineticEnergy;
    const int steps = 200;
    h.run(engine, steps);
    const double ke1 = engine.computeStats().kineticEnergy;
    const double k = 2.0 * PI / n;
    const double measured = -std::log(ke1 / ke0) / steps;
    const double theory = 6.0 * nu * k * k;
    CHECK(std::abs(measured - theory) / theory < 0.10);
    engine.cleanup();
  }
}

TEST_CASE("LBM lid-driven cavity vs Ghia et al. (Re=100)") {
  Harness h;
  const int n = 64;
  const double uLid = 0.1, re = 100.0;
  const double nu = uLid * n / re;
  lbm::Config cfg = baseConfig(lbm::Lattice::D2Q9, n, n, 1);
  cfg.collision = lbm::Collision::TRT;
  cfg.tau = nu * 3.0 + 0.5;
  cfg.periodic = {false, false, true};
  cfg.faces[3].velocity = {uLid, 0.0, 0.0};
  LBMEngine engine;
  engine.config = cfg;
  h.initEngine(engine);
  h.run(engine, 10000);
  std::vector<float> rho, vel;
  engine.computeMacroscopicAndReadback(rho, vel);
  // Ghia, Ghia & Shin (1982) Re=100、鉛直中心線 u/U
  const double ghiaY[] = {0.9766, 0.9531, 0.8516, 0.7344, 0.6172, 0.5,
                          0.4531, 0.2813, 0.1719, 0.1016, 0.0625};
  const double ghiaU[] = {0.84123, 0.68717, 0.23151, 0.00332, -0.13641, -0.20581,
                          -0.21090, -0.15662, -0.10150, -0.06434, -0.04192};
  double maxDiff = 0.0;
  for(size_t i = 0; i < sizeof(ghiaY) / sizeof(double); ++i) {
    const int y = std::clamp(static_cast<int>(ghiaY[i] * n), 0, n - 1);
    const double u = vel[(n / 2 + n * y) * 3 + 0] / uLid;
    maxDiff = std::max(maxDiff, std::abs(u - ghiaU[i]));
  }
  CHECK(maxDiff < 0.04);
  engine.cleanup();
}

TEST_CASE("LBM AA vs AB, sparse vs dense, decomposition vs single") {
  Harness h;
  auto makeMask = [](int nx, int ny) {
    std::vector<uint8_t> mask(static_cast<size_t>(nx) * ny, 0);
    for(int y = 0; y < ny; ++y)
      for(int x = 0; x < nx; ++x) {
        const double dx = x - nx * 0.35, dy = y - ny * 0.5;
        if(dx * dx + dy * dy < 100.0) mask[static_cast<size_t>(x) + nx * y] = 1;
      }
    return mask;
  };
  auto runPops = [&](const lbm::Config& cfg, const std::vector<uint8_t>& mask, int steps) {
    LBMEngine engine;
    engine.config = cfg;
    if(!mask.empty()) engine.setSolidMask(mask);
    engine.initializeUniform(1.0, {0.03, 0.0, 0.0});
    h.initEngine(engine);
    h.run(engine, steps);
    std::vector<float> pops;
    engine.readPopulations(pops);
    auto bricks = engine.brickStats();
    engine.cleanup();
    return std::pair<std::vector<float>, std::pair<int, int>>{pops, bricks};
  };
  auto maxDiff = [](const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0.0;
    for(size_t i = 0; i < a.size(); ++i) d = std::max(d, std::abs(static_cast<double>(a[i] - b[i])));
    return d;
  };

  const int nx = 64, ny = 48;
  const auto mask = makeMask(nx, ny);
  lbm::Config cfg = baseConfig(lbm::Lattice::D2Q9, nx, ny, 1);
  cfg.collision = lbm::Collision::TRT;
  cfg.periodic = {true, false, true};
  cfg.bodyForce = {1e-5, 0.0, 0.0};
  cfg.streaming = lbm::Streaming::AA;
  auto aa = runPops(cfg, mask, 201); // 奇数ステップ (AA 奇相の readback も検証)
  cfg.streaming = lbm::Streaming::AB;
  auto ab = runPops(cfg, mask, 201);
  CHECK(maxDiff(aa.first, ab.first) < 1e-6);

  cfg.streaming = lbm::Streaming::AA;
  cfg.brickSize = 8;
  auto sparse = runPops(cfg, mask, 201);
  CHECK(maxDiff(aa.first, sparse.first) < 1e-6);
  CHECK(sparse.second.second < sparse.second.first); // 活性 brick < 総数
  CHECK(sparse.second.second > 0);

  cfg.brickSize = 0;
  cfg.streaming = lbm::Streaming::AB;
  cfg.tiles = {2, 2, 1};
  auto decomposed = runPops(cfg, mask, 201);
  CHECK(maxDiff(ab.first, decomposed.first) < 1e-6);
}

TEST_CASE("LBM FP16 storage (native and packed) vs FP32, memory report") {
  Harness h;
  auto runVel = [&](lbm::Storage storage, bool native) {
    lbm::Config cfg = baseConfig(lbm::Lattice::D3Q19, 32, 32, 32);
    cfg.collision = lbm::Collision::TRT;
    cfg.storage = storage;
    cfg.periodic = {false, false, false};
    cfg.faces[5].velocity = {0.1, 0.0, 0.0};
    cfg.tau = 0.1 * 32 / 100.0 * 3.0 + 0.5;
    LBMEngine engine;
    engine.config = cfg;
    h.initEngine(engine, native);
    const bool isNative = engine.fp16Native();
    const auto mem = engine.memoryReport();
    h.run(engine, 300);
    std::vector<float> rho, vel;
    engine.computeMacroscopicAndReadback(rho, vel);
    engine.cleanup();
    return std::tuple<std::vector<float>, bool, lbm::MemoryReport>{vel, isNative, mem};
  };
  auto [vel32, native32, mem32] = runVel(lbm::Storage::FP32, true);
  auto [vel16, native16, mem16] = runVel(lbm::Storage::FP16, true);
  auto [vel16p, native16p, mem16p] = runVel(lbm::Storage::FP16, false);
  auto relErr = [&](const std::vector<float>& v) {
    double err2 = 0, ref2 = 0;
    for(size_t i = 0; i < v.size(); ++i) {
      err2 += (v[i] - vel32[i]) * (v[i] - vel32[i]);
      ref2 += static_cast<double>(vel32[i]) * vel32[i];
    }
    return std::sqrt(err2 / ref2);
  };
  CHECK(relErr(vel16) < 2e-3);
  CHECK(relErr(vel16p) < 2e-3);
  CHECK(mem16.bytesPerCell == doctest::Approx(39.0));
  CHECK(mem32.bytesPerCell == doctest::Approx(77.0));
  if(h.ctx.supportsFp16Native) CHECK(native16);
  CHECK(!native16p);
  // packed フォールバックは奇数 Q の分だけ確保量が増える
  CHECK(mem16p.allocatedBytesPerCell >= mem16.allocatedBytesPerCell);

  // 大きめ格子での実確保量 (halo 固定費込みでも 45 B/cell 未満)
  lbm::Config cfg = baseConfig(lbm::Lattice::D3Q19, 64, 64, 64);
  cfg.storage = lbm::Storage::FP16;
  LBMEngine engine;
  engine.config = cfg;
  h.initEngine(engine);
  const auto mem = engine.memoryReport();
  CHECK(mem.allocatedBytesPerCell < 45.0);
  CHECK(mem.allocatedBytesPerCell > 39.0);
  engine.cleanup();
}

TEST_CASE("LBM Zou-He channel and solid force (cylinder)") {
  Harness h;
  const int nx = 192, ny = 96;
  const double diameter = 16.0, uIn = 0.05, re = 100.0;
  const double nu = uIn * diameter / re;
  lbm::Config cfg = baseConfig(lbm::Lattice::D2Q9, nx, ny, 1);
  cfg.collision = lbm::Collision::TRT;
  cfg.tau = nu * 3.0 + 0.5;
  cfg.periodic = {false, false, true};
  cfg.faces[0].type = lbm::FaceBC::ZouHeVelocity;
  cfg.faces[0].velocity = {uIn, 0.0, 0.0};
  cfg.faces[1].type = lbm::FaceBC::ZouHeDensity;
  cfg.faces[1].density = 1.0;
  cfg.computeSolidForce = true;
  std::vector<uint8_t> mask(static_cast<size_t>(nx) * ny, 0);
  for(int y = 0; y < ny; ++y)
    for(int x = 0; x < nx; ++x) {
      const double dx = x + 0.5 - nx * 0.25, dy = y + 0.5 - ny * 0.5;
      if(dx * dx + dy * dy < diameter * diameter / 4.0) mask[static_cast<size_t>(x) + nx * y] = 1;
    }
  LBMEngine engine;
  engine.config = cfg;
  engine.setSolidMask(mask);
  engine.initializeUniform(1.0, {uIn, 0.0, 0.0});
  h.initEngine(engine);
  h.run(engine, 2800);
  // 運動量交換力は音響波・後流で大きく振動するため、時間平均で評価する
  std::array<double, 3> forceAvg{0.0, 0.0, 0.0};
  for(int sample = 0; sample < 20; ++sample) {
    h.run(engine, 10);
    const auto f = engine.solidForce();
    for(int a = 0; a < 3; ++a) forceAvg[a] += f[a] / 20.0;
  }
  std::vector<float> rho, vel;
  engine.computeMacroscopicAndReadback(rho, vel);
  double inletU = 0.0, outletRho = 0.0;
  for(int y = 0; y < ny; ++y) {
    inletU += vel[(0 + nx * y) * 3 + 0];
    outletRho += rho[(nx - 1) + nx * y];
  }
  inletU /= ny;
  outletRho /= ny;
  CHECK(std::abs(inletU - uIn) < 0.005);
  CHECK(std::abs(outletRho - 1.0) < 0.01);
  const double cd = forceAvg[0] / (0.5 * uIn * uIn * diameter);
  CHECK(cd > 0.3);
  CHECK(cd < 4.0);
  engine.cleanup();
}

TEST_CASE("LBM high-Re stability with LES") {
  Harness h;
  const int n = 64;
  const double uLid = 0.1, re = 3000.0;
  const double nu = uLid * n / re;
  auto runCavity = [&](bool les) {
    lbm::Config cfg = baseConfig(lbm::Lattice::D2Q9, n, n, 1);
    cfg.collision = lbm::Collision::Regularized;
    cfg.tau = nu * 3.0 + 0.5;
    cfg.periodic = {false, false, true};
    cfg.faces[3].velocity = {uLid, 0.0, 0.0};
    cfg.les = les;
    cfg.lesCs = 0.1;
    LBMEngine engine;
    engine.config = cfg;
    h.initEngine(engine);
    h.run(engine, 4000);
    const lbm::Stats s = engine.computeStats();
    engine.cleanup();
    return s;
  };
  const lbm::Stats withLes = runCavity(true);
  CHECK(withLes.finite);
  CHECK(withLes.maxSpeed < 1.0);
  const lbm::Stats withoutLes = runCavity(false);
  // LES 無しでは発散するか、少なくとも物理的でない速度に達する
  CHECK((!withoutLes.finite || withoutLes.maxSpeed > 0.5));
}
