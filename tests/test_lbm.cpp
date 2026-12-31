// LBM (格子ボルツマン法) Vulkan 経路テスト。
// 物理演算は全て LBMEngine の Vulkan compute で実行し、解析解・文献値・
// 自己一致 (AA vs AB、分解 vs 単一、sparse vs dense、FP16 vs FP32) で検証する。
// CPU solver との一致テストは持たない (CPU solver 自体が無い)。
#include "core/Collider.h"
#include "core/Emitter.h"
#include "engine/lbm/LBMLattice.h"
#include "engine/lbm/LBMEngine.h"
#include "engine/lbm/LBMOutput.h"
#include "helpers/HeadlessCtx.h"
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include <glm/gtc/quaternion.hpp>

using namespace nebula;

static const std::string SHADERS = SHADER_DIR;
static constexpr double PI = 3.14159265358979323846;

namespace {

struct Harness {
  // HeadlessCtx (instance/device) は LBM 全ケースで共有する。ケースごとに
  // 作り直すと、同一 SPIR-V の pipeline 生成 (lavapipe の JIT / 実 GPU の
  // シェーダーコンパイル) が VkPipelineCache (ComputePipeline) の再利用を
  // 受けられず、初期化時間が支配的になるため。エンジン自体は従来どおり
  // ケース内で cleanup するので、検証内容・分離は変わらない。
  // device はプロセス終了まで破棄しない (意図的なリーク。静的破棄順序に
  // 依存しないため)。
  HeadlessCtx& ctx;
  Harness() : ctx(sharedCtx()) {}
  static HeadlessCtx& sharedCtx() {
    static HeadlessCtx* c = new HeadlessCtx();
    return *c;
  }
  void initCtx() {
    if(ctx.device == VK_NULL_HANDLE) ctx.init();
  }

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

LBMConfig baseConfig(LBMLattice lattice, int nx, int ny, int nz) {
  LBMConfig cfg;
  cfg.lattice = lattice;
  cfg.nx = nx; cfg.ny = ny; cfg.nz = nz;
  cfg.tau = 0.8;
  cfg.periodic = {true, true, true};
  return cfg;
}

double equilibrium(const LBMLatticeInfo& info, int i, double rho,
                   const std::array<double, 3>& u) {
  const double eu = info.e[i][0] * u[0] + info.e[i][1] * u[1] + info.e[i][2] * u[2];
  const double u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
  return info.w[i] * rho * (1.0 + eu / info.cs2 +
                            eu * eu / (2.0 * info.cs2 * info.cs2) - u2 / (2.0 * info.cs2));
}

} // namespace

TEST_CASE("LBM lattice tables: equilibrium moments for all lattices") {
  const LBMLattice all[] = {LBMLattice::D2Q5, LBMLattice::D2Q9, LBMLattice::D2Q13,
                              LBMLattice::D2Q17, LBMLattice::D2Q21, LBMLattice::D3Q7,
                              LBMLattice::D3Q13, LBMLattice::D3Q15, LBMLattice::D3Q19,
                              LBMLattice::D3Q27, LBMLattice::D3Q33, LBMLattice::D3Q39};
  for(LBMLattice lattice : all) {
    const auto& info = lbmLatticeInfo(lattice);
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
    CHECK(lbmTheoreticalBytesPerCell(lattice, LBMStreaming::AA, LBMStorage::FP16) ==
          doctest::Approx(2.0 * info.q + 1.0));
    CHECK(lbmTheoreticalBytesPerCell(lattice, LBMStreaming::AA, LBMStorage::FP32) ==
          doctest::Approx(4.0 * info.q + 1.0));
    CHECK(lbmTheoreticalBytesPerCell(lattice, LBMStreaming::AB, LBMStorage::FP16) ==
          doctest::Approx(4.0 * info.q + 1.0));
    CHECK(lbmTheoreticalBytesPerCell(lattice, LBMStreaming::AB, LBMStorage::FP32) ==
          doctest::Approx(8.0 * info.q + 1.0));
  }
}

TEST_CASE("LBM invalid combinations are rejected with reasons") {
  auto cfg = baseConfig(LBMLattice::D2Q5, 32, 32, 1);
  cfg.collision = LBMCollision::Regularized;
  CHECK_THROWS(LBMEngine::validateConfig(cfg));
  cfg = baseConfig(LBMLattice::D3Q7, 16, 16, 16);
  cfg.les = true;
  CHECK_THROWS(LBMEngine::validateConfig(cfg));
  cfg = baseConfig(LBMLattice::D3Q13, 16, 16, 16);
  cfg.collision = LBMCollision::Regularized;
  CHECK_THROWS(LBMEngine::validateConfig(cfg));
  // recursive regularized も 4 次等方性が前提 (理由付きエラー)
  cfg = baseConfig(LBMLattice::D2Q5, 32, 32, 1);
  cfg.collision = LBMCollision::RecursiveRegularized;
  CHECK_THROWS(LBMEngine::validateConfig(cfg));
  cfg = baseConfig(LBMLattice::D3Q13, 16, 16, 16);
  cfg.collision = LBMCollision::RecursiveRegularized;
  CHECK_THROWS(LBMEngine::validateConfig(cfg));
  cfg = baseConfig(LBMLattice::D2Q9, 32, 32, 1);
  cfg.collision = LBMCollision::RecursiveRegularized;
  CHECK_NOTHROW(LBMEngine::validateConfig(cfg));
  for(LBMLattice lattice : {LBMLattice::D2Q13, LBMLattice::D2Q17, LBMLattice::D2Q21,
                              LBMLattice::D3Q33, LBMLattice::D3Q39, LBMLattice::D2Q5,
                              LBMLattice::D3Q7}) {
    const auto& info = lbmLatticeInfo(lattice);
    cfg = baseConfig(lattice, 32, 32, info.dim == 3 ? 32 : 1);
    cfg.periodic = {false, true, true};
    cfg.faces[0].type = LBMFaceBC::ZouHeVelocity;
    cfg.faces[0].velocity = {0.05, 0.0, 0.0};
    CAPTURE(std::string(info.name));
    CHECK_THROWS(LBMEngine::validateConfig(cfg));
  }
  cfg = baseConfig(LBMLattice::D2Q9, 64, 64, 1);
  cfg.tiles = {2, 2, 1}; // AA + decomposition (Phase 2 項目2で対応)
  CHECK_NOTHROW(LBMEngine::validateConfig(cfg));
  cfg.brickSize = 8; // sparse + decomposition (AA でも理由付きエラー)
  CHECK_THROWS(LBMEngine::validateConfig(cfg));
  cfg.streaming = LBMStreaming::AB;
  CHECK_THROWS(LBMEngine::validateConfig(cfg));
  cfg.brickSize = 0;
  CHECK_NOTHROW(LBMEngine::validateConfig(cfg));
}

TEST_CASE("LBM all lattices: GPU equilibrium init, mass conservation, TG smoke") {
  Harness h;
  const LBMLattice all[] = {LBMLattice::D2Q5, LBMLattice::D2Q9, LBMLattice::D2Q13,
                              LBMLattice::D2Q17, LBMLattice::D2Q21, LBMLattice::D3Q7,
                              LBMLattice::D3Q13, LBMLattice::D3Q15, LBMLattice::D3Q19,
                              LBMLattice::D3Q27, LBMLattice::D3Q33, LBMLattice::D3Q39};
  for(LBMLattice lattice : all) {
    const auto& info = lbmLatticeInfo(lattice);
    CAPTURE(std::string(info.name));
    const int n = (info.dim == 2) ? 40 : 20;
    LBMConfig cfg = baseConfig(lattice, n, n, info.dim == 3 ? n : 1);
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
    const LBMStats s0 = engine.computeStats();
    h.run(engine, 40);
    const LBMStats s1 = engine.computeStats();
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
    LBMConfig cfg = baseConfig(LBMLattice::D2Q9, nx, ny, 1);
    cfg.collision = LBMCollision::TRT;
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
    // 解析解そのものを初期値にするため、定常への到達待ちは不要。
    // 音響波の横断 (ny/cs ~ 55 step) の 10 倍回して、強制・壁 BC の
    // 誤りによるプロファイルの崩れが無いことを見る。
    h.run(engine, 600);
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
    LBMConfig cfg = baseConfig(LBMLattice::D2Q9, nx, ny, 1);
    cfg.collision = LBMCollision::TRT;
    cfg.periodic = {true, false, true};
    cfg.faces[3].velocity = {0.05, 0.0, 0.0};
    LBMEngine engine;
    engine.config = cfg;
    engine.initializeField([&](int, int y, int, double& rho, std::array<double, 3>& u) {
      rho = 1.0;
      u = {0.05 * (y + 0.5) / ny, 0.0, 0.0};
    });
    h.initEngine(engine);
    h.run(engine, 600); // Poiseuille と同じ理由 (解析解を初期値にする)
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
    LBMConfig cfg = baseConfig(LBMLattice::D2Q9, n, n, 1);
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
    LBMConfig cfg = baseConfig(LBMLattice::D3Q19, n, n, n);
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
  LBMConfig cfg = baseConfig(LBMLattice::D2Q9, n, n, 1);
  cfg.collision = LBMCollision::TRT;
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
  auto runPops = [&](const LBMConfig& cfg, const std::vector<uint8_t>& mask, int steps) {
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
  LBMConfig cfg = baseConfig(LBMLattice::D2Q9, nx, ny, 1);
  cfg.collision = LBMCollision::TRT;
  cfg.periodic = {true, false, true};
  cfg.bodyForce = {1e-5, 0.0, 0.0};
  cfg.streaming = LBMStreaming::AA;
  auto aa = runPops(cfg, mask, 201); // 奇数ステップ (AA 奇相の readback も検証)
  cfg.streaming = LBMStreaming::AB;
  auto ab = runPops(cfg, mask, 201);
  CHECK(maxDiff(aa.first, ab.first) < 1e-6);

  cfg.streaming = LBMStreaming::AA;
  cfg.brickSize = 8;
  auto sparse = runPops(cfg, mask, 201);
  CHECK(maxDiff(aa.first, sparse.first) < 1e-6);
  CHECK(sparse.second.second < sparse.second.first); // 活性 brick < 総数
  CHECK(sparse.second.second > 0);

  cfg.brickSize = 0;
  cfg.streaming = LBMStreaming::AB;
  cfg.tiles = {2, 2, 1};
  auto decomposed = runPops(cfg, mask, 201);
  CHECK(maxDiff(ab.first, decomposed.first) < 1e-6);
}

TEST_CASE("LBM sparse blocks match dense and reduce allocation") {
  // 真の疎確保 (sparseBlockSize): 流体+膨張層を含むブロックだけに
  // 分布関数を確保する。非活性ブロックの人口は静止平衡 w_i を暗黙値と
  // するため、人口は密格子と一致し (FP32 はほぼビット一致、FP16 は
  // 閾値 1e-4)、分布関数の確保量だけが減ることを確認する。
  Harness h;
  const int nx = 96, ny = 64, nz = 64;
  std::vector<uint8_t> solid(static_cast<size_t>(nx) * ny * nz, 0);
  std::vector<uint8_t> inactive(static_cast<size_t>(nx) * ny * nz, 0);
  for(int z = 0; z < nz; ++z)
    for(int y = 0; y < ny; ++y)
      for(int x = 0; x < nx; ++x) {
        const size_t i = static_cast<size_t>(x) + nx * (y + static_cast<size_t>(ny) * z);
        if(z >= 32) inactive[i] = 1; // 上半分は非活性 (遠方場の代表)
        const double dx = x - 32.0, dy = y - 32.0, dz = z - 16.0;
        if(dx * dx + dy * dy + dz * dz < 64.0) solid[i] = 1;
      }
  struct Result {
    std::vector<float> pops;
    LBMMemoryReport mem;
    LBMEngine::LBMSparseBlockStats blocks;
    bool slowList = false;
  };
  auto runCase = [&](const LBMConfig& cfg, int steps) {
    LBMEngine engine;
    engine.config = cfg;
    engine.setSolidMask(solid);
    engine.setInactiveMask(inactive);
    engine.initializeUniform(1.0, {0.03, 0.0, 0.0});
    h.initEngine(engine);
    h.run(engine, steps);
    Result r;
    engine.readPopulations(r.pops);
    r.mem      = engine.memoryReport();
    r.blocks   = engine.sparseBlockStats();
    r.slowList = engine.slowListActive();
    engine.cleanup();
    return r;
  };
  auto maxDiff = [](const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0.0;
    for(size_t i = 0; i < a.size(); ++i)
      d = std::max(d, std::abs(static_cast<double>(a[i] - b[i])));
    return d;
  };

  LBMConfig cfg = baseConfig(LBMLattice::D3Q19, nx, ny, nz);
  cfg.periodic  = {true, false, false};
  cfg.bodyForce = {1e-5, 0.0, 0.0};
  cfg.streaming = LBMStreaming::AA;
  cfg.storage   = LBMStorage::FP32;
  auto dense    = runCase(cfg, 51); // 奇数ステップ (AA 奇相 readback)
  cfg.sparseBlockSize = 8;
  auto sparse         = runCase(cfg, 51);
  CHECK(maxDiff(dense.pops, sparse.pops) < 1e-6);
  CHECK(sparse.blocks.activeBlocks > 0);
  CHECK(sparse.blocks.activeBlocks < sparse.blocks.totalBlocks);
  CHECK(sparse.mem.distributionBytes < dense.mem.distributionBytes * 3 / 4);
  CHECK(sparse.mem.sparseCompactCells == sparse.blocks.compactCells);
  // flags は密のまま (内部 x 寸法のパディング分だけ僅かに増える)
  CHECK(sparse.mem.flagBytes >= dense.mem.flagBytes);
  CHECK(sparse.mem.flagBytes < dense.mem.flagBytes * 11 / 10);

  // AB + FP16 + brick dispatch 省略との併用 (FP16 閾値は 1e-4)
  cfg.streaming = LBMStreaming::AB;
  cfg.storage   = LBMStorage::FP16;
  cfg.sparseBlockSize = 0;
  auto denseAb        = runCase(cfg, 50);
  cfg.sparseBlockSize = 4;
  cfg.brickSize       = 8;
  auto sparseAb       = runCase(cfg, 50);
  CHECK(maxDiff(denseAb.pops, sparseAb.pops) < 1e-4);
  CHECK(sparseAb.mem.distributionBytes < denseAb.mem.distributionBytes);
  CHECK(!sparseAb.slowList); // 疎確保では slow_list は無効

  // Zou-He 入口/出口 + 非活性領域 (2D)
  {
    const int mx = 96, my = 32;
    std::vector<uint8_t> inact2(static_cast<size_t>(mx) * my, 0);
    for(int y = 24; y < my; ++y)
      for(int x = 0; x < mx; ++x) inact2[static_cast<size_t>(x) + mx * y] = 1;
    auto run2d = [&](int sparseBlock) {
      LBMConfig c   = baseConfig(LBMLattice::D2Q9, mx, my, 1);
      c.periodic    = {false, false, true};
      c.faces[0].type     = LBMFaceBC::ZouHeVelocity;
      c.faces[0].velocity = {0.05, 0.0, 0.0};
      c.faces[1].type     = LBMFaceBC::ZouHeDensity;
      c.faces[1].density  = 1.0;
      c.sparseBlockSize   = sparseBlock;
      LBMEngine engine;
      engine.config = c;
      engine.setInactiveMask(inact2);
      engine.initializeUniform(1.0, {0.05, 0.0, 0.0});
      h.initEngine(engine);
      h.run(engine, 201);
      std::vector<float> pops;
      engine.readPopulations(pops);
      engine.cleanup();
      return pops;
    };
    CHECK(maxDiff(run2d(0), run2d(8)) < 1e-6);
  }

  // 多速度格子 (D2Q13、最大速度 2): 近傍ボックスが反射スロットを
  // 含むことを密格子との一致で確認する
  {
    const int mx = 64, my = 48;
    std::vector<uint8_t> inact(static_cast<size_t>(mx) * my, 0);
    for(int y = 32; y < my; ++y)
      for(int x = 0; x < mx; ++x) inact[static_cast<size_t>(x) + mx * y] = 1;
    auto runMs = [&](int sparseBlock) {
      LBMConfig c       = baseConfig(LBMLattice::D2Q13, mx, my, 1);
      c.periodic        = {true, false, true};
      c.bodyForce       = {1e-5, 0.0, 0.0};
      c.sparseBlockSize = sparseBlock;
      LBMEngine engine;
      engine.config = c;
      engine.setInactiveMask(inact);
      engine.initializeUniform(1.0, {0.03, 0.0, 0.0});
      h.initEngine(engine);
      h.run(engine, 51);
      std::vector<float> pops;
      engine.readPopulations(pops);
      engine.cleanup();
      return pops;
    };
    CHECK(maxDiff(runMs(0), runMs(4)) < 1e-6);
  }

  // 不正な組み合わせは理由付きエラー
  cfg = baseConfig(LBMLattice::D3Q19, 32, 32, 32);
  cfg.sparseBlockSize = 6; // 2 の冪でない
  CHECK_THROWS(LBMEngine::validateConfig(cfg));
  cfg.sparseBlockSize = 2; // 範囲外
  CHECK_THROWS(LBMEngine::validateConfig(cfg));
  cfg.sparseBlockSize = 8;
  cfg.tiles           = {2, 1, 1}; // decomposition と併用不可
  CHECK_THROWS(LBMEngine::validateConfig(cfg));
  cfg.tiles = {1, 1, 1};
  CHECK_NOTHROW(LBMEngine::validateConfig(cfg));
  {
    // Collider 併用と、init 後に活性ブロックが容量を超えるマスク変更
    cfg.periodic = {false, false, false};
    LBMEngine engine;
    engine.config = cfg;
    engine.setInactiveMask(
        std::vector<uint8_t>(static_cast<size_t>(32) * 32 * 32, 0));
    std::vector<uint8_t> half(static_cast<size_t>(32) * 32 * 32, 0);
    for(int z = 16; z < 32; ++z)
      for(int y = 0; y < 32; ++y)
        for(int x = 0; x < 32; ++x)
          half[static_cast<size_t>(x) + 32 * (y + 32 * z)] = 1;
    engine.setInactiveMask(half);
    engine.initializeUniform(1.0, {0.0, 0.0, 0.0});
    h.initEngine(engine);
    ColliderSet cols;
    cols.addSphere({16, 16, 8}, 4.0f, 0.3f, 0.0f);
    CHECK_THROWS(engine.setColliders(cols));
    CHECK_THROWS(engine.setInactiveMask(
        std::vector<uint8_t>(static_cast<size_t>(32) * 32 * 32, 0)));
    engine.cleanup();
  }
}


TEST_CASE("LBM AA domain decomposition matches single domain") {
  // Phase 2 項目2: AA 分解 (偶相後 pre-exchange + 奇相後 post-exchange) が
  // 単一ドメインと一致すること。偶数ステップ (AA 偶相状態) と奇数ステップ
  // (奇相状態、readPopulations / macro が halo スロットを読む) の両方で
  // 人口を比較する。FP16 の一致閾値は 1e-4 以上とする (実 GPU の丸め差を
  // lavapipe だけで決めない。実際は halo コピーが格納値そのままなので
  // ほぼビット一致するはずだが、閾値は緩い側に固定する)。
  Harness h;
  h.initCtx();
  auto maxDiff = [](const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0.0;
    for(size_t i = 0; i < a.size(); ++i)
      d = std::max(d, std::abs(static_cast<double>(a[i]) - b[i]));
    return d;
  };
  struct Result {
    std::vector<float> popsEven, popsOdd, rho, vel;
    std::array<double, 3> force{0, 0, 0};
  };
  // 偶数 stepsEven まで進めて人口を読み、1 step 追加して再度読む
  auto runCase = [&](const LBMConfig& cfg, const std::vector<uint8_t>& mask,
                     bool fp16Native, int stepsEven,
                     const std::vector<std::string>& benchDefines = {}) {
    LBMEngine engine;
    engine.config       = cfg;
    engine.benchDefines = benchDefines;
    if(!mask.empty()) engine.setSolidMask(mask);
    engine.initializeUniform(1.0, {0.03, 0.01, 0.0});
    h.initEngine(engine, fp16Native);
    Result r;
    h.run(engine, stepsEven);
    engine.readPopulations(r.popsEven);
    h.run(engine, 1);
    engine.readPopulations(r.popsOdd);
    engine.computeMacroscopicAndReadback(r.rho, r.vel);
    if(cfg.computeSolidForce) r.force = engine.solidForce();
    engine.cleanup();
    return r;
  };
  auto checkMatch = [&](const Result& single, const Result& decomp, double tol) {
    CAPTURE(maxDiff(single.popsEven, decomp.popsEven));
    CAPTURE(maxDiff(single.popsOdd, decomp.popsOdd));
    CHECK(maxDiff(single.popsEven, decomp.popsEven) < tol);
    CHECK(maxDiff(single.popsOdd, decomp.popsOdd) < tol);
    CHECK(maxDiff(single.rho, decomp.rho) < tol);
    CHECK(maxDiff(single.vel, decomp.vel) < tol);
  };

  // 周期 x + 壁 y (移動壁) + タイル境界を跨ぐ固体 + 固体速度 + 体積力
  {
    const int nx = 64, ny = 48;
    std::vector<uint8_t> mask(static_cast<size_t>(nx) * ny, 0);
    for(int y = 0; y < ny; ++y)
      for(int x = 0; x < nx; ++x) {
        const int dx = x - 32, dy = y - 24; // タイル境界 (32, 24) を跨ぐ円
        if(dx * dx + dy * dy < 81) mask[static_cast<size_t>(x) + nx * y] = 1;
      }
    struct Combo { LBMStorage storage; bool native; double tol; };
    for(const Combo combo : {Combo{LBMStorage::FP32, true, 1e-6},
                             Combo{LBMStorage::FP16, true, 1e-4},
                             Combo{LBMStorage::FP16, false, 1e-4}}) {
      if(combo.storage == LBMStorage::FP16 && combo.native &&
         !h.ctx.supportsFp16Native)
        continue;
      CAPTURE(static_cast<int>(combo.storage));
      CAPTURE(combo.native);
      LBMConfig cfg = baseConfig(LBMLattice::D2Q9, nx, ny, 1);
      cfg.collision     = LBMCollision::TRT;
      cfg.storage       = combo.storage;
      cfg.periodic      = {true, false, true};
      cfg.faces[3].velocity = {0.04, 0.0, 0.0}; // 上壁移動
      cfg.solidVelocity = {0.0, 0.01, 0.0};
      cfg.bodyForce     = {1e-5, 0.0, 0.0};
      auto single = runCase(cfg, mask, combo.native, 120);
      cfg.tiles   = {2, 2, 1};
      auto decomp = runCase(cfg, mask, combo.native, 120);
      CAPTURE("wall-periodic-solid");
      checkMatch(single, decomp, combo.tol);
      // 分割バッファ併用 (halo exchange のチャンク参照を含む)
      if(combo.storage == LBMStorage::FP32) {
        cfg.maxBufferBytes = 16 * 1024;
        auto splitDecomp   = runCase(cfg, mask, combo.native, 120);
        CAPTURE("split-decomp");
        checkMatch(decomp, splitDecomp, 1e-6);
      }
    }
    // wall_lean variant (既定 off) でも AA 分解が一致すること
    LBMConfig cfg = baseConfig(LBMLattice::D2Q9, nx, ny, 1);
    cfg.periodic     = {true, false, true};
    const std::vector<std::string> lean{"LBM_BENCH_WALL_LEAN"};
    auto single = runCase(cfg, mask, true, 60, lean);
    cfg.tiles   = {2, 2, 1};
    auto decomp = runCase(cfg, mask, true, 60, lean);
    CAPTURE("wall-lean");
    checkMatch(single, decomp, 1e-6);
  }

  // 全周期 3D + タイル境界を跨ぐ球固体 + 固体力
  {
    const int n = 24;
    std::vector<uint8_t> mask(static_cast<size_t>(n) * n * n, 0);
    for(int z = 0; z < n; ++z)
      for(int y = 0; y < n; ++y)
        for(int x = 0; x < n; ++x) {
          const int dx = x - 12, dy = y - 12, dz = z - 12;
          if(dx * dx + dy * dy + dz * dz < 36)
            mask[x + n * (y + n * z)] = 1;
        }
    LBMConfig cfg     = baseConfig(LBMLattice::D3Q19, n, n, n);
    cfg.computeSolidForce = true;
    auto single = runCase(cfg, mask, true, 60);
    cfg.tiles   = {2, 2, 2};
    auto decomp = runCase(cfg, mask, true, 60);
    CAPTURE("3d-periodic-force");
    checkMatch(single, decomp, 1e-6);
    CHECK(std::abs(single.force[0]) > 0.0); // 固体力が実際に働いている
    for(int a = 0; a < 3; ++a)
      CHECK(std::abs(single.force[a] - decomp.force[a]) < 1e-5);
  }

  // 多速度格子 (D2Q13、halo 厚さ 2) + 全周期 + 固体
  {
    const int nx = 48, ny = 36;
    std::vector<uint8_t> mask(static_cast<size_t>(nx) * ny, 0);
    for(int y = 0; y < ny; ++y)
      for(int x = 0; x < nx; ++x) {
        const int dx = x - 16, dy = y - 18;
        if(dx * dx + dy * dy < 49) mask[static_cast<size_t>(x) + nx * y] = 1;
      }
    LBMConfig cfg = baseConfig(LBMLattice::D2Q13, nx, ny, 1);
    auto single     = runCase(cfg, mask, true, 80);
    cfg.tiles       = {3, 2, 1}; // タイル幅 16 x 18
    auto decomp     = runCase(cfg, mask, true, 80);
    CAPTURE("d2q13");
    checkMatch(single, decomp, 1e-6);
  }

  // Zou-He 速度入口 / 密度出口 + 壁 + 固体 (薄いタイルでも入口セルの
  // 内側近傍が隣接タイルにある場合を含む)
  {
    const int nx = 48, ny = 24;
    std::vector<uint8_t> mask(static_cast<size_t>(nx) * ny, 0);
    for(int y = 0; y < ny; ++y)
      for(int x = 0; x < nx; ++x) {
        const int dx = x - 24, dy = y - 12;
        if(dx * dx + dy * dy < 16) mask[static_cast<size_t>(x) + nx * y] = 1;
      }
    // AB も含める: exchange を Zou-He の前に行わないと、接線方向の
    // タイル境界を跨いだ既知人口が Zou-He 読みに間に合わない
    for(const auto streaming : {LBMStreaming::AA, LBMStreaming::AB})
    for(const auto storage : {LBMStorage::FP32, LBMStorage::FP16}) {
      CAPTURE(static_cast<int>(streaming));
      CAPTURE(static_cast<int>(storage));
      LBMConfig cfg = baseConfig(LBMLattice::D2Q9, nx, ny, 1);
      cfg.streaming   = streaming;
      cfg.storage     = storage;
      cfg.periodic    = {false, false, true};
      cfg.faces[0].type     = LBMFaceBC::ZouHeVelocity;
      cfg.faces[0].velocity = {0.05, 0.0, 0.0};
      cfg.faces[1].type     = LBMFaceBC::ZouHeDensity;
      cfg.faces[1].density  = 1.0;
      const bool native = false; // FP16 は packed 経路で検証する
      auto single       = runCase(cfg, mask, native, 100);
      // AA はタイル幅 6 x 12。AB は分布バッファ 2 本/タイルで
      // 16 タイルだと bindless 予算 (48) を超えるため 8 タイルにする
      cfg.tiles = (streaming == LBMStreaming::AA)
                      ? std::array<int, 3>{8, 2, 1}
                      : std::array<int, 3>{4, 2, 1};
      auto decomp       = runCase(cfg, mask, native, 100);
      CAPTURE("zouhe");
      checkMatch(single, decomp, storage == LBMStorage::FP32 ? 1e-6 : 1e-4);
    }
  }

  // 移動 Collider (タイル境界を跨ぐ球) + Emitter (境界中心) の併用。
  // 人口は Collider 固体セルの不定スロットを含むため巨視量で比較する。
  {
    auto runColliderEmitter = [&](std::array<int, 3> tiles) {
      LBMConfig cfg = baseConfig(LBMLattice::D2Q9, 48, 32, 1);
      cfg.periodic    = {true, false, true};
      cfg.tiles       = tiles;
      LBMEngine engine;
      engine.config = cfg; // cellSize = dt = 1 (格子単位そのまま)
      engine.initializeUniform(1.0, {0.03, 0.0, 0.0});
      auto emitter            = std::make_shared<SphereEmitter>();
      emitter->center         = {24.0f, 16.0f, 0.5f}; // タイル境界 x=24 中心
      emitter->radius         = 6.0f;
      emitter->inflowVelocity = {0.05f, 0.0f, 0.0f};
      emitter->velRate        = 0.5f;
      emitter->step_count     = 0;
      engine.addEmitter(emitter);
      h.initEngine(engine);
      for(int chunk = 0; chunk < 6; ++chunk) {
        ColliderSet cols;
        cols.addSphere({24.0f + 0.2f * chunk, 16.0f, 0.5f}, 5.0f, 0.3f, 0.0f,
                       {0.02f, 0.0f, 0.0f});
        engine.setColliders(cols);
        h.run(engine, 10);
      }
      h.run(engine, 1); // 奇数ステップ (奇相) で比較
      Result r;
      engine.computeMacroscopicAndReadback(r.rho, r.vel);
      engine.cleanup();
      return r;
    };
    auto single = runColliderEmitter({1, 1, 1});
    auto decomp = runColliderEmitter({2, 2, 1});
    CHECK(maxDiff(single.rho, decomp.rho) < 1e-6);
    CHECK(maxDiff(single.vel, decomp.vel) < 1e-6);
  }
}


TEST_CASE("LBM host memory streaming: tiny transfer chunk matches default") {
  // Phase 2 項目3: 初期場評価・flags 構築・macro/readPopulations
  // readback・統計・固体力・writeVTI を固定 chunk ストリーミング化しても
  // 結果が変わらないこと。chunk を 4 KiB まで小さくして全経路で
  // chunk 境界を跨がせる。
  Harness h;
  h.initCtx();
  auto maxDiff = [](const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0.0;
    for(size_t i = 0; i < a.size(); ++i)
      d = std::max(d, std::abs(static_cast<double>(a[i]) - b[i]));
    return d;
  };
  auto readFile = [](const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<char>(std::istreambuf_iterator<char>(in),
                             std::istreambuf_iterator<char>());
  };

  struct Result {
    std::vector<float> pops, rho, vel;
    LBMStats stats;
    std::array<double, 3> force{0, 0, 0};
    std::vector<char> vti;
  };
  auto runCase = [&](size_t chunkBytes, const std::string& vtiPath) {
    LBMConfig cfg = baseConfig(LBMLattice::D2Q9, 48, 32, 1);
    cfg.periodic    = {false, false, true};
    cfg.faces[0].type     = LBMFaceBC::ZouHeVelocity;
    cfg.faces[0].velocity = {0.05, 0.0, 0.0};
    cfg.faces[1].type     = LBMFaceBC::ZouHeDensity;
    cfg.faces[1].density  = 1.0;
    cfg.tiles             = {2, 2, 1}; // AA 分解併用
    cfg.computeSolidForce = true;
    LBMEngine engine;
    engine.config                 = cfg;
    engine.hostTransferChunkBytes = chunkBytes;
    engine.cellSize               = 0.1f;
    engine.dt                     = 0.05f;
    std::vector<uint8_t> mask(engine.cells(), 0), inactive(engine.cells(), 0);
    for(int y = 0; y < 32; ++y)
      for(int x = 0; x < 48; ++x) {
        const int dx = x - 24, dy = y - 16;
        if(dx * dx + dy * dy < 25) mask[x + 48 * y] = 1;
        if(x >= 40 && y >= 24) inactive[x + 48 * y] = 1;
      }
    engine.setSolidMask(mask);
    engine.setInactiveMask(inactive);
    engine.initializeField([](int x, int y, int, double& rho,
                              std::array<double, 3>& u) {
      rho = 1.0 + 0.01 * std::sin(2.0 * PI * x / 48);
      u   = {0.03 * std::sin(2.0 * PI * y / 32), 0.01, 0.0};
    });
    auto emitter            = std::make_shared<SphereEmitter>();
    emitter->center         = {2.4f, 1.6f, 0.05f};
    emitter->radius         = 0.6f;
    emitter->inflowVelocity = {0.1f, 0.0f, 0.0f};
    emitter->velRate        = 20.0f;
    emitter->step_count     = 0;
    engine.addEmitter(emitter);
    h.initEngine(engine);
    ColliderSet cols;
    cols.addSphere({1.2f, 1.6f, 0.05f}, 0.4f, 0.3f, 0.0f, {0.01f, 0.0f, 0.0f});
    engine.setColliders(cols);
    h.run(engine, 61); // 奇数ステップ (AA 奇相 readback)
    Result r;
    engine.readPopulations(r.pops);
    engine.computeMacroscopicAndReadback(r.rho, r.vel);
    r.stats = engine.computeStats();
    r.force = engine.solidForce();
    engine.writeVTI(vtiPath, 0.2);
    r.vti = readFile(vtiPath);

    // writeVTI ストリーミング版が writeVTI (全体配列版) と
    // バイト一致すること (速度換算・Collider mask 込み)
    VtiField field;
    field.nx      = 48;
    field.ny      = 32;
    field.nz      = 1;
    field.spacing = 0.2;
    field.origin  = {0.5 * 0.2, 0.5 * 0.2, 0.5 * 0.2};
    field.density = r.rho;
    field.velocity.resize(r.vel.size());
    const double velScale = 0.1 / 0.05;
    for(size_t i = 0; i < r.vel.size(); ++i)
      field.velocity[i] = static_cast<float>(r.vel[i] * velScale);
    field.solidMask = mask;
    for(size_t i = 0; i < field.solidMask.size(); ++i)
      if(field.density[i] == 0.0f && !inactive[i]) field.solidMask[i] = 1;
    const std::string expectedPath = vtiPath + ".expected";
    writeVTI(expectedPath, field);
    CHECK(r.vti == readFile(expectedPath));
    engine.cleanup();
    return r;
  };
  auto def  = runCase(size_t(16) << 20, "/tmp/lbm_hostmem_default.vti");
  auto tiny = runCase(4096, "/tmp/lbm_hostmem_tiny.vti");
  CHECK(maxDiff(def.pops, tiny.pops) == 0.0);
  CHECK(maxDiff(def.rho, tiny.rho) == 0.0);
  CHECK(maxDiff(def.vel, tiny.vel) == 0.0);
  CHECK(def.stats.mass == tiny.stats.mass);
  CHECK(def.stats.kineticEnergy == tiny.stats.kineticEnergy);
  CHECK(def.force == tiny.force);
  CHECK(def.vti == tiny.vti);
  CHECK(!def.vti.empty());

  // sparse brick リストのストリーミング upload
  auto runSparse = [&](size_t chunkBytes) {
    LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 24, 24, 24);
    cfg.brickSize   = 6;
    LBMEngine engine;
    engine.config                 = cfg;
    engine.hostTransferChunkBytes = chunkBytes;
    std::vector<uint8_t> mask(engine.cells(), 0);
    for(int z = 0; z < 24; ++z)
      for(int y = 0; y < 24; ++y)
        for(int x = 12; x < 24; ++x) mask[x + 24 * (y + 24 * z)] = 1;
    engine.setSolidMask(mask);
    engine.initializeUniform(1.0, {0.03, 0.0, 0.0});
    h.initEngine(engine);
    h.run(engine, 15);
    std::vector<float> pops;
    engine.readPopulations(pops);
    auto bricks = engine.brickStats();
    engine.cleanup();
    return std::pair<std::vector<float>, std::pair<int, int>>{pops, bricks};
  };
  auto sparseDef  = runSparse(size_t(16) << 20);
  auto sparseTiny = runSparse(4096);
  CHECK(maxDiff(sparseDef.first, sparseTiny.first) == 0.0);
  CHECK(sparseDef.second == sparseTiny.second);
  CHECK(sparseDef.second.second < sparseDef.second.first);

  // 不正な chunk サイズは理由付きエラー
  LBMEngine bad;
  bad.config                    = baseConfig(LBMLattice::D2Q9, 16, 16, 1);
  bad.hostTransferChunkBytes    = 8;
  CHECK_THROWS(h.initEngine(bad));
}


TEST_CASE("LBM outlet sponge layer reduces reflection and matches across variants") {
  // Phase 3 項目1: 出口 sponge 層 (既定 off、LBM_SPONGE define variant)。
  Harness h;
  h.initCtx();

  // 不正設定は理由付きエラー
  {
    LBMConfig cfg = baseConfig(LBMLattice::D2Q9, 64, 32, 1);
    cfg.faces[1].spongeWidth    = 16; // 周期面には設定できない
    cfg.faces[1].spongeStrength = 0.05;
    CHECK_THROWS(LBMEngine::validateConfig(cfg));
    cfg.periodic = {false, true, true};
    cfg.faces[1].spongeStrength = 1.5;
    CHECK_THROWS(LBMEngine::validateConfig(cfg));
    cfg.faces[1].spongeStrength = 0.0; // width > 0 で強さ 0 は不可
    CHECK_THROWS(LBMEngine::validateConfig(cfg));
    cfg.faces[1].spongeStrength = 0.05;
    cfg.faces[1].spongeWidth    = 65; // ドメイン幅超過
    CHECK_THROWS(LBMEngine::validateConfig(cfg));
    cfg.faces[1].spongeWidth = 16;
    CHECK_NOTHROW(LBMEngine::validateConfig(cfg));
  }

  auto maxDiff = [](const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0.0;
    for(size_t i = 0; i < a.size(); ++i)
      d = std::max(d, std::abs(static_cast<double>(a[i]) - b[i]));
    return d;
  };

  // 反射指標: 右向き音響パルスを Zou-He 密度出口へ入射し、反射波が
  // 戻る領域 (x=100..170) の密度変動 RMS (空間平均を引く) を
  // t=160..320 で測る。sponge 幅 48・強さ 0.05 で大きく下がること。
  auto reflectionMetric = [&](int spongeWidth, double spongeStrength) {
    const int nx = 256, ny = 16;
    LBMConfig cfg = baseConfig(LBMLattice::D2Q9, nx, ny, 1);
    cfg.periodic    = {false, true, true};
    cfg.faces[0].type     = LBMFaceBC::ZouHeVelocity;
    cfg.faces[0].velocity = {0.05, 0.0, 0.0};
    cfg.faces[1].type           = LBMFaceBC::ZouHeDensity;
    cfg.faces[1].density        = 1.0;
    cfg.faces[1].spongeWidth    = spongeWidth;
    cfg.faces[1].spongeStrength = spongeStrength;
    LBMEngine engine;
    engine.config = cfg;
    engine.initializeField([](int x, int, int, double& rho,
                              std::array<double, 3>& u) {
      const double d = (x - 180) / 6.0;
      rho = 1.0 + 0.02 * std::exp(-d * d);
      u   = {0.05 + 0.577350269 * (rho - 1.0), 0.0, 0.0}; // 右向き音響波
    });
    h.initEngine(engine);
    double sumSq = 0.0;
    long long cnt = 0;
    for(int t = 0; t < 320; t += 10) {
      h.run(engine, 10);
      if(t + 10 < 160) continue;
      std::vector<float> rho, vel;
      engine.computeMacroscopicAndReadback(rho, vel);
      double mean = 0.0;
      for(int x = 100; x < 170; ++x)
        for(int y = 0; y < ny; ++y) mean += rho[x + nx * y] - 1.0;
      mean /= 70 * ny;
      for(int x = 100; x < 170; ++x)
        for(int y = 0; y < ny; ++y) {
          const double dev = rho[x + nx * y] - 1.0 - mean;
          sumSq += dev * dev;
          ++cnt;
        }
    }
    const LBMStats s = engine.computeStats();
    CHECK(s.finite);
    CHECK(s.maxSpeed < 0.1);
    engine.cleanup();
    return std::sqrt(sumSq / cnt);
  };
  const double rmsNone   = reflectionMetric(0, 0.0);
  const double rmsSponge = reflectionMetric(48, 0.05);
  CAPTURE(rmsNone);
  CAPTURE(rmsSponge);
  CHECK(rmsNone > 0.0);
  CHECK(rmsSponge < 0.6 * rmsNone);

  // 一致性: AA vs AB、分解 vs 単一、FP16 (閾値 1e-4 以上)、
  // sponge off (width=0) は従来結果と完全一致
  auto runPops = [&](LBMStreaming streaming, LBMStorage storage,
                     bool native, std::array<int, 3> tiles, int spongeWidth) {
    LBMConfig cfg = baseConfig(LBMLattice::D2Q9, 64, 32, 1);
    cfg.streaming   = streaming;
    cfg.storage     = storage;
    cfg.tiles       = tiles;
    cfg.periodic    = {false, false, true};
    cfg.faces[0].type     = LBMFaceBC::ZouHeVelocity;
    cfg.faces[0].velocity = {0.05, 0.0, 0.0};
    cfg.faces[1].type           = LBMFaceBC::ZouHeDensity;
    cfg.faces[1].density        = 1.0;
    cfg.faces[1].spongeWidth    = spongeWidth;
    cfg.faces[1].spongeStrength = 0.05;
    LBMEngine engine;
    engine.config = cfg;
    std::vector<uint8_t> mask(engine.cells(), 0);
    for(int y = 0; y < 32; ++y)
      for(int x = 0; x < 64; ++x) {
        const int dx = x - 16, dy = y - 16;
        if(dx * dx + dy * dy < 36) mask[x + 64 * y] = 1;
      }
    engine.setSolidMask(mask);
    engine.initializeUniform(1.0, {0.05, 0.0, 0.0});
    h.initEngine(engine, native);
    h.run(engine, 201);
    std::vector<float> pops;
    engine.readPopulations(pops);
    engine.cleanup();
    return pops;
  };
  auto aaSingle = runPops(LBMStreaming::AA, LBMStorage::FP32, true, {1, 1, 1}, 16);
  auto abSingle = runPops(LBMStreaming::AB, LBMStorage::FP32, true, {1, 1, 1}, 16);
  auto aaDecomp = runPops(LBMStreaming::AA, LBMStorage::FP32, true, {2, 2, 1}, 16);
  CHECK(maxDiff(aaSingle, abSingle) < 1e-6);
  CHECK(maxDiff(aaSingle, aaDecomp) < 1e-6);
  auto aaFp16 = runPops(LBMStreaming::AA, LBMStorage::FP16, false, {2, 2, 1}, 16);
  CHECK(maxDiff(aaDecomp, aaFp16) < 1e-3); // FP16 丸め差 (閾値は 1e-4 以上)
  auto offA = runPops(LBMStreaming::AA, LBMStorage::FP32, true, {1, 1, 1}, 0);
  auto offB = runPops(LBMStreaming::AA, LBMStorage::FP32, true, {1, 1, 1}, 0);
  CHECK(maxDiff(offA, offB) == 0.0);

  // 安定性: 円柱チャネル + sponge 出口を長めに回す
  {
    LBMConfig cfg = baseConfig(LBMLattice::D2Q9, 192, 64, 1);
    cfg.collision   = LBMCollision::TRT;
    cfg.periodic    = {false, false, true};
    cfg.faces[0].type     = LBMFaceBC::ZouHeVelocity;
    cfg.faces[0].velocity = {0.05, 0.0, 0.0};
    cfg.faces[1].type           = LBMFaceBC::ZouHeDensity;
    cfg.faces[1].density        = 1.0;
    cfg.faces[1].spongeWidth    = 32;
    cfg.faces[1].spongeStrength = 0.05;
    LBMEngine engine;
    engine.config = cfg;
    std::vector<uint8_t> mask(engine.cells(), 0);
    for(int y = 0; y < 64; ++y)
      for(int x = 0; x < 192; ++x) {
        const int dx = x - 48, dy = y - 32;
        if(dx * dx + dy * dy < 144) mask[x + 192 * y] = 1;
      }
    engine.setSolidMask(mask);
    engine.initializeUniform(1.0, {0.05, 0.0, 0.0});
    h.initEngine(engine);
    const double mass0 = engine.computeStats().mass;
    h.run(engine, 1000);
    const LBMStats s = engine.computeStats();
    CHECK(s.finite);
    CHECK(s.maxSpeed < 0.2);
    CHECK(s.maxSpeed > 0.03); // 流れが塞がれていない
    CHECK(std::abs(s.mass - mass0) / mass0 < 0.05);
    engine.cleanup();
  }
}

TEST_CASE("LBM FP16 storage (native and packed) vs FP32, memory report") {
  Harness h;
  auto runVel = [&](LBMStorage storage, bool native) {
    // Re=100 の 3D cavity。FP16/FP32 の相対誤差を見るのが目的で、
    // 格子 24^3 でも誤差の発生機構 (偏差形 half 格納の丸め蓄積) は
    // 同じ。ステップ数は従来どおり 300 で蓄積量は変えない。
    LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 24, 24, 24);
    cfg.collision = LBMCollision::TRT;
    cfg.storage = storage;
    cfg.periodic = {false, false, false};
    cfg.faces[5].velocity = {0.1, 0.0, 0.0};
    cfg.tau = 0.1 * 24 / 100.0 * 3.0 + 0.5;
    LBMEngine engine;
    engine.config = cfg;
    h.initEngine(engine, native);
    const bool isNative = engine.fp16Native();
    const auto mem = engine.memoryReport();
    h.run(engine, 300);
    std::vector<float> rho, vel;
    engine.computeMacroscopicAndReadback(rho, vel);
    engine.cleanup();
    return std::tuple<std::vector<float>, bool, LBMMemoryReport>{vel, isNative, mem};
  };
  auto [vel32, native32, mem32] = runVel(LBMStorage::FP32, true);
  auto [vel16, native16, mem16] = runVel(LBMStorage::FP16, true);
  auto [vel16p, native16p, mem16p] = runVel(LBMStorage::FP16, false);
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

  // 大きめ格子での実確保量 (halo 固定費込みで 48 B/cell 未満。
  // AA + FP16 既定で slow_list 有効。Collider が無ければリストは
  // 実際の slow セル数まで縮小される)
  LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 64, 64, 64);
  cfg.singleDispatch = false; // slow_list 経路を検証する
  cfg.storage = LBMStorage::FP16;
  LBMEngine engine;
  engine.config = cfg;
  h.initEngine(engine);
  CHECK(engine.slowListActive());
  const auto mem = engine.memoryReport();
  CHECK(mem.auxiliaryBytes < engine.cells() * 4);
  CHECK(mem.allocatedBytesPerCell < 48.0);
  CHECK(mem.allocatedBytesPerCell > 39.0);
  engine.cleanup();
}

TEST_CASE("LBM Zou-He channel and solid force (cylinder)") {
  Harness h;
  const int nx = 192, ny = 96;
  const double diameter = 16.0, uIn = 0.05, re = 100.0;
  const double nu = uIn * diameter / re;
  LBMConfig cfg = baseConfig(LBMLattice::D2Q9, nx, ny, 1);
  cfg.collision = LBMCollision::TRT;
  cfg.tau = nu * 3.0 + 0.5;
  cfg.periodic = {false, false, true};
  cfg.faces[0].type = LBMFaceBC::ZouHeVelocity;
  cfg.faces[0].velocity = {uIn, 0.0, 0.0};
  cfg.faces[1].type = LBMFaceBC::ZouHeDensity;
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
  h.run(engine, 1800);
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
    LBMConfig cfg = baseConfig(LBMLattice::D2Q9, n, n, 1);
    cfg.collision = LBMCollision::Regularized;
    cfg.tau = nu * 3.0 + 0.5;
    cfg.periodic = {false, false, true};
    cfg.faces[3].velocity = {uLid, 0.0, 0.0};
    cfg.les = les;
    cfg.lesCs = 0.1;
    LBMEngine engine;
    engine.config = cfg;
    h.initEngine(engine);
    h.run(engine, 2500);
    const LBMStats s = engine.computeStats();
    engine.cleanup();
    return s;
  };
  const LBMStats withLes = runCavity(true);
  CHECK(withLes.finite);
  CHECK(withLes.maxSpeed < 1.0);
  const LBMStats withoutLes = runCavity(false);
  // LES 無しでは発散するか、少なくとも物理的でない速度に達する
  CHECK((!withoutLes.finite || withoutLes.maxSpeed > 0.5));
}

TEST_CASE("LBM recursive regularized collision: accuracy and consistency") {
  // RR (Malaspinas 2015): regularized に 3 次 Hermite 項を再帰関係で加えた
  // 高 Re 向け衝突モデル (既定 off)。精度 (解析解・減衰率) と AA/AB・
  // FP16/FP32 の一致を確認する。到達 Re/tau の表は docs/LBM.md。
  Harness h;
  { // Poiseuille 解析解 (Guo forcing 併用時の精度)
    const int nx = 8, ny = 32;
    const double tau = 0.8, nu = (tau - 0.5) / 3.0, uMax = 0.05;
    const double gx = 8.0 * nu * uMax / (ny * ny);
    LBMConfig cfg = baseConfig(LBMLattice::D2Q9, nx, ny, 1);
    cfg.collision = LBMCollision::RecursiveRegularized;
    cfg.tau = tau;
    cfg.periodic = {true, false, true};
    cfg.bodyForce = {gx, 0.0, 0.0};
    LBMEngine engine;
    engine.config = cfg;
    engine.initializeField([&](int, int y, int, double& rho, std::array<double, 3>& u) {
      const double Y = y + 0.5;
      rho = 1.0;
      u = {gx / (2.0 * nu) * Y * (ny - Y), 0.0, 0.0};
    });
    h.initEngine(engine);
    h.run(engine, 600); // TRT 版と同じ理由 (解析解を初期値にする)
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
  { // Taylor-Green 減衰率 + 質量保存 + AA/AB 一致 + FP16/FP32 差
    const int n = 64;
    const double nu = 0.02;
    auto runTG = [&](LBMStreaming streaming, LBMStorage storage, int steps,
                     LBMStats& s0, LBMStats& s1, std::vector<float>& pops) {
      LBMConfig cfg = baseConfig(LBMLattice::D2Q9, n, n, 1);
      cfg.collision = LBMCollision::RecursiveRegularized;
      cfg.streaming = streaming;
      cfg.storage = storage;
      cfg.tau = nu * 3.0 + 0.5;
      LBMEngine engine;
      engine.config = cfg;
      engine.initializeField([&](int x, int y, int, double& rho, std::array<double, 3>& u) {
        const double kx = 2.0 * PI * x / n, ky = 2.0 * PI * y / n;
        rho = 1.0;
        u = {0.04 * std::sin(kx) * std::cos(ky), -0.04 * std::cos(kx) * std::sin(ky), 0.0};
      });
      h.initEngine(engine);
      s0 = engine.computeStats();
      h.run(engine, steps);
      s1 = engine.computeStats();
      engine.readPopulations(pops);
      engine.cleanup();
    };
    LBMStats s0, s1;
    std::vector<float> popsAA;
    runTG(LBMStreaming::AA, LBMStorage::FP32, 500, s0, s1, popsAA);
    CHECK(s1.finite);
    CHECK(std::abs(s1.mass - s0.mass) / s0.mass < 1e-5);
    const double k = 2.0 * PI / n;
    const double measured = -std::log(s1.kineticEnergy / s0.kineticEnergy) / 500.0;
    const double theory = 4.0 * nu * k * k;
    CHECK(std::abs(measured - theory) / theory < 0.05);

    LBMStats t0, t1;
    std::vector<float> popsAB;
    runTG(LBMStreaming::AB, LBMStorage::FP32, 201, t0, t1, popsAB);
    LBMStats a0, a1;
    std::vector<float> popsAA201;
    runTG(LBMStreaming::AA, LBMStorage::FP32, 201, a0, a1, popsAA201);
    double maxDiff = 0.0;
    for(size_t i = 0; i < popsAA201.size(); ++i)
      maxDiff = std::max(maxDiff, std::abs(static_cast<double>(popsAA201[i] - popsAB[i])));
    CHECK(maxDiff < 1e-6);

    LBMStats f0, f1;
    std::vector<float> popsFP16;
    runTG(LBMStreaming::AA, LBMStorage::FP16, 201, f0, f1, popsFP16);
    CHECK(f1.finite);
    // FP16 格納 (偏差形 half) の人口差。基本閾値 1e-4 に対して余裕を見る
    double maxDiff16 = 0.0;
    for(size_t i = 0; i < popsAA201.size(); ++i)
      maxDiff16 = std::max(maxDiff16, std::abs(static_cast<double>(popsAA201[i] - popsFP16[i])));
    CHECK(maxDiff16 < 1e-3);
    CHECK(std::abs(f1.kineticEnergy - a1.kineticEnergy) / a1.kineticEnergy < 1e-3);
  }
  { // 高 Re cavity: N=64, u_lid=0.1, Re=2000 (tau=0.5096) は LES 無しで
    // BGK/TRT/regularized が 4000 step 以内に発散する条件 (docs/LBM.md の実測)。
    // RR は有限・物理的速度・質量保存を保つ。
    const int n = 64;
    const double uLid = 0.1, re = 2000.0;
    const double nu = uLid * n / re;
    LBMConfig cfg = baseConfig(LBMLattice::D2Q9, n, n, 1);
    cfg.collision = LBMCollision::RecursiveRegularized;
    cfg.tau = nu * 3.0 + 0.5;
    cfg.periodic = {false, false, true};
    cfg.faces[3].velocity = {uLid, 0.0, 0.0};
    LBMEngine engine;
    engine.config = cfg;
    h.initEngine(engine);
    const double mass0 = engine.computeStats().mass;
    h.run(engine, 4000);
    const LBMStats s = engine.computeStats();
    CHECK(s.finite);
    CHECK(s.maxSpeed < 3.0 * uLid);
    CHECK(std::abs(s.mass - mass0) / mass0 < 1e-2);
    engine.cleanup();
  }
}


TEST_CASE("LBM units, emitter/collider validation errors") {
  LBMEngine engine;
  engine.cellSize = 0.1f;
  engine.dt       = 0.02f;
  engine.origin   = {1.0f, 2.0f, 3.0f};
  // u_lattice = u_phys * dt / cellSize = 0.5 * 0.2
  CHECK(engine.latticeVelocity({0.5f, 0.0f, 0.0f}).x == doctest::Approx(0.1f));
  CHECK(engine.physicalVelocity({0.1f, 0.0f, 0.0f}).x == doctest::Approx(0.5f));
  const glm::vec3 c = engine.cellCenterWorld({0, 0, 0});
  CHECK(c.x == doctest::Approx(1.05f));
  CHECK(c.z == doctest::Approx(3.05f));
  engine.config.lattice = LBMLattice::D3Q19;
  engine.setViscosityPhysical(1.0e-3); // nu_lat = 1e-3*0.02/0.01 = 0.002
  CHECK(engine.viscosity() == doctest::Approx(0.002));
  CHECK(engine.viscosityPhysical() == doctest::Approx(1.0e-3));

  auto sphere = std::make_shared<SphereEmitter>();
  sphere->center = {0.0f, 0.0f, 0.0f};
  sphere->radius = 0.5f;
  sphere->inflowVelocity = {0.2f, 0.0f, 0.0f};
  sphere->velRate = 10.0f;
  engine.addEmitter(sphere);
  engine.clearEmitters();

  auto bad = std::make_shared<SphereEmitter>(*sphere);
  bad->densityRate = 1.0f;
  CHECK_THROWS(engine.addEmitter(bad));
  bad = std::make_shared<SphereEmitter>(*sphere);
  bad->temperature = 100.0f;
  CHECK_THROWS(engine.addEmitter(bad));
  bad = std::make_shared<SphereEmitter>(*sphere);
  bad->fuelRate = 1.0f;
  CHECK_THROWS(engine.addEmitter(bad));
  bad = std::make_shared<SphereEmitter>(*sphere);
  bad->expansion = 1.0f;
  CHECK_THROWS(engine.addEmitter(bad));

  ColliderSet many;
  for(int i = 0; i < 65; ++i) many.addSphere({0, 0, 0}, 0.1f);
  CHECK_THROWS(engine.setColliders(many));

  LocalMeshSDF soft;
  soft.res      = 2;
  soft.cellSize = 0.1f;
  soft.data.assign(8, 1.0f);
  ColliderSet banded;
  banded.addMeshSDF(0, soft, {0, 0, 0}, glm::quat(1, 0, 0, 0), {0, 0, 0}, {0, 0, 0}, 0.3f, 0.0f, 0.1f);
  CHECK_THROWS(engine.setColliders(banded));

  LBMEngine badUnits;
  badUnits.cellSize = 0.0f;
  CHECK_THROWS(badUnits.addEmitter(sphere));
}

TEST_CASE("LBM moving sphere collider (AA/AB, FP16/FP32, sparse, decomposition)") {
  Harness h;
  struct Combo {
    LBMStreaming streaming;
    LBMStorage storage;
    bool fp16Native;
    int brick;
    std::array<int, 3> tiles;
  };
  const Combo combos[] = {
      {LBMStreaming::AA, LBMStorage::FP32, true, 0, {1, 1, 1}},
      {LBMStreaming::AB, LBMStorage::FP16, false, 0, {2, 1, 1}}, // packed + 分解
      {LBMStreaming::AA, LBMStorage::FP16, true, 6, {1, 1, 1}},  // native + sparse
  };
  for(const Combo& combo : combos) {
    LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 36, 24, 24);
    cfg.streaming = combo.streaming;
    cfg.storage   = combo.storage;
    cfg.brickSize = combo.brick;
    cfg.tiles     = combo.tiles;
    LBMEngine engine;
    engine.config   = cfg;
    engine.cellSize = 0.1f; // ドメイン 3.6 x 2.4 x 2.4 m
    engine.dt       = 0.1f;  // 速度換算係数 dt/cellSize = 1
    engine.initializeUniform(1.0, {0.04, 0.0, 0.0});
    h.initEngine(engine, combo.fp16Native);
    // 球 (半径 0.5 m) が +x へ 0.02 m/s で移動。100 step で 0.2 m = 2 セル
    const glm::vec3 start{1.25f, 1.25f, 1.25f};
    const glm::vec3 vel{0.02f, 0.0f, 0.0f};
    for(int chunk = 0; chunk < 10; ++chunk) {
      ColliderSet cols;
      cols.addSphere(start + vel * (engine.dt * 10.0f * chunk), 0.5f, 0.3f, 0.0f, vel);
      engine.setColliders(cols);
      h.run(engine, 10);
    }
    std::vector<float> rho, vel3;
    engine.computeMacroscopicAndReadback(rho, vel3);
    auto idx = [](int x, int y, int z) { return x + 36 * (y + 24 * z); };
    const LBMStats s = engine.computeStats();
    CHECK(s.finite);
    CHECK(s.maxSpeed < 0.3);
    // 球中心 (x=14 セル付近) は固体: 速度 0
    CHECK(std::abs(vel3[idx(14, 12, 12) * 3 + 0]) < 1e-6);
    CHECK(rho[idx(14, 12, 12)] == 0.0f);
    // 最初は球内 (中心 x=12 セル、半径 5 セル) で移動後に流体へ戻ったセル:
    // 平衡分布で埋め直されているので密度は 1 付近
    CHECK(rho[idx(8, 12, 12)] > 0.8f);
    CHECK(rho[idx(8, 12, 12)] < 1.2f);
    // 上流の流体は流れ続けている
    CHECK(vel3[idx(2, 12, 12) * 3 + 0] > 0.01f);
    // Collider を外すと静的 flags へ戻り、球内だった場所にも流れが入る
    engine.clearColliders();
    h.run(engine, 30);
    engine.computeMacroscopicAndReadback(rho, vel3);
    CHECK(rho[idx(14, 12, 12)] > 0.8f);
    CHECK(engine.computeStats().finite);
    engine.cleanup();
  }
}

TEST_CASE("LBM collider primitive types and mesh SDF") {
  Harness h;
  LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 32, 24, 24);
  LBMEngine engine;
  engine.config   = cfg;
  engine.cellSize = 0.1f;
  engine.dt       = 0.1f;
  engine.initializeUniform(1.0, {0.04, 0.0, 0.0});
  h.initEngine(engine);
  // メッシュ SDF: 一辺 0.8 m の箱をローカル SDF に焼く (ホストで解析的に作る)
  LocalMeshSDF grid;
  grid.res      = 16;
  grid.cellSize = 0.1f;
  grid.localMin = {-0.8f, -0.8f, -0.8f};
  grid.data.resize(16 * 16 * 16);
  for(int z = 0; z < 16; ++z)
    for(int y = 0; y < 16; ++y)
      for(int x = 0; x < 16; ++x) {
        const glm::vec3 p = grid.localMin + glm::vec3(x, y, z) * grid.cellSize;
        const glm::vec3 d = glm::abs(p) - glm::vec3(0.4f);
        grid.data[x + 16 * (y + 16 * z)] =
            glm::length(glm::max(d, glm::vec3(0.0f))) +
            std::min(std::max(d.x, std::max(d.y, d.z)), 0.0f);
      }
  const uint32_t sdfIdx = engine.uploadColliderMeshSDF(grid);
  ColliderSet cols;
  cols.addPlane({0.5f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f});        // x < 0.5 m が固体
  cols.addCylinder({1.6f, 0.6f, 1.2f}, 0.3f, 0.5f);               // 鉛直円柱
  cols.addCapsule({2.6f, 1.8f, 0.4f}, {0.0f, 0.0f, 1.6f}, 0.25f); // 鉛直カプセル
  cols.addMeshSDF(sdfIdx, grid, {1.6f, 1.8f, 1.2f}, glm::quat(1, 0, 0, 0));
  engine.setColliders(cols);
  h.run(engine, 50);
  std::vector<float> rho, vel;
  engine.computeMacroscopicAndReadback(rho, vel);
  auto idx = [](int x, int y, int z) { return x + 32 * (y + 24 * z); };
  CHECK(engine.computeStats().finite);
  CHECK(rho[idx(2, 12, 12)] == 0.0f);   // 平面の内側
  CHECK(rho[idx(16, 6, 12)] == 0.0f);   // 円柱中心
  CHECK(rho[idx(26, 18, 12)] == 0.0f);  // カプセル中心
  CHECK(rho[idx(16, 18, 12)] == 0.0f);  // メッシュ箱中心
  CHECK(rho[idx(16, 12, 12)] > 0.8f);   // 流体
  engine.cleanup();
}

TEST_CASE("LBM rotating box collider drags fluid") {
  Harness h;
  LBMConfig cfg = baseConfig(LBMLattice::D2Q9, 48, 48, 1);
  LBMEngine engine;
  engine.config   = cfg;
  engine.cellSize = 0.1f;  // 4.8 x 4.8 m
  engine.dt       = 0.02f; // 速度換算係数 0.2
  engine.initializeUniform(1.0, {0.0, 0.0, 0.0});
  h.initEngine(engine);
  const glm::vec3 center{2.4f, 2.4f, 0.05f};
  const float omega = 1.0f; // rad/s (z 軸まわり yaw)
  for(int chunk = 0; chunk < 20; ++chunk) {
    const float t     = engine.dt * 10.0f * chunk;
    const glm::quat q = glm::angleAxis(omega * t, glm::vec3(0, 0, 1));
    ColliderSet cols;
    cols.addBox(center, {0.8f, 0.25f, 0.5f}, 0.3f, 0.0f, {0, 0, 0}, q, {0, 0, omega});
    engine.setColliders(cols);
    h.run(engine, 10);
  }
  std::vector<float> rho, vel;
  engine.computeMacroscopicAndReadback(rho, vel);
  const LBMStats s = engine.computeStats();
  CHECK(s.finite);
  CHECK(s.maxSpeed < 0.5);
  CHECK(rho[24 + 48 * 24] == 0.0f); // 箱中心は固体
  // 角運動量 (中心まわり) が回転方向 (+) に生じている
  double angMom = 0.0;
  for(int y = 0; y < 48; ++y)
    for(int x = 0; x < 48; ++x) {
      const size_t i = x + 48 * y;
      const double rx = (x + 0.5) * 0.1 - 2.4, ry = (y + 0.5) * 0.1 - 2.4;
      angMom += rho[i] * (rx * vel[i * 3 + 1] - ry * vel[i * 3 + 0]);
    }
  CHECK(angMom > 0.01);
  engine.cleanup();
}

TEST_CASE("LBM emitter inflow (all shapes, center_vel, step_count, radial)") {
  Harness h;
  // 全形状スモーク (3D): 目標速度 0.2 m/s、換算係数 0.5 で格子速度 0.1
  for(int shape = 0; shape < 5; ++shape) {
    LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 24, 24, 24);
    LBMEngine engine;
    engine.config   = cfg;
    engine.cellSize = 0.1f;
    engine.dt       = 0.05f;
    engine.initializeUniform(1.0, {0.0, 0.0, 0.0});
    std::shared_ptr<Emitter> e;
    switch(static_cast<EmitterShape>(shape)) {
      case EmitterShape::AABB: {
        auto a = std::make_shared<AABBEmitter>();
        a->size = {1.0f, 1.0f, 1.0f};
        e = a;
        break;
      }
      case EmitterShape::SPHERE: {
        auto a = std::make_shared<SphereEmitter>();
        a->radius = 0.5f;
        e = a;
        break;
      }
      case EmitterShape::ELLIPSE: {
        auto a = std::make_shared<EllipseEmitter>();
        a->semiA = 0.6f; a->semiB = 0.4f; a->halfHeightZ = 0.3f;
        e = a;
        break;
      }
      case EmitterShape::RING: {
        auto a = std::make_shared<RingEmitter>();
        a->radius = 0.6f; a->tubeRadius = 0.25f; a->halfHeight = 0.25f;
        e = a;
        break;
      }
      case EmitterShape::ELLIPSOID: {
        auto a = std::make_shared<EllipsoidEmitter>();
        a->radii = {0.6f, 0.4f, 0.3f};
        e = a;
        break;
      }
    }
    e->center         = {1.2f, 1.2f, 1.2f};
    e->inflowVelocity = {0.2f, 0.0f, 0.0f};
    e->velRate        = 100.0f;
    e->step_count     = 0;
    engine.addEmitter(e);
    h.initEngine(engine);
    h.run(engine, 5);
    const LBMStats s = engine.computeStats();
    CAPTURE(shape);
    CHECK(s.finite);
    CHECK(s.maxSpeed > 0.03);
    engine.cleanup();
  }

  // center_vel / step_count / 放射速度 (2D)
  LBMConfig cfg = baseConfig(LBMLattice::D2Q9, 48, 32, 1);
  LBMEngine engine;
  engine.config   = cfg;
  engine.cellSize = 0.1f;
  engine.dt       = 0.05f;
  engine.initializeUniform(1.0, {0.0, 0.0, 0.0});
  auto e = std::make_shared<SphereEmitter>();
  e->center         = {1.0f, 1.6f, 0.05f};
  e->radius         = 0.4f;
  e->inflowVelocity = {0.2f, 0.0f, 0.0f};
  e->velRate        = 200.0f;
  e->center_vel     = {0.5f, 0.0f, 0.0f};
  e->step_count     = 3;
  engine.addEmitter(e);
  h.initEngine(engine);
  h.run(engine, 3);
  // 中心は 3 step 分移動している (注入は移動前の中心、Pyro と同じ)
  CHECK(e->center.x == doctest::Approx(1.0f + 3 * 0.5f * 0.05f));
  std::vector<float> rho, vel;
  engine.computeMacroscopicAndReadback(rho, vel);
  // 初期中心セル (10,16) の速度が目標格子速度 0.1 へ寄っている
  CHECK(vel[(10 + 48 * 16) * 3 + 0] > 0.05f);
  h.run(engine, 50); // step_count 超過後は注入しない
  CHECK(engine.computeStats().finite);
  engine.cleanup();

  // 放射速度のみ: 中心の左右で外向き速度になる
  LBMEngine engine2;
  engine2.config   = cfg;
  engine2.cellSize = 0.1f;
  engine2.dt       = 0.05f;
  engine2.initializeUniform(1.0, {0.0, 0.0, 0.0});
  auto r = std::make_shared<SphereEmitter>();
  r->center      = {2.4f, 1.6f, 0.05f};
  r->radius      = 0.6f;
  r->radialSpeed = 0.2f;
  r->velRate     = 200.0f;
  r->step_count  = 0;
  engine2.addEmitter(r);
  h.initEngine(engine2);
  h.run(engine2, 3);
  engine2.computeMacroscopicAndReadback(rho, vel);
  CHECK(vel[(27 + 48 * 16) * 3 + 0] > 0.02f);  // 中心 +x 側は +x 向き
  CHECK(vel[(21 + 48 * 16) * 3 + 0] < -0.02f); // 中心 -x 側は -x 向き
  engine2.cleanup();
}

TEST_CASE("LBM moving collider across a periodic boundary") {
  // 周期ドメインは並進不変なので、x=0 をまたぐ球と中央の球は
  // 半分ずらせば同じ流れ場になる (接線方向の壁速度も含めて)。
  Harness h;
  constexpr int N = 32;
  for(auto streaming : {LBMStreaming::AA, LBMStreaming::AB}) {
    auto run = [&](float centerX) {
      LBMConfig cfg = baseConfig(LBMLattice::D2Q9, N, N, 1);
      cfg.streaming   = streaming;
      LBMEngine engine;
      engine.config = cfg;
      engine.initializeUniform(1.0, {0.0, 0.0, 0.0});
      h.initEngine(engine);
      ColliderSet cols;
      cols.addSphere({centerX, 16.0f, 0.5f}, 4.0f, 0.3f, 0.0f, {0.0f, 0.05f, 0.0f});
      // Collider 形状は折り返されないので、端の球には周期像を足す
      if(centerX == 0.0f)
        cols.addSphere({float(N), 16.0f, 0.5f}, 4.0f, 0.3f, 0.0f, {0.0f, 0.05f, 0.0f});
      engine.setColliders(cols);
      h.run(engine, 20);
      std::vector<float> rho, vel;
      engine.computeMacroscopicAndReadback(rho, vel);
      engine.cleanup();
      return vel;
    };
    const std::vector<float> center = run(16.0f);
    const std::vector<float> edge   = run(0.0f);
    double maxDiff = 0.0, maxVel = 0.0;
    for(int y = 0; y < N; ++y)
      for(int x = 0; x < N; ++x)
        for(int k = 0; k < 2; ++k) {
          const double a = center[(((x + N / 2) % N) + N * y) * 3 + k];
          maxDiff = std::max(maxDiff, std::abs(a - edge[(x + N * y) * 3 + k]));
          maxVel  = std::max(maxVel, std::abs(a));
        }
    CAPTURE(static_cast<int>(streaming));
    CHECK(maxVel > 0.02);
    CHECK(maxDiff < 1e-5);
  }
}

TEST_CASE("LBM phase1 bench split pipeline and collider AABB default match full") {
  // Phase 1 追加切り分け variant のうち結果が base と一致するはずの
  // split_slow_pipeline / collider_aabb を小格子で検証する。
  Harness h;
  auto maxFieldDiff = [](const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0.0;
    for(size_t i = 0; i < a.size(); ++i)
      d = std::max(d, std::abs(static_cast<double>(a[i]) - b[i]));
    return d;
  };

  // split: 静的固体マスクで slow セルを作り、AA/AB 両方で比較する
  for(auto streaming : {LBMStreaming::AA, LBMStreaming::AB}) {
    std::vector<float> refRho, refVel;
    for(int variant = 0; variant < 2; ++variant) {
      LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 32, 24, 24);
      cfg.streaming   = streaming;
      LBMEngine engine;
      engine.config = cfg;
      if(variant == 1) engine.benchDefines = {"LBM_BENCH_SPLIT_PIPELINE"};
      std::vector<uint8_t> mask(engine.cells(), 0);
      for(int z = 0; z < 24; ++z)
        for(int y = 0; y < 24; ++y)
          for(int x = 0; x < 32; ++x) {
            const double dx = x - 16, dy = y - 12, dz = z - 12;
            if(dx * dx + dy * dy + dz * dz < 36) mask[x + 32 * (y + 24 * z)] = 1;
          }
      engine.setSolidMask(mask);
      engine.initializeUniform(1.0, {0.04, 0.0, 0.0});
      h.initEngine(engine);
      h.run(engine, 30);
      std::vector<float> rho, vel;
      engine.computeMacroscopicAndReadback(rho, vel);
      engine.cleanup();
      if(variant == 0) {
        refRho = rho;
        refVel = vel;
      } else {
        CAPTURE(static_cast<int>(streaming));
        CHECK(maxFieldDiff(rho, refRho) < 1e-6);
        CHECK(maxFieldDiff(vel, refVel) < 1e-6);
      }
    }
  }

  // collider AABB 既定: 移動する球 (前ステップ分 AABB 和集合が必要な
  // ケース) で、全領域 dispatch (LBM_BENCH_COLLIDER_FULL) と一致すること。
  // FP32 (atomic バイト更新) と FP16 native (2 セル詰めワード書き) の両方。
  struct Combo {
    LBMStreaming streaming;
    LBMStorage storage;
    bool fp16Native;
  };
  for(const Combo combo : {Combo{LBMStreaming::AA, LBMStorage::FP32, true},
                           Combo{LBMStreaming::AB, LBMStorage::FP16, true},
                           Combo{LBMStreaming::AA, LBMStorage::FP16, false}}) {
    std::vector<float> refRho, refVel;
    for(int variant = 0; variant < 2; ++variant) {
      LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 36, 24, 24);
      cfg.streaming   = combo.streaming;
      cfg.storage     = combo.storage;
      LBMEngine engine;
      engine.config   = cfg;
      engine.cellSize = 0.1f;
      engine.dt       = 0.1f;
      if(variant == 0) engine.benchDefines = {"LBM_BENCH_COLLIDER_FULL"};
      engine.initializeUniform(1.0, {0.04, 0.0, 0.0});
      h.initEngine(engine, combo.fp16Native);
      const glm::vec3 start{1.25f, 1.25f, 1.25f};
      const glm::vec3 vel{0.02f, 0.01f, 0.0f};
      for(int chunk = 0; chunk < 6; ++chunk) {
        ColliderSet cols;
        cols.addSphere(start + vel * (engine.dt * 5.0f * chunk), 0.5f, 0.3f, 0.0f, vel);
        engine.setColliders(cols);
        h.run(engine, 5);
      }
      std::vector<float> rho, vel3;
      engine.computeMacroscopicAndReadback(rho, vel3);
      CHECK(engine.computeStats().finite);
      engine.cleanup();
      if(variant == 0) {
        refRho = rho;
        refVel = vel3;
      } else {
        CAPTURE(static_cast<int>(combo.streaming));
        CAPTURE(static_cast<int>(combo.storage));
        CHECK(maxFieldDiff(rho, refRho) < 1e-6);
        CHECK(maxFieldDiff(vel3, refVel) < 1e-6);
      }
    }
  }
}

TEST_CASE("LBM periodic edge fast path matches slow path") {
  // 周期境界の端セルを fast path に入れる修正 (halo コピー pass) が、
  // 従来動作 (LBM_BENCH_NO_PERIODIC_FAST: 端セルは slow path) と
  // 一致すること。固体を端に置いて fast/slow が混在するケースと、
  // 周期軸が 1 軸だけ (他軸は壁) のケースも含める。
  Harness h;
  auto maxFieldDiff = [](const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0.0;
    for(size_t i = 0; i < a.size(); ++i)
      d = std::max(d, std::abs(static_cast<double>(a[i]) - b[i]));
    return d;
  };
  struct Case {
    LBMLattice lattice;
    int nx, ny, nz;
    std::array<bool, 3> periodic;
    bool solidAtEdge;
  };
  const Case cases[] = {
      {LBMLattice::D3Q19, 32, 24, 24, {true, true, true}, false},
      {LBMLattice::D3Q19, 32, 24, 24, {true, true, true}, true},
      {LBMLattice::D3Q19, 32, 24, 24, {true, false, false}, true},
      {LBMLattice::D2Q9, 48, 32, 1, {true, true, true}, true},
      {LBMLattice::D3Q27, 24, 20, 20, {true, true, true}, true},
  };
  int caseIdx = 0;
  for(const Case& c : cases) {
    ++caseIdx;
    for(auto streaming : {LBMStreaming::AA, LBMStreaming::AB})
      // FP16 と偶数ステップは代表ケースのみ (シェーダーコンパイル削減)
      for(auto storage : (caseIdx <= 2
                              ? std::vector<LBMStorage>{LBMStorage::FP32,
                                                          LBMStorage::FP16}
                              : std::vector<LBMStorage>{LBMStorage::FP32}))
        for(int steps : (caseIdx == 1 ? std::vector<int>{30, 31}
                                      : std::vector<int>{31})) {
          std::vector<float> refRho, refVel;
          for(int variant = 0; variant < 2; ++variant) {
            LBMConfig cfg = baseConfig(c.lattice, c.nx, c.ny, c.nz);
            cfg.streaming = streaming;
            cfg.storage = storage;
            cfg.periodic = c.periodic;
            LBMEngine engine;
            engine.config = cfg;
            if(variant == 0) engine.benchDefines = {"LBM_BENCH_NO_PERIODIC_FAST"};
            if(c.solidAtEdge) {
              std::vector<uint8_t> mask(engine.cells(), 0);
              for(int z = 0; z < c.nz; ++z)
                for(int y = 0; y < c.ny; ++y)
                  for(int x = 0; x < c.nx; ++x) {
                    // x=0 面に接する球と中央の球 (端の fast/slow 混在を作る)
                    const double d0 = x * x + (y - c.ny / 2) * (y - c.ny / 2) +
                                      (z - c.nz / 2) * (z - c.nz / 2);
                    const double dx = x - c.nx / 2, dy = y - c.ny / 2, dz = z - c.nz / 2;
                    if(d0 < 16 || dx * dx + dy * dy + dz * dz < 16)
                      mask[x + c.nx * (y + c.ny * z)] = 1;
                  }
              engine.setSolidMask(mask);
            }
            engine.initializeField([](int x, int y, int z, double& rho,
                                      std::array<double, 3>& u) {
              rho = 1.0 + 0.01 * std::sin(0.3 * x + 0.2 * y);
              u = {0.05 * std::sin(0.2 * y + 0.1 * z), 0.03 * std::cos(0.25 * x),
                   0.02 * std::sin(0.15 * x + 0.3 * z)};
            });
            h.initEngine(engine);
            h.run(engine, steps);
            std::vector<float> rho, vel;
            engine.computeMacroscopicAndReadback(rho, vel);
            CHECK(engine.computeStats().finite);
            engine.cleanup();
            if(variant == 0) {
              refRho = rho;
              refVel = vel;
            } else {
              CAPTURE(static_cast<int>(c.lattice));
              CAPTURE(static_cast<int>(streaming));
              CAPTURE(static_cast<int>(storage));
              CAPTURE(steps);
              // fast/slow は演算順序が違うため丸めがずれる。FP16 は格納の
              // 丸めで拡大し、実 GPU では既存の slow 経路どうしでも 1.5e-5 ずれる
              const double tol = storage == LBMStorage::FP16 ? 1e-4 : 1e-6;
              CHECK(maxFieldDiff(rho, refRho) < tol);
              CHECK(maxFieldDiff(vel, refVel) < tol);
            }
          }
        }
  }
}

TEST_CASE("LBM wall lean slow path matches legacy slow path (wall/solid cases)") {
  // 既定の lean slow path (オフセット添字化 + 「壁面のみ slow」印 0x40 で
  // 近傍 flag 読み省略) と、slow_list (AA + FP16 では既定、他構成では
  // LBM_BENCH_SLOW_LIST で強制) が、従来 slow path
  // (LBM_BENCH_NO_WALL_LEAN) と一致すること。
  // 演算順序・書き込み先は通常 slow path と同一なのでビット一致を期待するが、
  // 実 GPU の丸め差を考慮し FP32 1e-6 / FP16 1e-4 (既存教訓) で判定する。
  Harness h;
  auto maxFieldDiff = [](const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0.0;
    for(size_t i = 0; i < a.size(); ++i)
      d = std::max(d, std::abs(static_cast<double>(a[i]) - b[i]));
    return d;
  };
  struct Result {
    std::vector<float> rho, vel;
    std::array<double, 3> force{0.0, 0.0, 0.0};
  };
  // kind: 0=cavity 移動壁+固体力, 1=channel 周期+壁+体積力,
  //       2=Zou-He 円柱+移動固体速度+固体力, 3=球固体+周期,
  //       4=cavity+移動球 Collider (印が再構築範囲で消える経路)
  // mode: 0=既定 lean, 1=従来 slow path, 3=slow_list 強制
  auto runCase = [&](int kind, LBMStreaming streaming, LBMStorage storage,
                     int mode) {
    LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 32, 24, 24);
    cfg.streaming = streaming;
    cfg.storage = storage;
    std::vector<uint8_t> mask(static_cast<size_t>(32) * 24 * 24, 0);
    std::array<double, 3> initU{0.03, 0.0, 0.0};
    if(kind == 0 || kind == 4) {
      cfg.periodic = {false, false, false};
      cfg.faces[5].velocity = {0.05, 0.0, 0.0}; // 蓋 (+z 面) 移動壁
      cfg.computeSolidForce = (kind == 0);
      initU = {0.0, 0.0, 0.0};
    } else if(kind == 1) {
      cfg.periodic = {true, false, false};
      cfg.bodyForce = {1e-5, 0.0, 0.0};
    } else if(kind == 2) {
      cfg.periodic = {false, false, true};
      cfg.faces[0].type = LBMFaceBC::ZouHeVelocity;
      cfg.faces[0].velocity = {0.05, 0.0, 0.0};
      cfg.faces[1].type = LBMFaceBC::ZouHeDensity;
      cfg.faces[1].density = 1.0;
      cfg.solidVelocity = {0.0, 0.02, 0.0}; // 静的固体の壁速度経路
      cfg.computeSolidForce = true;
      initU = {0.05, 0.0, 0.0};
      for(int z = 0; z < 24; ++z)
        for(int y = 0; y < 24; ++y)
          for(int x = 0; x < 32; ++x) {
            const double dx = x + 0.5 - 12.0, dy = y + 0.5 - 12.0;
            if(dx * dx + dy * dy < 36.0) mask[x + 32 * (y + 24 * z)] = 1;
          }
    } else {
      cfg.bodyForce = {1e-5, 0.0, 0.0};
      for(int z = 0; z < 24; ++z)
        for(int y = 0; y < 24; ++y)
          for(int x = 0; x < 32; ++x) {
            const double dx = x + 0.5 - 16.0, dy = y + 0.5 - 12.0,
                         dz = z + 0.5 - 12.0;
            if(dx * dx + dy * dy + dz * dz < 36.0) mask[x + 32 * (y + 24 * z)] = 1;
          }
    }
    LBMEngine engine;
    engine.config = cfg;
    if(mode == 1) engine.benchDefines = {"LBM_BENCH_NO_WALL_LEAN"};
    if(mode == 3) engine.benchDefines = {"LBM_BENCH_SLOW_LIST"};
    engine.setSolidMask(mask);
    engine.initializeUniform(1.0, initU);
    h.initEngine(engine);
    if(kind == 4) {
      // 壁際を移動する球 Collider: AABB 再構築範囲内では壁面のみ印が
      // 消え、範囲外の壁セルでは印が残る。どちらも base と一致すること。
      for(int chunk = 0; chunk < 4; ++chunk) {
        ColliderSet cols;
        cols.addSphere({10.0f + 1.5f * chunk, 8.0f, 12.0f}, 4.0f, 0.3f, 0.0f,
                       {0.01f, 0.0f, 0.0f});
        engine.setColliders(cols);
        h.run(engine, 8); // 合計 32 step (偶奇両相)
      }
    } else {
      h.run(engine, 31); // 奇数 step で AA 両相を通す
    }
    Result res;
    engine.computeMacroscopicAndReadback(res.rho, res.vel);
    if(cfg.computeSolidForce) res.force = engine.solidForce();
    CHECK(engine.computeStats().finite);
    engine.cleanup();
    return res;
  };
  for(int kind = 0; kind < 5; ++kind)
    for(auto streaming : {LBMStreaming::AA, LBMStreaming::AB})
      // FP16 は代表ケース (cavity / Zou-He 円柱 / Collider) のみ
      for(auto storage : (kind == 0 || kind == 2 || kind == 4
                              ? std::vector<LBMStorage>{LBMStorage::FP32,
                                                          LBMStorage::FP16}
                              : std::vector<LBMStorage>{LBMStorage::FP32})) {
        const Result ref = runCase(kind, streaming, storage, 1);
        // slow_list 強制は Collider 併用でも GPU リスト構築で動く
        for(int mode : {0, 3}) {
          const Result got = runCase(kind, streaming, storage, mode);
          CAPTURE(kind);
          CAPTURE(mode);
          CAPTURE(static_cast<int>(streaming));
          CAPTURE(static_cast<int>(storage));
          const double tol = storage == LBMStorage::FP16 ? 1e-4 : 1e-6;
          CHECK(maxFieldDiff(got.rho, ref.rho) < tol);
          CHECK(maxFieldDiff(got.vel, ref.vel) < tol);
          // 固体力は表面セル全体の和なので FP16 の丸め (1 セルあたり
          // 1e-4 級) が集積する。場の閾値とは別に和の規模で判定する。
          const double forceTol = storage == LBMStorage::FP16 ? 5e-3 : 1e-6;
          for(int a = 0; a < 3; ++a)
            CHECK(std::abs(got.force[a] - ref.force[a]) < forceTol);
        }
      }
  // 周期軸寸法 < 最大速度では lean を自動で外して従来 slow path で動く
  // (既定化に伴い、以前の理由付きエラーからフォールバックに変更)
  {
    LBMConfig cfg = baseConfig(LBMLattice::D3Q39, 2, 16, 16);
    LBMEngine engine;
    engine.config = cfg;
    engine.initializeUniform(1.0, {0.0, 0.0, 0.0});
    h.initEngine(engine);
    h.run(engine, 4);
    CHECK(engine.computeStats().finite);
    engine.cleanup();
  }
}

TEST_CASE("LBM slow list default: AA+FP16 only, fallback, matches legacy") {
  // slow_list は AA + FP16 のみ既定有効 (実 GPU 実測: cavity AA_FP16
  // +69% / zouhe AA_FP16 +34%、AB は -7〜8%)。sparse / decomposition
  // 時は従来の単一 dispatch にフォールバックし、結果は従来経路
  // (LBM_BENCH_NO_SLOW_LIST) と一致すること。Collider 併用時は
  // リストを GPU 構築して有効のまま。FP16 の閾値は
  // 実 GPU の丸め差を考慮した既存教訓の 1e-4 (lavapipe の一致だけで
  // 決めない)。
  Harness h;
  auto maxFieldDiff = [](const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0.0;
    for(size_t i = 0; i < a.size(); ++i)
      d = std::max(d, std::abs(static_cast<double>(a[i]) - b[i]));
    return d;
  };

  // ── 有効条件マトリクス ──────────────────────────────────────────────
  auto checkActive = [&](LBMConfig cfg, std::vector<std::string> bench,
                         bool colliderBeforeInit, bool expected) {
    LBMEngine engine;
    engine.config       = cfg;
    engine.benchDefines = bench;
    engine.initializeUniform(1.0, {0.01, 0.0, 0.0});
    if(colliderBeforeInit) {
      ColliderSet cols;
      cols.addSphere({8.0f, 8.0f, 8.0f}, 3.0f);
      engine.setColliders(cols);
    }
    h.initEngine(engine);
    CHECK(engine.slowListActive() == expected);
    h.run(engine, 2);
    CHECK(engine.computeStats().finite);
    engine.cleanup();
  };
  {
    LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 16, 16, 16);
    cfg.singleDispatch = false; // slow_list 経路を検証する
    cfg.periodic  = {false, false, false}; // 壁あり (slow セルが存在する)
    cfg.streaming = LBMStreaming::AA;
    cfg.storage   = LBMStorage::FP16;
    checkActive(cfg, {}, false, true); // AA + FP16: 既定有効
    checkActive(cfg, {"LBM_BENCH_NO_SLOW_LIST"}, false, false);
    { LBMConfig c = cfg; c.singleDispatch = true; checkActive(c, {}, false, false); }
    checkActive(cfg, {}, true, true); // Collider: GPU リスト構築で有効
    LBMConfig c = cfg;
    c.storage   = LBMStorage::FP32;
    checkActive(c, {}, false, false); // AA + FP32: 無効
    c           = cfg;
    c.streaming = LBMStreaming::AB;
    checkActive(c, {}, false, false); // AB + FP16: 無効 (実測 -7〜8%)
    c.storage = LBMStorage::FP32;
    checkActive(c, {}, false, false);              // AB + FP32: 無効
    checkActive(c, {"LBM_BENCH_SLOW_LIST"}, false, true); // 強制有効化
    c           = cfg;
    c.brickSize = 8;
    checkActive(c, {}, false, false); // sparse: フォールバック
    c       = cfg;
    c.tiles = {2, 1, 1};
    checkActive(c, {}, false, false); // decomposition: フォールバック
  }
  // 強制有効化とフォールバック条件の併用・矛盾する bench define は弾く
  {
    LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 16, 16, 16);
    cfg.singleDispatch = false; // slow_list 経路を検証する
    cfg.brickSize = 8;
    LBMEngine engine;
    engine.config       = cfg;
    engine.benchDefines = {"LBM_BENCH_SLOW_LIST"};
    h.initCtx();
    CHECK_THROWS(engine.init(h.ctx.device, h.ctx.allocator, h.ctx.descriptorPool,
                             h.ctx.commandPool, h.ctx.computeQueue, SHADERS,
                             h.ctx.supportsFp16Native));
    LBMEngine engine2;
    engine2.config       = baseConfig(LBMLattice::D3Q19, 16, 16, 16);
    engine2.benchDefines = {"LBM_BENCH_SLOW_LIST", "LBM_BENCH_NO_SLOW_LIST"};
    CHECK_THROWS(engine2.init(h.ctx.device, h.ctx.allocator,
                              h.ctx.descriptorPool, h.ctx.commandPool,
                              h.ctx.computeQueue, SHADERS,
                              h.ctx.supportsFp16Native));
  }

  // ── 既定 (slow_list) vs 従来経路の一致: cavity / Zou-He 円柱 ────────
  // kind: 0=cavity 移動壁+固体力, 1=Zou-He 円柱+固体力, 2=周期空箱
  // (slow セル 0)。偶数/奇数ステップ両方で比較する (AA 両相)。
  struct Result {
    std::vector<float> rho, vel;
    std::array<double, 3> force{0.0, 0.0, 0.0};
    uint32_t slowCells = 0;
    size_t auxiliary   = 0;
  };
  auto runCase = [&](int kind, int steps, bool noSlowList) {
    LBMConfig cfg  = baseConfig(LBMLattice::D3Q19, 32, 24, 24);
    cfg.singleDispatch = false; // slow_list 経路を検証する
    cfg.streaming  = LBMStreaming::AA;
    cfg.storage    = LBMStorage::FP16;
    std::vector<uint8_t> mask(static_cast<size_t>(32) * 24 * 24, 0);
    std::array<double, 3> initU{0.03, 0.0, 0.0};
    if(kind == 0) {
      cfg.periodic          = {false, false, false};
      cfg.faces[5].velocity = {0.05, 0.0, 0.0};
      cfg.computeSolidForce = true;
      initU                 = {0.0, 0.0, 0.0};
    } else if(kind == 1) {
      cfg.periodic        = {false, false, true};
      cfg.faces[0].type   = LBMFaceBC::ZouHeVelocity;
      cfg.faces[0].velocity = {0.05, 0.0, 0.0};
      cfg.faces[1].type     = LBMFaceBC::ZouHeDensity;
      cfg.faces[1].density  = 1.0;
      cfg.computeSolidForce = true;
      initU                 = {0.05, 0.0, 0.0};
      for(int z = 0; z < 24; ++z)
        for(int y = 0; y < 24; ++y)
          for(int x = 0; x < 32; ++x) {
            const double dx = x + 0.5 - 12.0, dy = y + 0.5 - 12.0;
            if(dx * dx + dy * dy < 36.0) mask[x + 32 * (y + 24 * z)] = 1;
          }
    }
    // kind 2 は baseConfig の全周期・固体なし (全セル fast)
    LBMEngine engine;
    engine.config = cfg;
    if(noSlowList) engine.benchDefines = {"LBM_BENCH_NO_SLOW_LIST"};
    engine.setSolidMask(mask);
    engine.initializeUniform(1.0, initU);
    h.initEngine(engine);
    CHECK(engine.slowListActive() == !noSlowList);
    Result res;
    res.slowCells = engine.slowCellCount();
    res.auxiliary = engine.memoryReport().auxiliaryBytes;
    h.run(engine, steps);
    engine.computeMacroscopicAndReadback(res.rho, res.vel);
    if(cfg.computeSolidForce) res.force = engine.solidForce();
    CHECK(engine.computeStats().finite);
    engine.cleanup();
    return res;
  };
  for(int kind = 0; kind < 3; ++kind)
    for(int steps : {31, 32}) { // 奇数/偶数 (AA 両相)
      const Result got = runCase(kind, steps, false);
      const Result ref = runCase(kind, steps, true);
      CAPTURE(kind);
      CAPTURE(steps);
      CHECK(maxFieldDiff(got.rho, ref.rho) < 1e-4);
      CHECK(maxFieldDiff(got.vel, ref.vel) < 1e-4);
      for(int a = 0; a < 3; ++a)
        CHECK(std::abs(got.force[a] - ref.force[a]) < 5e-3);
      if(kind == 2) {
        CHECK(got.slowCells == 0); // 全セル fast: slow dispatch なし
      } else {
        CHECK(got.slowCells > 0);
        CHECK(ref.slowCells == 0);
        // 静的リストは実際の slow セル数まで縮小して確保する
        CHECK(got.auxiliary ==
              ref.auxiliary + size_t(got.slowCells) * 4);
      }
    }

  // ── Collider 併用 (init 前 / init 後) ───────────────────────────────
  // GPU リスト構築で slow_list が有効なまま動き、結果が従来経路と
  // 一致すること。
  auto runCollider = [&](bool colliderBeforeInit, bool noSlowList) {
    LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 24, 24, 24);
    cfg.singleDispatch = false; // slow_list 経路を検証する
    cfg.periodic  = {false, false, false};
    cfg.streaming = LBMStreaming::AA;
    cfg.storage   = LBMStorage::FP16;
    LBMEngine engine;
    engine.config = cfg;
    if(noSlowList) engine.benchDefines = {"LBM_BENCH_NO_SLOW_LIST"};
    engine.initializeUniform(1.0, {0.0, 0.0, 0.0});
    ColliderSet cols;
    cols.addSphere({12.0f, 12.0f, 12.0f}, 4.0f, 0.3f, 0.0f, {0.01f, 0.0f, 0.0f});
    if(colliderBeforeInit) engine.setColliders(cols);
    h.initEngine(engine);
    CHECK(engine.slowListActive() == !noSlowList);
    h.run(engine, 5);
    if(!colliderBeforeInit) {
      engine.setColliders(cols); // GPU リスト構築経路へ切り替わる
      CHECK(engine.slowListActive() == !noSlowList);
    }
    h.run(engine, 26); // 合計 31 step (奇数)
    std::vector<float> rho, vel;
    engine.computeMacroscopicAndReadback(rho, vel);
    CHECK(engine.computeStats().finite);
    engine.cleanup();
    return vel;
  };
  for(bool before : {true, false}) {
    const std::vector<float> got = runCollider(before, false);
    const std::vector<float> ref = runCollider(before, true);
    CAPTURE(before);
    CHECK(maxFieldDiff(got, ref) < 1e-4);
  }

  // ── 分割バッファ併用 ────────────────────────────────────────────────
  {
    auto runSplit = [&](bool noSlowList) {
      LBMConfig cfg  = baseConfig(LBMLattice::D3Q19, 20, 20, 20);
      cfg.singleDispatch = false; // slow_list 経路を検証する
      cfg.periodic   = {false, false, false};
      cfg.streaming  = LBMStreaming::AA;
      cfg.storage    = LBMStorage::FP16;
      cfg.maxBufferBytes = 32 * 1024; // 分割バッファ強制
      LBMEngine engine;
      engine.config = cfg;
      if(noSlowList) engine.benchDefines = {"LBM_BENCH_NO_SLOW_LIST"};
      engine.initializeUniform(1.0, {0.03, 0.0, 0.0});
      h.initEngine(engine, false); // packed FP16 経路でも確認する
      CHECK(engine.splitBuffers());
      CHECK(engine.slowListActive() == !noSlowList);
      h.run(engine, 21);
      std::vector<float> rho, vel;
      engine.computeMacroscopicAndReadback(rho, vel);
      CHECK(engine.computeStats().finite);
      engine.cleanup();
      return vel;
    };
    CHECK(maxFieldDiff(runSplit(false), runSplit(true)) < 1e-4);
  }
}

TEST_CASE("LBM collider AABB dispatch keeps the static moving wall velocity") {
  // Collider から離れた静的固体も config.solidVelocity で動き続ける
  Harness h;
  constexpr int N = 48;
  auto run = [&](bool full) {
    LBMConfig cfg   = baseConfig(LBMLattice::D2Q9, N, N, 1);
    cfg.solidVelocity = {0.05, 0.0, 0.0};
    LBMEngine engine;
    engine.config = cfg;
    if(full) engine.benchDefines = {"LBM_BENCH_COLLIDER_FULL"};
    std::vector<uint8_t> mask(N * N, 0);
    for(int x = 0; x < N; ++x) mask[x + N * 4] = 1;
    engine.setSolidMask(mask);
    engine.initializeUniform(1.0, {0.0, 0.0, 0.0});
    h.initEngine(engine);
    ColliderSet cols;
    cols.addSphere({24.0f, 36.0f, 0.5f}, 3.0f);
    engine.setColliders(cols);
    h.run(engine, 40);
    std::vector<float> rho, vel;
    engine.computeMacroscopicAndReadback(rho, vel);
    engine.cleanup();
    return vel;
  };
  const std::vector<float> full = run(true);
  const std::vector<float> aabb = run(false);
  double maxDiff = 0.0;
  for(size_t i = 0; i < full.size(); ++i)
    maxDiff = std::max(maxDiff, static_cast<double>(std::abs(full[i] - aabb[i])));
  CHECK(full[(24 + N * 5) * 3] > 0.01f); // 壁の隣の流体が引きずられる
  CHECK(maxDiff < 1e-6);
}

// ── Phase 2 項目1: 分割バッファ ─────────────────────────────────────────────
// config.maxBufferBytes を小さくして小格子でも分割経路 (LBM_SPLIT_BUFFERS)
// を強制し、分割なしと結果が一致すること (メモリ配置だけの変更なので
// 丸めの範囲で一致する) と、上限・予算の理由付きエラーを検証する。
namespace {

struct SplitResult {
  std::vector<float> rho, vel, pops;
  std::array<double, 3> force{0.0, 0.0, 0.0};
  bool split = false;
  size_t chunk = 0;
  LBMMemoryReport report;
};

double maxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  double d = 0.0;
  for(size_t i = 0; i < a.size(); ++i)
    d = std::max(d, std::abs(static_cast<double>(a[i]) - b[i]));
  return d;
}

void checkSplitMatches(const SplitResult& ref, const SplitResult& got,
                       size_t expectedChunk) {
  CHECK(!ref.split);
  CHECK(got.split);
  CHECK(got.chunk == expectedChunk);
  // 分割の有無でシェーダーのコードが変わるため、実 GPU では丸めが数 ulp ずれることがある
  CHECK(maxAbsDiff(got.rho, ref.rho) < 1e-6);
  CHECK(maxAbsDiff(got.vel, ref.vel) < 1e-6);
  CHECK(maxAbsDiff(got.pops, ref.pops) < 1e-6);
  CHECK(got.force == ref.force);
  CHECK(got.report.totalBytes == ref.report.totalBytes);
  CHECK(got.report.bytesPerCell == ref.report.bytesPerCell);
}

} // namespace

TEST_CASE("LBM split buffers match single buffer (AA/AB, FP32/FP16)") {
  Harness h;
  h.initCtx();
  struct Combo {
    LBMLattice lattice;
    int nx, ny, nz;
    LBMStreaming streaming;
    LBMStorage storage;
    bool fp16Native;
    size_t maxBufferBytes;
  };
  const Combo combos[] = {
      // AA FP32 D3Q19: plane 内分割 (nChunks=2) + macro/initField 分割
      {LBMLattice::D3Q19, 24, 24, 24, LBMStreaming::AA, LBMStorage::FP32,
       true, 64 * 1024},
      // AB FP32 D2Q9: plane 内分割
      {LBMLattice::D2Q9, 64, 64, 1, LBMStreaming::AB, LBMStorage::FP32,
       true, 16 * 1024},
      // AA FP16 packed D3Q19: 方向ペア plane の分割 + atomic 半ワード更新
      {LBMLattice::D3Q19, 20, 20, 20, LBMStreaming::AA, LBMStorage::FP16,
       false, 32 * 1024},
      // AB FP16 packed D2Q9
      {LBMLattice::D2Q9, 64, 64, 1, LBMStreaming::AB, LBMStorage::FP16,
       false, 16 * 1024},
      // AA FP16 native D3Q7 (デバイス対応時のみ)
      {LBMLattice::D3Q7, 24, 24, 24, LBMStreaming::AA, LBMStorage::FP16,
       true, 32 * 1024},
  };
  for(const Combo& combo : combos) {
    const auto& info = lbmLatticeInfo(combo.lattice);
    CAPTURE(std::string(info.name));
    CAPTURE(static_cast<int>(combo.streaming));
    CAPTURE(static_cast<int>(combo.storage));
    CAPTURE(combo.fp16Native);
    if(combo.storage == LBMStorage::FP16 && combo.fp16Native &&
       !h.ctx.supportsFp16Native) {
      MESSAGE("FP16 native not supported on this device; skipping native combo");
      continue;
    }
    SplitResult results[2];
    for(int variant = 0; variant < 2; ++variant) {
      LBMConfig cfg = baseConfig(combo.lattice, combo.nx, combo.ny, combo.nz);
      cfg.streaming   = combo.streaming;
      cfg.storage     = combo.storage;
      if(variant == 1) cfg.maxBufferBytes = combo.maxBufferBytes;
      LBMEngine engine;
      engine.config = cfg;
      // 静的固体マスクで slow path も通す
      std::vector<uint8_t> mask(engine.cells(), 0);
      for(int z = 0; z < combo.nz; ++z)
        for(int y = 0; y < combo.ny; ++y)
          for(int x = 0; x < combo.nx; ++x) {
            const int dx = x - combo.nx / 2, dy = y - combo.ny / 2;
            const int dz = (info.dim == 3) ? z - combo.nz / 2 : 0;
            if(dx * dx + dy * dy + dz * dz < 16)
              mask[x + combo.nx * (y + combo.ny * z)] = 1;
          }
      engine.setSolidMask(mask);
      engine.initializeField(
          [&](int x, int y, int z, double& rho, std::array<double, 3>& u) {
            rho = 1.0 + 0.01 * std::sin(2.0 * PI * x / combo.nx);
            u   = {0.03 * std::sin(2.0 * PI * y / combo.ny),
                   0.02 * std::cos(2.0 * PI * x / combo.nx),
                   info.dim == 3 ? 0.01 * std::sin(2.0 * PI * z / combo.nz)
                                 : 0.0};
          });
      h.initEngine(engine, combo.fp16Native);
      h.run(engine, 21); // AA 奇相でも比較する
      SplitResult& r = results[variant];
      engine.computeMacroscopicAndReadback(r.rho, r.vel);
      engine.readPopulations(r.pops);
      r.split  = engine.splitBuffers();
      r.chunk  = engine.chunkBytes();
      r.report = engine.memoryReport();
      engine.cleanup();
    }
    checkSplitMatches(results[0], results[1], combo.maxBufferBytes);
  }
}

TEST_CASE("LBM split buffers with Zou-He, solid force, collider, emitter, "
          "sparse, decomposition") {
  Harness h;
  h.initCtx();

  // Zou-He 入口/出口 + 固体力 (force scratch / partials の分割を含む)
  {
    SplitResult results[2];
    for(int variant = 0; variant < 2; ++variant) {
      LBMConfig cfg = baseConfig(LBMLattice::D2Q9, 48, 24, 1);
      cfg.periodic           = {false, false, true};
      cfg.faces[0].type      = LBMFaceBC::ZouHeVelocity;
      cfg.faces[0].velocity  = {0.05, 0.0, 0.0};
      cfg.faces[1].type      = LBMFaceBC::ZouHeDensity;
      cfg.faces[1].density   = 1.0;
      cfg.computeSolidForce  = true;
      if(variant == 1) cfg.maxBufferBytes = 4 * 1024;
      LBMEngine engine;
      engine.config = cfg;
      std::vector<uint8_t> mask(engine.cells(), 0);
      for(int y = 0; y < 24; ++y)
        for(int x = 0; x < 48; ++x) {
          const int dx = x - 24, dy = y - 12;
          if(dx * dx + dy * dy < 16) mask[x + 48 * y] = 1;
        }
      engine.setSolidMask(mask);
      engine.initializeUniform(1.0, {0.03, 0.0, 0.0});
      h.initEngine(engine);
      h.run(engine, 30);
      SplitResult& r = results[variant];
      engine.computeMacroscopicAndReadback(r.rho, r.vel);
      engine.readPopulations(r.pops);
      r.force  = engine.solidForce();
      r.split  = engine.splitBuffers();
      r.chunk  = engine.chunkBytes();
      r.report = engine.memoryReport();
      engine.cleanup();
    }
    checkSplitMatches(results[0], results[1], 4 * 1024);
    CHECK(results[0].force[0] != 0.0); // 固体力が実際に働いている
  }

  // Collider (移動球 + メッシュ SDF) + Emitter
  // (baseFlags / wallVel / プリミティブ配列 / SDF の分割を含む)
  {
    SplitResult results[2];
    for(int variant = 0; variant < 2; ++variant) {
      LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 20, 20, 20);
      if(variant == 1) cfg.maxBufferBytes = 64 * 1024;
      LBMEngine engine;
      engine.config   = cfg;
      engine.cellSize = 0.1f;
      engine.dt       = 0.1f;
      engine.initializeUniform(1.0, {0.04, 0.0, 0.0});
      auto emitter           = std::make_shared<SphereEmitter>();
      emitter->center        = {0.5f, 1.0f, 1.0f};
      emitter->radius        = 0.3f;
      emitter->inflowVelocity = {0.1f, 0.0f, 0.0f};
      emitter->velRate       = 50.0f;
      emitter->step_count    = 0;
      engine.addEmitter(emitter);
      h.initEngine(engine);
      LocalMeshSDF grid;
      grid.res      = 32; // 32^3 * 4B = 128 KiB (分割時は 2 チャンク)
      grid.cellSize = 0.05f;
      grid.localMin = {-0.8f, -0.8f, -0.8f};
      grid.data.resize(32 * 32 * 32);
      for(int z = 0; z < 32; ++z)
        for(int y = 0; y < 32; ++y)
          for(int x = 0; x < 32; ++x) {
            const glm::vec3 p = grid.localMin + glm::vec3(x, y, z) * grid.cellSize;
            const glm::vec3 d = glm::abs(p) - glm::vec3(0.3f);
            grid.data[x + 32 * (y + 32 * z)] =
                glm::length(glm::max(d, glm::vec3(0.0f))) +
                std::min(std::max(d.x, std::max(d.y, d.z)), 0.0f);
          }
      const uint32_t sdfIdx = engine.uploadColliderMeshSDF(grid);
      const glm::vec3 start{1.0f, 1.0f, 1.0f};
      const glm::vec3 vel{0.02f, 0.0f, 0.0f};
      for(int chunk = 0; chunk < 4; ++chunk) {
        ColliderSet cols;
        cols.addSphere(start + vel * (engine.dt * 5.0f * chunk), 0.4f, 0.3f,
                       0.0f, vel);
        cols.addMeshSDF(sdfIdx, grid, {1.5f, 1.5f, 1.0f}, glm::quat(1, 0, 0, 0));
        engine.setColliders(cols);
        h.run(engine, 5);
      }
      engine.clearColliders(); // 静的 flags へ戻す経路も通す
      h.run(engine, 5);
      SplitResult& r = results[variant];
      engine.computeMacroscopicAndReadback(r.rho, r.vel);
      engine.readPopulations(r.pops);
      r.split  = engine.splitBuffers();
      r.chunk  = engine.chunkBytes();
      r.report = engine.memoryReport();
      engine.cleanup();
    }
    checkSplitMatches(results[0], results[1], 64 * 1024);
  }

  // sparse brick (brick リストの分割経路を含む。予算ちょうど 48 本)
  {
    SplitResult results[2];
    for(int variant = 0; variant < 2; ++variant) {
      LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 24, 24, 24);
      cfg.brickSize   = 6;
      if(variant == 1) cfg.maxBufferBytes = 64 * 1024;
      LBMEngine engine;
      engine.config = cfg;
      std::vector<uint8_t> mask(engine.cells(), 0);
      for(int z = 0; z < 24; ++z)
        for(int y = 0; y < 24; ++y)
          for(int x = 12; x < 24; ++x) mask[x + 24 * (y + 24 * z)] = 1;
      engine.setSolidMask(mask);
      engine.initializeField(
          [](int x, int, int, double& rho, std::array<double, 3>& u) {
            rho = 1.0;
            u   = {0.03, 0.01 * std::sin(2.0 * PI * x / 24), 0.0};
          });
      h.initEngine(engine);
      h.run(engine, 15);
      SplitResult& r = results[variant];
      engine.computeMacroscopicAndReadback(r.rho, r.vel);
      engine.readPopulations(r.pops);
      r.split  = engine.splitBuffers();
      r.chunk  = engine.chunkBytes();
      r.report = engine.memoryReport();
      engine.cleanup();
    }
    checkSplitMatches(results[0], results[1], 64 * 1024);
  }

  // domain decomposition (AB、halo exchange の送り側チャンク参照を含む)
  {
    SplitResult results[2];
    for(int variant = 0; variant < 2; ++variant) {
      LBMConfig cfg = baseConfig(LBMLattice::D2Q9, 63, 64, 1);
      cfg.streaming   = LBMStreaming::AB;
      cfg.tiles       = {2, 1, 1}; // 不均等タイル (32 + 31)
      if(variant == 1) cfg.maxBufferBytes = 16 * 1024;
      LBMEngine engine;
      engine.config = cfg;
      engine.initializeField(
          [](int x, int y, int, double& rho, std::array<double, 3>& u) {
            rho = 1.0;
            u   = {0.03 * std::sin(2.0 * PI * y / 64),
                   0.02 * std::cos(2.0 * PI * x / 64), 0.0};
          });
      h.initEngine(engine);
      h.run(engine, 21);
      SplitResult& r = results[variant];
      engine.computeMacroscopicAndReadback(r.rho, r.vel);
      engine.readPopulations(r.pops);
      r.split  = engine.splitBuffers();
      r.chunk  = engine.chunkBytes();
      r.report = engine.memoryReport();
      engine.cleanup();
    }
    checkSplitMatches(results[0], results[1], 16 * 1024);
  }

  // init 後の初期場設定・固体マスク設定 (遅延確保の分割経路)
  {
    SplitResult results[2];
    for(int variant = 0; variant < 2; ++variant) {
      LBMConfig cfg = baseConfig(LBMLattice::D2Q9, 32, 32, 1);
      if(variant == 1) cfg.maxBufferBytes = 8 * 1024;
      LBMEngine engine;
      engine.config = cfg;
      engine.initializeUniform(1.0, {0.0, 0.0, 0.0});
      h.initEngine(engine);
      std::vector<uint8_t> mask(engine.cells(), 0);
      for(int y = 0; y < 32; ++y)
        for(int x = 0; x < 32; ++x) {
          const int dx = x - 16, dy = y - 16;
          if(dx * dx + dy * dy < 25) mask[x + 32 * y] = 1;
        }
      engine.setSolidMask(mask);
      engine.initializeField(
          [](int x, int y, int, double& rho, std::array<double, 3>& u) {
            rho = 1.0;
            u   = {0.03 * std::sin(2.0 * PI * y / 32),
                   0.02 * std::cos(2.0 * PI * x / 32), 0.0};
          });
      h.run(engine, 11);
      SplitResult& r = results[variant];
      engine.computeMacroscopicAndReadback(r.rho, r.vel);
      engine.readPopulations(r.pops);
      r.split  = engine.splitBuffers();
      r.chunk  = engine.chunkBytes();
      r.report = engine.memoryReport();
      engine.cleanup();
    }
    checkSplitMatches(results[0], results[1], 8 * 1024);
  }

  // FP16 native + Collider (flags ワード書きの分割経路、対応時のみ)
  if(h.ctx.supportsFp16Native) {
    SplitResult results[2];
    for(int variant = 0; variant < 2; ++variant) {
      LBMConfig cfg = baseConfig(LBMLattice::D3Q7, 16, 16, 16);
      cfg.storage     = LBMStorage::FP16;
      if(variant == 1) cfg.maxBufferBytes = 16 * 1024;
      LBMEngine engine;
      engine.config   = cfg;
      engine.cellSize = 0.1f;
      engine.dt       = 0.1f;
      engine.initializeUniform(1.0, {0.04, 0.0, 0.0});
      ColliderSet cols;
      cols.addSphere({0.8f, 0.8f, 0.8f}, 0.4f, 0.3f, 0.0f, {0.02f, 0.0f, 0.0f});
      engine.setColliders(cols); // init 前に有効化する経路
      h.initEngine(engine, true);
      h.run(engine, 10);
      SplitResult& r = results[variant];
      engine.computeMacroscopicAndReadback(r.rho, r.vel);
      engine.readPopulations(r.pops);
      r.split  = engine.splitBuffers();
      r.chunk  = engine.chunkBytes();
      r.report = engine.memoryReport();
      engine.cleanup();
    }
    checkSplitMatches(results[0], results[1], 16 * 1024);
  } else {
    MESSAGE("FP16 native not supported on this device; skipping native "
            "collider combo");
  }
}

TEST_CASE("LBM split buffer limits and budget errors") {
  Harness h;
  // maxBufferBytes が小さすぎる
  LBMConfig cfg = baseConfig(LBMLattice::D2Q9, 32, 32, 1);
  cfg.maxBufferBytes = 32;
  CHECK_THROWS(LBMEngine::validateConfig(cfg));
  // チャンクが細かすぎて bindless 48 本を超える
  cfg = baseConfig(LBMLattice::D3Q19, 64, 64, 64);
  cfg.streaming      = LBMStreaming::AB;
  cfg.maxBufferBytes = 64 * 1024;
  CHECK_THROWS(LBMEngine::validateConfig(cfg));
  // 全体セル数上限 (2^32-1)/4 は分割時も維持
  cfg = baseConfig(LBMLattice::D3Q19, 2000, 2000, 300);
  cfg.maxBufferBytes = 1024 * 1024;
  CHECK_THROWS(LBMEngine::validateConfig(cfg));
  // 軸長異常: ix*iy が int32 を超える薄い大面積ドメイン
  cfg = baseConfig(LBMLattice::D2Q9, 1, 800000000, 1);
  cfg.maxBufferBytes = 64 * 1024;
  CHECK_THROWS(LBMEngine::validateConfig(cfg));
  // タイル内部セル数の旧上限 (2^32-1)/Q: 分割なしでは弾き、
  // 分割を強制すれば通る (確保はしない validate のみ)
  cfg = baseConfig(LBMLattice::D3Q19, 700, 700, 700);
  cfg.storage        = LBMStorage::FP16;
  cfg.maxBufferBytes = size_t(64) << 30; // 分割しない
  CHECK_THROWS(LBMEngine::validateConfig(cfg));
  cfg.maxBufferBytes = size_t(1) << 30; // 分割する (チャンク 1 GiB)
  CHECK_NOTHROW(LBMEngine::validateConfig(cfg));

  // init 後に追加されるバッファが単一上限を超える場合は理由付きエラー。
  // Collider: D2Q5 FP16 native 4x4 は分布関数 (10 B/内部セル) と macro が
  // 上限以下だが wallVel (12 B/内部セル) が超える (native 対応時のみ)。
  h.initCtx();
  if(h.ctx.supportsFp16Native) {
    LBMConfig small = baseConfig(LBMLattice::D2Q5, 4, 4, 1);
    small.storage        = LBMStorage::FP16;
    small.maxBufferBytes = 400;
    LBMEngine engine;
    engine.config = small;
    engine.initializeUniform(1.0, {0.01, 0.0, 0.0});
    h.initEngine(engine, true);
    CHECK(!engine.splitBuffers());
    ColliderSet cols;
    cols.addSphere({2.0f, 2.0f, 0.0f}, 1.0f, 0.3f, 0.0f, {0.0f, 0.0f, 0.0f});
    CHECK_THROWS(engine.setColliders(cols));
    // エラー後もエンジンは従来どおり動く
    h.run(engine, 3);
    CHECK(engine.computeStats().finite);
    engine.cleanup();
  } else {
    MESSAGE("FP16 native not supported on this device; skipping collider "
            "fit error combo");
  }
  // メッシュ SDF: 上限以下で init した後に大きい SDF を渡すと弾く
  {
    LBMConfig small = baseConfig(LBMLattice::D2Q9, 8, 8, 1);
    small.maxBufferBytes = 4096;
    LBMEngine engine;
    engine.config = small;
    engine.initializeUniform(1.0, {0.01, 0.0, 0.0});
    h.initEngine(engine);
    CHECK(!engine.splitBuffers());
    LocalMeshSDF grid;
    grid.res      = 16;
    grid.cellSize = 0.5f;
    grid.localMin = {-4.0f, -4.0f, -4.0f};
    grid.data.assign(16 * 16 * 16, 1.0f); // 16 KiB > 上限 4 KiB
    CHECK_THROWS(engine.uploadColliderMeshSDF(grid));
    h.run(engine, 3);
    CHECK(engine.computeStats().finite);
    engine.cleanup();
  }

  // 上限が十分大きければ分割しない (既定構成と同一)
  {
    LBMConfig cfg2 = baseConfig(LBMLattice::D2Q9, 16, 16, 1);
    cfg2.maxBufferBytes = size_t(1) << 30;
    LBMEngine engine;
    engine.config = cfg2;
    engine.initializeUniform(1.0, {0.02, 0.0, 0.0});
    h.initEngine(engine);
    CHECK(!engine.splitBuffers());
    CHECK(engine.chunkBytes() == 0);
    h.run(engine, 5);
    CHECK(engine.computeStats().finite);
    engine.cleanup();
  }
}

namespace {
// 軸平行立方体 [lo,hi]^3 の 12 三角形 (外向き法線)
std::vector<MeshTriangle> cubeTriangles(glm::vec3 lo, glm::vec3 hi) {
  const glm::vec3 c[8] = {
      {lo.x, lo.y, lo.z}, {hi.x, lo.y, lo.z}, {hi.x, hi.y, lo.z},
      {lo.x, hi.y, lo.z}, {lo.x, lo.y, hi.z}, {hi.x, lo.y, hi.z},
      {hi.x, hi.y, hi.z}, {lo.x, hi.y, hi.z}};
  const int faces[6][4] = {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4},
                           {2, 3, 7, 6}, {0, 4, 7, 3}, {1, 2, 6, 5}};
  std::vector<MeshTriangle> tris;
  for(const auto& f : faces) {
    for(int k = 0; k < 2; ++k) {
      MeshTriangle tri;
      tri.v[0] = c[f[0]];
      tri.v[1] = c[f[1 + k]];
      tri.v[2] = c[f[2 + k]];
      tri.n = glm::normalize(glm::cross(tri.v[1] - tri.v[0], tri.v[2] - tri.v[0]));
      tris.push_back(tri);
    }
  }
  return tris;
}
// 球 (中心・半径) の lat/long 三角形分割 (外向き法線)
std::vector<MeshTriangle> sphereTriangles(glm::vec3 center, float radius,
                                          int nLat, int nLon) {
  auto point = [&](int i, int j) {
    const float theta = static_cast<float>(PI) * i / nLat;
    const float phi = 2.0f * static_cast<float>(PI) * (j % nLon) / nLon;
    return center + radius * glm::vec3(std::sin(theta) * std::cos(phi),
                                       std::sin(theta) * std::sin(phi),
                                       std::cos(theta));
  };
  std::vector<MeshTriangle> tris;
  for(int i = 0; i < nLat; ++i)
    for(int j = 0; j < nLon; ++j) {
      const glm::vec3 a = point(i, j), b = point(i, j + 1);
      const glm::vec3 c = point(i + 1, j + 1), d = point(i + 1, j);
      for(const auto& vs : {std::array<glm::vec3, 3>{a, d, c},
                            std::array<glm::vec3, 3>{a, c, b}}) {
        MeshTriangle tri;
        tri.v[0] = vs[0]; tri.v[1] = vs[1]; tri.v[2] = vs[2];
        const glm::vec3 cr = glm::cross(tri.v[1] - tri.v[0], tri.v[2] - tri.v[0]);
        tri.n = glm::length(cr) > 0.0f ? glm::normalize(cr) : glm::vec3(0.0f);
        tris.push_back(tri);
      }
    }
  return tris;
}
} // namespace

TEST_CASE("LBM STL GPU voxelization matches CPU bake, mask and collider") {
  Harness h;
  LBMEngine e;
  e.config = baseConfig(LBMLattice::D3Q19, 48, 48, 48);
  h.initEngine(e);

  // ASCII STL の読み込み (立方体)
  const auto cube = cubeTriangles({16, 16, 16}, {32, 32, 32});
  {
    std::ofstream f("/tmp/lbm_cube_ascii.stl");
    f << "solid cube\n";
    for(const auto& tri : cube) {
      f << " facet normal " << tri.n.x << ' ' << tri.n.y << ' ' << tri.n.z
        << "\n  outer loop\n";
      for(int i = 0; i < 3; ++i)
        f << "   vertex " << tri.v[i].x << ' ' << tri.v[i].y << ' '
          << tri.v[i].z << "\n";
      f << "  endloop\n endfacet\n";
    }
    f << "endsolid cube\n";
  }
  const auto loaded = loadSTL("/tmp/lbm_cube_ascii.stl");
  REQUIRE(loaded.size() == 12);

  // GPU ベイクと CPU ベイク (bakeLocalMeshSDF) の一致
  const auto sphere = sphereTriangles({0, 0, 0}, 10.0f, 16, 24);
  const LocalMeshSDF gpuGrid = e.bakeMeshSDFOnGPU(sphere, 32, 2.0f);
  const LocalMeshSDF cpuGrid = bakeLocalMeshSDF(sphere, 32, 2.0f);
  REQUIRE(gpuGrid.data.size() == cpuGrid.data.size());
  CHECK(std::abs(gpuGrid.cellSize - cpuGrid.cellSize) < 1e-6f);
  CHECK(glm::length(gpuGrid.localMin - cpuGrid.localMin) < 1e-5f);
  double maxDiff = 0.0;
  size_t signMismatch = 0;
  for(size_t i = 0; i < gpuGrid.data.size(); ++i) {
    maxDiff = std::max(maxDiff, static_cast<double>(
                                    std::abs(gpuGrid.data[i] - cpuGrid.data[i])));
    if((gpuGrid.data[i] < 0.0f) != (cpuGrid.data[i] < 0.0f) &&
       std::abs(cpuGrid.data[i]) > 1e-4f)
      ++signMismatch;
  }
  CHECK(maxDiff < 1e-4);
  CHECK(signMismatch == 0);

  // 体積: SDF 符号カウント × セル体積が解析体積に近い
  const auto sphereGrid = e.bakeMeshSDFOnGPU(sphere, 48, 2.0f);
  size_t inside = 0;
  for(float v : sphereGrid.data) inside += v < 0.0f ? 1 : 0;
  const double volume = inside * std::pow(sphereGrid.cellSize, 3);
  const double analytic = 4.0 / 3.0 * PI * 1000.0;
  CHECK(std::abs(volume - analytic) / analytic < 0.05);

  // 固体マスク: 立方体 STL と解析マスクが完全一致する
  e.setSolidMaskFromTriangles(loaded);
  std::vector<float> popsStl;
  e.readPopulations(popsStl);
  std::vector<uint8_t> analyticMask(48 * 48 * 48, 0);
  for(int z = 16; z < 32; ++z)
    for(int y = 16; y < 32; ++y)
      for(int x = 16; x < 32; ++x)
        analyticMask[x + 48 * (y + 48 * z)] = 1;
  e.setSolidMask(analyticMask);
  std::vector<float> popsAnalytic;
  e.readPopulations(popsAnalytic);
  REQUIRE(popsStl.size() == popsAnalytic.size());
  CHECK(popsStl == popsAnalytic);

  // Collider 接続: GPU ベイクした球を移動・回転させて流す
  const uint32_t sdfIdx = e.uploadColliderMeshSDF(gpuGrid);
  ColliderSet colliders;
  colliders.addMeshSDF(sdfIdx, gpuGrid, {24, 24, 24},
                       glm::angleAxis(0.5f, glm::normalize(glm::vec3(1, 2, 3))),
                       {0.01f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.001f});
  e.config.bodyForce = {1e-5, 0.0, 0.0};
  e.setColliders(colliders);
  e.initializeUniform(1.0, {0.05, 0.0, 0.0});
  h.run(e, 50);
  const auto stats = e.computeStats();
  CHECK(std::isfinite(stats.maxSpeed));
  CHECK(stats.maxSpeed < 0.3);

  // 不正入力は理由付きエラー
  CHECK_THROWS_AS(e.bakeMeshSDFOnGPU({}, 32, 2.0f), std::runtime_error);
  CHECK_THROWS_AS(e.bakeMeshSDFOnGPU(sphere, 4, 2.0f), std::runtime_error);
  CHECK_THROWS_AS(e.setSolidMaskFromTriangles({}), std::runtime_error);
  e.cleanup();
}

TEST_CASE("LBM GPU rendering: volume and Q iso-surface without field readback") {
  Harness h;
  h.initCtx();
  auto countNonBackground = [](const LBMRenderResult& img) {
    // 背景色 (0.05,0.07,0.10) の sRGB 化は概ね (65,74,89) 付近。
    // 左上隅ピクセルを背景として、それと違う画素を数える。
    size_t n = 0;
    for(size_t i = 0; i + 3 < img.rgba.size(); i += 4) {
      CHECK(img.rgba[i + 3] == 255);
      if(std::abs(static_cast<int>(img.rgba[i]) - img.rgba[0]) > 12 ||
         std::abs(static_cast<int>(img.rgba[i + 1]) - img.rgba[1]) > 12 ||
         std::abs(static_cast<int>(img.rgba[i + 2]) - img.rgba[2]) > 12)
        ++n;
    }
    return n;
  };

  // 均一流: 体積描画 (|u-uRef|=0) も Q 等値面 (Q=0) も背景だけになる
  {
    LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 24, 24, 24);
    LBMEngine engine;
    engine.config = cfg;
    engine.initializeUniform(1.0, {0.05, 0.0, 0.0});
    h.initEngine(engine);
    h.run(engine, 5);
    LBMRenderParams params;
    params.width = 64;
    params.height = 48;
    params.referenceVelocity = {0.05, 0.0, 0.0};
    params.mode = LBMRenderMode::Volume;
    const auto volume = engine.renderImage(params);
    CHECK(volume.rgba.size() == 64u * 48u * 4u);
    CHECK(volume.imageBytes >= 64u * 48u * 4u);
    CHECK(volume.renderMs >= 0.0);
    CHECK(countNonBackground(volume) == 0);
    params.mode = LBMRenderMode::QIso;
    params.qThreshold = 1e-6;
    const auto qiso = engine.renderImage(params);
    CHECK(countNonBackground(qiso) == 0);
    // 不正パラメータは理由付きエラー
    LBMRenderParams bad = params;
    bad.width = 0;
    CHECK_THROWS_AS(engine.renderImage(bad), std::runtime_error);
    bad = params;
    bad.qThreshold = 0.0;
    CHECK_THROWS_AS(engine.renderImage(bad), std::runtime_error);
    bad = params;
    bad.speedMax = bad.speedMin;
    CHECK_THROWS_AS(engine.renderImage(bad), std::runtime_error);
    bad = params;
    bad.stepSize = -1.0;
    CHECK_THROWS_AS(engine.renderImage(bad), std::runtime_error);
    engine.cleanup();
  }

  // 球まわり流れ: 両方式とも背景以外の画素を持ち、再描画でビット一致する。
  // 分割バッファ強制時も同じ画像になる (macro/画像のチャンク経路検証)。
  LBMRenderResult reference[2];
  for(int variant = 0; variant < 2; ++variant) {
    LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 64, 32, 32);
    cfg.collision = LBMCollision::TRT;
    cfg.periodic = {false, false, false};
    cfg.faces[0].type = LBMFaceBC::ZouHeVelocity;
    cfg.faces[0].velocity = {0.06, 0.0, 0.0};
    cfg.faces[1].type = LBMFaceBC::ZouHeDensity;
    cfg.faces[1].density = 1.0;
    if(variant == 1) cfg.maxBufferBytes = 256 * 1024; // 分割バッファ強制 (bindless 48 本以内)
    LBMEngine engine;
    engine.config = cfg;
    std::vector<uint8_t> mask(engine.cells(), 0);
    for(int z = 0; z < 32; ++z)
      for(int y = 0; y < 32; ++y)
        for(int x = 0; x < 64; ++x) {
          const double dx = x + 0.5 - 16.0, dy = y + 0.5 - 16.0,
                       dz = z + 0.5 - 16.0;
          if(dx * dx + dy * dy + dz * dz < 36.0)
            mask[x + 64 * (y + 32 * z)] = 1;
        }
    engine.setSolidMask(mask);
    engine.initializeUniform(1.0, {0.06, 0.0, 0.0});
    h.initEngine(engine);
    CHECK(engine.splitBuffers() == (variant == 1));
    // 描画方式・決定性・分割一致を見るのが目的で、後流の発達待ちは
    // 不要 (球まわりの剪断層で Q 等値面は初期から立つ)。
    h.run(engine, 200);
    LBMRenderParams params;
    params.width = 128;
    params.height = 96;
    params.referenceVelocity = {0.06, 0.0, 0.0};
    params.speedMax = 0.08;
    params.qThreshold = 2e-5;
    for(int modeIdx = 0; modeIdx < 2; ++modeIdx) {
      params.mode = modeIdx == 0 ? LBMRenderMode::Volume
                                 : LBMRenderMode::QIso;
      const auto img = engine.renderImage(params);
      CAPTURE(variant);
      CAPTURE(modeIdx);
      CHECK(countNonBackground(img) > 200);
      if(variant == 0) {
        reference[modeIdx] = img;
        // 決定性: 同じ場の再描画はビット一致
        const auto again = engine.renderImage(params);
        CHECK(again.rgba == img.rgba);
      } else {
        CHECK(img.rgba == reference[modeIdx].rgba);
      }
    }
    if(variant == 0) {
      // PNG 出力: シグネチャと IHDR 寸法を確認する
      const std::string path = "lbm_render_test.png";
      params.mode = LBMRenderMode::QIso;
      engine.writeRenderPNG(path, params);
      std::ifstream in(path, std::ios::binary);
      REQUIRE(in.good());
      std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                 std::istreambuf_iterator<char>());
      REQUIRE(bytes.size() > 8 + 25);
      CHECK(bytes[0] == 137);
      CHECK(bytes[1] == 'P');
      CHECK(bytes[2] == 'N');
      CHECK(bytes[3] == 'G');
      auto be32 = [&](size_t off) {
        return (static_cast<uint32_t>(bytes[off]) << 24) |
               (static_cast<uint32_t>(bytes[off + 1]) << 16) |
               (static_cast<uint32_t>(bytes[off + 2]) << 8) |
               static_cast<uint32_t>(bytes[off + 3]);
      };
      CHECK(be32(16) == 128u); // IHDR width
      CHECK(be32(20) == 96u);  // IHDR height
      std::remove(path.c_str());

      // 計測内訳: 生成済み pipeline / 確保済みバッファでは初回コストが
      // 立たず、renderMs は dispatch + readback と一致する
      params.mode = LBMRenderMode::QIso;
      const auto timed = engine.renderImage(params);
      CHECK(!timed.timing.pipelineCreated);
      CHECK(!timed.timing.bufferAllocated);
      CHECK(timed.timing.pipelineMs >= 0.0);
      CHECK(timed.timing.dispatchMs > 0.0);
      CHECK(timed.renderMs ==
            timed.timing.dispatchMs + timed.timing.readbackMs);
      CHECK(timed.rgba == reference[1].rgba);

      // drawSolids=false は define variant 切替。prepare で生成を
      // 先に済ませると初回描画でも pipeline 生成が立たない。
      // 球が描かれない分、固体あり画像とは異なる。
      CHECK(engine.prepareRenderPipelines(LBMRenderMode::QIso, false) >= 0.0);
      params.drawSolids = false;
      const auto noSolids = engine.renderImage(params);
      CHECK(!noSolids.timing.pipelineCreated);
      CHECK(noSolids.rgba != reference[1].rgba);
      CHECK(countNonBackground(noSolids) > 0); // 後流の等値面は残る
      // 固体ありに戻すと元の画像にビット一致する (variant 往復)
      params.drawSolids = true;
      CHECK(engine.renderImage(params).rgba == reference[1].rgba);
    }
    engine.cleanup();
  }
}

TEST_CASE("LBM flag stats and pass profiling instrumentation") {
  // 計測手段 (computeFlagStats / profilePasses) の検証。集計は担当セル
  // 全体と一致し、Collider 有効化で固体セルが増えること。pass 時間は
  // タイムスタンプ対応デバイスでのみ steps>0 になる (lavapipe は対応)。
  Harness h;
  LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 32, 24, 24);
  cfg.streaming = LBMStreaming::AA;
  cfg.storage   = LBMStorage::FP16;
  cfg.periodic  = {false, false, false}; // 壁あり (slow / wall-only が出る)
  LBMEngine engine;
  engine.config = cfg;
  std::vector<uint8_t> mask(static_cast<size_t>(32) * 24 * 24, 0);
  for(int z = 0; z < 24; ++z)
    for(int y = 0; y < 24; ++y)
      for(int x = 0; x < 32; ++x) {
        const double dx = x + 0.5 - 10.0, dy = y + 0.5 - 12.0,
                     dz = z + 0.5 - 12.0;
        if(dx * dx + dy * dy + dz * dz < 16.0) mask[x + 32 * (y + 24 * z)] = 1;
      }
  engine.setSolidMask(mask);
  engine.initializeUniform(1.0, {0.02, 0.0, 0.0});
  h.initEngine(engine);
  const LBMFlagStats st0 = engine.computeFlagStats();
  CHECK(st0.cells == engine.cells());
  CHECK(st0.fluid() + st0.solid + st0.ghost + st0.inactive == st0.cells);
  CHECK(st0.solid > 0);
  CHECK(st0.fastFluid > 0);
  CHECK(st0.slow() > 0); // 壁際・固体際
  CHECK(st0.ghost == 0); // ghost は halo 側のみ

  // Collider 球を追加すると固体セルが増え、合計は変わらない
  ColliderSet cols;
  cols.addSphere({22.0f, 12.0f, 12.0f}, 4.0f, 0.3f, 0.0f, {0.01f, 0.0f, 0.0f});
  engine.setColliders(cols);
  h.run(engine, 4);
  const LBMFlagStats st1 = engine.computeFlagStats();
  CHECK(st1.fluid() + st1.solid + st1.ghost + st1.inactive == st1.cells);
  CHECK(st1.solid > st0.solid);
  CHECK(engine.computeStats().finite);

  // pass プロファイル: 周期を取得して設定する。timestampValidBits が
  // 0 のデバイスでは計測なし (steps=0) が正しい動作。
  h.initCtx();
  VkPhysicalDeviceProperties props{};
  vkGetPhysicalDeviceProperties(h.ctx.physicalDevice, &props);
  uint32_t familyCount = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(h.ctx.physicalDevice, &familyCount,
                                           nullptr);
  std::vector<VkQueueFamilyProperties> families(familyCount);
  vkGetPhysicalDeviceQueueFamilyProperties(h.ctx.physicalDevice, &familyCount,
                                           families.data());
  const uint32_t validBits =
      families[h.ctx.computeFamily].timestampValidBits;
  engine.gpuTimestampPeriodNs = props.limits.timestampPeriod;
  engine.profilePasses        = true;
  h.run(engine, 10);
  const LBMPassTimings tm = engine.lastPassTimings();
  if(validBits > 0 && props.limits.timestampPeriod > 0.0f) {
    CHECK(tm.steps == 10);
    CHECK(tm.stepMs > 0.0);
    CHECK(tm.colliderMs >= 0.0);
    CHECK(tm.totalMs() >= tm.stepMs);
  } else {
    CHECK(tm.steps == 0);
  }
  // 計測 off に戻すと記録されず steps=0。結果は計測有無で変わらない
  engine.profilePasses = false;
  h.run(engine, 2);
  CHECK(engine.lastPassTimings().steps == 0);
  CHECK(engine.computeStats().finite);
  engine.cleanup();
}

TEST_CASE("LBM collider kernel lightening matches legacy evaluation") {
  // flags 再構築の軽量化 (法線なし SDF・包囲球棄却・静的印の引き継ぎ・
  // 壁速度の固体セルのみ書き) が従来評価 (LBM_BENCH_COLLIDER_LEGACY) と
  // 一致すること。回転箱+回転円柱+移動球+静止平面で、固体→流体の
  // 埋め直し (直前壁速度の読み) も通す。FP16 閾値は実 GPU 丸め差を
  // 考慮した 1e-4、FP32 は 1e-6。
  Harness h;
  auto maxFieldDiff = [](const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0.0;
    for(size_t i = 0; i < a.size(); ++i)
      d = std::max(d, std::abs(static_cast<double>(a[i]) - b[i]));
    return d;
  };
  struct Result {
    std::vector<float> rho, vel;
    LBMFlagStats flags;
  };
  auto runCase = [&](LBMStreaming streaming, LBMStorage storage, bool legacy) {
    LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 40, 32, 24);
    cfg.streaming = streaming;
    cfg.storage   = storage;
    cfg.periodic  = {false, false, true}; // x/y 壁 (壁面のみ印) + z 周期
    LBMEngine engine;
    engine.config = cfg;
    if(legacy) engine.benchDefines = {"LBM_BENCH_COLLIDER_LEGACY"};
    engine.initializeUniform(1.0, {0.02, 0.0, 0.0});
    h.initEngine(engine);
    const float omega = 0.02f; // rad/step (cellSize=dt=1)
    for(int chunk = 0; chunk < 6; ++chunk) {
      const float a = omega * 7.0f * chunk;
      ColliderSet cols;
      cols.addPlane({2.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f});
      cols.addCylinder({12.0f, 16.0f, 12.0f}, 5.0f, 12.0f, 0.3f, 0.0f,
                       {0, 0, 0}, glm::angleAxis(a, glm::vec3(0, 0, 1)),
                       {0, 0, omega});
      cols.addBox({28.0f, 16.0f, 12.0f}, {6.0f, 1.0f, 6.0f}, 0.3f, 0.0f,
                  {0, 0, 0},
                  glm::angleAxis(a, glm::vec3(0, 0, 1)) *
                      glm::angleAxis(glm::radians(30.0f), glm::vec3(1, 0, 0)),
                  {0, 0, omega});
      cols.addSphere({20.0f + 0.8f * chunk, 8.0f, 12.0f}, 3.5f, 0.3f, 0.0f,
                     {0.11f, 0.0f, 0.0f});
      cols.addCapsule({34.0f, 26.0f, 4.0f}, {0.0f, 0.0f, 14.0f}, 2.0f);
      engine.setColliders(cols);
      h.run(engine, 7); // 合計 42 step (AA 両相)
    }
    Result res;
    engine.computeMacroscopicAndReadback(res.rho, res.vel);
    res.flags = engine.computeFlagStats();
    CHECK(engine.computeStats().finite);
    engine.cleanup();
    return res;
  };
  for(auto streaming : {LBMStreaming::AA, LBMStreaming::AB})
    for(auto storage : {LBMStorage::FP32, LBMStorage::FP16}) {
      const Result ref = runCase(streaming, storage, true);
      const Result got = runCase(streaming, storage, false);
      CAPTURE(static_cast<int>(streaming));
      CAPTURE(static_cast<int>(storage));
      const double tol = storage == LBMStorage::FP16 ? 1e-4 : 1e-6;
      CHECK(maxFieldDiff(got.rho, ref.rho) < tol);
      CHECK(maxFieldDiff(got.vel, ref.vel) < tol);
      // 種別数は壁面のみ印の有無を除き一致する (印は軽量化側でのみ
      // 再構築範囲内でも付く)
      CHECK(got.flags.solid == ref.flags.solid);
      CHECK(got.flags.fastFluid == ref.flags.fastFluid);
      CHECK(got.flags.fluid() == ref.flags.fluid());
      CHECK(got.flags.wallOnlyFluid >= ref.flags.wallOnlyFluid);
      CHECK(got.flags.slowFluid <= ref.flags.slowFluid);
    }
}

TEST_CASE("LBM collider pass skip for invariant shapes") {
  // 形状・壁速度場が変わらない集合 (軸まわり回転の円柱の姿勢更新、
  // 同一集合の再指定) では flags 再構築を省略し、結果は省略しない
  // 場合 (LBM_BENCH_NO_COLLIDER_SKIP) と一致すること。角速度の変更・
  // 箱の回転・clearColliders では再構築に戻ること。
  Harness h;
  auto maxFieldDiff = [](const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0.0;
    for(size_t i = 0; i < a.size(); ++i)
      d = std::max(d, std::abs(static_cast<double>(a[i]) - b[i]));
    return d;
  };
  auto runTc = [&](bool noSkip) {
    LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 36, 36, 24);
    cfg.streaming = LBMStreaming::AA;
    cfg.storage   = LBMStorage::FP16;
    cfg.periodic  = {false, false, true};
    LBMEngine engine;
    engine.config = cfg;
    if(noSkip) engine.benchDefines = {"LBM_BENCH_NO_COLLIDER_SKIP"};
    engine.initializeUniform(1.0, {0.0, 0.0, 0.0});
    h.initEngine(engine);
    const float omega = 0.01f;
    for(int i = 0; i < 30; ++i) {
      ColliderSet cols;
      // 内筒: 姿勢は軸まわりに回るが形状・壁速度場は不変
      cols.addCylinder({18.0f, 18.0f, 12.0f}, 8.0f, 12.0f, 0.3f, 0.0f,
                       {0, 0, 0},
                       glm::angleAxis(omega * i, glm::vec3(0, 0, 1)),
                       {0, 0, omega});
      cols.addSphere({30.0f, 30.0f, 12.0f}, 3.0f);
      engine.setColliders(cols);
      h.run(engine, 1);
    }
    std::vector<float> rho, vel;
    engine.computeMacroscopicAndReadback(rho, vel);
    const auto stats = engine.colliderPassStats();
    CHECK(engine.computeStats().finite);
    engine.cleanup();
    return std::tuple{rho, vel, stats};
  };
  const auto [rhoRef, velRef, statsRef] = runTc(true);
  const auto [rhoGot, velGot, statsGot] = runTc(false);
  CHECK(statsRef.first == 30);  // 省略なし: 毎ステップ再構築
  CHECK(statsRef.second == 0);
  CHECK(statsGot.first == 1);   // 省略あり: 初回だけ再構築
  CHECK(statsGot.second == 29);
  CHECK(maxFieldDiff(rhoGot, rhoRef) < 1e-4);
  CHECK(maxFieldDiff(velGot, velRef) < 1e-4);

  // 変更検出: 角速度変更・箱回転・clear・固体マスク変更で再構築に戻る
  {
    LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 24, 24, 16);
    cfg.streaming = LBMStreaming::AA;
    cfg.storage   = LBMStorage::FP16;
    LBMEngine engine;
    engine.config = cfg;
    engine.initializeUniform(1.0, {0.0, 0.0, 0.0});
    h.initEngine(engine);
    auto cylinder = [](float angle, float omega) {
      ColliderSet cols;
      cols.addCylinder({12.0f, 12.0f, 8.0f}, 5.0f, 8.0f, 0.3f, 0.0f,
                       {0, 0, 0}, glm::angleAxis(angle, glm::vec3(0, 0, 1)),
                       {0, 0, omega});
      return cols;
    };
    engine.setColliders(cylinder(0.0f, 0.01f));
    h.run(engine, 3); // 記録 1 + 省略 2 (姿勢は同じ集合のまま)
    CHECK(engine.colliderPassStats() == std::pair<uint64_t, uint64_t>{1, 2});
    engine.setColliders(cylinder(0.5f, 0.01f)); // 軸まわり回転: 省略
    h.run(engine, 1);
    CHECK(engine.colliderPassStats().first == 1);
    engine.setColliders(cylinder(0.5f, 0.02f)); // 角速度変更: 再構築
    h.run(engine, 1);
    CHECK(engine.colliderPassStats().first == 2);
    ColliderSet box;
    box.addBox({12.0f, 12.0f, 8.0f}, {6.0f, 1.0f, 4.0f}, 0.3f, 0.0f,
               {0, 0, 0}, glm::angleAxis(0.3f, glm::vec3(0, 0, 1)),
               {0, 0, 0.01f});
    engine.setColliders(box); // 箱へ変更: 再構築
    h.run(engine, 1);
    CHECK(engine.colliderPassStats().first == 3);
    engine.setColliders(box); // 同一箱の再指定: 省略
    h.run(engine, 1);
    CHECK(engine.colliderPassStats().first == 3);
    engine.clearColliders(); // 静的 flags へ復元: 再構築 1 回
    h.run(engine, 2);
    CHECK(engine.colliderPassStats().first == 4);
    // 固体マスク変更は flags を作り直すので次回再構築する
    std::vector<uint8_t> mask(engine.cells(), 0);
    mask[0] = 1;
    engine.setSolidMask(mask);
    engine.setColliders(cylinder(0.0f, 0.01f));
    h.run(engine, 1);
    CHECK(engine.colliderPassStats().first == 5);
    CHECK(engine.computeStats().finite);
    engine.cleanup();
  }
}

TEST_CASE("LBM slow list with colliders matches single dispatch") {
  // Collider 併用 slow_list (GPU リスト構築 + indirect dispatch) が
  // 従来の単一 dispatch (LBM_BENCH_NO_SLOW_LIST) と一致すること。
  // 回転ファン相当 (hub 円柱 + 羽根箱 8 枚) で slow セルが毎ステップ
  // 移動する条件。AA + FP16 既定と、強制有効化した AB + FP32 の両方。
  // FP16 閾値は実 GPU 丸め差を考慮した 1e-4、FP32 は 1e-6。
  Harness h;
  auto maxFieldDiff = [](const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0.0;
    for(size_t i = 0; i < a.size(); ++i)
      d = std::max(d, std::abs(static_cast<double>(a[i]) - b[i]));
    return d;
  };
  auto runFan = [&](LBMStreaming streaming, LBMStorage storage, bool noSlowList,
                    bool colliderAfterInit) {
    LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 48, 48, 20);
    cfg.singleDispatch = false; // slow_list 経路を検証する
    cfg.streaming = streaming;
    cfg.storage   = storage;
    cfg.periodic  = {false, false, false};
    LBMEngine engine;
    engine.config = cfg;
    if(noSlowList)
      engine.benchDefines = {"LBM_BENCH_NO_SLOW_LIST"};
    else if(streaming == LBMStreaming::AB)
      engine.benchDefines = {"LBM_BENCH_SLOW_LIST"}; // 強制有効化
    engine.initializeUniform(1.0, {0.0, 0.0, 0.0});
    const float omega = 0.01f;
    auto fanAt = [&](float angle) {
      ColliderSet cols;
      cols.addCylinder({24.0f, 24.0f, 10.0f}, 5.0f, 6.0f, 0.3f, 0.0f,
                       {0, 0, 0}, glm::angleAxis(angle, glm::vec3(0, 0, 1)),
                       {0, 0, omega});
      for(int i = 0; i < 8; ++i) {
        const float th = angle + i * glm::radians(45.0f);
        cols.addBox({24.0f + 13.0f * std::cos(th),
                     24.0f + 13.0f * std::sin(th), 10.0f},
                    {7.0f, 0.7f, 5.0f}, 0.3f, 0.0f, {0, 0, 0},
                    glm::angleAxis(th, glm::vec3(0, 0, 1)) *
                        glm::angleAxis(glm::radians(30.0f), glm::vec3(1, 0, 0)),
                    {0, 0, omega});
      }
      return cols;
    };
    if(!colliderAfterInit) engine.setColliders(fanAt(0.0f));
    h.initEngine(engine);
    CHECK(engine.slowListActive() == !noSlowList);
    for(int i = 0; i < 25; ++i) {
      engine.setColliders(fanAt(omega * i));
      h.run(engine, 1);
    }
    std::vector<float> rho, vel;
    engine.computeMacroscopicAndReadback(rho, vel);
    CHECK(engine.computeStats().finite);
    const LBMFlagStats fs = engine.computeFlagStats();
    CHECK(fs.slow() > 0);
    CHECK(fs.solid > 0);
    engine.cleanup();
    return std::pair{rho, vel};
  };
  for(auto [streaming, storage] :
      {std::pair{LBMStreaming::AA, LBMStorage::FP16},
       std::pair{LBMStreaming::AB, LBMStorage::FP32}}) {
    const auto [rhoRef, velRef] = runFan(streaming, storage, true, false);
    const double tol = storage == LBMStorage::FP16 ? 1e-4 : 1e-6;
    for(bool afterInit : {false, true}) {
      const auto [rhoGot, velGot] = runFan(streaming, storage, false, afterInit);
      CAPTURE(static_cast<int>(streaming));
      CAPTURE(afterInit);
      CHECK(maxFieldDiff(rhoGot, rhoRef) < tol);
      CHECK(maxFieldDiff(velGot, velRef) < tol);
    }
  }
}

TEST_CASE("LBM collider two-pass marks match single-pass neighbor evaluation") {
  // 印確定の 2 パス化 (種別書き込み + 近傍 flag による印確定) が従来の
  // 1 パス近傍 SDF 評価 (LBM_BENCH_COLLIDER_SINGLE_PASS) と一致する
  // こと。回転ファン (hub + 羽根 8 枚、壁面のみ印が出る非周期面) と
  // 周期 z + 静的固体マスク併用で、flags 種別数が完全一致し場も
  // 一致すること。FP16 閾値は実 GPU 丸め差を考慮した 1e-4、FP32 は
  // 1e-6 (印が一致すればビット一致が期待できる)。
  Harness h;
  auto maxFieldDiff = [](const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0.0;
    for(size_t i = 0; i < a.size(); ++i)
      d = std::max(d, std::abs(static_cast<double>(a[i]) - b[i]));
    return d;
  };
  struct Result {
    std::vector<float> rho, vel;
    LBMFlagStats flags;
  };
  auto runFan = [&](LBMStreaming streaming, LBMStorage storage, bool singlePass,
                    bool periodicZ) {
    LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 48, 48, 20);
    cfg.streaming = streaming;
    cfg.storage   = storage;
    cfg.periodic  = {false, false, periodicZ};
    LBMEngine engine;
    engine.config = cfg;
    if(singlePass)
      engine.benchDefines = {"LBM_BENCH_COLLIDER_SINGLE_PASS",
                             "LBM_BENCH_COLLIDER_UNION_BOX"};
    engine.initializeUniform(1.0, {0.0, 0.0, 0.0});
    if(periodicZ) {
      // 静的固体ブロック (壁面のみ印の候補セルと Collider 帯の重なり)
      std::vector<uint8_t> mask(48 * 48 * 20, 0);
      for(int z = 0; z < 20; ++z)
        for(int y = 36; y < 42; ++y)
          for(int x = 4; x < 12; ++x) mask[x + 48 * (y + 48 * z)] = 1;
      engine.setSolidMask(mask);
    }
    h.initEngine(engine);
    const float omega = 0.01f;
    for(int i = 0; i < 25; ++i) {
      const float angle = omega * i;
      ColliderSet cols;
      cols.addCylinder({24.0f, 24.0f, 10.0f}, 5.0f, 6.0f, 0.3f, 0.0f,
                       {0, 0, 0}, glm::angleAxis(angle, glm::vec3(0, 0, 1)),
                       {0, 0, omega});
      for(int b = 0; b < 8; ++b) {
        const float th = angle + b * glm::radians(45.0f);
        cols.addBox({24.0f + 13.0f * std::cos(th),
                     24.0f + 13.0f * std::sin(th), 10.0f},
                    {7.0f, 0.7f, 5.0f}, 0.3f, 0.0f, {0, 0, 0},
                    glm::angleAxis(th, glm::vec3(0, 0, 1)) *
                        glm::angleAxis(glm::radians(30.0f), glm::vec3(1, 0, 0)),
                    {0, 0, omega});
      }
      engine.setColliders(cols);
      h.run(engine, 1);
    }
    Result res;
    engine.computeMacroscopicAndReadback(res.rho, res.vel);
    res.flags = engine.computeFlagStats();
    CHECK(engine.computeStats().finite);
    CHECK(res.flags.solid > 0);
    CHECK(res.flags.fastFluid > 0);
    engine.cleanup();
    return res;
  };
  for(auto streaming : {LBMStreaming::AA, LBMStreaming::AB})
    for(auto storage : {LBMStorage::FP32, LBMStorage::FP16})
      for(bool periodicZ : {false, true}) {
        const Result ref = runFan(streaming, storage, true, periodicZ);
        const Result got = runFan(streaming, storage, false, periodicZ);
        CAPTURE(static_cast<int>(streaming));
        CAPTURE(static_cast<int>(storage));
        CAPTURE(periodicZ);
        const double tol = storage == LBMStorage::FP16 ? 1e-4 : 1e-6;
        CHECK(maxFieldDiff(got.rho, ref.rho) < tol);
        CHECK(maxFieldDiff(got.vel, ref.vel) < tol);
        CHECK(got.flags.fastFluid == ref.flags.fastFluid);
        CHECK(got.flags.wallOnlyFluid == ref.flags.wallOnlyFluid);
        CHECK(got.flags.slowFluid == ref.flags.slowFluid);
        CHECK(got.flags.solid == ref.flags.solid);
      }
}

TEST_CASE("LBM stats and readback do not keep a full macroscopic buffer") {
  // 区間ごとの作業バッファで計算した巨視量が、区間の大きさによらず一致し、
  // 呼び出し後に確保量が増えないこと。
  Harness h;
  auto run = [&](size_t chunkBytes) {
    LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 24, 20, 16);
    LBMEngine engine;
    engine.config                 = cfg;
    engine.hostTransferChunkBytes = chunkBytes;
    engine.initializeField([](int x, int y, int z, double& rho, std::array<double, 3>& u) {
      rho = 1.0 + 0.001 * ((x + y + z) % 5);
      u   = {0.01 * std::sin(0.3 * y), 0.01 * std::sin(0.4 * z), 0.01 * std::sin(0.5 * x)};
    });
    h.initEngine(engine);
    h.run(engine, 7);
    const size_t before = engine.memoryReport().auxiliaryBytes;
    std::pair<std::vector<float>, std::vector<float>> res;
    engine.computeMacroscopicAndReadback(res.first, res.second);
    CHECK(engine.computeStats().finite);
    CHECK(engine.memoryReport().auxiliaryBytes == before);
    engine.cleanup();
    return res;
  };
  const auto whole  = run(size_t{16} << 20);
  const auto blocks = run(4096);
  CHECK(whole.first == blocks.first);
  CHECK(whole.second == blocks.second);
}

TEST_CASE("LBM fast preset: implicit static walls stay close to accurate and conserve mass") {
  // 静止壁 + 静的固体 + 回転 Collider。Fast は動かない固体・壁の近傍を
  // 内部セル経路で処理するので、内部セル印が増え、場は Accurate に近いままで
  // 質量が保たれること。Collider の印はホスト構築と一致すること。
  Harness h;
  struct Result {
    std::vector<float> rho, vel;
    LBMFlagStats flags;
    double massEnd = 0.0;
  };
  auto run = [&](LBMPreset preset, bool rotate) {
    LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 32, 32, 16);
    cfg.preset    = preset;
    cfg.storage   = LBMStorage::FP16;
    cfg.periodic  = {false, false, false};
    LBMEngine engine;
    engine.config = cfg;
    std::vector<uint8_t> mask(32 * 32 * 16, 0);
    for(int z = 0; z < 16; ++z)
      for(int y = 4; y < 8; ++y)
        for(int x = 4; x < 8; ++x) mask[x + 32 * (y + 32 * z)] = 1;
    engine.setSolidMask(mask);
    engine.initializeUniform(1.0, {0.0, 0.0, 0.0});
    ColliderSet cols;
    const float omega = rotate ? 0.01f : 0.0f;
    cols.addCylinder({16.0f, 16.0f, 8.0f}, 5.0f, 5.0f, 0.0f, 0.0f, {0, 0, 0},
                     glm::quat(1, 0, 0, 0), {0, 0, omega});
    engine.setColliders(cols);
    h.initEngine(engine);
    Result res;
    h.run(engine, 200);
    engine.computeMacroscopicAndReadback(res.rho, res.vel);
    res.massEnd = engine.computeStats().mass;
    res.flags   = engine.computeFlagStats();
    CHECK(engine.computeStats().finite);
    engine.cleanup();
    return res;
  };
  for(bool rotate : {false, true}) {
    CAPTURE(rotate);
    const Result accurate = run(LBMPreset::Accurate, rotate);
    const Result fast     = run(LBMPreset::Fast, rotate);
    CHECK(fast.flags.fastFluid > accurate.flags.fastFluid);
    CHECK(fast.flags.fluid() == accurate.flags.fluid());
    CHECK(std::abs(fast.massEnd - accurate.massEnd) / accurate.massEnd < 2e-3);
    double diff = 0.0;
    for(size_t i = 0; i < fast.vel.size(); ++i)
      diff = std::max(diff, std::abs(static_cast<double>(fast.vel[i]) - accurate.vel[i]));
    CHECK(diff < 5e-3);
    // 回転する円柱の周りは slow のまま、静止していれば壁以外は全部 fast
    if(!rotate) CHECK(fast.flags.slow() == 0);
    else CHECK(fast.flags.slow() > 0);
  }
}

TEST_CASE("LBM fast preset keeps periodic-direction symmetry") {
  // z 周期の角柱。周期面の端だけ反射の扱いが違うと z 一様な解が崩れる。
  // 奇数ステップの出力 (巻き戻し先を読む側) も z 一様であること。
  Harness h;
  LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 32, 32, 6);
  cfg.preset    = LBMPreset::Fast;
  cfg.periodic  = {true, true, true};
  cfg.bodyForce = {1e-5, 0.0, 0.0};
  LBMEngine engine;
  engine.config = cfg;
  std::vector<uint8_t> mask(32 * 32 * 6, 0);
  for(int z = 0; z < 6; ++z)
    for(int y = 12; y < 20; ++y)
      for(int x = 12; x < 20; ++x) mask[x + 32 * (y + 32 * z)] = 1;
  engine.setSolidMask(mask);
  engine.initializeUniform(1.0, {0.0, 0.0, 0.0});
  h.initEngine(engine);
  for(int extra : {100, 1}) {
    h.run(engine, extra);
    std::vector<float> rho, vel;
    engine.computeMacroscopicAndReadback(rho, vel);
    double diff = 0.0, uz = 0.0;
    for(int z = 1; z < 6; ++z)
      for(int i = 0; i < 32 * 32; ++i)
        for(int a = 0; a < 3; ++a) {
          diff = std::max(diff, std::abs(static_cast<double>(vel[(z * 1024 + i) * 3 + a]) - vel[i * 3 + a]));
          uz   = std::max(uz, std::abs(static_cast<double>(vel[(z * 1024 + i) * 3 + 2])));
        }
    CAPTURE(extra);
    CHECK(diff < 1e-6);
    CHECK(uz < 1e-6);
  }
  CHECK(engine.computeFlagStats().slow() == 0);
  engine.cleanup();
}

TEST_CASE("LBM global mass correction stops TC mass drift") {
  // 回転内筒 + 外側静止マスクの Taylor-Couette 型。壁面の収支が釣り合っても
  // FP16 格納の丸めで質量は少しずつ増える。全域質量補正
  // (config.massCorrectionInterval) では
  // ドリフトが補正間隔分の増加以下に抑えられ、速度場は大きく
  // 変わらないこと。
  Harness h;
  struct Result {
    double drift = 0.0;
    double maxSpeed = 0.0;
    std::vector<float> vel;
  };
  auto run = [&](int interval, LBMPreset preset) {
    LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 48, 48, 8);
    cfg.storage   = LBMStorage::FP16;
    cfg.periodic  = {false, false, true};
    cfg.preset    = preset;
    cfg.massCorrectionInterval = interval;
    LBMEngine engine;
    engine.config = cfg;
    std::vector<uint8_t> mask(48 * 48 * 8, 0);
    double fluidCells = 0.0;
    for(int z = 0; z < 8; ++z)
      for(int y = 0; y < 48; ++y)
        for(int x = 0; x < 48; ++x) {
          const double dx = x + 0.5 - 24.0, dy = y + 0.5 - 24.0;
          const double r2 = dx * dx + dy * dy;
          if(r2 > 22.08 * 22.08) mask[x + 48 * (y + 48 * z)] = 1;
          else if(r2 >= 16.0 * 16.0) fluidCells += 1.0;
        }
    engine.setSolidMask(mask);
    engine.initializeUniform(1.0, {0.0, 0.0, 0.0});
    ColliderSet cols;
    cols.addCylinder({24.0f, 24.0f, 4.0f}, 16.0f, 4.0f, 0.0f, 0.0f,
                     {0, 0, 0}, glm::quat(1, 0, 0, 0), {0, 0, 0.005f});
    engine.setColliders(cols);
    h.initEngine(engine);
    h.run(engine, 8000);
    Result res;
    const LBMStats st = engine.computeStats();
    res.drift    = st.mass / fluidCells - 1.0;
    res.maxSpeed = st.maxSpeed;
    std::vector<float> rho;
    engine.computeMacroscopicAndReadback(rho, res.vel);
    CHECK(st.finite);
    engine.cleanup();
    return res;
  };
  const Result base = run(0, LBMPreset::Accurate);
  const Result corr = run(50, LBMPreset::Accurate);
  const Result fast = run(100, LBMPreset::Fast);
  // 補正なしは 8000 ステップで 0.1% 級の増加、補正で間隔分以下になる
  CHECK(base.drift > 1e-3);
  CHECK(std::abs(corr.drift) < 2e-4);
  // 間隔 100 (Fast と併用) は残留が最大 100 ステップ分の増加
  // (実測 2.7e-4)。補正なしの 1/3 未満であること
  CHECK(std::abs(fast.drift) < 4e-4);
  CHECK(std::abs(fast.drift) < base.drift / 3.0);
  // 速度場の差は壁速度 U=0.08 に対して小さい (一様スケールは
  // 速度を変えないため、差は密度履歴の違い分だけ)
  double diff = 0.0;
  for(size_t i = 0; i < base.vel.size(); ++i)
    diff = std::max(diff, std::abs(static_cast<double>(corr.vel[i]) -
                                   base.vel[i]));
  CHECK(diff < 5e-3);
  CHECK(std::abs(corr.maxSpeed - base.maxSpeed) < 5e-3);
  // Zou-He 境界との併用は理由付きエラー
  {
    LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 32, 32, 8);
    cfg.periodic = {false, true, true};
    cfg.faces[0].type = LBMFaceBC::ZouHeVelocity;
    cfg.massCorrectionInterval = 100;
    LBMEngine engine;
    engine.config = cfg;
    engine.initializeUniform(1.0, {0.0, 0.0, 0.0});
    CHECK_THROWS(h.initEngine(engine));
    engine.cleanup();
  }
}

TEST_CASE("LBM Zou-He slab dispatch matches full-domain dispatch") {
  // Zou-He 補正は境界層のスラブだけ dispatch する。角のセルが 2 軸の
  // Zou-He 面に入る構成 (x と y)、AA/AB、分割タイルで、全領域 dispatch
  // (LBM_BENCH_ZOUHE_FULL) と人口がビット一致すること。
  Harness h;
  auto run = [&](LBMStreaming streaming, std::array<int, 3> tiles, bool full) {
    LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 32, 24, 8);
    cfg.streaming = streaming;
    cfg.storage   = LBMStorage::FP16;
    cfg.periodic  = {false, false, true};
    cfg.tiles     = tiles;
    cfg.faces[0].type     = LBMFaceBC::ZouHeVelocity;
    cfg.faces[0].velocity = {0.05, 0.0, 0.0};
    cfg.faces[1].type     = LBMFaceBC::ZouHeDensity;
    cfg.faces[2].type     = LBMFaceBC::ZouHeVelocity;
    cfg.faces[2].velocity = {0.0, 0.02, 0.0};
    cfg.faces[3].type     = LBMFaceBC::ZouHeDensity;
    LBMEngine engine;
    engine.config = cfg;
    if(full) engine.benchDefines = {"LBM_BENCH_ZOUHE_FULL"};
    engine.initializeUniform(1.0, {0.02, 0.01, 0.0});
    h.initEngine(engine);
    h.run(engine, 21);
    std::vector<float> pops;
    engine.readPopulations(pops);
    engine.cleanup();
    return pops;
  };
  for(const LBMStreaming s : {LBMStreaming::AA, LBMStreaming::AB}) {
    for(const std::array<int, 3> tiles : {std::array<int, 3>{1, 1, 1},
                                          std::array<int, 3>{2, 2, 1}}) {
      CHECK(run(s, tiles, false) == run(s, tiles, true));
    }
  }
}

TEST_CASE("LBM init field buffer and static slow list are shrunk after init") {
  // 初期場を与えた初期化の後は初期場バッファを持ち続けず、再初期化と
  // 後からの Collider 有効化 (slow リストを上限容量へ戻す) ができること。
  Harness h;
  LBMConfig cfg = baseConfig(LBMLattice::D3Q19, 32, 24, 16);
  cfg.storage   = LBMStorage::FP16;
  cfg.periodic  = {true, false, true};
  auto field = [](int, int y, int, double& rho, std::array<double, 3>& u) {
    rho = 1.0;
    u   = {0.001 * y, 0.0, 0.0};
  };
  LBMEngine engine;
  engine.config = cfg;
  engine.initializeField(field);
  h.initEngine(engine);
  const size_t cells = 32 * 24 * 16;
  CHECK(engine.memoryReport().auxiliaryBytes < cells * 4);
  engine.initializeField(field);
  CHECK(engine.memoryReport().auxiliaryBytes < cells * 4);
  h.run(engine, 4);
  ColliderSet cols;
  cols.addSphere({16.0f, 12.0f, 8.0f}, 4.0f, 0.0f, 0.0f, {0.01f, 0.0f, 0.0f});
  engine.setColliders(cols);
  CHECK(engine.memoryReport().auxiliaryBytes >= cells * 4);
  h.run(engine, 5);
  CHECK(engine.computeStats().finite);
  engine.cleanup();
}

TEST_CASE("LBM rotating wall keeps mass (staircase moving bounce-back)") {
  // 静止外壁の中で内筒が回る Taylor-Couette。移動壁補正に局所 rho を
  // そのまま掛けると、階段状の壁で打ち消し合わず質量が増え続ける
  // (この条件の修正前は 2000 step で 0.1% を大きく超える)。
  Harness h;
  const int n = 48, nz = 4;
  const double ri = 16.0, ro = 22.0, speed = 0.08;
  for(const LBMStreaming streaming : {LBMStreaming::AA, LBMStreaming::AB}) {
    LBMConfig cfg = baseConfig(LBMLattice::D3Q19, n, n, nz);
    cfg.streaming = streaming;
    cfg.storage   = LBMStorage::FP32;
    cfg.tau       = 0.8;
    cfg.periodic  = {false, false, true};
    std::vector<uint8_t> mask(static_cast<size_t>(n) * n * nz, 0);
    double fluidCells = 0.0;
    for(int z = 0; z < nz; ++z)
      for(int y = 0; y < n; ++y)
        for(int x = 0; x < n; ++x) {
          const double r = std::hypot(x + 0.5 - 0.5 * n, y + 0.5 - 0.5 * n);
          if(r > ro) mask[x + static_cast<size_t>(n) * (y + n * z)] = 1;
          else if(r >= ri) fluidCells += 1.0;
        }
    LBMEngine engine;
    engine.config   = cfg;
    engine.cellSize = 1.0f;
    engine.dt       = 1.0f;
    engine.setSolidMask(mask);
    engine.initializeUniform(1.0, {0.0, 0.0, 0.0});
    h.initEngine(engine);
    ColliderSet cols;
    cols.addCylinder({0.5f * n, 0.5f * n, 0.5f * nz}, static_cast<float>(ri),
                     static_cast<float>(nz), 0.0f, 0.0f, {0, 0, 0},
                     glm::quat(1, 0, 0, 0),
                     {0, 0, static_cast<float>(speed / ri)});
    engine.setColliders(cols);
    h.run(engine, 2000);
    const LBMStats s = engine.computeStats();
    CHECK(s.finite);
    CHECK(s.maxSpeed > 0.5 * speed); // 内筒が流体を引きずっている
    CHECK(std::abs(s.mass / fluidCells - 1.0) < 1e-3);
    engine.cleanup();
  }
}
