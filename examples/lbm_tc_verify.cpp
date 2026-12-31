// lbm_tc_verify: Taylor-Couette (回転内筒 Collider + 外側静止固体マスク)
// の質量ドリフト・解析解誤差・周方向速度プロファイルを測る検証 example。
// 内筒半径 Ri が角速度 omega で回り、外筒半径 Ro の外側は静止固体。
// z は周期。解析解 u_theta(r) = U * Ri / (Ro^2 - Ri^2) * (Ro^2 / r - r)
// (U = omega * Ri)。質量は computeStats() の流体総質量で、初期値との
// 相対差をドリフトとして出す。
//
// 例:
//   ./build/lbm_tc_verify --steps 40000
//   ./build/lbm_tc_verify --nx 48 --nz 16 --steps 4000 --stats-every 1000
//   ./build/lbm_tc_verify --preset fast --steps 40000
#include "LbmExampleCommon.h"
#include "core/Collider.h"
#include <argparse/argparse.hpp>
#include <chrono>
#include <cmath>
#include <glm/gtc/quaternion.hpp>

using namespace nebula;

struct Args : public argparse::Args {
  int& nx = kwarg("nx", "grid x/y size").set_default(96);
  int& nz = kwarg("nz", "grid z size (periodic)").set_default(192);
  double& ri = kwarg("ri", "inner radius [cells] (0 = nx/3)").set_default(0.0);
  double& ro = kwarg("ro", "outer radius [cells] (0 = nx*0.46)").set_default(0.0);
  int& steps = kwarg("steps", "total steps").set_default(40000);
  int& stats_every = kwarg("stats-every", "mass report interval").set_default(5000);
  double& tip_speed = kwarg("tip-speed", "inner wall speed U [lattice]").set_default(0.08);
  double& tau = kwarg("tau", "relaxation time").set_default(0.8);
  std::string& preset = kwarg("preset", "accurate/fast").set_default(std::string("accurate"));
  std::string& streaming = kwarg("streaming", "aa/ab").set_default(std::string("aa"));
  std::string& storage = kwarg("storage", "fp16/fp32").set_default(std::string("fp16"));
  int& pose_every = kwarg("pose-every", "collider pose update interval").set_default(1);
  bool& no_outer = flag("no-outer", "no outer solid mask (domain faces are walls)");
  int& mass_correction = kwarg("mass-correction", "config.massCorrectionInterval").set_default(0);
  bool& no_colliders = flag("no-colliders", "static inner mask instead of collider");
  std::string& bench_defines =
      kwarg("bench-defines", "comma-separated LBM_BENCH_* defines")
          .set_default(std::string(""));
};

int main(int argc, char* argv[]) {
  auto args = argparse::parse<Args>(argc, argv);
  try {
    const int nx = args.nx, ny = args.nx, nz = args.nz;
    const double ri = args.ri > 0 ? args.ri : nx / 3.0;
    const double ro = args.ro > 0 ? args.ro : nx * 0.46;
    const double omega = args.tip_speed / ri;
    const double cx = nx * 0.5, cy = ny * 0.5;

    LBMConfig cfg;
    cfg.lattice   = LBMLattice::D3Q19;
    cfg.collision = LBMCollision::BGK;
    cfg.nx        = nx;
    cfg.ny        = ny;
    cfg.nz        = nz;
    cfg.tau       = args.tau;
    cfg.streaming = detail::parseStreaming(args.streaming);
    cfg.storage   = detail::parseStorage(args.storage);
    cfg.periodic  = {false, false, true};
    cfg.massCorrectionInterval = args.mass_correction;
    if(args.preset == "fast") cfg.preset = LBMPreset::Fast;
    else if(args.preset != "accurate")
      throw std::runtime_error("unknown preset: " + args.preset);

    // 静的固体マスク: 外筒の外側 (+ collider 無効時は内筒も)
    std::vector<uint8_t> mask(static_cast<size_t>(nx) * ny * nz, 0);
    auto radius = [&](int x, int y) {
      const double dx = x + 0.5 - cx, dy = y + 0.5 - cy;
      return std::sqrt(dx * dx + dy * dy);
    };
    for(int z = 0; z < nz; ++z)
      for(int y = 0; y < ny; ++y)
        for(int x = 0; x < nx; ++x) {
          const double r = radius(x, y);
          if((!args.no_outer && r > ro) || (args.no_colliders && r < ri))
            mask[(static_cast<size_t>(z) * ny + y) * nx + x] = 1;
        }

    HeadlessCtx ctx;
    ctx.init();
    LBMEngine engine;
    engine.config   = cfg;
    engine.cellSize = 1.0f;
    engine.dt       = 1.0f;
    engine.origin   = {0.0f, 0.0f, 0.0f};
    {
      std::string cur;
      for(char c : args.bench_defines + ",") {
        if(c == ',') {
          if(!cur.empty()) engine.benchDefines.push_back(cur);
          cur.clear();
        } else {
          cur += c;
        }
      }
    }
    engine.setSolidMask(mask);
    engine.initializeUniform(1.0, {0.0, 0.0, 0.0});
    engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool,
                ctx.computeQueue, detail::SHADER_DIR_STR,
                ctx.supportsFp16Native);

    auto collidersAt = [&](double angle) {
      ColliderSet cols;
      const glm::quat q =
          glm::angleAxis(static_cast<float>(angle), glm::vec3(0, 0, 1));
      cols.addCylinder({static_cast<float>(cx), static_cast<float>(cy),
                        nz * 0.5f},
                       static_cast<float>(ri), nz * 0.5f, 0.3f, 0.0f,
                       {0, 0, 0}, q, {0, 0, static_cast<float>(omega)});
      return cols;
    };

    // 初期質量の基準は流体セル数 (rho=1)。computeStats() は Collider
    // 適用前だと内筒内部の人口も数えるため使わない。
    double fluidCells = 0.0;
    for(int y = 0; y < ny; ++y)
      for(int x = 0; x < nx; ++x) {
        const double r = radius(x, y);
        const bool solid = (!args.no_outer && r > ro) ||
                           (!args.no_colliders && r < ri) ||
                           (args.no_colliders && r < ri);
        if(!solid) fluidCells += nz;
      }
    LBMStats s0;
    s0.mass = fluidCells;
    std::printf("tc grid=%dx%dx%d ri=%.2f ro=%.2f U=%.4f omega=%.6f tau=%.3f "
                "preset=%s streaming=%s storage=%s poseEvery=%d\n",
                nx, ny, nz, ri, ro, args.tip_speed, omega, args.tau,
                args.preset.c_str(), args.streaming.c_str(),
                args.storage.c_str(), args.pose_every);
    std::printf("step 0 mass=%.4f\n", s0.mass);

    const auto t0 = std::chrono::steady_clock::now();
    int done = 0;
    LBMStats st = s0;
    while(done < args.steps) {
      const int chunk =
          std::min(args.stats_every > 0 ? args.stats_every : args.steps,
                   args.steps - done);
      // 姿勢を更新しない区間はまとめて submit する (毎 step の submit は速度計測を歪める)
      for(int i = 0; i < chunk;) {
        if(!args.no_colliders && (done + i) % args.pose_every == 0)
          engine.setColliders(collidersAt(omega * (done + i)));
        const int n = std::min({chunk - i, 100, args.pose_every - (done + i) % args.pose_every});
        VkCommandBuffer cmd = ctx.beginCmd();
        engine.step(cmd, n);
        ctx.submitCmd(cmd);
        i += n;
      }
      done += chunk;
      st = engine.computeStats();
      std::printf("step %d mass=%.4f drift=%+.5f%% max|u|=%.5f finite=%d\n",
                  done, st.mass, 100.0 * (st.mass / s0.mass - 1.0),
                  st.maxSpeed, st.finite ? 1 : 0);
      if(!st.finite) throw std::runtime_error("diverged");
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    const LBMFlagStats fs = engine.computeFlagStats();
    const double inv = 100.0 / static_cast<double>(fs.cells);
    std::printf("MLUPS=%.1f flags: fast=%.2f%% wallOnly=%.2f%% slow=%.2f%% "
                "solid=%.2f%%\n",
                static_cast<double>(engine.cells()) * args.steps / seconds /
                    1e6,
                fs.fastFluid * inv, fs.wallOnlyFluid * inv,
                fs.slowFluid * inv, fs.solid * inv);

    // 解析解との比較 (流体セルのみ、z 平均は取らず全セル)
    std::vector<float> rho, vel;
    engine.computeMacroscopicAndReadback(rho, vel);
    auto analytic = [&](double r) {
      return args.tip_speed * ri / (ro * ro - ri * ri) * (ro * ro / r - r);
    };
    double num = 0.0, den = 0.0;
    // 半径ビンごとの u_theta 平均
    const int nbin = 16;
    std::vector<double> binSum(nbin, 0.0);
    std::vector<int> binCnt(nbin, 0);
    for(int z = 0; z < nz; ++z)
      for(int y = 0; y < ny; ++y)
        for(int x = 0; x < nx; ++x) {
          const double r = radius(x, y);
          if(r <= ri || (!args.no_outer && r > ro)) continue;
          const size_t idx = (static_cast<size_t>(z) * ny + y) * nx + x;
          const double dx = x + 0.5 - cx, dy = y + 0.5 - cy;
          const double ut =
              (-dy * vel[idx * 3 + 0] + dx * vel[idx * 3 + 1]) / r;
          const double ua = analytic(r);
          num += (ut - ua) * (ut - ua);
          den += ua * ua;
          const int b = std::min(
              nbin - 1,
              static_cast<int>((r - ri) / (ro - ri) * nbin));
          if(b >= 0) {
            binSum[b] += ut;
            binCnt[b]++;
          }
        }
    std::printf("analytic relL2=%.4f%% massDrift=%+.5f%%\n",
                100.0 * std::sqrt(num / den),
                100.0 * (st.mass / s0.mass - 1.0));
    for(int b = 0; b < nbin; ++b) {
      if(binCnt[b] == 0) continue;
      const double r = ri + (b + 0.5) / nbin * (ro - ri);
      std::printf("  r=%.2f u_theta/U=%.4f analytic=%.4f\n", r,
                  binSum[b] / binCnt[b] / args.tip_speed,
                  analytic(r) / args.tip_speed);
    }
    engine.cleanup();
    ctx.cleanup();
  } catch(const std::exception& e) {
    std::fprintf(stderr, "Fatal: %s\n", e.what());
    return 1;
  }
  return 0;
}
