// lbm_moving_body: 移動・回転する Collider と Emitter のデモ。
// 物理単位 (m, s) で指定する: cellSize / dt / origin をエンジンに与え、
// 球コライダーが流れを横切り、箱コライダーが yaw 回転し、球 Emitter が
// 流入速度を注入する。位置・姿勢は毎チャンク setColliders() で与え直す
// (ParticleGridEngine と同じ書き方)。headless Vulkan 実行で .vti + 統計
// .csv を出力する。可視化は tools/lbm_view.py (PyVista)。
#include "LbmExampleCommon.h"
#include "core/Collider.h"
#include "core/Emitter.h"
#include <argparse/argparse.hpp>
#include <cmath>
#include <glm/gtc/quaternion.hpp>

struct Args : public argparse::Args {
  int& nx = kwarg("nx", "grid size x").set_default(96);
  int& ny = kwarg("ny", "grid size y").set_default(48);
  int& nz = kwarg("nz", "grid size z").set_default(48);
  float& cell_size = kwarg("cell-size", "cell size [m]").set_default(0.05f);
  float& dt = kwarg("dt", "time step [s]").set_default(0.005f);
  float& u_in = kwarg("u-in", "inflow velocity [m/s]").set_default(0.5f);
  float& nu = kwarg("nu", "kinematic viscosity [m^2/s]").set_default(0.05f);
  int& steps = kwarg("steps", "time steps").set_default(2000);
  int& chunk = kwarg("chunk", "collider update interval [steps]").set_default(10);
  std::string& lattice = kwarg("lattice", "3D lattice").set_default(std::string("d3q19"));
  std::string& collision = kwarg("collision", "bgk/trt/regularized").set_default(std::string("trt"));
  std::string& streaming = kwarg("streaming", "aa/ab").set_default(std::string("aa"));
  std::string& storage = kwarg("storage", "fp32/fp16").set_default(std::string("fp32"));
  int& stats_every = kwarg("stats-every", "stats interval").set_default(200);
  std::string& out = kwarg("out", "output prefix").set_default(std::string("lbm_moving_body"));
};

int main(int argc, char* argv[]) {
  auto args = argparse::parse<Args>(argc, argv);
  try {
    lbm::Config cfg;
    cfg.lattice   = lbm_example::parseLattice(args.lattice, 3);
    cfg.nx        = args.nx;
    cfg.ny        = args.ny;
    cfg.nz        = args.nz;
    cfg.collision = lbm_example::parseCollision(args.collision);
    cfg.streaming = lbm_example::parseStreaming(args.streaming);
    cfg.storage   = lbm_example::parseStorage(args.storage);
    cfg.periodic  = {true, false, false}; // x 周期、y/z 壁

    HeadlessCtx ctx;
    ctx.init();
    LBMEngine engine;
    engine.config   = cfg;
    engine.cellSize = args.cell_size;
    engine.dt       = args.dt;
    engine.origin   = {0.0f, 0.0f, 0.0f};
    engine.setViscosityPhysical(args.nu);
    const glm::vec3 domain{args.nx * args.cell_size, args.ny * args.cell_size,
                           args.nz * args.cell_size};
    const glm::vec3 uLat = engine.latticeVelocity({args.u_in, 0.0f, 0.0f});
    engine.initializeUniform(1.0, {uLat.x, 0.0, 0.0});

    // 流入 Emitter: 上流側の球領域の速度を u_in へ寄せ続ける
    auto emitter = std::make_shared<SphereEmitter>();
    emitter->center         = {0.15f * domain.x, 0.5f * domain.y, 0.5f * domain.z};
    emitter->radius         = 0.35f * domain.y;
    emitter->inflowVelocity = {args.u_in, 0.0f, 0.0f};
    emitter->velRate        = 20.0f; // [1/s]
    emitter->step_count     = 0;     // 無限
    engine.addEmitter(emitter);

    engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool,
                ctx.computeQueue, lbm_example::SHADER_DIR_STR, ctx.supportsFp16Native);
    std::printf("domain %.2f x %.2f x %.2f m, cellSize=%.3f m, dt=%.4f s, "
                "tau=%.4f, u_lattice=%.4f\n",
                domain.x, domain.y, domain.z, engine.cellSize, engine.dt,
                engine.config.tau, uLat.x);
    std::printf("memory: %s\n", engine.memoryReport().describe().c_str());

    lbm::StatsCsvWriter csv(args.out + ".csv");
    const float sphereRadius = 0.18f * domain.y;
    const float boxOmega     = 1.5f; // [rad/s] z 軸まわり yaw
    int done = 0;
    while(done < args.steps) {
      const int chunk = std::min(args.chunk, args.steps - done);
      const float t   = engine.dt * static_cast<float>(done);
      // 球: y 方向に往復しながら x 方向へゆっくり移動
      const glm::vec3 sphereCenter{
          0.45f * domain.x + 0.05f * domain.x * std::sin(0.3f * t),
          0.5f * domain.y + 0.2f * domain.y * std::sin(0.8f * t),
          0.5f * domain.z};
      const glm::vec3 sphereVel{
          0.05f * domain.x * 0.3f * std::cos(0.3f * t),
          0.2f * domain.y * 0.8f * std::cos(0.8f * t), 0.0f};
      // 箱: 下流で yaw 回転
      const glm::vec3 boxCenter{0.75f * domain.x, 0.5f * domain.y, 0.5f * domain.z};
      const glm::quat boxRot = glm::angleAxis(boxOmega * t, glm::vec3(0, 0, 1));
      ColliderSet cols;
      cols.addSphere(sphereCenter, sphereRadius, 0.3f, 0.0f, sphereVel);
      cols.addBox(boxCenter,
                  {0.22f * domain.y, 0.07f * domain.y, 0.3f * domain.z},
                  0.3f, 0.0f, {0, 0, 0}, boxRot, {0, 0, boxOmega});
      engine.setColliders(cols);

      VkCommandBuffer cmd = ctx.beginCmd();
      engine.step(cmd, chunk);
      ctx.submitCmd(cmd);
      done += chunk;
      if(done % args.stats_every == 0 || done == args.steps) {
        const lbm::Stats s = engine.computeStats();
        csv.writeRow(s, engine.dt * done);
        std::printf("step %6d t=%.3f s mass=%.4f max|u|=%.5f (lattice) "
                    "max|u|=%.3f m/s finite=%d\n",
                    done, engine.dt * done, s.mass, s.maxSpeed,
                    s.maxSpeed * engine.cellSize / engine.dt, s.finite ? 1 : 0);
        if(!s.finite) throw std::runtime_error("simulation diverged (non-finite)");
      }
    }
    engine.writeVTI(args.out + ".vti");
    std::printf("wrote %s.vti / %s.csv\n", args.out.c_str(), args.out.c_str());
    std::printf("memory(final): %s\n", engine.memoryReport().describe().c_str());
    engine.cleanup();
    ctx.cleanup();
  } catch(const std::exception& e) {
    std::fprintf(stderr, "Fatal: %s\n", e.what());
    return 1;
  }
  return 0;
}
