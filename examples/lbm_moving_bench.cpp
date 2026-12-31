// lbm_moving_bench: 動く物体 (回転 Collider) がある場合の速度ベンチ。
// 実測条件 3 件を再現する:
//   tc      Taylor-Couette 96x96x192 (回転内筒 Cylinder + 外側静止壁)
//   fan     回転ファン 218x218x73 (hub Cylinder + 羽根 Box 8 枚)
//   fan-xl  同 436x436x146
// 既定は D3Q19 / BGK / FP16 / AA。--scale で格子を等方に縮小できる
// (lavapipe 等の相対傾向確認用。縮小時は物体も比例して縮む)。
// 出力: MLUPS、pass ごとの GPU 時間 (profilePasses)、flags 種別比率
// (computeFlagStats)、理論帯域効率の前提値。A/B 用に
// --bench-defines (カンマ区切り、LBM_BENCH_* を engine.benchDefines へ)、
// --no-colliders (Collider なし)、--skip-collider-pass
// (benchSkipColliderPass) を持つ。
//
// 実 GPU での再測 1 コマンド例 (ビルド済み前提):
//   ./build/lbm_moving_bench --case fan --streaming aa
//   ./build/lbm_moving_bench --case tc --streaming aa
//   ./build/lbm_moving_bench --case fan-xl --streaming aa
// 判定基準は docs/LBM.md「動く物体の高速化」節を参照。
#include "LbmExampleCommon.h"
#include "core/Collider.h"
#include <argparse/argparse.hpp>
#include <chrono>
#include <cmath>
#include <glm/gtc/quaternion.hpp>

using namespace nebula;

struct Args : public argparse::Args {
  std::string& case_name = kwarg("case", "tc / fan / fan-xl").set_default(std::string("fan"));
  std::string& streaming = kwarg("streaming", "aa/ab").set_default(std::string("aa"));
  std::string& storage = kwarg("storage", "fp16/fp32").set_default(std::string("fp16"));
  double& scale = kwarg("scale", "isotropic grid scale (1 = measured size)").set_default(1.0);
  int& steps = kwarg("steps", "timed steps").set_default(200);
  int& warmup = kwarg("warmup", "warmup steps").set_default(20);
  double& omega = kwarg("omega", "rotation speed [rad/step] (0 = auto: tip speed 0.08)").set_default(0.0);
  int& pose_every = kwarg("pose-every", "collider pose update interval [steps]").set_default(1);
  bool& no_colliders = flag("no-colliders", "run without colliders");
  bool& skip_collider_pass = flag("skip-collider-pass", "benchSkipColliderPass (wrong physics)");
  bool& static_pose = flag("static-pose", "keep collider pose fixed (omega only)");
  int& mass_correction = kwarg("mass-correction", "config.massCorrectionInterval").set_default(0);
  bool& outer_mask = flag("outer-mask", "tc: outer static solid mask (solid ~65%)");
  std::string& preset = kwarg("preset", "accurate/fast").set_default(std::string("accurate"));
  std::string& bench_defines =
      kwarg("bench-defines", "comma-separated LBM_BENCH_* defines")
          .set_default(std::string(""));
};

// ケース定義 (格子単位、cellSize=dt=1)。物体寸法は実測条件の再現を
// 意図した代表値で、ドメインに対する比率を保って scale する。
struct CaseDef {
  int nx, ny, nz;
  bool periodic[3];
};

static CaseDef caseDef(const std::string& name, double scale) {
  CaseDef d{};
  if(name == "tc") {
    d = {96, 96, 192, {false, false, true}};
  } else if(name == "fan") {
    d = {218, 218, 73, {false, false, false}};
  } else if(name == "fan-xl") {
    d = {436, 436, 146, {false, false, false}};
  } else {
    throw std::runtime_error("unknown case: " + name + " (tc/fan/fan-xl)");
  }
  d.nx = std::max(8, static_cast<int>(std::lround(d.nx * scale)));
  d.ny = std::max(8, static_cast<int>(std::lround(d.ny * scale)));
  d.nz = std::max(8, static_cast<int>(std::lround(d.nz * scale)));
  return d;
}

// 角度 angle [rad] での Collider 集合。poseFixed のとき姿勢は angle=0 の
// まま角速度だけ与える (円柱は軸まわり回転で形状不変、羽根は静止形状)。
static ColliderSet collidersAt(const std::string& name, const CaseDef& d, double angle,
                        double omega, bool poseFixed) {
  const float cx = d.nx * 0.5f, cy = d.ny * 0.5f, cz = d.nz * 0.5f;
  const float a  = poseFixed ? 0.0f : static_cast<float>(angle);
  ColliderSet cols;
  if(name == "tc") {
    // 回転内筒 (半径 = ドメイン幅の 1/3、軸 z) + 外側静止壁は
    // ドメイン面 (非周期 x/y) が担う
    const glm::quat q = glm::angleAxis(a, glm::vec3(0, 0, 1));
    cols.addCylinder({cx, cy, cz}, d.nx / 3.0f, d.nz * 0.5f, 0.3f, 0.0f,
                     {0, 0, 0}, q, {0, 0, static_cast<float>(omega)});
  } else {
    // ファン: hub 円柱 (軸 z) + 羽根 Box 8 枚 (半径方向に長い薄板、
    // ピッチ角 30 度)。羽根中心は hub 外周〜外周の間。
    const float hubR   = d.nx * 0.10f;
    const float tipR   = d.nx * 0.48f;
    const float bladeL = (tipR - hubR) * 0.5f; // 半径方向半長
    const float bladeC = hubR + bladeL;        // 羽根中心半径
    const glm::quat qz = glm::angleAxis(a, glm::vec3(0, 0, 1));
    cols.addCylinder({cx, cy, cz}, hubR, d.nz * 0.30f, 0.3f, 0.0f, {0, 0, 0},
                     qz, {0, 0, static_cast<float>(omega)});
    const glm::quat pitch =
        glm::angleAxis(glm::radians(30.0f), glm::vec3(1, 0, 0));
    for(int i = 0; i < 8; ++i) {
      const float th = a + i * glm::radians(45.0f);
      const glm::vec3 center{cx + bladeC * std::cos(th),
                             cy + bladeC * std::sin(th), cz};
      const glm::quat q =
          glm::angleAxis(th, glm::vec3(0, 0, 1)) * pitch;
      cols.addBox(center, {bladeL, d.nz * 0.02f + 0.5f, d.nz * 0.28f}, 0.3f,
                  0.0f, {0, 0, 0}, q, {0, 0, static_cast<float>(omega)});
    }
  }
  return cols;
}

int main(int argc, char* argv[]) {
  auto args = argparse::parse<Args>(argc, argv);
  try {
    const CaseDef d = caseDef(args.case_name, args.scale);
    LBMConfig cfg;
    cfg.lattice   = LBMLattice::D3Q19;
    cfg.collision = LBMCollision::BGK;
    cfg.nx        = d.nx;
    cfg.ny        = d.ny;
    cfg.nz        = d.nz;
    cfg.tau       = 0.8;
    cfg.streaming = detail::parseStreaming(args.streaming);
    cfg.storage   = detail::parseStorage(args.storage);
    cfg.periodic  = {d.periodic[0], d.periodic[1], d.periodic[2]};
    cfg.massCorrectionInterval = args.mass_correction;
    if(args.preset == "fast") cfg.preset = LBMPreset::Fast;
    else if(args.preset != "accurate")
      throw std::runtime_error("unknown preset: " + args.preset);

    HeadlessCtx ctx;
    ctx.init();
    LBMEngine engine;
    engine.config   = cfg;
    engine.cellSize = 1.0f; // 格子単位で指定する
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
    engine.benchSkipColliderPass = args.skip_collider_pass;
    engine.initializeUniform(1.0, {0.0, 0.0, 0.0});
    engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool,
                ctx.computeQueue, detail::SHADER_DIR_STR,
                ctx.supportsFp16Native);

    // GPU タイムスタンプ周期 (pass 内訳用)
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.physicalDevice, &props);
    uint32_t familyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx.physicalDevice, &familyCount,
                                             nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(ctx.physicalDevice, &familyCount,
                                             families.data());
    if(families[ctx.computeFamily].timestampValidBits > 0)
      engine.gpuTimestampPeriodNs = props.limits.timestampPeriod;
    engine.profilePasses = true;

    // 角速度の既定は先端速度 0.08 [格子単位] になる値 (格子を縮小しても
    // 壁速度の規模が保たれる)
    const double omega =
        args.omega > 0.0 ? args.omega
                         : 0.08 / (args.case_name == "tc" ? d.nx / 3.0
                                                          : d.nx * 0.48);
    LBMPassTimings passSum;
    auto runSteps = [&](int n, double angle0, bool accumulate) {
      // 姿勢はステップごとに更新する (実測条件と同じ使い方)
      for(int i = 0; i < n; ++i) {
        if(!args.no_colliders && i % args.pose_every == 0)
          engine.setColliders(collidersAt(args.case_name, d,
                                          angle0 + omega * i, omega,
                                          args.static_pose));
        VkCommandBuffer cmd = ctx.beginCmd();
        engine.step(cmd, 1);
        ctx.submitCmd(cmd);
        if(accumulate) {
          const LBMPassTimings t = engine.lastPassTimings();
          passSum.steps += t.steps;
          passSum.colliderMs += t.colliderMs;
          passSum.emitterMs += t.emitterMs;
          passSum.stepMs += t.stepMs;
          passSum.haloMs += t.haloMs;
          passSum.boundaryMs += t.boundaryMs;
        }
      }
    };
    runSteps(args.warmup, 0.0, false);
    const auto t0 = std::chrono::steady_clock::now();
    runSteps(args.steps, omega * args.warmup, true);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    const double mlups =
        static_cast<double>(engine.cells()) * args.steps / seconds / 1e6;
    const LBMPassTimings tm = passSum;
    const LBMFlagStats fs   = engine.computeFlagStats();
    const LBMStats st       = engine.computeStats();

    std::printf("case=%s grid=%dx%dx%d cells=%zu streaming=%s storage=%s%s "
                "colliders=%s%s scale=%.3g steps=%d\n",
                args.case_name.c_str(), d.nx, d.ny, d.nz, engine.cells(),
                args.streaming.c_str(), args.storage.c_str(),
                engine.fp16Native() ? "(native)" : "",
                args.no_colliders ? "off" : "on",
                args.skip_collider_pass ? "(pass skipped)" : "", args.scale,
                args.steps);
    for(const std::string& b : engine.benchDefines)
      std::printf("bench-define: %s\n", b.c_str());
    std::printf("MLUPS=%.1f  ms/step=%.4f  finite=%d max|u|=%.5f\n", mlups,
                seconds * 1e3 / args.steps, st.finite ? 1 : 0, st.maxSpeed);
    if(tm.steps > 0) {
      const double n = static_cast<double>(tm.steps);
      std::printf("pass ms/step (GPU timestamp, %llu steps): collider=%.4f "
                  "emitter=%.4f step=%.4f halo=%.4f boundary=%.4f "
                  "total=%.4f\n",
                  static_cast<unsigned long long>(tm.steps),
                  tm.colliderMs / n, tm.emitterMs / n, tm.stepMs / n,
                  tm.haloMs / n, tm.boundaryMs / n, tm.totalMs() / n);
    } else {
      std::printf("pass ms/step: unavailable (no timestamps)\n");
    }
    const double inv = 100.0 / static_cast<double>(fs.cells);
    std::printf("flags: fast=%.2f%% wallOnly=%.2f%% slow=%.2f%% solid=%.2f%% "
                "inactive=%.2f%% (slow ratio=%.2f%%)\n",
                fs.fastFluid * inv, fs.wallOnlyFluid * inv, fs.slowFluid * inv,
                fs.solid * inv, fs.inactive * inv, fs.slow() * inv);
    std::printf("memory: %s\n", engine.memoryReport().describe().c_str());
    std::printf("slowListActive=%d slowCells(host)=%u\n",
                engine.slowListActive() ? 1 : 0, engine.slowCellCount());
    engine.cleanup();
    ctx.cleanup();
    if(!st.finite) return 1;
  } catch(const std::exception& e) {
    std::fprintf(stderr, "Fatal: %s\n", e.what());
    return 1;
  }
  return 0;
}
