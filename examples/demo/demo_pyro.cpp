/**
 * demo_pyro — 爆発・火災・粉塵の shot を PyroEngine (fx 拡張) で計算する。
 *
 * shot は examples/demo/pyro/shots/<name>.json。出力は <out>/ に
 *   frame_%04d.pyv     疎な 8^3 タイル (half float): density, temperature, flame [, vx, vy, vz]
 *   particles_%04d.bin 破片・火花・水しぶき粒子
 *   shot.json          実際に使った設定 (描画スクリプトが読む)
 *   stats.json         計算時間・メモリ
 * 描画は render/render_pyro.py (Blender)。
 */
#include "engine/PyroEngine.h"
#include "helpers/HeadlessCtx.h"
#include "pyro/Json.h"
#include "pyro/Lagrangian.h"

#include <argparse/argparse.hpp>
#include <glm/gtc/packing.hpp>

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <thread>

namespace fs = std::filesystem;
using Clock  = std::chrono::steady_clock;

struct Args : public argparse::Args {
  std::string& shot      = kwarg("shot", "shot 名 (shots/<name>.json) または JSON のパス").set_default(std::string(""));
  std::string& shots_dir = kwarg("shots-dir", "shot 定義のディレクトリ").set_default(std::string(PYRO_SHOTS_DIR));
  bool& list             = flag("list", "shot の一覧を表示して終了");
  std::string& out       = kwarg("out", "出力ディレクトリ (既定 out/pyro/<shot>)").set_default(std::string(""));
  int& res               = kwarg("res", "最長軸のセル数 (0 = shot の値)").set_default(0);
  float& res_scale       = kwarg("res-scale", "shot の解像度に掛ける係数").set_default(1.0f);
  int& frames            = kwarg("frames", "出力フレーム数 (0 = shot の duration*fps)").set_default(0);
  int& substeps          = kwarg("substeps", "1 出力フレームあたりのステップ数 (0 = shot の値)").set_default(0);
  int& output_every      = kwarg("output-every", "何フレームごとに書き出すか").set_default(1);
  std::string& set       = kwarg("set", "shot の値の上書き 'key=value,...' (physics の項目、または duration/fps/time_scale)").set_default(std::string(""));
  bool& no_maccormack    = flag("no-maccormack", "移流をセミラグランジュにする");
  bool& no_multigrid     = flag("no-multigrid", "圧力解法を Red-Black GS にする");
  int& pressure_iters    = kwarg("pressure-iters", "--no-multigrid のときの sweep 回数").set_default(40);
  bool& no_turbulence    = flag("no-turbulence", "curl noise 乱流を切る");
  bool& no_vorticity     = flag("no-vorticity", "渦度閉じ込めを切る");
  bool& no_particles     = flag("no-particles", "破片・火花・水しぶきを切る");
  bool& no_output        = flag("no-output", "体積を書き出さない (速度計測用)");
  bool& no_parcels       = flag("no-parcels", "液滴・土砂の塊 (shot の parcels) を切る");
  bool& no_bodies        = flag("no-bodies", "剛体の破片 (shot の bodies) を切る");
  bool& no_cloth         = flag("no-cloth", "XPBD の布 (shot の cloth) を切る");
  bool& no_body_collide  = flag("no-body-collisions", "剛体の破片どうしの衝突 (shot の body_collisions) を切る");
  bool& no_body_break    = flag("no-body-break", "剛体の破片が折れる処理 (shot の body_break) を切る");
  bool& no_upres         = flag("no-upres", "2 倍解像度のスカラー (physics の upres) を切る");
  bool& velocity         = flag("velocity", "速度も書き出す (モーションブラー用)");
  bool& report_residual  = flag("report-residual", "最後に圧力ポアソン残差と発散の RMS を表示する");
};

static glm::vec3 vec3Of(const Json& j, glm::vec3 def = glm::vec3(0.0f)) {
  if(j.type == Json::Number) return glm::vec3(float(j.num));
  if(j.type != Json::Array || j.arr.size() != 3) return def;
  return {float(j.arr[0].num), float(j.arr[1].num), float(j.arr[2].num)};
}

// ── 時間変化する Emitter ───────────────────────────────────────────
// shot の size は Box が半寸法、Sphere が x=半径、Cylinder が (半径, 半径, 半高)、Ring が (大半径, 管の半径, 半高)、Ellipsoid が各半径。
static void setSize(Emitter& e, glm::vec3 size) {
  if(auto* b = dynamic_cast<AABBEmitter*>(&e)) b->size = size * 2.0f;
  else if(auto* s = dynamic_cast<SphereEmitter*>(&e)) s->radius = size.x;
  else if(auto* c = dynamic_cast<EllipseEmitter*>(&e)) c->semiA = c->semiB = size.x, c->halfHeightZ = size.z;
  else if(auto* r = dynamic_cast<RingEmitter*>(&e)) r->radius = size.x, r->tubeRadius = size.y, r->halfHeight = size.z;
  else if(auto* q = dynamic_cast<EllipsoidEmitter*>(&e)) q->radii = size;
}

struct TimedSource {
  std::shared_ptr<Emitter> emitter;
  glm::vec3 center{0.0f}, size{1.0f}; // t0 での値
  float density = 0.0f, fuel = 0.0f, expansion = 0.0f, seed = 0.0f;
  float t0 = 0.0f, t1 = 1e9f;
  float fadeIn = 0.0f, fadeOut = 0.0f;
  glm::vec3 move{0.0f}; // 中心の速度 [m/s]
  float grow = 0.0f, growDecay = 0.0f; // size.x の成長速度と減速率 (ダストリング・膨張する火球)
  float churn = 0.0f;   // ノイズ模様の変化の速さ
  float flicker = 0.0f; // 供給量の揺らぎ (0..1)

  // 時刻 t の状態に書き換えた Emitter を返す。放出していなければ nullptr
  std::shared_ptr<Emitter> at(float t, float dt) const {
    if(t + dt <= t0 || t >= t1) return nullptr;
    const float tau = std::max(0.0f, t - t0);
    float k         = 1.0f;
    if(fadeIn > 0.0f) k *= std::min(1.0f, (tau + dt) / fadeIn);
    if(fadeOut > 0.0f) k *= std::clamp((t1 - t) / fadeOut, 0.0f, 1.0f);
    if(flicker > 0.0f) k *= 1.0f + flicker * std::sin(t * 17.0f + seed * 3.1f) * std::sin(t * 7.3f + seed);
    glm::vec3 s = size;
    s.x += growDecay > 0.0f ? grow / growDecay * (1.0f - std::exp(-growDecay * tau)) : grow * tau;
    setSize(*emitter, s);
    emitter->center      = center + move * tau;
    emitter->seed        = seed + churn * t;
    emitter->densityRate = density * k, emitter->fuelRate = fuel * k, emitter->expansion = expansion * k;
    return emitter;
  }
};

static TimedSource parseSource(const Json& j) {
  TimedSource s;
  const std::string shape = j.text("shape", "sphere");
  if(shape == "box") s.emitter = std::make_shared<AABBEmitter>();
  else if(shape == "cylinder") s.emitter = std::make_shared<EllipseEmitter>();
  else if(shape == "ring") s.emitter = std::make_shared<RingEmitter>();
  else if(shape == "ellipsoid") s.emitter = std::make_shared<EllipsoidEmitter>();
  else s.emitter = std::make_shared<SphereEmitter>();
  Emitter& e        = *s.emitter;
  e.step_count      = 0; // 放出期間は t0 / t1 で決める
  e.setValue        = j.number("set", 0) != 0;
  e.temperature     = float(j.number("temperature", 0));
  e.inflowVelocity  = vec3Of(j["velocity"]);
  e.radialSpeed     = float(j.number("radial", 0));
  const bool hasVel = j.has("velocity") || j.has("radial");
  e.velRate         = float(j.number("vel_rate", hasVel ? 6.0 : 0.0));
  e.noise           = float(j.number("noise", 0.0));
  e.breakup         = float(j.number("breakup", 0.0));
  e.noiseScale      = float(j.number("noise_scale", 1.0));
  s.center          = vec3Of(j["center"]);
  s.size            = vec3Of(j["size"], glm::vec3(1.0f));
  s.density         = float(j.number("density", 0));
  s.fuel            = float(j.number("fuel", 0));
  s.expansion       = float(j.number("expansion", 0));
  s.seed            = float(j.number("seed", 0.0));
  s.t0              = float(j.number("t0", 0));
  s.t1              = float(j.number("t1", 1e9));
  s.fadeIn          = float(j.number("fade_in", 0));
  s.fadeOut         = float(j.number("fade_out", 0));
  s.move            = vec3Of(j["move"]);
  s.grow            = float(j.number("grow", 0));
  s.growDecay       = float(j.number("grow_decay", 0));
  s.churn           = float(j.number("churn", 0));
  s.flicker         = float(j.number("flicker", 0));
  return s;
}

// ── 障害物 ────────────────────────────────────────────────────────
struct Obstacle {
  std::string shape;
  glm::vec3 center{0.0f}, size{1.0f}; // center は底面ではなく中心。size は全寸
  float thickness = 0.2f;
  float yaw       = 0.0f; // box の Z 軸まわりの回転 [deg]
  float collapseStart = -1.0f, collapseDuration = 1.0f, sink = 0.0f; // 沈下崩壊: 高さが (1-sink) まで縮む
};

static float boxSdf(glm::vec3 p, glm::vec3 c, glm::vec3 h) {
  const glm::vec3 d = glm::abs(p - c) - h;
  return glm::length(glm::max(d, glm::vec3(0.0f))) + std::min(std::max(d.x, std::max(d.y, d.z)), 0.0f);
}

static float obstacleSdf(const Obstacle& o, glm::vec3 p, float t, float cell) {
  glm::vec3 c = o.center, h = o.size * 0.5f;
  if(o.collapseStart >= 0.0f && t > o.collapseStart) {
    float u = std::clamp((t - o.collapseStart) / o.collapseDuration, 0.0f, 1.0f);
    u *= u; // 重力落下に近い加速
    const float bottom = c.z - h.z;
    h.z *= 1.0f - o.sink * u;
    c.z = bottom + h.z;
  }
  if(o.shape == "cylinder" || o.shape == "tower") {
    const glm::vec2 d(p.x - c.x, p.y - c.y);
    float radius = h.x;
    if(o.shape == "tower") { // 冷却塔: 腰がくびれた回転面
      const float u = std::clamp((p.z - (c.z - h.z)) / (2.0f * h.z), 0.0f, 1.0f);
      radius        = h.x * (0.60f + 0.40f * std::pow(std::abs(u - 0.75f) / 0.75f, 2.0f));
    }
    const glm::vec2 q(glm::length(d) - radius, std::abs(p.z - c.z) - h.z);
    return glm::length(glm::max(q, glm::vec2(0.0f))) + std::min(std::max(q.x, q.y), 0.0f);
  }
  if(o.shape == "sphere") return glm::length(p - c) - h.x;
  if(o.shape == "walls") { // 4 枚の壁 (角に隙間)。火災旋風の吸い込み口
    const float th = std::max(o.thickness, cell * 1.2f) * 0.5f, gap = o.size.x * 0.12f;
    float s = boxSdf(p, c + glm::vec3(h.x, gap, 0), {th, h.y - gap, h.z});
    s       = std::min(s, boxSdf(p, c + glm::vec3(-h.x, -gap, 0), {th, h.y - gap, h.z}));
    s       = std::min(s, boxSdf(p, c + glm::vec3(gap, -h.y, 0), {h.x - gap, th, h.z}));
    s       = std::min(s, boxSdf(p, c + glm::vec3(-gap, h.y, 0), {h.x - gap, th, h.z}));
    return s;
  }
  // box: 薄い板でも少なくとも 1 セルは固体になるようにする
  if(o.yaw != 0.0f) {
    const float a     = glm::radians(o.yaw);
    const glm::vec3 d = p - c;
    p                 = c + glm::vec3(d.x * std::cos(a) + d.y * std::sin(a), -d.x * std::sin(a) + d.y * std::cos(a), d.z);
  }
  return boxSdf(p, c, glm::max(h, glm::vec3(cell * 0.6f)));
}

static void parallelFor(uint32_t n, const std::function<void(uint32_t, uint32_t)>& f) {
  const uint32_t nt = std::max(1u, std::min(12u, std::thread::hardware_concurrency()));
  std::vector<std::thread> th;
  for(uint32_t i = 0; i < nt; i++) th.emplace_back([&, i] { f(uint32_t(uint64_t(n) * i / nt), uint32_t(uint64_t(n) * (i + 1) / nt)); });
  for(auto& t : th) t.join();
}

// ── 粒子 (CPU)。空気抵抗で格子の速度場に引かれる ────────────────────
struct Particle {
  glm::vec3 pos, vel;
  float size, age, life, drag, spin;
  uint32_t type; // 0 破片, 1 火花, 2 水しぶき
  bool trail;
};
struct Emit {
  uint32_t type, count;
  float t, radius, speedMin, speedMax, upBias, drag, sizeMin, sizeMax, lifeMin, lifeMax, spread;
  glm::vec3 center, dir;
  int trails;
  float trailDensity, trailTemp, trailFuel, trailRadius, trailTime;
  bool done = false;
};
static Emit parseEmit(const Json& j) {
  Emit e{};
  const std::string t = j.text("type", "debris");
  e.type              = t == "spark" ? 1u : t == "spray" ? 2u : 0u;
  e.count             = uint32_t(j.number("count", 200));
  e.t                 = float(j.number("t", 0));
  e.center            = vec3Of(j["center"]);
  e.radius            = float(j.number("radius", 1));
  e.speedMin          = float(j.number("speed_min", 5));
  e.speedMax          = float(j.number("speed_max", 20));
  e.upBias            = float(j.number("up", 0.4));
  e.dir               = vec3Of(j["dir"]);
  e.spread            = float(j.number("spread", 1.0));
  e.drag              = float(j.number("drag", e.type == 1u ? 1.5 : 0.15));
  e.sizeMin           = float(j.number("size_min", 0.05));
  e.sizeMax           = float(j.number("size_max", 0.2));
  e.lifeMin           = float(j.number("life_min", 1.0));
  e.lifeMax           = float(j.number("life_max", 4.0));
  e.trails            = int(j.number("trails", 0));
  e.trailDensity      = float(j.number("trail_density", 6));
  e.trailTemp         = float(j.number("trail_temp", 0));
  e.trailFuel         = float(j.number("trail_fuel", 0));
  e.trailRadius       = float(j.number("trail_radius", 0.3));
  e.trailTime         = float(j.number("trail_time", 0.8));
  return e;
}

int main(int argc, char* argv[]) {
  auto args = argparse::parse<Args>(argc, argv);
  try {
    if(args.list || args.shot.empty()) {
      std::vector<std::string> names;
      for(const auto& e : fs::directory_iterator(args.shots_dir))
        if(e.path().extension() == ".json") names.push_back(e.path().stem().string());
      std::sort(names.begin(), names.end());
      for(const auto& n : names) std::printf("%s\n", n.c_str());
      return 0;
    }
    const std::string path = args.shot.find(".json") != std::string::npos ? args.shot : args.shots_dir + "/" + args.shot + ".json";
    Json shot              = Json::load(path);
    const std::string name = fs::path(path).stem().string();

    // --set の上書き
    {
      std::stringstream ss(args.set);
      std::string kv;
      while(std::getline(ss, kv, ',')) {
        const size_t eq = kv.find('=');
        if(eq == std::string::npos) continue;
        const std::string k = kv.substr(0, eq);
        const Json v        = Json::parse(kv.substr(eq + 1));
        if(k == "duration" || k == "fps" || k == "time_scale" || k == "substeps") shot.obj[k] = v;
        else {
          shot.obj["physics"].type   = Json::Object;
          shot.obj["physics"].obj[k] = v;
        }
      }
    }

    const glm::vec3 domain = vec3Of(shot["domain"], glm::vec3(10.0f));
    const float maxAxis    = std::max({domain.x, domain.y, domain.z});
    int res                = args.res > 0 ? args.res : int(std::lround(shot.number("res", 160) * args.res_scale));
    const float cell       = maxAxis / float(res);
    const float fps        = float(shot.number("fps", 30));
    const float timeScale  = float(shot.number("time_scale", 1.0));
    const int substeps     = args.substeps > 0 ? args.substeps : std::max(1, int(shot.number("substeps", 1)));
    const int frames       = args.frames > 0 ? args.frames : int(std::lround(shot.number("duration", 5.0) * fps));
    const float frameDt    = timeScale / fps;
    const float dt         = frameDt / float(substeps);
    const std::string out  = args.out.empty() ? "out/pyro/" + name : args.out;
    fs::create_directories(out);

    lag::System lagr; // shot に parcels / bodies / cloth があるときだけ使う
    lagr.init(shot, domain, !args.no_parcels, !args.no_bodies, !args.no_cloth, !args.no_body_collide, !args.no_body_break);
    // 前回の実行の出力が残っていると、切った要素が描かれてしまう
    for(const auto& e : fs::directory_iterator(out)) {
      const std::string f = e.path().filename().string();
      if(!args.no_output && (f.starts_with("parcels") || f.starts_with("bodies_") || f.starts_with("cloth_"))) fs::remove(e.path());
    }

    const auto tStart = Clock::now();
    if(shot["sources"].arr.empty() && !lagr.empty()) { // 流体を解かない shot (液滴だけ): GPU を使わない
      Json used = shot;
      auto num  = [](double v) {
        Json j;
        j.type = Json::Number, j.num = v;
        return j;
      };
      used.obj["name"]     = Json{};
      used.obj["name"].type = Json::String, used.obj["name"].str = name;
      used.obj["frames"]   = num(frames);
      std::ofstream(out + "/shot.json") << used.dump() << "\n";
      float t       = 0.0f;
      double stepSec = 0.0, writeSec = 0.0;
      for(int frame = 0; frame < frames; frame++) {
        const auto s0 = Clock::now();
        lagr.step(t, frameDt, substeps, {});
        stepSec += std::chrono::duration<double>(Clock::now() - s0).count();
        t += frameDt;
        if(args.no_output) continue;
        const auto w0 = Clock::now();
        lagr.write(out, frame, t);
        // 描画スクリプトはフレーム番号を frame_*.pyv で数えるので、空の体積を置く
        char fn[512];
        std::snprintf(fn, sizeof(fn), "%s/frame_%04d.pyv", out.c_str(), frame);
        std::ofstream os(fn, std::ios::binary);
        const uint32_t head[3] = {8, 8, 8}, nc = 3, cnt = 0;
        os.write("PYV1", 4);
        os.write(reinterpret_cast<const char*>(head), 12);
        os.write(reinterpret_cast<const char*>(&cell), 4);
        os.write(reinterpret_cast<const char*>(&t), 4);
        os.write(reinterpret_cast<const char*>(&nc), 4);
        os.write(reinterpret_cast<const char*>(&cnt), 4);
        writeSec += std::chrono::duration<double>(Clock::now() - w0).count();
      }
      const double total = std::chrono::duration<double>(Clock::now() - tStart).count();
      struct rusage ru{};
      getrusage(RUSAGE_SELF, &ru);
      const glm::uvec3 g = lagr.parcels.n;
      char js[600];
      std::snprintf(js, sizeof(js), "{\"shot\":\"%s\",\"grid\":[%u,%u,%u],\"frames\":%d,\"substeps\":%d,\"ms_per_step_median\":%.3f,\"sim_seconds\":%.3f,\"write_seconds\":%.3f,\"total_seconds\":%.3f,\"gpu_buffer_mb\":0,\"ram_peak_mb\":%.1f}\n",
                    name.c_str(), g.x, g.y, g.z, frames, substeps, total * 1e3 / (frames * substeps), stepSec, writeSec, total, ru.ru_maxrss / 1024.0);
      std::ofstream(out + "/stats.json") << js;
      std::printf("%s", js);
      return 0;
    }
    HeadlessCtx ctx;
    ctx.init();

    PyroEngine engine;
    // 軸ごとのセル数を 8 の倍数にそろえる (出力タイルが端数にならないように)
    const glm::uvec3 cells = glm::uvec3(glm::ceil(domain / cell / 8.0f - 1e-3f)) * 8u;
    engine.cellSize        = cell;
    engine.domainSize      = glm::vec3(cells) * cell * (1.0f - 1e-6f);
    engine.fx.enabled      = true;
    // 2 倍解像度のスカラー出力は確保前に決める (速度の出力とは併用しない)
    const bool useUpres = !args.velocity && !args.no_upres && shot["features"].number("upres", 1) != 0;
    engine.fx.upres     = useUpres ? int(shot["physics"].number("upres", 1)) : 1;
    // 高解像度場は出力にしか使わないので、既定では 1 出力フレームに 1 回だけ移流する
    engine.fx.upresEvery = std::max(1, int(shot["physics"].number("upres_every", substeps)));
    engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADER_DIR);

    const Json& ph = shot["physics"];
    PyroFx& fx     = engine.fx;
#define P(field, key) fx.field = float(ph.number(key, fx.field))
    P(burnRate, "burn_rate");
    P(ignitionK, "ignition_k");
    P(heatK, "heat_k");
    P(maxTempK, "max_temp_k");
    P(sootYield, "soot_yield");
    P(expansion, "expansion");
    P(flameGain, "flame_gain");
    P(flameDecay, "flame_decay");
    P(mixing, "mixing");
    P(buoyancy, "buoyancy");
    P(buoyancySatK, "buoyancy_sat_k");
    P(sootWeight, "soot_weight");
    P(cooling, "cooling");
    P(coolingSoot, "cooling_soot");
    P(tempDiss, "temp_diss");
    P(densDiss, "dens_diss");
    P(densDissCore, "dens_diss_core");
    P(fuelDiss, "fuel_diss");
    P(turbulence, "turbulence");
    P(turbScale, "turb_scale");
    P(turbEvolve, "turb_evolve");
    P(windRate, "wind_rate");
    P(windShear, "wind_shear");
    P(swirl, "swirl");
    P(swirlRadius, "swirl_radius");
    P(swirlHeight, "swirl_height");
    P(swirlInflow, "swirl_inflow");
    P(swirlUpdraft, "swirl_updraft");
    P(swirlRate, "swirl_rate");
    P(lift, "lift");
    P(liftHeight, "lift_height");
    P(liftMaxVel, "lift_max_vel");
    P(spongeRate, "sponge_rate");
    P(stratLapse, "strat_lapse");
    P(stratHeight, "strat_height");
    P(upresTurb, "upres_turb");
    P(upresRate, "upres_rate");
    P(upresShell, "upres_shell");
    P(radOpacity, "rad_opacity");
    P(radLength, "rad_length");
    P(confinementMax, "confinement_max");
    P(maxSpeed, "max_speed");
#undef P
    fx.spongeCells = int(ph.number("sponge_cells", fx.spongeCells));
    fx.mgCycles    = int(ph.number("mg_cycles", fx.mgCycles));
    fx.wind        = vec3Of(ph["wind"]);
    if(fx.wind != glm::vec3(0.0f) && !ph.has("wind_rate")) fx.windRate = 0.5f;
    fx.swirlCenter          = vec3Of(ph["swirl_center"], domain * glm::vec3(0.5f, 0.5f, 0.0f));
    fx.macCormack           = !args.no_maccormack && ph.number("maccormack", 1) != 0;
    fx.multigrid            = !args.no_multigrid && ph.number("multigrid", 1) != 0;
    engine.numPressureIters = args.pressure_iters;
    engine.pc_.vorticityEps = args.no_vorticity ? 0.0f : float(ph.number("vorticity", 4.0));
    if(args.no_turbulence) fx.turbulence = 0.0f;
    // 側面と上面は開放、地面 (-Z) は閉じる
    engine.pc_.openBoundaryMask = uint32_t(ph.number("open_mask", 1 | 2 | 4 | 8 | 32));

    std::vector<TimedSource> sources;
    for(const Json& j : shot["sources"].arr) sources.push_back(parseSource(j));
    std::vector<Obstacle> obstacles;
    for(const Json& j : shot["obstacles"].arr) {
      if(j.number("solid", 1) == 0) continue; // 見た目だけの構造物
      Obstacle o;
      o.shape            = j.text("shape", "box");
      o.center           = vec3Of(j["center"]);
      o.size             = vec3Of(j["size"], glm::vec3(1.0f));
      o.thickness        = float(j.number("thickness", 0.2));
      o.yaw              = float(j.number("yaw", 0));
      o.collapseStart    = float(j.number("collapse_start", -1));
      o.collapseDuration = float(j.number("collapse_duration", 1));
      o.sink             = float(j.number("sink", 0));
      obstacles.push_back(o);
    }
    std::vector<Emit> emits;
    if(!args.no_particles)
      for(const Json& j : shot["particles"].arr) emits.push_back(parseEmit(j));

    const glm::uvec3 n = engine.gridRes();
    const uint32_t NC  = engine.totalCells();
    std::printf("[%s] grid %ux%ux%u (%.1fM cells, h=%.3fm) frames=%d substeps=%d dt=%.5fs\n", name.c_str(), n.x, n.y, n.z, NC / 1e6, cell, frames, substeps, dt);

    // ── 障害物 SDF ──
    double sdfSeconds = 0.0;
    std::vector<float> lastSdf; // 残差の計算で固体セルを除くために保持
    auto buildSdf     = [&](float t) {
      const auto t0 = Clock::now();
      std::vector<float> sdf(NC, 1e6f);
      for(const Obstacle& o : obstacles) {
        glm::vec3 half = o.size * 0.5f + glm::vec3(3.0f * cell);
        if(o.yaw != 0.0f) half.x = half.y = glm::length(glm::vec2(half.x, half.y)); // 回転した分を含む範囲
        const glm::ivec3 lo  = glm::max(glm::ivec3(glm::floor((o.center - half) / cell)), glm::ivec3(0));
        const glm::ivec3 hi  = glm::min(glm::ivec3(glm::ceil((o.center + half) / cell)), glm::ivec3(n));
        if(hi.x <= lo.x || hi.y <= lo.y || hi.z <= lo.z) continue;
        parallelFor(uint32_t(hi.z - lo.z), [&](uint32_t a, uint32_t b) {
          for(int z = lo.z + int(a); z < lo.z + int(b); z++)
            for(int y = lo.y; y < hi.y; y++)
              for(int x = lo.x; x < hi.x; x++) {
                float& s = sdf[engine.cellIndex(uint32_t(x), uint32_t(y), uint32_t(z))];
                s        = std::min(s, obstacleSdf(o, (glm::vec3(x, y, z) + 0.5f) * cell, t, cell));
              }
        });
      }
      engine.setColliderSDF(sdf);
      lastSdf = std::move(sdf);
      sdfSeconds += std::chrono::duration<double>(Clock::now() - t0).count();
    };
    float collapseEnd = -1.0f;
    for(const auto& o : obstacles)
      if(o.collapseStart >= 0.0f) collapseEnd = std::max(collapseEnd, o.collapseStart + o.collapseDuration);
    if(!obstacles.empty()) buildSdf(0.0f);

    // ── 読み戻し用ステージング ──
    struct Staging {
      VkBuffer buf = VK_NULL_HANDLE;
      VmaAllocation alloc{};
      void* ptr         = nullptr;
      VkDeviceSize size = 0;
    };
    auto makeStaging = [&](VkDeviceSize size) {
      Staging s;
      s.size = size;
      VkBufferCreateInfo bi{};
      bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
      bi.size  = size;
      bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      VmaAllocationCreateInfo ai{};
      ai.usage = VMA_MEMORY_USAGE_GPU_TO_CPU;
      ai.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT;
      VmaAllocationInfo info;
      if(vmaCreateBuffer(ctx.allocator, &bi, &ai, &s.buf, &s.alloc, &info) != VK_SUCCESS) throw std::runtime_error("staging alloc failed");
      s.ptr = info.pMappedData;
      return s;
    };
    const uint32_t os_ = engine.outputScale(); // スカラー出力の解像度の倍率
    const uint64_t NO  = uint64_t(NC) * os_ * os_ * os_;
    Staging stDens = makeStaging(NO * 4ull), stTemp = makeStaging(NO * 4ull), stFlame = makeStaging(NO * 4ull), stVel = makeStaging(NC * 16ull);
    auto readback = [&](const std::vector<std::pair<VkBuffer, Staging*>>& list) {
      VkCommandBuffer cmd = ctx.beginCmd();
      VkMemoryBarrier b{};
      b.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
      b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
      for(const auto& [src, dst] : list) {
        VkBufferCopy region{0, 0, dst->size};
        vkCmdCopyBuffer(cmd, src, dst->buf, 1, &region);
      }
      ctx.submitCmd(cmd);
      for(const auto& [src, dst] : list) vmaInvalidateAllocation(ctx.allocator, dst->alloc, 0, VK_WHOLE_SIZE);
    };

    // ── 疎タイル書き出し ──
    const glm::uvec3 outN = n * os_;
    const float outCell   = cell / float(os_);
    const glm::uvec3 nt   = outN / 8u;
    auto outIndex = [&](uint32_t x, uint32_t y, uint32_t z) { return size_t(x) + size_t(outN.x) * (size_t(y) + size_t(outN.y) * z); };
    double writeSeconds = 0.0;
    uint64_t bytesWritten = 0;
    auto writeFrame = [&](int frame, float t) {
      const auto t0 = Clock::now();
      std::vector<std::pair<VkBuffer, Staging*>> list{{engine.getOutputDensityBuffer(), &stDens}, {engine.getOutputTemperatureBuffer(), &stTemp}, {engine.getOutputFlameBuffer(), &stFlame}};
      if(args.velocity) list.push_back({engine.getVelocityBuffer(), &stVel});
      readback(list);
      const float *d = static_cast<float*>(stDens.ptr), *T = static_cast<float*>(stTemp.ptr), *f = static_cast<float*>(stFlame.ptr), *v = static_cast<float*>(stVel.ptr);
      const uint32_t ntiles = nt.x * nt.y * nt.z;
      std::vector<uint8_t> active(ntiles, 0);
      parallelFor(ntiles, [&](uint32_t a, uint32_t b) {
        for(uint32_t ti = a; ti < b; ti++) {
          const glm::uvec3 o = glm::uvec3(ti % nt.x, (ti / nt.x) % nt.y, ti / (nt.x * nt.y)) * 8u;
          for(uint32_t z = 0; z < 8 && !active[ti]; z++)
            for(uint32_t y = 0; y < 8 && !active[ti]; y++) {
              const size_t base = outIndex(o.x, o.y + y, o.z + z);
              for(uint32_t x = 0; x < 8; x++)
                if(d[base + x] > 2e-3f || T[base + x] > 60.0f || f[base + x] > 2e-3f) {
                  active[ti] = 1;
                  break;
                }
            }
        }
      });
      std::vector<uint32_t> tiles;
      for(uint32_t ti = 0; ti < ntiles; ti++)
        if(active[ti]) tiles.push_back(ti);
      const uint32_t nc = args.velocity ? 6u : 3u;
      std::vector<uint16_t> data(size_t(nc) * tiles.size() * 512u);
      parallelFor(uint32_t(tiles.size()), [&](uint32_t a, uint32_t b) {
        for(uint32_t k = a; k < b; k++) {
          const uint32_t ti  = tiles[k];
          const glm::uvec3 o = glm::uvec3(ti % nt.x, (ti / nt.x) % nt.y, ti / (nt.x * nt.y)) * 8u;
          for(uint32_t z = 0; z < 8; z++)
            for(uint32_t y = 0; y < 8; y++) {
              const size_t base = outIndex(o.x, o.y + y, o.z + z);
              for(uint32_t x = 0; x < 8; x++) {
                const size_t l = size_t(k) * 512u + x + 8u * (y + 8u * z), stride = tiles.size() * 512u;
                data[l]              = glm::packHalf1x16(std::min(d[base + x], 6e4f));
                data[stride + l]     = glm::packHalf1x16(std::min(T[base + x], 6e4f));
                data[2 * stride + l] = glm::packHalf1x16(std::min(f[base + x], 6e4f));
                if(args.velocity)
                  for(uint32_t c = 0; c < 3; c++) data[(3 + c) * stride + l] = glm::packHalf1x16(v[size_t(base + x) * 4u + c]);
              }
            }
        }
      });
      char fn[512];
      std::snprintf(fn, sizeof(fn), "%s/frame_%04d.pyv", out.c_str(), frame);
      std::ofstream os(fn, std::ios::binary);
      const uint32_t cnt = uint32_t(tiles.size());
      os.write("PYV1", 4);
      os.write(reinterpret_cast<const char*>(&outN), 12);
      os.write(reinterpret_cast<const char*>(&outCell), 4);
      os.write(reinterpret_cast<const char*>(&t), 4);
      os.write(reinterpret_cast<const char*>(&nc), 4);
      os.write(reinterpret_cast<const char*>(&cnt), 4);
      os.write(reinterpret_cast<const char*>(tiles.data()), std::streamsize(tiles.size() * 4));
      os.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size() * 2));
      if(!os) throw std::runtime_error(std::string("write failed: ") + fn);
      bytesWritten += 36 + tiles.size() * 4 + data.size() * 2;
      writeSeconds += std::chrono::duration<double>(Clock::now() - t0).count();
    };

    // ── 粒子 ──
    std::vector<Particle> parts;
    std::mt19937 rng(uint32_t(shot.number("seed", 7)));
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    struct Trail {
      size_t part;
      const Emit* e;
    };
    std::vector<Trail> trails;
    auto spawn = [&](const Emit& e) {
      int made = 0;
      for(uint32_t i = 0; i < e.count; i++) {
        glm::vec3 d;
        do d = glm::vec3(U(rng), U(rng), U(rng)) * 2.0f - 1.0f;
        while(glm::dot(d, d) > 1.0f || glm::dot(d, d) < 1e-3f);
        d = glm::normalize(d);
        d.z = std::abs(d.z) * (1.0f - e.upBias) + e.upBias;
        if(e.dir != glm::vec3(0.0f)) d = glm::normalize(e.dir) + d * e.spread;
        d                    = glm::normalize(d);
        const float speed    = glm::mix(e.speedMin, e.speedMax, std::pow(U(rng), 1.5f));
        const glm::vec3 off  = glm::vec3(U(rng), U(rng), U(rng)) * 2.0f - 1.0f;
        Particle p;
        p.pos   = e.center + off * e.radius;
        p.pos.z = std::max(p.pos.z, 0.05f);
        p.vel   = d * speed;
        p.size  = glm::mix(e.sizeMin, e.sizeMax, std::pow(U(rng), 3.0f));
        p.age = 0.0f, p.life = glm::mix(e.lifeMin, e.lifeMax, U(rng)), p.drag = e.drag, p.spin = U(rng) * 6.283f;
        p.type  = e.type;
        p.trail = made < e.trails;
        parts.push_back(p);
        if(p.trail) trails.push_back({parts.size() - 1, &e}), made++;
      }
    };
    auto stepParticles = [&](float h, const float* vel) {
      parallelFor(uint32_t(parts.size()), [&](uint32_t a, uint32_t b) {
        for(uint32_t i = a; i < b; i++) {
          Particle& p = parts[i];
          if(p.age >= p.life) continue;
          p.age += h;
          glm::vec3 air(0.0f);
          const glm::ivec3 c = glm::ivec3(glm::floor(p.pos / cell));
          if(vel && glm::all(glm::greaterThanEqual(c, glm::ivec3(0))) && glm::all(glm::lessThan(c, glm::ivec3(n)))) {
            const size_t id = size_t(engine.cellIndex(uint32_t(c.x), uint32_t(c.y), uint32_t(c.z))) * 4u;
            air             = {vel[id], vel[id + 1], vel[id + 2]};
          }
          const float k = p.drag / (1.0f + p.size * 4.0f);
          p.vel += (air - p.vel) * (1.0f - std::exp(-k * h));
          p.vel.z -= 9.81f * h;
          p.pos += p.vel * h;
          if(p.pos.z < p.size * 0.5f) {
            p.pos.z = p.size * 0.5f;
            p.vel   = glm::vec3(p.vel.x * 0.5f, p.vel.y * 0.5f, -p.vel.z * 0.25f);
          } else
            p.spin += h * glm::length(p.vel) * 0.8f;
          for(const Obstacle& o : obstacles)
            if(obstacleSdf(o, p.pos, 0.0f, cell) < 0.0f && o.collapseStart < 0.0f) {
              p.pos -= p.vel * h;
              p.vel *= -0.25f;
            }
        }
      });
    };
    auto writeParticles = [&](int frame) {
      std::vector<float> rec;
      for(const Particle& p : parts) {
        if(p.age >= p.life) continue;
        const float u = p.age / p.life;
        rec.insert(rec.end(), {p.pos.x, p.pos.y, p.pos.z, p.size, float(p.type), 1.0f - u, p.spin, p.vel.x, p.vel.y, p.vel.z});
      }
      if(rec.empty() && emits.empty()) return;
      char fn[512];
      std::snprintf(fn, sizeof(fn), "%s/particles_%04d.bin", out.c_str(), frame);
      std::ofstream os(fn, std::ios::binary);
      const uint32_t cnt = uint32_t(rec.size() / 10);
      os.write(reinterpret_cast<const char*>(&cnt), 4);
      os.write(reinterpret_cast<const char*>(rec.data()), std::streamsize(rec.size() * 4));
    };

    // --output-every を指定しなければ shot の "output_every" (大きい出力を間引く shot 用。既定 1)
    const int outputEvery = std::max(1, args.output_every > 1 ? args.output_every : int(shot.number("output_every", 1)));

    { // 描画側が読む shot.json
      Json used            = shot;
      used.obj["name"]     = Json{};
      used.obj["name"].type = Json::String, used.obj["name"].str = name;
      auto num = [](double v) {
        Json j;
        j.type = Json::Number, j.num = v;
        return j;
      };
      used.obj["grid"].type = Json::Array;
      used.obj["grid"].arr  = {num(n.x), num(n.y), num(n.z)};
      used.obj["cell"]      = num(cell);
      used.obj["frames"]    = num(frames);
      used.obj["output_every"] = num(outputEvery);
      used.obj["substeps"]  = num(substeps);
      std::ofstream(out + "/shot.json") << used.dump() << "\n";
    }

    double simSeconds = 0.0, particleSeconds = 0.0, lagrStepSec = 0.0, lagrWriteSec = 0.0;
    float t = 0.0f;
    std::vector<double> stepMs;
    // "warmup" 秒: 撮影開始時点で既に燃えている火のために、t=0 から燃える火源だけで先に計算する (出力しない)
    if(const float warmup = float(shot.number("warmup", 0)); warmup > 0.0f) {
      if(!obstacles.empty()) buildSdf(0.0f);
      for(int i = 0; i < int(std::lround(warmup / dt)); i++) {
        engine.clearEmitters();
        for(const TimedSource& ts : sources)
          if(ts.t0 <= 0.0f)
            if(auto e = ts.at(float(i) * dt, dt)) engine.addEmitter(e);
        VkCommandBuffer cmd = ctx.beginCmd();
        engine.step(cmd, dt);
        ctx.submitCmd(cmd);
      }
    }
    for(int frame = 0; frame < frames; frame++) {
      if(!obstacles.empty() && collapseEnd > 0.0f && t <= collapseEnd + frameDt) buildSdf(t);
      for(Emit& e : emits)
        if(!e.done && t + frameDt > e.t) spawn(e), e.done = true;
      // 1 フレーム = substeps 回のステップ (コマンドバッファは 1 ステップごと。ソースは毎ステップ詰め直す)
      for(int s = 0; s < substeps; s++) {
        engine.clearEmitters();
        for(const TimedSource& ts : sources)
          if(auto e = ts.at(t, dt)) engine.addEmitter(e);
        for(const Trail& tr : trails) {
          const Particle& p = parts[tr.part];
          if(p.age >= tr.e->trailTime || p.pos.z <= p.size) continue;
          const float k     = 1.0f - p.age / tr.e->trailTime;
          auto q            = std::make_shared<SphereEmitter>();
          q->step_count     = 0;
          q->center         = p.pos;
          q->radius         = std::max(tr.e->trailRadius * (0.5f + k), cell * 1.2f);
          q->densityRate    = tr.e->trailDensity * k, q->temperature = tr.e->trailTemp * k, q->fuelRate = tr.e->trailFuel * k;
          q->inflowVelocity = p.vel * 0.25f, q->velRate = 8.0f, q->noise = 0.4f, q->noiseScale = tr.e->trailRadius * 1.5f, q->seed = float(tr.part);
          engine.addEmitter(q);
        }
        const auto t0       = Clock::now();
        VkCommandBuffer cmd = ctx.beginCmd();
        engine.step(cmd, dt);
        ctx.submitCmd(cmd);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        stepMs.push_back(ms);
        simSeconds += ms * 1e-3;
        t += dt;
      }
      if(!parts.empty() || !lagr.empty()) {
        const auto t0 = Clock::now();
        readback({{engine.getVelocityBuffer(), &stVel}});
        const float* vel = static_cast<float*>(stVel.ptr);
        if(!parts.empty())
          for(int s = 0; s < 4; s++) stepParticles(frameDt / 4.0f, vel);
        const auto l0 = Clock::now();
        if(!lagr.empty())
          lagr.step(t - frameDt, frameDt, 8, [&](const glm::vec3& p) {
            const glm::ivec3 c = glm::ivec3(glm::floor(p / cell));
            if(glm::any(glm::lessThan(c, glm::ivec3(0))) || glm::any(glm::greaterThanEqual(c, glm::ivec3(n)))) return glm::vec3(0.0f);
            const size_t id = size_t(engine.cellIndex(uint32_t(c.x), uint32_t(c.y), uint32_t(c.z))) * 4u;
            return glm::vec3(vel[id], vel[id + 1], vel[id + 2]);
          });
        lagrStepSec += std::chrono::duration<double>(Clock::now() - l0).count();
        particleSeconds += std::chrono::duration<double>(Clock::now() - t0).count();
      }
      if(!args.no_output && frame % outputEvery == 0) {
        writeFrame(frame, t);
        writeParticles(frame);
        const auto w0 = Clock::now();
        lagr.write(out, frame, t);
        lagrWriteSec += std::chrono::duration<double>(Clock::now() - w0).count();
      }
      if(frame % 20 == 0 || frame + 1 == frames) {
        std::printf("  frame %4d/%d t=%.2fs step=%.1fms\n", frame + 1, frames, t, stepMs.back());
        std::fflush(stdout);
      }
    }

    VmaTotalStatistics vmaStats;
    vmaCalculateStatistics(ctx.allocator, &vmaStats);

    double residual = -1.0, divRms = -1.0;
    if(args.report_residual) {
      Staging stP = makeStaging(2ull * ((n.x + 1) / 2) * n.y * n.z * 4ull), stB = makeStaging(stP.size);
      readback({{engine.getPressureBuffer(), &stP}, {engine.getDivergenceBuffer(), &stB}, {engine.getVelocityBuffer(), &stVel}});
      const float *p = static_cast<float*>(stP.ptr), *b = static_cast<float*>(stB.ptr), *v = static_cast<float*>(stVel.ptr);
      auto rb = [&](int x, int y, int z) {
        const size_t half = (n.x + 1) / 2;
        return size_t((x + y + z) & 1) * half * n.y * n.z + (size_t(y) + size_t(n.y) * z) * half + size_t(x >> 1);
      };
      double r2 = 0.0, b2 = 0.0, d2 = 0.0, vmax = 0.0;
      uint64_t count = 0;
      glm::ivec3 vmaxAt(0);
      auto solid = [&](int x, int y, int z) { return !lastSdf.empty() && lastSdf[engine.cellIndex(x, y, z)] < 0.0f; };
      for(int z = 1; z + 1 < int(n.z); z++)
        for(int y = 1; y + 1 < int(n.y); y++)
          for(int x = 1; x + 1 < int(n.x); x++) {
            if(solid(x, y, z)) continue;
            const double pc = p[rb(x, y, z)];
            double sum      = 0.0;
            const int nb[6][3] = {{x + 1, y, z}, {x - 1, y, z}, {x, y + 1, z}, {x, y - 1, z}, {x, y, z + 1}, {x, y, z - 1}};
            for(const auto& q : nb)
              if(!solid(q[0], q[1], q[2])) sum += double(p[rb(q[0], q[1], q[2])]) - pc;
            const double r = b[rb(x, y, z)] + sum;
            r2 += r * r, b2 += double(b[rb(x, y, z)]) * b[rb(x, y, z)];
            const double dv = (double(v[engine.cellIndex(x + 1, y, z) * 4ull]) - v[engine.cellIndex(x - 1, y, z) * 4ull] + v[engine.cellIndex(x, y + 1, z) * 4ull + 1] - v[engine.cellIndex(x, y - 1, z) * 4ull + 1] +
                               v[engine.cellIndex(x, y, z + 1) * 4ull + 2] - v[engine.cellIndex(x, y, z - 1) * 4ull + 2]) /
                              (2.0 * cell);
            d2 += dv * dv;
            const float* q = v + size_t(engine.cellIndex(x, y, z)) * 4u;
            const double sp = std::sqrt(double(q[0]) * q[0] + double(q[1]) * q[1] + double(q[2]) * q[2]);
            if(sp > vmax) vmax = sp, vmaxAt = glm::ivec3(x, y, z);
            count++;
          }
      std::printf("max speed=%.2f m/s at cell (%d,%d,%d)\n", vmax, vmaxAt.x, vmaxAt.y, vmaxAt.z);
      residual = std::sqrt(r2 / std::max(b2, 1e-30));
      divRms   = std::sqrt(d2 / double(std::max<uint64_t>(count, 1)));
      std::printf("pressure relative residual=%.4f  divergence rms=%.4f 1/s\n", residual, divRms);
      vmaDestroyBuffer(ctx.allocator, stP.buf, stP.alloc);
      vmaDestroyBuffer(ctx.allocator, stB.buf, stB.alloc);
    }

    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    std::sort(stepMs.begin(), stepMs.end());
    const double total = std::chrono::duration<double>(Clock::now() - tStart).count();
    uint64_t stagingBytes = stDens.size + stTemp.size + stFlame.size + stVel.size;
    char js[1200];
    std::snprintf(js, sizeof(js),
                  "{\"shot\":\"%s\",\"grid\":[%u,%u,%u],\"cell\":%.5f,\"frames\":%d,\"substeps\":%d,\"steps\":%zu,\n"
                  " \"ms_per_step_median\":%.3f,\"ms_per_step_mean\":%.3f,\"sim_seconds\":%.3f,\"write_seconds\":%.3f,\"sdf_seconds\":%.3f,\"particle_seconds\":%.3f,\"lagr_step_seconds\":%.3f,\"lagr_write_seconds\":%.3f,\"total_seconds\":%.3f,\n"
                  " \"gpu_buffer_mb\":%.1f,\"ram_peak_mb\":%.1f,\"output_mb\":%.1f,\"maccormack\":%d,\"multigrid\":%d,\"pressure_residual\":%.5f,\"divergence_rms\":%.5f}\n",
                  name.c_str(), n.x, n.y, n.z, cell, frames, substeps, stepMs.size(), stepMs.empty() ? 0.0 : stepMs[stepMs.size() / 2], stepMs.empty() ? 0.0 : simSeconds * 1e3 / double(stepMs.size()), simSeconds, writeSeconds, sdfSeconds,
                  particleSeconds, lagrStepSec, lagrWriteSec, total, double(vmaStats.total.statistics.allocationBytes - stagingBytes) / 1048576.0, ru.ru_maxrss / 1024.0, bytesWritten / 1048576.0, int(fx.macCormack), int(fx.multigrid), residual, divRms);
    std::ofstream(out + "/stats.json") << js;
    std::printf("%s", js);

    for(Staging* s : {&stDens, &stTemp, &stFlame, &stVel}) vmaDestroyBuffer(ctx.allocator, s->buf, s->alloc);
    engine.cleanup();
    ctx.cleanup();
  } catch(const std::exception& e) {
    std::fprintf(stderr, "Fatal: %s\n", e.what());
    return 1;
  }
  return 0;
}
