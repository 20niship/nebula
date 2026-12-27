/**
 * demo_pyro — 爆発・火災・粉塵の shot を PyroEngine (fx 拡張) で計算する。
 *
 *   demo_pyro --list
 *   demo_pyro --shot moab-dust-ring [--out DIR]
 *   blender -b -P examples/demo/render/render_pyro.py -- DIR
 *
 * 全 shot の計算条件と見た目 (空・ライト・背景の物体) はこのファイルに C++ の struct で定義する。
 * 出力 (<out>/):
 *   frame_%04d.pyv     疎な 8^3 タイル (half float): density, temperature, flame [, vx, vy, vz]
 *   particles_%04d.bin 破片・火花・水しぶき粒子
 *   shot.json          描画スクリプトが読む情報 (カメラと見た目)
 *   stats.json         計算時間・メモリ
 */
#include "engine/pyro/PyroEngine.h"
#include "helpers/HeadlessCtx.h"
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
#include <optional>
#include <random>
#include <thread>

using namespace nebula;

namespace fs = std::filesystem;
using Clock  = std::chrono::steady_clock;
using glm::vec2;
using glm::vec3;

// ══ 形状 ══════════════════════════════════════════════════════════
// 発生源・障害物・背景の物体は同じ Shape で表す。座標は右手系 Z-up [m] (x: 右、y: カメラから奥、z: 高さ)。
// size は発生源では半寸法 (Sphere は x が半径、Cylinder は (半径, 半径, 半高)、Ring は (大半径, 管の半径, 半高))、
// 障害物と背景では全寸法 (Sphere は半径、Ellipsoid は各半径)。
enum class Kind { Box, Sphere, Ellipsoid, Cylinder, Ring, Tower, Plane };

struct Shape {
  Kind kind = Kind::Box;
  vec3 center{0.0f}, size{1.0f};
  vec3 axis{0.0f, 0.0f, 1.0f}; // size.z の向き (棒を傾けるときに使う)
};

static Shape box(vec3 c, vec3 s) { return {Kind::Box, c, s}; }
static Shape sphere(vec3 c, float r) { return {Kind::Sphere, c, vec3(r)}; }
static Shape ellipsoid(vec3 c, vec3 radii) { return {Kind::Ellipsoid, c, radii}; }
static Shape cylinder(vec3 c, vec3 s) { return {Kind::Cylinder, c, s}; }
static Shape ring(vec3 c, vec3 s) { return {Kind::Ring, c, s}; }
static Shape tower(vec3 c, vec3 s) { return {Kind::Tower, c, s}; }
static Shape plane(vec3 c, vec2 s) { return {Kind::Plane, c, vec3(s, 1.0f)}; }
static Shape rod(vec3 p0, vec3 p1, float r) { return {Kind::Cylinder, (p0 + p1) * 0.5f, vec3(2 * r, 2 * r, glm::length(p1 - p0)), glm::normalize(p1 - p0)}; }

// ══ 計算条件 ═══════════════════════════════════════════════════════
struct Source {
  Shape shape{};
  float t0 = 0.0f, t1 = 1e9f;
  float density = 0.0f, fuel = 0.0f, temperature = 0.0f, expansion = 0.0f;
  vec3 velocity{0.0f};
  float radial  = 0.0f;
  float velRate = -1.0f; // < 0: velocity か radial があれば 6、なければ 0
  float noise = 0.0f, breakup = 0.0f, noiseScale = 1.0f, seed = 0.0f;
  float churn = 0.0f, flicker = 0.0f; // ノイズ模様の変化の速さ、供給量の揺らぎ (0..1)
  float fadeIn = 0.0f, fadeOut = 0.0f;
  vec3 move{0.0f};                     // 中心の速度 [m/s]
  float grow = 0.0f, growDecay = 0.0f; // size.x の成長速度と減速率 (ダストリング・膨張する火球)
  bool set = false;                    // 加算ではなく値の上書き
};

struct Obstacle {
  Shape shape{};
  bool solid = true, bodySolid = true; // solid=false は見た目用、bodySolid=false は剛体の破片が素通りする
  float yaw  = 0.0f;                   // box の Z 軸まわりの回転 [deg]
  float collapseStart = -1.0f, collapseDuration = 1.0f, sink = 0.0f, tilt = 0.0f; // 沈下崩壊: 高さが (1-sink) まで縮む
};

struct Emit { // 破片・火花・水しぶきの放出
  enum Type : uint32_t { Debris, Spark, Spray };
  Type type      = Debris;
  uint32_t count = 200;
  float t        = 0.0f;
  vec3 center{0.0f};
  float radius = 1.0f, speedMin = 5.0f, speedMax = 20.0f, up = 0.4f;
  vec3 dir{0.0f};
  float spread = 1.0f;
  float drag   = -1.0f; // < 0: 種類ごとの既定値
  float sizeMin = 0.05f, sizeMax = 0.2f, lifeMin = 1.0f, lifeMax = 4.0f;
  int trails = 0;
  float trailDensity = 6.0f, trailTemp = 0.0f, trailFuel = 0.0f, trailRadius = 0.3f, trailTime = 0.8f;
  bool done = false;
};

struct Camera {
  vec3 position{0.0f}, target{0.0f};
  float vfov = 40.0f;
  int width = 960, height = 540;
};

// ══ 見た目 (render_pyro.py に shot.json で渡す) ═══════════════════════
struct Ramp { // 高さなどで散乱色を変える
  int axis;
  float full, none;
  vec3 color;
};
struct DenseAlbedo { // 密度が lo→hi で散乱色を color にする
  vec3 color;
  float lo, hi;
};

/// 指定した値だけを書き出す。意味は render_pyro.py の LOOK
struct Look {
  std::optional<float> densityScale{}, anisotropy{}, emission{}, emissionStart{}, emissionPower{}, flameEmission{}, flamePower{}, tempScale{}, tempBias{}, exposure{}, glare{}, glareThreshold{},
      flameSigma{}, flameRadiance{}, hotClear{}, densityCut{}, emissionMask{}, stepScale{};
  std::optional<int> bounces{}, volumeBounces{};
  std::optional<vec3> albedo{}, hotAlbedo{}, emissionTint{}, debrisColor{};
  std::optional<std::string> view{}, look{};
  std::vector<Ramp> ramps{};
  std::optional<DenseAlbedo> denseAlbedo{};
};

struct Collapse {
  float start, duration, sink, tilt;
};
struct Key {
  float t, v;
};
struct SkyKey {
  float t;
  vec3 horizon, zenith;
  float strength;
};

struct Prop { // 背景の物体
  Shape shape{};
  vec3 color{0.3f, 0.28f, 0.25f};
  float rough = 0.8f, metal = 0.0f, noise = 0.0f, noiseScale = 1.0f, yaw = 0.0f;
  float top = 1.0f;                   // 円柱の上端の半径の比
  float haze = 0.0f, glow = 0.0f;     // haze > 0 は体積 (glow > 0 で発光)
  std::vector<Key> hazeKeys{};        // 時間変化する密度
  std::optional<vec2> show{};         // 表示する時刻の範囲 [s]
  std::optional<Collapse> collapse{}; // 地面を支点に沈んで傾く
  bool sea = false;
  std::optional<std::pair<vec3, vec3>> checker{}; // 市松の 2 色
  float checkerSize = 1.0f;
};

struct Sky {
  vec3 zenith{0.2f, 0.3f, 0.5f}, horizon{0.5f, 0.6f, 0.7f};
  float strength = 1.0f, clouds = 0.0f;
  vec3 cloudColor{0.9f, 0.9f, 0.92f};
  float cloudScale = 2.2f;
  bool altocumulus = false;
};
struct Sun {
  vec3 direction;
  float strength = 3.0f;
  vec3 color{1.0f, 0.96f, 0.9f};
  float angle = 0.6f;
  bool shadow = true;
};
struct Light {
  vec3 position, color;
  float radius = 0.5f;
  float area   = 0.0f; // > 0 は一辺 area の面光源 (target を向く)
  vec3 target{0.0f};
  std::vector<Key> energy;
};
struct Shake { // 爆風がカメラに届いた瞬間からの減衰振動
  float t, amp, decay, freq;
};

struct Visual {
  Look look;
  Sky sky;
  std::vector<Sun> suns;
  std::vector<Light> lights;
  std::vector<Prop> props;
  std::vector<Key> exposure, exposureAdd, sunEnergy;
  std::vector<SkyKey> skyKeys;
  float panX = 0.0f;
  std::vector<Shake> shake;
  std::vector<Look> parcels;    // 液滴グループごとの体積の見た目
  std::vector<vec3> bodyColors; // 破片の種類ごとの色
};

// 力 (Force) の設定。0 の項目は力を登録しない
struct Air {
  float buoyancy = 0.0335f, buoyancySat = 1200.0f, sootWeight = 0.3f;
  float turbulence = 0.0f, turbScale = 1.0f, turbEvolve = 1.0f;
  vec3 wind{0.0f};
  float windRate = 0.0f, windShear = 0.0f;
  float swirl = 0.0f, swirlRadius = 1.0f, swirlHeight = 10.0f, swirlInflow = 0.0f, swirlUpdraft = 0.0f, swirlRate = 4.0f;
  float lift = 0.0f, liftHeight = 0.0f, liftMaxVel = 2.0f;
};

static PyroConfig shotConfig() {
  PyroConfig c;
  c.burnRate = 0.0f; // 燃焼は burnRate を指定した shot だけ
  return c;
}

struct Shot {
  std::string name;
  vec3 domain{10.0f};
  int res = 160, fps = 30, substeps = 1, outputEvery = 1, upresEvery = 0; // upresEvery=0: substeps と同じ
  float duration = 5.0f, timeScale = 1.0f;
  float warmup = 0.0f; // 撮影開始時点で既に燃えている火のために、t=0 の火源だけで先に計算する秒数
  Camera camera;
  PyroConfig cfg = shotConfig();
  Air air{};
  std::vector<Source> sources;
  std::vector<Obstacle> obstacles;
  std::vector<Emit> particles;
  detail::Config lagrangian;
  std::vector<vec2> fireline;
  Visual visual;
};

// ── shot.json の書き出し ─────────────────────────────────────────
static std::string js(float v) {
  char b[32];
  std::snprintf(b, sizeof(b), "%.9g", double(std::clamp(v, -1e9f, 1e9f)));
  return b;
}
static std::string js(int v) { return std::to_string(v); }
static std::string js(bool v) { return v ? "true" : "false"; }
static std::string js(const std::string& v) { return "\"" + v + "\""; }
static std::string js(vec2 v) { return "[" + js(v.x) + "," + js(v.y) + "]"; }
static std::string js(vec3 v) { return "[" + js(v.x) + "," + js(v.y) + "," + js(v.z) + "]"; }
template <class T> static std::string js(const std::vector<T>& v) {
  std::string s = "[";
  for(const T& x : v) s += (s.size() > 1 ? "," : "") + js(x);
  return s + "]";
}
struct JsonObj {
  std::string s = "{";
  JsonObj& raw(const char* k, const std::string& v) {
    s += (s.size() > 1 ? ",\"" : "\"") + std::string(k) + "\":" + v;
    return *this;
  }
  template <class T> JsonObj& add(const char* k, const T& v) { return raw(k, js(v)); }
  template <class T> JsonObj& opt(const char* k, const std::optional<T>& v) {
    if(v) add(k, *v);
    return *this;
  }
  std::string str() const { return s + "}"; }
};
static std::string js(const Ramp& r) { return "[" + js(r.axis) + "," + js(r.full) + "," + js(r.none) + "," + js(r.color) + "]"; }
static std::string js(const Look& l) {
  JsonObj o;
  o.opt("density_scale", l.densityScale).opt("anisotropy", l.anisotropy).opt("emission", l.emission).opt("emission_start", l.emissionStart).opt("emission_power", l.emissionPower);
  o.opt("flame_emission", l.flameEmission).opt("flame_power", l.flamePower).opt("temp_scale", l.tempScale).opt("temp_bias", l.tempBias).opt("exposure", l.exposure);
  o.opt("glare", l.glare).opt("glare_threshold", l.glareThreshold).opt("flame_sigma", l.flameSigma).opt("flame_radiance", l.flameRadiance).opt("hot_clear", l.hotClear);
  o.opt("density_cut", l.densityCut).opt("emission_mask", l.emissionMask).opt("step_scale", l.stepScale).opt("bounces", l.bounces).opt("volume_bounces", l.volumeBounces);
  o.opt("albedo", l.albedo).opt("hot_albedo", l.hotAlbedo).opt("emission_tint", l.emissionTint).opt("debris_color", l.debrisColor).opt("view", l.view).opt("look", l.look);
  if(!l.ramps.empty()) o.add("albedo_ramps", l.ramps);
  if(l.denseAlbedo) o.raw("dense_albedo", "[" + js(l.denseAlbedo->color) + "," + js(l.denseAlbedo->lo) + "," + js(l.denseAlbedo->hi) + "]");
  return o.str();
}
static std::string js(const Key& k) { return "[" + js(k.t) + "," + js(k.v) + "]"; }
static std::string js(const SkyKey& k) { return "[" + js(k.t) + "," + js(k.horizon) + "," + js(k.zenith) + "," + js(k.strength) + "]"; }
static std::string js(const Shake& k) { return "[" + js(k.t) + "," + js(k.amp) + "," + js(k.decay) + "," + js(k.freq) + "]"; }
static std::string js(const Prop& p) {
  static const char* kinds[] = {"box", "sphere", "ellipsoid", "cylinder", "ring", "tower", "plane"};
  JsonObj o;
  o.add("kind", std::string(kinds[int(p.shape.kind)])).add("center", p.shape.center).add("size", p.shape.size).add("axis", p.shape.axis);
  o.add("color", p.color).add("rough", p.rough).add("metal", p.metal).add("noise", p.noise).add("noise_scale", p.noiseScale).add("yaw", p.yaw).add("top", p.top);
  if(p.haze > 0.0f || !p.hazeKeys.empty()) o.add("haze", p.haze).add("glow", p.glow);
  if(!p.hazeKeys.empty()) o.add("haze_keys", p.hazeKeys);
  o.opt("show", p.show);
  if(p.collapse) o.raw("collapse", JsonObj().add("start", p.collapse->start).add("duration", p.collapse->duration).add("sink", p.collapse->sink).add("tilt", p.collapse->tilt).str());
  if(p.sea) o.add("sea", true);
  if(p.checker) o.raw("checker", "[" + js(p.checker->first) + "," + js(p.checker->second) + "," + js(p.checkerSize) + "]");
  return o.str();
}
static std::string js(const Sky& k) {
  return JsonObj().add("zenith", k.zenith).add("horizon", k.horizon).add("strength", k.strength).add("clouds", k.clouds).add("cloud_color", k.cloudColor).add("cloud_scale", k.cloudScale).add("altocumulus", k.altocumulus).str();
}
static std::string js(const Sun& k) { return JsonObj().add("direction", k.direction).add("strength", k.strength).add("color", k.color).add("angle", k.angle).add("shadow", k.shadow).str(); }
static std::string js(const Light& k) { return JsonObj().add("position", k.position).add("color", k.color).add("radius", k.radius).add("area", k.area).add("target", k.target).add("energy", k.energy).str(); }
static std::string js(const Visual& v) {
  JsonObj o;
  o.add("look", v.look).add("sky", v.sky).add("suns", v.suns).add("lights", v.lights).add("props", v.props).add("exposure", v.exposure).add("exposure_add", v.exposureAdd);
  return o.add("sun_energy", v.sunEnergy).add("sky_keys", v.skyKeys).add("pan_x", v.panX).add("shake", v.shake).add("parcels", v.parcels).add("body_colors", v.bodyColors).str();
}

// ══ 背景づくりの部品 ═════════════════════════════════════════════════
static const vec3 DARK(0.012f, 0.011f, 0.01f), STEEL(0.05f, 0.045f, 0.04f), WOOD(0.05f, 0.022f, 0.01f);

/// 範囲内の疑似乱数 (x, y, 0..1) を n 個
static std::vector<vec3> scatter(int n, vec2 x, vec2 y, uint32_t seed) {
  std::mt19937 g(seed);
  std::uniform_real_distribution<float> U(0.0f, 1.0f);
  std::vector<vec3> v(n);
  for(vec3& p : v) p.x = glm::mix(x.x, x.y, U(g)), p.y = glm::mix(y.x, y.y, U(g)), p.z = U(g);
  return v;
}
/// 木立: 球を並べる
static void trees(std::vector<Prop>& out, int n, vec2 x, vec2 y, float height, vec3 color = {0.03f, 0.06f, 0.02f}, uint32_t seed = 3) {
  for(const vec3 p : scatter(n, x, y, seed)) out.push_back({.shape = sphere({p.x, p.y, height * (0.35f + 0.2f * p.z)}, height * (0.3f + 0.2f * p.z)), .color = color});
}

static Look fireball() {
  return {.densityScale = 14.0f, .emission = 14.0f, .emissionStart = 250.0f, .emissionPower = 2.0f, .flameEmission = 1.6f, .tempScale = 1.25f, .tempBias = 550.0f, .glare = 0.12f,
          .albedo = vec3(0.2f, 0.18f, 0.17f), .view = "Standard"};
}
static Look fire() {
  return {.densityScale = 6.0f, .emission = 12.0f, .emissionStart = 220.0f, .emissionPower = 1.6f, .flameEmission = 4.0f, .tempScale = 1.1f, .tempBias = 500.0f, .glare = 0.15f,
          .albedo = vec3(0.12f, 0.11f, 0.1f), .view = "Standard"};
}
static Look dust() { return {.anisotropy = 0.2f, .emission = 0.0f, .flameEmission = 0.0f, .glare = 0.0f, .bounces = 3}; }

// ══ shot の定義 ══════════════════════════════════════════════════════
// ── A: 火球・キノコ雲 ────────────────────────────────────────────
static Shot groundExplosion() {
  Shot s{.name = "ground_explosion_refloop"};
  s.domain = {12, 12.375f, 13.5f};
  s.res = 192, s.fps = 30, s.duration = 4.5f, s.substeps = 3, s.timeScale = 1;
  s.camera = {.position = {6, -6.625f, 3.8f}, .target = {6, 6.375f, 3}, .vfov = 50, .width = 1020, .height = 628};
  s.cfg.burnRate = 3.5f, s.cfg.ignitionK = 250, s.cfg.heatK = 1900, s.cfg.maxTempK = 2000, s.cfg.sootYield = 1, s.cfg.expansionRate = 0.3f, s.cfg.coolingRate = 0.9f, s.cfg.tempDiss = 0.15f, s.cfg.densDiss = 1,
      s.cfg.densDissCore = 1, s.air.sootWeight = 0.3f, s.air.turbulence = 7, s.air.turbScale = 0.6f, s.cfg.vorticityEps = 10, s.air.buoyancy = 0.0024f, s.cfg.upres = 2, s.cfg.upresTurb = 1, s.cfg.upresShell = 1.2f,
      s.cfg.radOpacity = 22, s.cfg.radLength = 0.35f;
  s.sources = {
      {.shape = sphere({6, 6.375f, 1.3f}, 1), .t1 = 0.01f, .density = 0.3f, .fuel = 1.6f, .temperature = 1500, .velocity = {0, 0, 4}, .radial = 3, .noise = 0.35f, .breakup = 0.8f, .noiseScale = 0.6f,
          .seed = 11, .set = true},
      {.shape = sphere({6, 6.375f, 1}, 0.8f), .t1 = 0.6f, .fuel = 3.5f, .temperature = 1400, .expansion = 1.2f, .velocity = {0, 0, 6}, .noise = 0.5f, .breakup = 0.9f, .noiseScale = 0.45f, .seed = 12,
          .churn = 6},
      {.shape = cylinder({6, 6.375f, 0.25f}, {0.25f, 0.25f, 0.3f}), .t0 = 0.3f, .t1 = 0.9f, .density = 0.8f, .fuel = 0.45f, .temperature = 1000, .velocity = {0, 0, 3}, .noise = 0.5f, .breakup = 0.8f,
          .noiseScale = 0.4f, .churn = 5, .fadeOut = 0.5f},
  };
  // 見た目
  Look l = fireball();
  l.hotClear = 0.65f, l.densityScale = 45.0f, l.bounces = 2, l.albedo = vec3(0.8f, 0.66f, 0.52f), l.glare = 0.1f, l.emission = 30.0f, l.tempBias = 1400.0f, l.emissionStart = 300.0f,
  l.emissionPower = 2.2f, l.emissionTint = vec3(1.0f, 0.9f, 0.8f);
  s.visual.look  = l;
  s.visual.sky   = {.zenith = {0.10f, 0.19f, 0.36f}, .horizon = {0.22f, 0.32f, 0.45f}, .clouds = 0.75f, .cloudColor = {0.62f, 0.66f, 0.72f}, .cloudScale = 2.6f};
  s.visual.suns  = {{.direction = {0.45f, -0.55f, 0.75f}, .strength = 3.2f}, {.direction = {-0.5f, -0.2f, 0.8f}, .strength = 0.8f, .shadow = false}};
  s.visual.props = {{.shape = plane({6, 112, 0}, {600, 300}), .checker = {{vec3(0.07f, 0.055f, 0.035f), vec3(0.10f, 0.08f, 0.055f)}}, .checkerSize = 0.6f},
                    {.shape = plane({6, 912, -0.05f}, {3000, 1300}), .color = {0.06f, 0.12f, 0.22f}, .rough = 0.6f}};
  return s;
}

static Shot moabDustRing() {
  Shot s{.name = "moab-dust-ring"};
  s.domain = {40, 40, 32};
  s.res = 192, s.fps = 30, s.duration = 8.4f, s.substeps = 2, s.timeScale = 1;
  s.camera = {.position = {20, -33, 4.5f}, .target = {20, 20, 12}, .vfov = 40, .width = 872, .height = 640};
  s.cfg.burnRate = 3, s.cfg.ignitionK = 250, s.cfg.heatK = 1800, s.cfg.maxTempK = 2000, s.cfg.sootYield = 1.3f, s.cfg.expansionRate = 0.15f, s.cfg.coolingRate = 0.5f, s.cfg.tempDiss = 0.08f, s.cfg.densDiss = 0.18f,
      s.cfg.densDissCore = 1.8f, s.air.sootWeight = 0.05f, s.air.turbulence = 1.1f, s.air.turbScale = 2.8f, s.cfg.vorticityEps = 4.5f, s.air.buoyancy = 0.0018f, s.cfg.stratLapse = 35, s.cfg.stratHeight = 9,
      s.cfg.upres = 2, s.cfg.upresTurb = 0.8f;
  s.sources = {
      {.shape = ellipsoid({20, 20, 1.2f}, {6, 4.6f, 1.7f}), .t1 = 0.01f, .density = 0.8f, .fuel = 0.9f, .temperature = 2000, .velocity = {0, 0, 4}, .radial = 6.2f, .noise = 0.5f, .breakup = 0.6f,
          .noiseScale = 1.6f, .seed = 41, .set = true},
      {.shape = ellipsoid({20, 20, 1.4f}, {4.8f, 3.6f, 1.7f}), .t1 = 0.5f, .fuel = 0.9f, .temperature = 1700, .expansion = 0.2f, .velocity = {0, 0, 4.5f}, .radial = 1.4f, .noise = 0.6f,
          .breakup = 0.7f, .noiseScale = 1.3f, .seed = 42, .churn = 3},
      {.shape = cylinder({20, 20, 0.8f}, {1.3f, 1.3f, 1}), .t0 = 0.6f, .t1 = 4, .density = 0.9f, .temperature = 350, .velocity = {0, 0, 2.5f}, .velRate = 2, .noise = 0.5f, .breakup = 0.7f,
          .seed = 43, .churn = 2, .fadeOut = 2.5f},
      {.shape = ring({20, 20, 0.25f}, {5, 0.8f, 0.25f}), .t0 = 0.1f, .t1 = 2, .density = 0.18f, .radial = 1.8f, .noise = 0.7f, .breakup = 0.95f, .noiseScale = 0.9f, .seed = 44, .fadeOut = 1.2f,
          .grow = 4, .growDecay = 1.4f},
  };
  // 見た目
  Look l = fireball();
  l.densityScale = 4.6f, l.anisotropy = 0.15f, l.stepScale = 1.2f, l.ramps = {{2, 0.8f, 3.5f, {0.72f, 0.55f, 0.36f}}}, l.bounces = 4, l.albedo = vec3(0.85f, 0.83f, 0.79f), l.emission = 6.0f,
  l.flameEmission = 0.8f, l.tempBias = 1500.0f, l.emissionStart = 420.0f, l.glare = 0.3f;
  s.visual.look = l;
  s.visual.sky  = {.zenith = {0.18f, 0.31f, 0.56f}, .horizon = {0.42f, 0.46f, 0.48f}, .strength = 1.1f, .clouds = 0.15f};
  s.visual.suns = {{.direction = {-0.8f, -0.35f, 0.45f}, .strength = 5.6f, .color = {1.0f, 0.9f, 0.76f}}, {.direction = {0.75f, -0.6f, 0.3f}, .strength = 0.45f, .color = {0.36f, 0.45f, 0.85f}, .shadow = false}};
  auto& p = s.visual.props;
  p.push_back({.shape = plane({0, 340, 0}, {3000, 1400}), .color = {0.11f, 0.068f, 0.012f}, .noise = 0.6f, .noiseScale = 7.0f});
  trees(p, 150, {-220, 260}, {282, 318}, 11);
  for(int k = 0; k < 5; k++) p.push_back({.shape = box({-2 + k * 1.7f, k * 2.0f, 0.25f}, vec3(0.5f)), .color = {0.7f, 0.7f, 0.68f}});
  p.push_back({.shape = sphere({20, 17, 2.5f}, 6.0f), .color = {1.0f, 0.9f, 0.75f}, .haze = 0.025f, .glow = 11.0f, .show = vec2(0, 0.14f)}); // 起爆の閃光
  s.visual.skyKeys  = {{1.2f, {0.48f, 0.47f, 0.28f}, {0.21f, 0.32f, 0.32f}, 1.1f}, {2.6f, {0.42f, 0.46f, 0.48f}, {0.18f, 0.31f, 0.56f}, 1.1f}}; // 序盤のフィルムの色かぶり
  s.visual.exposure = {{0.0f, 0.55f}, {0.15f, -0.35f}, {1.2f, -0.45f}, {2.2f, 0.0f}};
  s.visual.lights   = {{.position = {20, 20, 3}, .color = {1.0f, 0.85f, 0.6f}, .radius = 3.0f, .energy = {{0.0f, 3.1e4f}, {0.14f, 5.3e3f}, {1.2f, 0.0f}}}};
  return s;
}

static Shot castleBravo() {
  Shot s{.name = "castle-bravo-mushroom"};
  s.domain = {48, 48, 48};
  s.res = 192, s.fps = 30, s.duration = 6.4f, s.substeps = 3, s.timeScale = 2.5f;
  s.camera = {.position = {24, -56, 6}, .target = {24, 24, 18}, .vfov = 34, .width = 800, .height = 600};
  s.cfg.burnRate = 1, s.cfg.heatK = 1700, s.cfg.maxTempK = 2000, s.cfg.sootYield = 0.5f, s.cfg.expansionRate = 0.3f, s.cfg.coolingRate = 0.006f, s.cfg.tempDiss = 0.01f, s.cfg.densDiss = 0.004f,
      s.air.sootWeight = 0.02f, s.air.turbulence = 0.3f, s.air.turbScale = 5, s.cfg.vorticityEps = 1.6f, s.air.buoyancy = 0.003f, s.cfg.stratLapse = 90, s.cfg.stratHeight = 17, s.cfg.spongeRate = 1,
      s.cfg.upresTurb = 1;
  s.sources = {
      {.shape = sphere({24, 24, 10}, 9.5f), .t1 = 0.01f, .density = 1.2f, .temperature = 2000, .noise = 0.3f, .breakup = 0.5f, .noiseScale = 2.5f, .seed = 51, .set = true},
      {.shape = sphere({24, 24, 8}, 5), .t1 = 0.8f, .density = 1, .temperature = 1900, .expansion = 0.25f, .velocity = {0, 0, 3}, .velRate = 2, .noise = 0.4f, .breakup = 0.6f, .noiseScale = 2,
          .seed = 52, .churn = 0.6f},
      {.shape = cylinder({24, 24, 1.5f}, {1.3f, 1.3f, 1.5f}), .t0 = 0.5f, .t1 = 7, .density = 0.45f, .temperature = 300, .velocity = {0, 0, 1.5f}, .velRate = 2, .noise = 0.5f, .breakup = 0.7f,
          .noiseScale = 1.2f, .seed = 53, .churn = 0.6f, .fadeOut = 3},
  };
  // 見た目
  Look l = fireball();
  l.densityScale = 2.0f, l.bounces = 4, l.albedo = vec3(0.98f, 0.95f, 0.74f), l.emissionMask = 0.15f, l.emission = 0.7f, l.flameEmission = 0.3f, l.tempScale = 0.9f, l.tempBias = 2100.0f,
  l.emissionStart = 60.0f, l.emissionPower = 1.5f, l.emissionTint = vec3(1.0f, 0.95f, 0.55f), l.glare = 0.5f;
  s.visual.look  = l;
  s.visual.sky   = {.zenith = {0.85f, 0.42f, 0.05f}, .horizon = {1.0f, 0.72f, 0.18f}, .strength = 0.9f, .clouds = 0.25f, .cloudColor = {1.0f, 0.8f, 0.3f}};
  s.visual.suns  = {{.direction = {-0.55f, -0.7f, 0.45f}, .strength = 5.5f, .color = {1.0f, 0.92f, 0.58f}}};
  s.visual.props = {{.shape = plane({24, 648, 0}, {3000, 2000}), .color = {0.16f, 0.075f, 0.012f}, .rough = 0.45f, .noise = 0.4f, .noiseScale = 3.0f},
                    // ウィルソン雲の円盤 (衝撃波後の凝結)
                    {.shape = ellipsoid({24, 24, 25}, {26, 16, 1.1f}), .color = {1.0f, 0.95f, 0.5f}, .haze = 0.05f, .glow = 1.3f, .show = vec2(1.2f, 99)},
                    {.shape = ellipsoid({20, 18, 21}, {20, 12, 0.7f}), .color = {1.0f, 0.92f, 0.45f}, .haze = 0.055f, .glow = 1.2f, .show = vec2(1.6f, 9)},
                    {.shape = ellipsoid({28, 28, 17.5f}, {24, 14, 0.6f}), .color = {1.0f, 0.86f, 0.34f}, .haze = 0.035f, .glow = 1.1f, .show = vec2(2.0f, 12)}};
  s.visual.skyKeys = {{0.0f, {1.0f, 0.16f, 0.05f}, {0.55f, 0.02f, 0.02f}, 0.9f}, // フィルムの露出と色の推移
                      {1.0f, {1.0f, 0.55f, 0.12f}, {0.8f, 0.25f, 0.04f}, 1.1f},   {2.6f, {0.95f, 0.85f, 0.2f}, {0.75f, 0.55f, 0.06f}, 1.1f},
                      {6.0f, {1.0f, 0.72f, 0.18f}, {0.8f, 0.4f, 0.05f}, 0.95f},   {10.0f, {0.55f, 0.16f, 0.03f}, {0.06f, 0.02f, 0.01f}, 0.75f},
                      {13.0f, {0.07f, 0.025f, 0.012f}, {0.004f, 0.002f, 0.003f}, 0.7f}, {15.5f, {0.012f, 0.006f, 0.005f}, {0.0008f, 0.0008f, 0.0015f}, 0.7f}};
  s.visual.sunEnergy = {{0, 1.0f}, {2.6f, 7.0f}, {10, 7.0f}, {15.5f, 2.6f}};
  s.visual.lights    = {{.position = {24, 22, 26}, .color = {1.0f, 0.72f, 0.45f}, .radius = 8.0f, .energy = {{0, 0}, {8, 0}, {11.5f, 3.5e4f}, {15, 1.9e5f}}}};
  return s;
}

static Shot bamCastor() {
  Shot s{.name = "bam-castor-bleve"};
  s.domain = {36, 36, 28};
  s.res = 192, s.fps = 30, s.duration = 7.2f, s.substeps = 2, s.timeScale = 1;
  s.camera = {.position = {18, -11, 4.5f}, .target = {18, 18, 8}, .vfov = 46, .width = 800, .height = 600};
  s.cfg.burnRate = 1.6f, s.cfg.ignitionK = 250, s.cfg.heatK = 1700, s.cfg.maxTempK = 1750, s.cfg.sootYield = 2, s.cfg.expansionRate = 0.45f, s.cfg.coolingRate = 0.18f, s.cfg.tempDiss = 0.15f, s.cfg.densDiss = 0.12f,
      s.cfg.densDissCore = 3, s.air.sootWeight = 0.2f, s.air.turbulence = 14, s.air.turbScale = 2, s.cfg.vorticityEps = 12, s.air.buoyancy = 0.012f, s.cfg.upresTurb = 1.2f, s.cfg.upresShell = 0.4f,
      s.cfg.radOpacity = 1.5f, s.cfg.radLength = 1.5f;
  s.sources = {
      {.shape = sphere({18, 18, 3}, 3.5f), .t1 = 0.01f, .density = 0.4f, .fuel = 2.5f, .temperature = 1700, .velocity = {0, 0, 4}, .radial = 13, .noise = 0.5f, .breakup = 0.5f, .noiseScale = 2,
          .seed = 61, .set = true},
      {.shape = sphere({18, 18, 3}, 3.5f), .t1 = 1.6f, .fuel = 4, .temperature = 1500, .expansion = 1.5f, .velocity = {0, 0, 5}, .radial = 8, .velRate = 3, .noise = 0.7f, .breakup = 0.8f,
          .noiseScale = 1.2f, .seed = 62, .churn = 3, .fadeOut = 0.8f},
      {.shape = box({18, 18, 0.4f}, {4, 2.5f, 0.4f}), .t1 = 8, .density = 0.6f, .fuel = 1, .temperature = 900, .velocity = {0, 0, 3}, .noise = 0.3f, .breakup = 0.8f, .noiseScale = 0.8f, .seed = 63,
          .churn = 4},
      {.shape = ellipsoid({18, 13, 2.5f}, {6, 4, 2.5f}), .t0 = 0.4f, .t1 = 2.4f, .fuel = 1.3f, .temperature = 1300, .expansion = 0.6f, .velocity = {0, -6, 2}, .velRate = 2, .noise = 0.7f,
          .breakup = 0.8f, .noiseScale = 1.5f, .seed = 64, .churn = 3, .fadeOut = 1.5f},
      {.shape = box({18, 16, 0.8f}, {6, 3, 0.8f}), .t0 = 1.5f, .t1 = 7.2f, .density = 0.25f, .temperature = 500, .velocity = {0, -1, 2.5f}, .velRate = 1, .noise = 0.6f, .breakup = 0.8f,
          .noiseScale = 1.8f, .seed = 65, .churn = 2},
      {.shape = sphere({15, 6, 3}, 1.89f), .t0 = 2.6f, .t1 = 3.05f, .density = 40, .temperature = 150, .velocity = {-1.5f, -7, 4}, .velRate = 8, .noise = 0.7f, .breakup = 0.8f, .noiseScale = 0.8f,
          .seed = 80, .churn = 2},
      {.shape = sphere({21.5f, 7, 2.5f}, 1.62f), .t0 = 3, .t1 = 3.45f, .density = 40, .temperature = 150, .velocity = {1, -8, 5}, .velRate = 8, .noise = 0.7f, .breakup = 0.8f, .noiseScale = 0.8f,
          .seed = 81, .churn = 2},
      {.shape = sphere({17, 5, 2}, 2.025f), .t0 = 3.9f, .t1 = 4.35f, .density = 40, .temperature = 150, .velocity = {-0.5f, -5, 3}, .velRate = 8, .noise = 0.7f, .breakup = 0.8f, .noiseScale = 0.8f,
          .seed = 82, .churn = 2},
      {.shape = sphere({22, 6, 2}, 1.755f), .t0 = 4.4f, .t1 = 4.85f, .density = 40, .temperature = 150, .velocity = {1.5f, -4, 4}, .velRate = 8, .noise = 0.7f, .breakup = 0.8f, .noiseScale = 0.8f,
          .seed = 83, .churn = 2},
      {.shape = sphere({14, 5, 2}, 2.16f), .t0 = 4.8f, .t1 = 5.25f, .density = 40, .temperature = 150, .velocity = {0, -4, 3}, .velRate = 8, .noise = 0.7f, .breakup = 0.8f, .noiseScale = 0.8f,
          .seed = 84, .churn = 2},
  };
  s.obstacles = {
      {.shape = box({10, 16, 1}, {6, 3, 2})},
      {.shape = box({27, 16, 1}, {6, 3, 2})},
  };
  s.particles = {
      {.type = Emit::Debris, .count = 250, .t = 0.03f, .center = {18, 18, 2}, .radius = 2, .speedMin = 6, .speedMax = 26, .up = 0.4f, .sizeMin = 0.08f, .sizeMax = 0.5f, .lifeMin = 1, .lifeMax = 4,
          .trails = 10, .trailDensity = 2, .trailTemp = 500, .trailFuel = 1, .trailRadius = 0.6f, .trailTime = 1},
      {.type = Emit::Debris, .count = 60, .t = 0.05f, .center = {18, 12, 2}, .radius = 2, .speedMin = 5, .speedMax = 16, .up = 0.6f, .dir = {0, -1, 0.5f}, .spread = 0.8f, .drag = 0.3f,
          .sizeMin = 0.25f, .sizeMax = 0.8f, .lifeMin = 3, .lifeMax = 7},
  };
  // 見た目
  Look l = fireball();
  l.hotClear = 0.5f, l.stepScale = 1.85f, l.denseAlbedo = DenseAlbedo{{0.14f, 0.065f, 0.028f}, 0.8f, 3.0f}, l.densityScale = 3.0f, l.bounces = 1, l.albedo = vec3(0.72f, 0.42f, 0.22f),
  l.emission = 2.1f, l.flameEmission = 0.45f, l.tempBias = 800.0f, l.tempScale = 1.0f, l.emissionStart = 180.0f, l.emissionPower = 1.6f, l.emissionTint = vec3(1.0f, 0.6f, 0.36f), l.glare = 0.05f;
  s.visual.look = l;
  s.visual.sky  = {.zenith = {0.22f, 0.20f, 0.20f}, .horizon = {0.50f, 0.33f, 0.24f}, .clouds = 0.3f, .cloudColor = {0.4f, 0.3f, 0.25f}};
  s.visual.suns = {{.direction = {0.5f, -0.6f, 0.55f}, .strength = 2.2f, .color = {1.0f, 0.85f, 0.7f}}};
  auto& p = s.visual.props;
  p.push_back({.shape = plane({0, 36, 0}, {4000, 4000}), .color = {0.17f, 0.11f, 0.065f}, .noise = 0.4f, .noiseScale = 3.0f});
  trees(p, 80, {-90, 130}, {73, 89}, 9, {0.02f, 0.035f, 0.012f});
  p.push_back({.shape = rod({14.5f, 16.5f, 1.6f}, {21.5f, 16.5f, 1.6f}, 1.3f), .color = {0.45f, 0.43f, 0.40f}, .metal = 0.5f}); // タンク
  for(float x : {15.5f, 18.0f, 20.5f}) p.push_back({.shape = box({x, 16.5f, 0.25f}, {0.5f, 2.8f, 0.5f}), .color = {0.1f, 0.08f, 0.06f}});
  for(const vec3 m : {vec3(5, 14, 6), vec3(10, 10, 4), vec3(31, 13, 5.5f), vec3(36, 18, 6), vec3(-2, 18, 7)}) // 盛り土 (x, y, 半径)
    p.push_back({.shape = ellipsoid({m.x, m.y, -m.z * 0.45f}, {m.z * 1.4f, m.z, m.z * 0.9f}), .color = {0.33f, 0.20f, 0.09f}});
  for(const auto& [a, b, r] : std::initializer_list<std::tuple<vec3, vec3, float>>{
          {{14.6f, -2.5f, 0}, {14.95f, -2.5f, 5.2f}, 0.18f}, {{16.0f, -1.5f, 0}, {15.7f, -1.5f, 3.4f}, 0.13f}, {{20.8f, -2.0f, 0}, {20.25f, -2.0f, 4.4f}, 0.17f}, {{22.4f, -3.0f, 0}, {23.1f, -3.0f, 2.6f}, 0.12f}})
    p.push_back({.shape = rod(a, b, r), .color = DARK}); // 手前の架台
  s.visual.sunEnergy = {{0.0f, 2.2f}, {3.0f, 3.5f}, {7.2f, 9.0f}};
  s.visual.exposure  = {{0.0f, 1.3f}, {0.3f, 0.0f}, {1.6f, 0.0f}, {3.1f, 0.45f}, {5.1f, 1.45f}, {7.2f, 2.3f}};
  s.visual.lights    = {{.position = {18, 9, 6}, .color = {1.0f, 0.45f, 0.15f}, .radius = 3.0f, .energy = {{0.0f, 4.0e4f}, {0.25f, 5.0e3f}, {3.0f, 8.0e3f}, {5.1f, 7.0e4f}, {7.2f, 6.0e4f}}}};
  return s;
}

static Shot slowmoPetrol() {
  Shot s{.name = "slowmo-petrol-fireball"};
  s.domain = {9, 9, 7.5f};
  s.res = 192, s.fps = 30, s.duration = 4, s.substeps = 2, s.timeScale = 0.3f;
  s.camera = {.position = {4.5f, 0.8f, 3.3f}, .target = {4.5f, 4.5f, 1}, .vfov = 44, .width = 960, .height = 540};
  s.cfg.burnRate = 6, s.cfg.ignitionK = 250, s.cfg.heatK = 1900, s.cfg.maxTempK = 2000, s.cfg.sootYield = 0.8f, s.cfg.expansionRate = 0.3f, s.cfg.coolingRate = 2.2f, s.cfg.tempDiss = 0.6f, s.cfg.densDiss = 0.08f,
      s.cfg.densDissCore = 3, s.air.sootWeight = 0.5f, s.air.turbulence = 10, s.air.turbScale = 0.5f, s.cfg.vorticityEps = 10, s.air.buoyancy = 0.012f, s.cfg.upres = 2, s.cfg.upresTurb = 1, s.cfg.upresShell = 0.8f,
      s.cfg.radOpacity = 14, s.cfg.radLength = 0.3f;
  s.sources = {
      {.shape = sphere({4.5f, 4.5f, 0.7f}, 0.8f), .t1 = 0.01f, .density = 0.3f, .fuel = 0.6f, .temperature = 2000, .velocity = {0, 0, 3}, .radial = 7, .noise = 0.6f, .breakup = 0.6f,
          .noiseScale = 0.25f, .seed = 71, .set = true},
      {.shape = ellipsoid({4.2f, 4.2f, 0.5f}, {1.7f, 1.4f, 0.9f}), .t1 = 0.85f, .density = 11, .velocity = {-0.6f, -0.8f, 1}, .radial = 4.5f, .velRate = 6, .noise = 0.7f, .breakup = 0.8f,
          .noiseScale = 0.3f, .seed = 72, .churn = 3, .fadeOut = 0.35f},
      {.shape = ellipsoid({4.9f, 5.1f, 2}, {1.5f, 1.1f, 0.9f}), .t0 = 0.22f, .t1 = 0.45f, .fuel = 2.4f, .velocity = {0, 0, 1}, .velRate = 2, .noise = 0.6f, .breakup = 0.7f, .noiseScale = 0.4f,
          .seed = 73, .churn = 3},
      {.shape = sphere({5.2f, 5.2f, 2.4f}, 0.4f), .t0 = 0.34f, .t1 = 0.5f, .fuel = 1, .temperature = 1800, .expansion = 2, .radial = 2, .noise = 0.5f, .noiseScale = 0.3f, .seed = 74},
      {.shape = ellipsoid({4.4f, 4.4f, 1}, {2, 1.6f, 1.1f}), .t0 = 0.45f, .t1 = 0.75f, .fuel = 7, .temperature = 1100, .expansion = 1.2f, .velocity = {0, -1, 1.5f}, .radial = 1.5f, .velRate = 2,
          .noise = 0.7f, .breakup = 0.8f, .noiseScale = 0.35f, .seed = 75, .churn = 4, .fadeOut = 0.2f},
      {.shape = ring({4.5f, 4.2f, 0.25f}, {1.8f, 0.7f, 0.25f}), .t0 = 0.05f, .t1 = 0.9f, .density = 9, .velocity = {-0.5f, -0.8f, 0.5f}, .radial = 2.5f, .velRate = 4, .noise = 0.7f, .breakup = 0.85f,
          .noiseScale = 0.35f, .seed = 79, .churn = 3, .fadeOut = 0.4f},
  };
  s.obstacles = {
      {.shape = box({3.25f, 2.9f, 0.85f}, {1.1f, 0.6f, 0.75f})},
      {.shape = box({3.05f, 2.75f, 0.25f}, {1.6f, 0.8f, 0.5f})},
  };
  s.particles = {
      {.type = Emit::Debris, .count = 350, .t = 0, .center = {4.5f, 4.5f, 0.5f}, .radius = 0.3f, .speedMin = 3, .speedMax = 14, .up = 0.45f, .sizeMin = 0.01f, .sizeMax = 0.07f, .lifeMin = 0.6f,
          .lifeMax = 2},
      {.type = Emit::Spark, .count = 150, .t = 0.3f, .center = {4.7f, 4.7f, 1}, .radius = 0.8f, .speedMin = 2, .speedMax = 7, .sizeMin = 0.008f, .sizeMax = 0.02f, .lifeMin = 0.3f, .lifeMax = 1},
  };
  // 見た目
  Look l = fireball();
  l.hotClear = 0.55f, l.densityScale = 30.0f, l.albedo = vec3(0.86f, 0.86f, 0.88f), l.hotAlbedo = vec3(0.3f, 0.27f, 0.24f), l.bounces = 2, l.emission = 40.0f, l.flameEmission = 2.0f,
  l.tempBias = 950.0f, l.emissionStart = 420.0f, l.debrisColor = vec3(0.03f, 0.025f, 0.02f);
  s.visual.look = l;
  s.visual.sky  = {.zenith = {0.10f, 0.09f, 0.07f}, .horizon = {0.17f, 0.14f, 0.10f}};
  s.visual.suns = {{.direction = {-0.6f, -0.5f, 0.6f}, .strength = 2.5f, .color = {1.0f, 0.9f, 0.75f}}};
  auto& p = s.visual.props;
  p.push_back({.shape = plane({0, 9, 0}, {4000, 4000}), .color = {0.17f, 0.11f, 0.065f}, .noise = 0.4f, .noiseScale = 3.0f});
  for(const Obstacle& o : s.obstacles) p.push_back({.shape = o.shape, .color = {0.14f, 0.11f, 0.08f}});
  for(const vec3 q : scatter(200, {-1, 10}, {1, 10}, 4)) p.push_back({.shape = sphere({q.x, q.y, 0}, 0.01f + 0.035f * q.z), .color = {0.16f, 0.13f, 0.09f}}); // 小石
  p.push_back({.shape = cylinder({4.5f, 4.5f, 0.19f}, {0.3f, 0.3f, 0.38f}), .color = {0.75f, 0.73f, 0.68f}, .rough = 0.3f});
  p.push_back({.shape = box({4.5f, 4.67f, 0.6f}, {0.4f, 0.16f, 0.42f}), .color = {0.75f, 0.73f, 0.68f}, .rough = 0.3f});
  s.visual.exposure = {{0.0f, 0.0f}, {0.06f, -0.8f}, {0.3f, -0.7f}, {0.45f, 0.0f}, {0.6f, 0.45f}, {0.8f, 0.45f}, {1.05f, -2.3f}};
  return s;
}

// ── B: 火災 ──────────────────────────────────────────────────────
static Shot arffFuelFire() {
  Shot s{.name = "arff-fuel-fire-iwakuni"};
  s.domain = {18, 12, 9};
  s.res = 192, s.fps = 30, s.duration = 9.5f, s.substeps = 2, s.timeScale = 1;
  s.camera = {.position = {8, -13, 1.3f}, .target = {8, 4, 1.93f}, .vfov = 30, .width = 960, .height = 540};
  s.cfg.burnRate = 3, s.cfg.ignitionK = 250, s.cfg.heatK = 1900, s.cfg.maxTempK = 2000, s.cfg.sootYield = 0.11f, s.cfg.expansionRate = 0.3f, s.cfg.coolingRate = 1, s.cfg.tempDiss = 0.15f, s.cfg.densDiss = 0.8f,
      s.cfg.densDissCore = 3, s.air.sootWeight = 0.5f, s.air.turbulence = 22, s.air.turbScale = 1.1f, s.cfg.vorticityEps = 20, s.air.buoyancy = 0.011f, s.air.wind = {0.5f, 0, 0}, s.cfg.mixing = 0.95f,
      s.cfg.flameDecay = 9, s.cfg.flameGain = 10, s.cfg.spongeCells = 6, s.air.turbEvolve = 2, s.cfg.upres = 2, s.cfg.upresTurb = 1.6f, s.cfg.upresRate = 5, s.cfg.macCormack = false, s.air.windRate = 0.5f;
  s.sources = {
      {.shape = ellipsoid({13.5f, 8, 0.2f}, {1.04f, 0.96f, 0.3f}), .t0 = 1.4f, .fuel = 2.1f, .temperature = 1100, .velocity = {0, 0, 0.6f}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.8f, .seed = 81, .churn = 4, .flicker = 0.4f, .fadeIn = 1},
      {.shape = ellipsoid({14.8f, 7, 0.2f}, {1.16f, 0.98f, 0.3f}), .t0 = 1.2f, .fuel = 2.49f, .temperature = 1100, .velocity = {0, 0, 0.6f}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.8f, .seed = 82, .churn = 4, .flicker = 0.4f, .fadeIn = 1},
      {.shape = ellipsoid({12.6f, 8.5f, 0.2f}, {1.35f, 1.02f, 0.3f}), .t0 = 1.7f, .fuel = 2.17f, .temperature = 1100, .velocity = {0, 0, 0.6f}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.8f, .seed = 83, .churn = 4, .flicker = 0.4f, .fadeIn = 1},
      {.shape = ellipsoid({12, 6.5f, 0.2f}, {1.05f, 1.12f, 0.3f}), .t0 = 2.3f, .fuel = 2.37f, .temperature = 1100, .velocity = {0, 0, 0.6f}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.8f, .seed = 84, .churn = 4, .flicker = 0.4f, .fadeIn = 1},
      {.shape = ellipsoid({13.8f, 6.5f, 0.2f}, {1.16f, 1.2f, 0.3f}), .t0 = 2.1f, .fuel = 2.59f, .temperature = 1100, .velocity = {0, 0, 0.6f}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.8f, .seed = 85, .churn = 4, .flicker = 0.4f, .fadeIn = 1},
      {.shape = ellipsoid({11, 8, 0.2f}, {1.47f, 0.95f, 0.3f}), .t0 = 2.4f, .fuel = 2.77f, .temperature = 1100, .velocity = {0, 0, 0.6f}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.8f, .seed = 86, .churn = 4, .flicker = 0.4f, .fadeIn = 1},
      {.shape = ellipsoid({15.8f, 8.5f, 0.2f}, {1.12f, 1.02f, 0.3f}), .t0 = 1.2f, .fuel = 3.01f, .temperature = 1100, .velocity = {0, 0, 0.6f}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.8f, .seed = 87, .churn = 4, .flicker = 0.4f, .fadeIn = 1},
      {.shape = ellipsoid({10.9f, 6.5f, 0.2f}, {1.31f, 1.08f, 0.3f}), .t0 = 2.6f, .fuel = 2.8f, .temperature = 1100, .velocity = {0, 0, 0.6f}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.8f, .seed = 88, .churn = 4, .flicker = 0.4f, .fadeIn = 1},
      {.shape = ellipsoid({14.5f, 9.5f, 0.2f}, {1.07f, 1.08f, 0.3f}), .t0 = 2, .fuel = 2.72f, .temperature = 1100, .velocity = {0, 0, 0.6f}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.8f, .seed = 89, .churn = 4, .flicker = 0.4f, .fadeIn = 1},
      {.shape = ellipsoid({4.9f, 6.5f, 0.2f}, {0.91f, 0.84f, 0.3f}), .t0 = 1.9f, .fuel = 2.94f, .temperature = 1100, .velocity = {0, 0, 0.6f}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.8f, .seed = 95, .churn = 4, .flicker = 0.4f, .fadeIn = 1},
      {.shape = ellipsoid({4.7f, 6, 0.2f}, {0.91f, 0.84f, 0.3f}), .t0 = 2.4f, .fuel = 2.66f, .temperature = 1100, .velocity = {0, 0, 0.6f}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.8f, .seed = 96, .churn = 4, .flicker = 0.4f, .fadeIn = 1},
      {.shape = ellipsoid({4.3f, 9, 0.2f}, {0.91f, 0.84f, 0.3f}), .t0 = 2.8f, .fuel = 3.54f, .temperature = 1100, .velocity = {0, 0, 0.6f}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.8f, .seed = 97, .churn = 4, .flicker = 0.4f, .fadeIn = 1},
      {.shape = ellipsoid({10.6f, 6.5f, 0.2f}, {0.91f, 0.84f, 0.3f}), .t0 = 2.8f, .fuel = 2.08f, .temperature = 1100, .velocity = {0, 0, 0.6f}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.8f, .seed = 98, .churn = 4, .flicker = 0.4f, .fadeIn = 1},
      {.shape = ellipsoid({8, 11.2f, 0.2f}, {0.91f, 0.84f, 0.3f}), .t0 = 3, .fuel = 3.38f, .temperature = 1100, .velocity = {0, 0, 0.6f}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.8f, .seed = 99, .churn = 4, .flicker = 0.4f, .fadeIn = 1},
      {.shape = ellipsoid({10.8f, 10.3f, 0.2f}, {0.91f, 0.84f, 0.3f}), .t0 = 2.4f, .fuel = 2.37f, .temperature = 1100, .velocity = {0, 0, 0.6f}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.8f, .seed = 100, .churn = 4, .flicker = 0.4f, .fadeIn = 1},
      {.shape = ellipsoid({5.5f, 6.2f, 0.25f}, {0.8f, 0.8f, 0.4f}), .t0 = 2.3f, .fuel = 4.5f, .temperature = 1100, .velocity = {0, 0, 2}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.7f, .seed = 120, .churn = 4, .flicker = 0.6f, .fadeIn = 1},
      {.shape = ellipsoid({10.6f, 6, 0.25f}, {0.8f, 0.8f, 0.4f}), .t0 = 1.8f, .fuel = 4.5f, .temperature = 1100, .velocity = {0, 0, 2}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.7f, .seed = 121, .churn = 4, .flicker = 0.6f, .fadeIn = 1},
      {.shape = ellipsoid({11.8f, 5.8f, 0.25f}, {0.8f, 0.8f, 0.4f}), .t0 = 1.6f, .fuel = 4, .temperature = 1100, .velocity = {0, 0, 2}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.7f, .seed = 122, .churn = 4, .flicker = 0.6f, .fadeIn = 1},
      {.shape = ellipsoid({4.4f, 7, 0.25f}, {0.8f, 0.8f, 0.4f}), .t0 = 2.7f, .fuel = 3.5f, .temperature = 1100, .velocity = {0, 0, 2}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.7f, .seed = 123, .churn = 4, .flicker = 0.6f, .fadeIn = 1},
      {.shape = ellipsoid({5.8f, 5.2f, 0.35f}, {0.55f, 0.8f, 0.45f}), .t0 = 1.5f, .fuel = 2.4f, .temperature = 1100, .velocity = {0, 0, 1.6f}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.8f, .seed = 201, .churn = 4, .flicker = 0.4f, .fadeIn = 1},
      {.shape = ellipsoid({10.3f, 5.3f, 0.35f}, {0.65f, 0.8f, 0.45f}), .t0 = 1.6f, .fuel = 2.6f, .temperature = 1100, .velocity = {0, 0, 1.6f}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.8f, .seed = 202, .churn = 4, .flicker = 0.4f, .fadeIn = 1},
      {.shape = ellipsoid({10.9f, 6, 0.35f}, {0.9f, 0.8f, 0.45f}), .t0 = 1.5f, .fuel = 2.6f, .temperature = 1100, .velocity = {0, 0, 1.6f}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.8f, .seed = 203, .churn = 4, .flicker = 0.4f, .fadeIn = 1},
      {.shape = ellipsoid({5.3f, 6.2f, 0.35f}, {0.8f, 0.8f, 0.45f}), .t0 = 1.9f, .fuel = 2.2f, .temperature = 1100, .velocity = {0, 0, 1.6f}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.8f, .seed = 204, .churn = 4, .flicker = 0.4f, .fadeIn = 1},
      {.shape = ellipsoid({5.95f, 3.4f, 1}, {0.5f, 0.45f, 1}), .t0 = 2.6f, .fuel = 3.2f, .temperature = 1100, .velocity = {0, 0, 2}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f, .noiseScale = 0.8f,
          .seed = 211, .churn = 4, .flicker = 0.4f, .fadeIn = 1},
      {.shape = ellipsoid({10.05f, 3.4f, 1}, {0.5f, 0.45f, 1}), .t0 = 2.3f, .fuel = 3.2f, .temperature = 1100, .velocity = {0, 0, 2}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.8f, .seed = 212, .churn = 4, .flicker = 0.4f, .fadeIn = 1},
      {.shape = ellipsoid({15.9f, 9, 0.2f}, {0.45f, 0.45f, 0.25f}), .t0 = 0.2f, .fuel = 1.6f, .temperature = 1100, .velocity = {0, 0, 0.6f}, .velRate = 3, .noise = 0.5f, .breakup = 0.95f,
          .noiseScale = 0.8f, .seed = 870, .churn = 4, .flicker = 0.4f, .fadeIn = 0.6f},
  };
  s.obstacles = {
      {.shape = box({8, 9.5f, 2.5f}, {3.8f, 11.5f, 3.6f})},
  };
  // 見た目
  Look l = fire();
  l.densityScale = 3.0f, l.albedo = vec3(0.2f, 0.18f, 0.17f), l.hotClear = 0.85f, l.flameSigma = 2.5f, l.flamePower = 2.0f, l.flameRadiance = 2.4f, l.emissionPower = 2.5f, l.emissionStart = 100.0f,
  l.tempBias = 350.0f, l.emissionTint = vec3(1.0f, 0.72f, 0.55f), l.glare = 0.08f, l.view = "AgX", l.exposure = -0.25f;
  s.visual.look = l;
  s.visual.sky  = {.zenith = {0.32f, 0.50f, 0.90f}, .horizon = {0.75f, 0.88f, 1.08f}};
  s.visual.suns = {{.direction = {-0.55f, -0.6f, 0.55f}, .strength = 2.6f}};
  const vec3 hull(0.022f, 0.018f, 0.016f);
  auto& p = s.visual.props;
  p.push_back({.shape = plane({0, 0, 0}, {4000, 4000}), .color = {0.09f, 0.09f, 0.1f}, .rough = 0.35f, .noise = 0.5f, .noiseScale = 4.0f});
  // 焼けた輸送機の模型: 胴体・尾部の塔・主翼・エンジン
  p.push_back({.shape = rod({8, 4.6f, 2}, {8, 14, 2}, 2.0f), .color = hull, .metal = 0.55f});
  p.push_back({.shape = sphere({8, 4.6f, 2}, 2.0f), .color = hull, .metal = 0.55f});
  p.push_back({.shape = box({11.7f, 6, 5.7f}, {4.2f, 1.4f, 0.5f}), .color = STEEL, .metal = 0.7f});
  p.push_back({.shape = rod({10.6f, 6, 2}, {10.6f, 6, 5.6f}, 0.2f), .color = STEEL, .metal = 0.7f});
  p.push_back({.shape = rod({11.1f, 6, 2}, {11.1f, 6, 5.6f}, 0.12f), .color = STEEL, .metal = 0.7f});
  p.push_back({.shape = box({3.5f, 5.6f, 3.2f}, {8.0f, 1.6f, 0.35f}), .color = hull, .metal = 0.55f});
  for(const auto& [c, r] : std::initializer_list<std::pair<vec3, float>>{{{2.0f, 3.4f, 1.5f}, 1.0f}, {{5.2f, 5.0f, 2.2f}, 0.8f}, {{10.3f, 5.6f, 4.9f}, 0.42f}})
    p.push_back({.shape = rod(c, c + vec3(0, 1.6f, 0), r), .color = DARK, .metal = 0.5f});
  for(float x : {1.0f, 2.4f, 5.6f}) p.push_back({.shape = rod({x, 3.6f, 0}, {x, 3.6f, 1.3f}, 0.14f), .color = STEEL});
  p.push_back({.shape = rod({11.5f, 2.6f, 0.45f}, {18, 2.6f, 0.3f}, 0.13f), .color = STEEL});                              // 燃料配管
  p.push_back({.shape = rod({-4, -2, 0.06f}, {20, -2, 0.06f}, 0.055f), .color = {0.35f, 0.36f, 0.37f}, .metal = 0.6f});      // 縁石
  p.push_back({.shape = plane({8, 190, 0.02f}, {900, 260}), .color = {0.13f, 0.15f, 0.06f}, .noise = 0.5f, .noiseScale = 8.0f}); // 草地・車両・山
  for(const vec3 q : scatter(12, {-150, 150}, {160, 220}, 7)) p.push_back({.shape = box({8 + q.x, q.y, 1.2f}, {6 + 8 * q.z, 5, 2.5f}), .color = {0.4f, 0.42f, 0.45f}});
  for(const vec3 q : scatter(14, {-900, 900}, {0, 1}, 5)) p.push_back({.shape = ellipsoid({q.x, 912, 0}, {180, 40, 25 + 20 * q.z}), .color = {0.20f, 0.29f, 0.43f}});
  return s;
}

static Shot roomFlashover() {
  Shot s{.name = "ul-fsri-room-flashover"};
  s.domain = {6, 5, 3.6f};
  s.res = 144, s.fps = 30, s.duration = 8.5f, s.substeps = 2, s.timeScale = 1, s.outputEvery = 2, s.warmup = 1.5f;
  s.camera = {.position = {3, -8, 1.25f}, .target = {3, 1, 1.74f}, .vfov = 26, .width = 760, .height = 560};
  s.cfg.burnRate = 3, s.cfg.ignitionK = 250, s.cfg.heatK = 1900, s.cfg.maxTempK = 2000, s.cfg.sootYield = 0.45f, s.cfg.expansionRate = 0.15f, s.cfg.coolingRate = 0.5f, s.cfg.tempDiss = 0.15f, s.cfg.densDiss = 0.06f,
      s.cfg.densDissCore = 3, s.air.sootWeight = 0.5f, s.air.turbulence = 4, s.air.turbScale = 0.45f, s.cfg.vorticityEps = 8, s.air.buoyancy = 0.014f, s.cfg.spongeCells = 3, s.cfg.mixing = 0.7f,
      s.cfg.flameDecay = 12, s.cfg.flameGain = 8, s.cfg.macCormack = false, s.cfg.upres = 2, s.cfg.upresTurb = 1.6f, s.cfg.upresRate = 5;
  s.sources = {
      {.shape = box({3, 2.8f, 2.75f}, {2.2f, 1.6f, 0.28f}), .t1 = 0.04f, .density = 0.9f, .temperature = 180, .noise = 0.5f, .breakup = 0.7f, .noiseScale = 0.6f, .seed = 7, .set = true},
      {.shape = ellipsoid({4.65f, 3.15f, 0.65f}, {0.42f, 0.4f, 0.35f}), .fuel = 5, .temperature = 1100, .velocity = {0, 0, 0.8f}, .velRate = 2, .noise = 0.5f, .breakup = 0.9f, .noiseScale = 0.25f,
          .seed = 91, .churn = 4, .flicker = 0.3f},
      {.shape = ellipsoid({4.95f, 3.4f, 0.9f}, {0.25f, 0.3f, 0.55f}), .fuel = 3.5f, .temperature = 1100, .velocity = {0, 0, 0.8f}, .velRate = 2, .noise = 0.5f, .breakup = 0.9f, .noiseScale = 0.25f,
          .seed = 92, .churn = 4, .flicker = 0.3f},
      {.shape = ellipsoid({4.45f, 2.55f, 0.12f}, {0.45f, 0.4f, 0.1f}), .t0 = 0.8f, .fuel = 2.5f, .temperature = 1100, .velocity = {0, 0, 0.8f}, .velRate = 2, .noise = 0.5f, .breakup = 0.9f,
          .noiseScale = 0.25f, .seed = 93, .churn = 4, .flicker = 0.3f, .fadeIn = 0.8f},
      {.shape = ellipsoid({3, 4, 0.6f}, {0.3f, 0.35f, 0.25f}), .t0 = 3, .fuel = 3, .temperature = 1100, .velocity = {0, 0, 0.8f}, .velRate = 2, .noise = 0.5f, .breakup = 0.9f, .noiseScale = 0.25f,
          .seed = 94, .churn = 4, .flicker = 0.3f, .fadeIn = 2},
      {.shape = box({3.2f, 2.8f, 2.75f}, {1.9f, 1.5f, 0.22f}), .t0 = 3, .t1 = 6.5f, .fuel = 1.5f, .temperature = 150, .noise = 0.5f, .breakup = 0.9f, .noiseScale = 0.45f, .seed = 95, .churn = 2,
          .fadeIn = 1},
      {.shape = ellipsoid({1.9f, 4, 0.75f}, {1.2f, 0.45f, 0.3f}), .t0 = 5.6f, .fuel = 3.4f, .temperature = 1100, .velocity = {0, 0, 0.8f}, .velRate = 2, .noise = 0.5f, .breakup = 0.9f,
          .noiseScale = 0.3f, .seed = 96, .churn = 4, .flicker = 0.3f, .fadeIn = 0.8f},
      {.shape = ellipsoid({3.2f, 2.4f, 0.12f}, {1.5f, 1.1f, 0.12f}), .t0 = 6, .fuel = 3.4f, .temperature = 1100, .velocity = {0, 0, 0.8f}, .velRate = 2, .noise = 0.5f, .breakup = 0.9f,
          .noiseScale = 0.35f, .seed = 97, .churn = 4, .flicker = 0.3f, .fadeIn = 0.8f},
      {.shape = ellipsoid({1.3f, 1.5f, 0.65f}, {0.45f, 0.4f, 0.3f}), .t0 = 6.6f, .fuel = 3.4f, .temperature = 1100, .velocity = {0, 0, 0.8f}, .velRate = 2, .noise = 0.5f, .breakup = 0.9f,
          .noiseScale = 0.25f, .seed = 98, .churn = 4, .flicker = 0.3f, .fadeIn = 0.8f},
      {.shape = ellipsoid({3.27f, 1.65f, 0.65f}, {0.45f, 0.25f, 0.1f}), .t0 = 6.8f, .fuel = 3.4f, .temperature = 1100, .velocity = {0, 0, 0.8f}, .velRate = 2, .noise = 0.5f, .breakup = 0.9f,
          .noiseScale = 0.25f, .seed = 99, .churn = 4, .flicker = 0.3f, .fadeIn = 0.8f},
  };
  s.obstacles = {
      {.shape = box({3, 4.625f, 1.5f}, {5, 0.25f, 3})},
      {.shape = box({0.625f, 2.75f, 1.5f}, {0.25f, 3.5f, 3})},
      {.shape = box({5.375f, 2.75f, 1.5f}, {0.25f, 3.5f, 3})},
      {.shape = box({3, 2.75f, 3.125f}, {5, 3.5f, 0.25f})},
      {.shape = box({3, 0.95f, 2.93f}, {4.5f, 0.12f, 0.3f})},
      {.shape = box({1.95f, 3.95f, 0.25f}, {2.4f, 0.9f, 0.42f})},
      {.shape = box({1.95f, 4.32f, 0.75f}, {2.4f, 0.25f, 0.65f})},
      {.shape = box({4.7f, 3.25f, 0.25f}, {0.85f, 0.8f, 0.4f})},
      {.shape = box({1.22f, 1.45f, 0.3f}, {0.85f, 0.8f, 0.5f})},
      {.shape = box({3.27f, 1.65f, 0.57f}, {1, 0.55f, 0.07f})},
  };
  // 見た目
  Look l = fire();
  l.densityScale = 4.0f, l.albedo = vec3(0.22f, 0.09f, 0.065f), l.hotClear = 0.55f, l.flameSigma = 5.0f, l.flamePower = 2.0f, l.flameRadiance = 4.0f, l.emissionPower = 3.0f, l.emissionStart = 150.0f,
  l.tempBias = 700.0f, l.emission = 0.2f, l.emissionTint = vec3(1.0f, 0.93f, 0.96f), l.glare = 0.45f, l.glareThreshold = 1.2f, l.view = "AgX", l.exposure = 0.3f, l.bounces = 1, l.stepScale = 3.0f,
  l.ramps = {{2, 2.7f, 1.7f, {0.07f, 0.035f, 0.028f}}};
  s.visual.look = l;
  s.visual.sky  = {.zenith = {0.012f, 0.012f, 0.013f}, .horizon = {0.03f, 0.03f, 0.032f}};
  const vec3 wall(0.55f, 0.45f, 0.33f), outer(0.06f, 0.065f, 0.068f), fabric(0.33f, 0.14f, 0.055f), white(0.66f, 0.60f, 0.52f), red(0.35f, 0.008f, 0.006f);
  auto& p = s.visual.props;
  p.push_back({.shape = plane({3, 2, 0}, {40, 40}), .color = {0.12f, 0.09f, 0.06f}, .rough = 0.7f, .noise = 0.3f, .noiseScale = 0.6f});
  // 部屋: 奥壁・左右の壁・天井 (開口 y=1) と開口の赤い枠
  p.push_back({.shape = box({3, 4.625f, 1.5f}, {5, 0.25f, 3}), .color = wall});
  for(float x : {0.625f, 5.375f}) p.push_back({.shape = box({x, 2.75f, 1.5f}, {0.25f, 3.5f, 3}), .color = wall});
  p.push_back({.shape = box({3, 2.75f, 3.125f}, {5, 3.5f, 0.25f}), .color = {0.35f, 0.28f, 0.2f}});
  for(float x : {-0.05f, 6.05f}) p.push_back({.shape = box({x, 0.92f, 2}, {1.6f, 0.12f, 4.2f}), .color = outer});
  p.push_back({.shape = box({3, 0.92f, 3.6f}, {4.5f, 0.12f, 1.2f}), .color = outer});
  p.push_back({.shape = rod({0.93f, 0.7f, 3.02f}, {5.07f, 0.7f, 3.02f}, 0.012f), .color = red});
  for(float x : {0.93f, 5.07f}) p.push_back({.shape = rod({x, 0.7f, 0}, {x, 0.7f, 3.02f}, 0.012f), .color = red});
  // ソファ・燃える一人掛け・手前の白い椅子・テーブル
  p.push_back({.shape = box({1.95f, 3.95f, 0.22f}, {2.4f, 0.95f, 0.34f}), .color = fabric, .rough = 1.0f});
  p.push_back({.shape = box({1.95f, 4.32f, 0.72f}, {2.4f, 0.28f, 0.72f}), .color = fabric, .rough = 1.0f});
  for(float x : {0.86f, 3.05f}) p.push_back({.shape = box({x, 3.9f, 0.45f}, {0.24f, 0.95f, 0.58f}), .color = fabric, .rough = 1.0f});
  p.push_back({.shape = box({4.7f, 3.25f, 0.28f}, {0.9f, 0.85f, 0.42f}), .color = white, .yaw = -0.35f});
  p.push_back({.shape = box({4.82f, 3.55f, 0.75f}, {0.85f, 0.24f, 0.75f}), .color = white, .yaw = -0.35f});
  p.push_back({.shape = box({1.22f, 1.45f, 0.28f}, {0.9f, 0.85f, 0.48f}), .color = white, .yaw = 0.25f});
  p.push_back({.shape = box({0.92f, 1.5f, 0.72f}, {0.25f, 0.85f, 0.75f}), .color = white, .yaw = 0.25f});
  p.push_back({.shape = box({3.27f, 1.65f, 0.57f}, {1.0f, 0.55f, 0.06f}), .color = WOOD, .rough = 0.35f});
  for(float x : {2.82f, 3.72f})
    for(float y : {1.87f, 1.43f}) p.push_back({.shape = box({x, y, 0.28f}, {0.07f, 0.07f, 0.56f}), .color = WOOD});
  p.push_back({.shape = cylinder({3.22f, 1.65f, 0.65f}, {0.34f, 0.34f, 0.11f}), .color = {0.12f, 0.07f, 0.03f}});
  p.push_back({.shape = cylinder({1.55f, 0.98f, 0.15f}, {0.4f, 0.4f, 0.3f}), .color = {0.32f, 0.18f, 0.06f}});
  s.visual.lights = {{.position = {2.2f, -2.5f, 2.3f}, .color = {0.9f, 0.93f, 1.0f}, .area = 2.5f, .target = {3, 3, 0.8f}, .energy = {{0, 260}}},
                     {.position = {4.75f, 3.1f, 0.9f}, .color = {1.0f, 0.5f, 0.18f}, .radius = 0.25f, .energy = {{0, 25}}}};
  return s;
}

static Shot prescribedBurn() {
  Shot s{.name = "usfs-prescribed-burn-line"};
  s.domain = {10, 8.333333f, 4};
  s.res = 192, s.fps = 30, s.duration = 7.5f, s.substeps = 2, s.timeScale = 1, s.warmup = 1;
  s.camera = {.position = {5, -1.666667f, 1.7f}, .target = {5, 3.333333f, 0.886f}, .vfov = 40, .width = 960, .height = 540};
  s.cfg.burnRate = 6, s.cfg.ignitionK = 250, s.cfg.heatK = 1900, s.cfg.maxTempK = 2000, s.cfg.sootYield = 0.4f, s.cfg.expansionRate = 0, s.cfg.coolingRate = 5, s.cfg.tempDiss = 0.15f, s.cfg.densDiss = 0.35f,
      s.cfg.densDissCore = 3, s.air.sootWeight = 0.5f, s.air.turbulence = 10, s.air.turbScale = 0.2f, s.cfg.vorticityEps = 10, s.air.buoyancy = 0.004f, s.air.wind = {0.55f, 0.15f, 0}, s.air.windShear = 1.5f,
      s.cfg.mixing = 0.7f, s.cfg.flameDecay = 16, s.cfg.flameGain = 10, s.air.turbEvolve = 2, s.air.windRate = 0.8f, s.cfg.spongeCells = 4, s.cfg.upres = 2, s.cfg.upresTurb = 1.6f, s.cfg.upresRate = 5;
  s.sources = {
      {.shape = ellipsoid({3.041f, 2.050333f, 0.07f}, {0.073f, 0.059f, 0.06f}), .fuel = 1.83f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f, .breakup = 0.95f,
          .noiseScale = 0.09f, .seed = 100, .churn = 6, .flicker = 0.75f},
      {.shape = ellipsoid({3.129f, 2.251333f, 0.07f}, {0.057f, 0.046f, 0.06f}), .fuel = 0.16f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f, .breakup = 0.95f,
          .noiseScale = 0.09f, .seed = 101, .churn = 6, .flicker = 0.95f},
      {.shape = ellipsoid({3.159f, 2.260333f, 0.07f}, {0.05f, 0.04f, 0.06f}), .fuel = 0.15f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f, .breakup = 0.95f,
          .noiseScale = 0.09f, .seed = 102, .churn = 6, .flicker = 0.8f},
      {.shape = ellipsoid({3.134f, 2.314333f, 0.07f}, {0.095f, 0.076f, 0.06f}), .fuel = 2.62f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f, .breakup = 0.95f,
          .noiseScale = 0.09f, .seed = 103, .churn = 6, .flicker = 0.63f},
      {.shape = ellipsoid({3.203f, 2.309333f, 0.07f}, {0.078f, 0.062f, 0.06f}), .fuel = 0.52f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f, .breakup = 0.95f,
          .noiseScale = 0.09f, .seed = 104, .churn = 6, .flicker = 0.85f},
      {.shape = ellipsoid({3.122f, 2.377333f, 0.07f}, {0.052f, 0.042f, 0.06f}), .fuel = 0.15f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f, .breakup = 0.95f,
          .noiseScale = 0.09f, .seed = 105, .churn = 6, .flicker = 0.75f},
      {.shape = ellipsoid({3.317f, 2.200333f, 0.07f}, {0.085f, 0.068f, 0.06f}), .fuel = 2.27f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f, .breakup = 0.95f,
          .noiseScale = 0.09f, .seed = 106, .churn = 6, .flicker = 0.78f},
      {.shape = ellipsoid({3.314f, 2.394333f, 0.07f}, {0.086f, 0.069f, 0.06f}), .fuel = 0.99f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f, .breakup = 0.95f,
          .noiseScale = 0.09f, .seed = 107, .churn = 6, .flicker = 0.66f},
      {.shape = ellipsoid({3.405f, 2.406333f, 0.07f}, {0.062f, 0.05f, 0.06f}), .fuel = 0.18f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f, .breakup = 0.95f,
          .noiseScale = 0.09f, .seed = 108, .churn = 6, .flicker = 0.64f},
      {.shape = ellipsoid({3.307f, 2.440333f, 0.07f}, {0.075f, 0.06f, 0.06f}), .fuel = 1.91f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f, .breakup = 0.95f,
          .noiseScale = 0.09f, .seed = 109, .churn = 6, .flicker = 0.97f},
      {.shape = ellipsoid({3.408f, 2.473333f, 0.07f}, {0.08f, 0.064f, 0.06f}), .fuel = 0.6f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f, .breakup = 0.95f,
          .noiseScale = 0.09f, .seed = 110, .churn = 6, .flicker = 0.91f},
      {.shape = ellipsoid({3.486f, 2.413333f, 0.07f}, {0.069f, 0.055f, 0.06f}), .fuel = 0.27f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f, .breakup = 0.95f,
          .noiseScale = 0.09f, .seed = 111, .churn = 6, .flicker = 0.9f},
      {.shape = ellipsoid({3.559f, 2.436333f, 0.07f}, {0.055f, 0.044f, 0.06f}), .fuel = 1.18f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f, .breakup = 0.95f,
          .noiseScale = 0.09f, .seed = 112, .churn = 6, .flicker = 0.72f},
      {.shape = ellipsoid({3.545f, 2.702333f, 0.07f}, {0.084f, 0.067f, 0.06f}), .fuel = 0.82f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f, .breakup = 0.95f,
          .noiseScale = 0.09f, .seed = 113, .churn = 6, .flicker = 0.89f},
      {.shape = ellipsoid({3.492f, 2.588333f, 0.07f}, {0.071f, 0.057f, 0.06f}), .fuel = 0.32f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f, .breakup = 0.95f,
          .noiseScale = 0.09f, .seed = 114, .churn = 6, .flicker = 0.64f},
      {.shape = ellipsoid({3.536f, 2.709333f, 0.07f}, {0.063f, 0.051f, 0.06f}), .fuel = 1.48f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f, .breakup = 0.95f,
          .noiseScale = 0.09f, .seed = 115, .churn = 6, .flicker = 0.68f},
      {.shape = ellipsoid({3.632f, 2.694333f, 0.07f}, {0.064f, 0.051f, 0.06f}), .fuel = 0.2f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f, .breakup = 0.95f,
          .noiseScale = 0.09f, .seed = 116, .churn = 6, .flicker = 0.92f},
      {.shape = ellipsoid({3.567f, 2.818333f, 0.07f}, {0.06f, 0.048f, 0.06f}), .fuel = 0.17f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f, .breakup = 0.95f,
          .noiseScale = 0.09f, .seed = 117, .churn = 6, .flicker = 0.95f},
      {.shape = ellipsoid({3.631f, 2.953333f, 0.07f}, {0.094f, 0.075f, 0.06f}), .fuel = 2.58f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f, .breakup = 0.95f,
          .noiseScale = 0.09f, .seed = 118, .churn = 6, .flicker = 0.62f},
      {.shape = ellipsoid({3.587f, 2.926333f, 0.07f}, {0.069f, 0.055f, 0.06f}), .fuel = 0.27f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f, .breakup = 0.95f,
          .noiseScale = 0.09f, .seed = 119, .churn = 6, .flicker = 0.8f},
      {.shape = ellipsoid({3.764f, 3.027333f, 0.07f}, {0.051f, 0.041f, 0.06f}), .fuel = 0.15f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f, .breakup = 0.95f,
          .noiseScale = 0.09f, .seed = 120, .churn = 6, .flicker = 0.77f},
      {.shape = ellipsoid({3.762f, 3.109333f, 0.07f}, {0.095f, 0.076f, 0.06f}), .t0 = 0.2f, .fuel = 2.63f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 121, .churn = 6, .flicker = 0.64f, .fadeIn = 0.35f},
      {.shape = ellipsoid({3.647f, 3.163333f, 0.07f}, {0.08f, 0.064f, 0.06f}), .t0 = 0.4f, .fuel = 0.62f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 122, .churn = 6, .flicker = 0.65f, .fadeIn = 0.42f},
      {.shape = ellipsoid({3.849f, 3.183333f, 0.07f}, {0.079f, 0.063f, 0.06f}), .t0 = 0.6f, .fuel = 0.58f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 123, .churn = 6, .flicker = 0.96f, .fadeIn = 0.4f},
      {.shape = ellipsoid({3.751f, 3.174333f, 0.07f}, {0.06f, 0.048f, 0.06f}), .t0 = 0.8f, .fuel = 1.37f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 124, .churn = 6, .flicker = 0.6f, .fadeIn = 0.71f},
      {.shape = ellipsoid({3.925f, 3.185333f, 0.07f}, {0.054f, 0.043f, 0.06f}), .t0 = 1, .fuel = 0.15f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 125, .churn = 6, .flicker = 0.82f, .fadeIn = 0.74f},
      {.shape = ellipsoid({3.904f, 3.392333f, 0.07f}, {0.051f, 0.041f, 0.06f}), .t0 = 1.2f, .fuel = 0.15f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 126, .churn = 6, .flicker = 0.63f, .fadeIn = 0.43f},
      {.shape = ellipsoid({4.043f, 3.274333f, 0.07f}, {0.075f, 0.06f, 0.06f}), .t0 = 1.4f, .fuel = 1.89f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 127, .churn = 6, .flicker = 0.97f, .fadeIn = 0.75f},
      {.shape = ellipsoid({3.928f, 3.482333f, 0.07f}, {0.071f, 0.057f, 0.06f}), .t0 = 1.6f, .fuel = 0.31f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 128, .churn = 6, .flicker = 0.76f, .fadeIn = 1.08f},
      {.shape = ellipsoid({4.089f, 3.422333f, 0.07f}, {0.082f, 0.066f, 0.06f}), .t0 = 1.8f, .fuel = 0.72f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 129, .churn = 6, .flicker = 0.64f, .fadeIn = 0.9f},
      {.shape = ellipsoid({4.047f, 3.503333f, 0.07f}, {0.079f, 0.063f, 0.06f}), .t0 = 2, .fuel = 2.04f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 130, .churn = 6, .flicker = 0.67f, .fadeIn = 0.74f},
      {.shape = ellipsoid({4.14f, 3.665333f, 0.07f}, {0.08f, 0.064f, 0.06f}), .t0 = 2.2f, .fuel = 0.65f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 131, .churn = 6, .flicker = 0.98f, .fadeIn = 0.88f},
      {.shape = ellipsoid({4.051f, 3.668333f, 0.07f}, {0.053f, 0.042f, 0.06f}), .t0 = 2.4f, .fuel = 0.15f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 132, .churn = 6, .flicker = 0.82f, .fadeIn = 0.9f},
      {.shape = ellipsoid({4.23f, 3.707333f, 0.07f}, {0.08f, 0.064f, 0.06f}), .t0 = 2.6f, .fuel = 2.09f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 133, .churn = 6, .flicker = 0.66f, .fadeIn = 0.61f},
      {.shape = ellipsoid({4.261f, 3.716333f, 0.07f}, {0.063f, 0.051f, 0.06f}), .t0 = 2.8f, .fuel = 0.19f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 134, .churn = 6, .flicker = 1, .fadeIn = 1.06f},
      {.shape = ellipsoid({4.327f, 3.697333f, 0.07f}, {0.1f, 0.08f, 0.06f}), .t0 = 3, .fuel = 2.34f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 135, .churn = 6, .flicker = 0.65f, .fadeIn = 0.77f},
      {.shape = ellipsoid({4.308f, 3.748333f, 0.07f}, {0.085f, 0.068f, 0.06f}), .t0 = 3.2f, .fuel = 2.27f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 136, .churn = 6, .flicker = 0.98f, .fadeIn = 0.73f},
      {.shape = ellipsoid({4.483f, 3.791333f, 0.07f}, {0.062f, 0.049f, 0.06f}), .t0 = 3.4f, .fuel = 0.18f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 137, .churn = 6, .flicker = 0.84f, .fadeIn = 1},
      {.shape = ellipsoid({4.548f, 3.882333f, 0.07f}, {0.052f, 0.042f, 0.06f}), .t0 = 3.6f, .fuel = 0.15f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 138, .churn = 6, .flicker = 0.75f, .fadeIn = 1},
      {.shape = ellipsoid({4.633f, 3.994333f, 0.07f}, {0.084f, 0.067f, 0.06f}), .t0 = 3.8f, .fuel = 2.21f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 139, .churn = 6, .flicker = 0.84f, .fadeIn = 0.7f},
      {.shape = ellipsoid({4.603f, 3.865333f, 0.07f}, {0.089f, 0.071f, 0.06f}), .t0 = 4, .fuel = 1.17f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 140, .churn = 6, .flicker = 0.63f, .fadeIn = 0.34f},
      {.shape = ellipsoid({4.656f, 4.053333f, 0.07f}, {0.067f, 0.054f, 0.06f}), .t0 = 4.2f, .fuel = 0.24f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 141, .churn = 6, .flicker = 0.95f, .fadeIn = 0.59f},
      {.shape = ellipsoid({4.701f, 4.093333f, 0.07f}, {0.079f, 0.063f, 0.06f}), .t0 = 4.4f, .fuel = 2.05f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 142, .churn = 6, .flicker = 0.78f, .fadeIn = 0.64f},
      {.shape = ellipsoid({4.824f, 4.081333f, 0.07f}, {0.07f, 0.056f, 0.06f}), .t0 = 4.6f, .fuel = 0.29f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 143, .churn = 6, .flicker = 0.99f, .fadeIn = 0.3f},
      {.shape = ellipsoid({4.819f, 4.076333f, 0.07f}, {0.079f, 0.063f, 0.06f}), .t0 = 4.8f, .fuel = 0.57f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 144, .churn = 6, .flicker = 0.61f, .fadeIn = 1.05f},
      {.shape = ellipsoid({4.826f, 4.064333f, 0.07f}, {0.09f, 0.072f, 0.06f}), .t0 = 5, .fuel = 2.44f, .temperature = 900, .velocity = {0.2f, 0.04f, 0.25f}, .velRate = 2, .noise = 0.6f,
          .breakup = 0.95f, .noiseScale = 0.09f, .seed = 145, .churn = 6, .flicker = 0.73f, .fadeIn = 0.79f},
  };
  s.fireline = {{3.019f, 2.108333f}, {3.21f, 2.276333f}, {3.502f, 2.470333f}, {3.593f, 2.837333f}, {3.744f, 3.193333f}, {4.007f, 3.433333f}, {4.199f, 3.790333f}, {4.622f, 3.887333f},
      {4.91f, 4.091333f}};
  // 見た目
  Look l = fire();
  l.densityScale = 0.55f, l.albedo = vec3(0.5f, 0.5f, 0.52f), l.hotClear = 0.9f, l.emission = 0.1f, l.emissionStart = 150.0f, l.flameSigma = 9.0f, l.flamePower = 1.6f, l.flameRadiance = 9.0f,
  l.emissionPower = 2.0f, l.tempBias = 900.0f, l.emissionTint = vec3(1.0f, 0.92f, 0.85f), l.exposure = 0.0f;
  s.visual.look = l;
  s.visual.sky  = {.zenith = {0.45f, 0.58f, 0.75f}, .horizon = {0.75f, 0.78f, 0.74f}, .strength = 1.1f};
  s.visual.suns = {{.direction = {0.55f, -0.45f, 0.7f}, .strength = 4.2f, .color = {1.0f, 0.93f, 0.8f}}};
  s.visual.panX = 0.07f;
  auto& p = s.visual.props;
  p.push_back({.shape = plane({5, 0, 0}, {4000, 4000}), .color = {0.20f, 0.16f, 0.07f}, .noise = 0.55f, .noiseScale = 1.0f});
  for(const vec3 q : scatter(1400, {-9, 19}, {0, 9}, 12)) { // 枯れ草 (細い棒)。火線の上は空ける
    float near = 1e9f;
    for(const vec2 f : s.fireline) near = std::min(near, glm::length(vec2(q) - f));
    if(near > 0.5f) p.push_back({.shape = rod({q.x, q.y, 0}, {q.x + q.z - 0.5f, q.y, 0.15f + 0.4f * q.z}, 0.008f), .color = q.z < 0.6f ? vec3(0.52f, 0.42f, 0.30f) : vec3(0.17f, 0.12f, 0.065f)});
  }
  for(size_t i = 0; i + 1 < s.fireline.size(); i++) // 着火の順に広がる燃え跡
    for(int k = 0; k < 12; k++) {
      const float u = (float(i) + k / 12.0f) / float(s.fireline.size() - 1);
      p.push_back({.shape = ellipsoid(vec3(glm::mix(s.fireline[i], s.fireline[i + 1], k / 12.0f), 0), {0.1f, 0.1f, 0.01f}), .color = {0.03f, 0.007f, 0.006f}, .show = vec2((u * 45 - 20) * 0.2f, 1e9f)});
    }
  // ドリップトーチを持つ隊員
  for(float d : {-0.2f, 0.2f}) p.push_back({.shape = rod({6 + d, 3.6f, 0}, {6, 3.6f, 0.85f}, 0.08f), .color = {0.02f, 0.022f, 0.028f}});
  p.push_back({.shape = rod({6, 3.6f, 0.85f}, {5.85f, 3.5f, 1.45f}, 0.19f), .color = {0.33f, 0.24f, 0.08f}});
  p.push_back({.shape = sphere({5.8f, 3.45f, 1.66f}, 0.11f), .color = {0.35f, 0.18f, 0.11f}});
  p.push_back({.shape = sphere({5.8f, 3.46f, 1.74f}, 0.14f), .color = {0.55f, 0.02f, 0.01f}, .rough = 0.3f});
  p.push_back({.shape = rod({5.75f, 3.3f, 1.0f}, {5.3f, 3.0f, 0.4f}, 0.015f), .color = {0.55f, 0.02f, 0.01f}});
  for(const vec3 q : scatter(90, {-16, 26}, {7, 34}, 21)) { // ナラの疎林: 幹と樹冠
    p.push_back({.shape = rod({q.x, q.y, 0}, {q.x + q.z - 0.5f, q.y, 2.5f + 2 * q.z}, 0.04f + 0.06f * q.z), .color = {0.035f, 0.028f, 0.022f}});
    p.push_back({.shape = sphere({q.x, q.y, 3.2f + 2 * q.z}, 0.7f + 0.8f * q.z), .color = {0.17f, 0.19f, 0.11f}});
  }
  trees(p, 70, {-60, 70}, {50, 80}, 7, {0.20f, 0.22f, 0.14f});
  return s;
}

// ── C: 粉塵 ──────────────────────────────────────────────────────
static Collapse collapseOf(const Obstacle& o) { return {o.collapseStart, o.collapseDuration, o.sink, o.tilt}; }

static Shot buildingImplosion() {
  Shot s{.name = "hna-building-implosion-dust"};
  s.domain = {40, 40, 32};
  s.res = 192, s.fps = 30, s.duration = 7.5f, s.substeps = 2, s.timeScale = 1;
  s.camera = {.position = {12, -20, 17}, .target = {13.5f, 22, 10.4f}, .vfov = 36, .width = 864, .height = 576};
  s.cfg.burnRate = 0, s.cfg.coolingRate = 0, s.cfg.tempDiss = 0.3f, s.cfg.densDiss = 0.24f, s.cfg.densDissCore = 2, s.air.sootWeight = 1.25f, s.air.turbulence = 5.5f, s.air.turbScale = 1.2f, s.cfg.vorticityEps = 12,
      s.air.buoyancy = 0.033f, s.air.wind = {-2.4f, -0.7f, 0}, s.air.windRate = 0.18f;
  s.sources = {
      {.shape = box({22, 24, 1.5f}, {5.5f, 5.5f, 1.4f}), .t0 = 0.05f, .t1 = 0.5f, .density = 3, .temperature = 10, .expansion = 1.6f, .velocity = {-1.5f, -2, 0.5f}, .radial = 9, .noise = 0.7f,
          .breakup = 0.8f, .noiseScale = 1.8f, .seed = 141, .churn = 2},
      {.shape = box({18.5f, 21.5f, 13}, {2.5f, 2.5f, 0.8f}), .t0 = 0.45f, .t1 = 1.1f, .density = 2.2f, .temperature = 8, .velocity = {-7, -3, 0}, .velRate = 6, .noise = 0.7f, .breakup = 0.85f,
          .noiseScale = 1.2f, .seed = 143, .churn = 2},
      {.shape = box({16.5f, 21, 13.5f}, {2.2f, 2, 1}), .t0 = 0.15f, .t1 = 0.6f, .density = 6, .temperature = 6, .expansion = 0.8f, .velocity = {-6, -2, 0.5f}, .velRate = 8, .noise = 0.7f,
          .breakup = 0.8f, .seed = 145, .churn = 2.5f},
      {.shape = cylinder({20.5f, 24, 2.2f}, {4.8f, 5.5f, 2.2f}), .t0 = 0.6f, .t1 = 2.6f, .density = 2.8f, .temperature = 5, .expansion = 0.25f, .velocity = {-2.5f, -2.5f, 1}, .radial = 2.2f,
          .noise = 0.7f, .breakup = 0.85f, .noiseScale = 2, .seed = 142, .churn = 1.2f, .fadeIn = 0.4f, .fadeOut = 0.8f},
      {.shape = box({19.5f, 21, 21}, {4, 3, 1.2f}), .t0 = 1.5f, .t1 = 3.1f, .density = 3.5f, .temperature = 6, .expansion = 0.5f, .velocity = {-3, -2.5f, -3}, .velRate = 5, .noise = 0.7f,
          .breakup = 0.85f, .noiseScale = 1.1f, .seed = 146, .churn = 2.5f, .fadeIn = 0.3f, .fadeOut = 0.5f, .move = {-0.8f, -0.3f, -9}},
      {.shape = sphere({17.5f, 19.5f, 20}, 0.9f), .t0 = 1.9f, .t1 = 3, .density = 8, .velocity = {-2, -1, -9}, .velRate = 8, .noise = 0.6f, .breakup = 0.7f, .noiseScale = 0.7f, .seed = 210,
          .churn = 2, .fadeOut = 0.4f, .move = {-1.2f, -0.3f, -8}},
      {.shape = sphere({21.5f, 19.5f, 20}, 0.9f), .t0 = 2.2f, .t1 = 3.3f, .density = 8, .velocity = {-0.5f, -1, -9}, .velRate = 8, .noise = 0.6f, .breakup = 0.7f, .noiseScale = 0.7f, .seed = 211,
          .churn = 2, .fadeOut = 0.4f, .move = {-0.3f, -0.3f, -8}},
      {.shape = sphere({24.5f, 19.5f, 20}, 0.9f), .t0 = 2.5f, .t1 = 3.6f, .density = 8, .velocity = {0.5f, -1, -9}, .velRate = 8, .noise = 0.6f, .breakup = 0.7f, .noiseScale = 0.7f, .seed = 212,
          .churn = 2, .fadeOut = 0.4f, .move = {0.3f, -0.3f, -8}},
      {.shape = sphere({19, 19.5f, 20}, 0.9f), .t0 = 2.8f, .t1 = 3.9f, .density = 8, .velocity = {-3, -1, -9}, .velRate = 8, .noise = 0.6f, .breakup = 0.7f, .noiseScale = 0.7f, .seed = 213,
          .churn = 2, .fadeOut = 0.4f, .move = {-1.8f, -0.3f, -8}},
      {.shape = ring({22, 24, 5.5f}, {5.2f, 1.6f, 2}), .t0 = 0.9f, .t1 = 2.7f, .density = 2.2f, .temperature = 10, .velocity = {-1.5f, -0.8f, 3.2f}, .velRate = 3, .noise = 0.7f, .breakup = 0.85f,
          .noiseScale = 1.6f, .seed = 144, .churn = 1.5f, .fadeOut = 0.8f},
      {.shape = sphere({16.5f, 22, 3}, 1.1f), .t0 = 0.9f, .t1 = 1.35f, .density = 7, .temperature = 6, .velocity = {-11, -2, 3}, .velRate = 14, .noise = 0.5f, .breakup = 0.6f, .noiseScale = 0.8f,
          .seed = 160, .churn = 3},
      {.shape = sphere({20, 18.5f, 2}, 1.1f), .t0 = 1.2f, .t1 = 1.65f, .density = 7, .temperature = 6, .velocity = {-3, -12, 2}, .velRate = 14, .noise = 0.5f, .breakup = 0.6f, .noiseScale = 0.8f,
          .seed = 161, .churn = 3},
      {.shape = sphere({26, 19, 2.5f}, 1.1f), .t0 = 1.6f, .t1 = 2.05f, .density = 7, .temperature = 6, .velocity = {1.5f, -10, 4}, .velRate = 14, .noise = 0.5f, .breakup = 0.6f, .noiseScale = 0.8f,
          .seed = 162, .churn = 3},
      {.shape = sphere({16.5f, 26, 6}, 1.1f), .t0 = 1.9f, .t1 = 2.35f, .density = 7, .temperature = 6, .velocity = {-10, 1, 6}, .velRate = 14, .noise = 0.5f, .breakup = 0.6f, .noiseScale = 0.8f,
          .seed = 163, .churn = 3},
      {.shape = sphere({27.5f, 23, 4}, 1.1f), .t0 = 2.1f, .t1 = 2.55f, .density = 7, .temperature = 6, .velocity = {3.5f, -3, 6}, .velRate = 14, .noise = 0.5f, .breakup = 0.6f, .noiseScale = 0.8f,
          .seed = 164, .churn = 3},
      {.shape = sphere({22, 19.5f, 9}, 1.1f), .t0 = 2.4f, .t1 = 2.85f, .density = 7, .temperature = 6, .velocity = {-2, -6, 8}, .velRate = 14, .noise = 0.5f, .breakup = 0.6f, .noiseScale = 0.8f,
          .seed = 165, .churn = 3},
      {.shape = sphere({18, 20, 5}, 1.1f), .t0 = 2.8f, .t1 = 3.25f, .density = 7, .temperature = 6, .velocity = {-7, -7, 7}, .velRate = 14, .noise = 0.5f, .breakup = 0.6f, .noiseScale = 0.8f,
          .seed = 166, .churn = 3},
  };
  s.obstacles = {
      {.shape = box({22, 24, 15}, {11, 9, 30}), .collapseStart = 0.5f, .collapseDuration = 3.2f, .sink = 0.92f, .tilt = 7},
      {.shape = box({5, 34, 4.5f}, {9, 5, 9})},
      {.shape = box({14, 38, 5.5f}, {7, 5, 11})},
      {.shape = box({3, 16, 1.5f}, {4, 14, 3})},
  };
  s.particles = {
      {.type = Emit::Debris, .count = 350, .t = 0.7f, .center = {22, 24, 3}, .radius = 4, .speedMin = 2, .speedMax = 11, .up = 0.3f, .sizeMin = 0.08f, .sizeMax = 0.45f, .lifeMin = 2, .lifeMax = 6,
          .trails = 24, .trailDensity = 5, .trailRadius = 0.4f, .trailTime = 1},
      {.type = Emit::Debris, .count = 250, .t = 2, .center = {22, 24, 8}, .radius = 4, .speedMin = 1, .speedMax = 8, .up = 0.2f, .sizeMin = 0.1f, .sizeMax = 0.55f, .lifeMin = 2, .lifeMax = 6,
          .trails = 16, .trailDensity = 4, .trailRadius = 0.35f, .trailTime = 0.8f},
  };
  // 見た目
  Look l = dust();
  l.look = "AgX - Base Contrast", l.densityScale = 3.2f, l.albedo = vec3(0.96f, 0.85f, 0.71f), l.densityCut = 0.12f, l.bounces = 2, l.anisotropy = 0.25f, l.debrisColor = vec3(0.16f, 0.13f, 0.10f);
  s.visual.look = l;
  s.visual.sky  = {.zenith = {0.72f, 0.78f, 0.78f}, .horizon = {0.93f, 0.95f, 0.92f}, .strength = 1.6f, .clouds = 0.35f, .cloudColor = {0.94f, 0.95f, 0.95f}};
  s.visual.suns = {{.direction = {-0.7f, -0.35f, 0.6f}, .strength = 1.8f, .angle = 30.0f}};
  const vec3 white(0.50f, 0.52f, 0.45f), cream(0.50f, 0.46f, 0.34f), grey(0.27f, 0.30f, 0.29f), pink(0.42f, 0.33f, 0.28f);
  auto& p = s.visual.props;
  p.push_back({.shape = plane({0, 40, 0}, {900, 900}), .color = {0.14f, 0.065f, 0.038f}, .noise = 0.45f, .noiseScale = 2.5f});
  { // 解体される棟は obstacles[0] の値で沈んで傾く
    const Obstacle& o = s.obstacles[0];
    const vec3 c = o.shape.center, d = o.shape.size;
    p.push_back({.shape = box({c.x, c.y, d.z / 2}, d), .color = {0.56f, 0.55f, 0.44f}, .collapse = collapseOf(o)});
    for(int z = 0; z < int(d.z / 2.4f); z++) p.push_back({.shape = box({c.x, c.y - d.y / 2 - 0.05f, z * 2.4f + 1.2f}, {d.x * 0.9f, 0.1f, 0.9f}), .color = DARK, .collapse = collapseOf(o)});
  }
  struct Block {
    float x, y, w, d, h;
    vec3 c;
  };
  for(const Block& b : std::initializer_list<Block>{{-8, 38, 8, 5, 12, white},   {1, 32, 7, 4, 8, white},      {7, 46, 6, 5, 14, cream},     {13, 37, 6.5f, 4.5f, 9, cream}, {-3, 52, 9, 5, 17, grey},
                                                    {19, 54, 7, 5, 13, white},   {38, 44, 7, 5, 10, grey},     {41, 30, 6, 5, 7, white},     {-14, 24, 7, 6, 9, pink},      {34, 52, 5.5f, 5, 33, white},
                                                    {2.5f, 13, 5, 10, 4.2f, grey}, {-3, 8, 6, 7, 5, grey},     {6.5f, 2, 6, 5, 3.4f, grey},  {0, -2, 7, 6, 4.5f, grey}}) { // 周囲の集合住宅
    p.push_back({.shape = box({b.x, b.y, b.h / 2}, {b.w, b.d, b.h}), .color = b.c});
    for(int z = 0; z < int(b.h) - 1; z += 2) p.push_back({.shape = box({b.x, b.y - b.d / 2 - 0.03f, z + 0.9f}, {b.w * 0.85f, 0.05f, 0.6f}), .color = {0.1f, 0.12f, 0.12f}});
  }
  const vec3 far[] = {white, cream, grey, pink}; // 遠景の高層群
  int row = 0;
  for(float y : {70.0f, 90.0f, 120.0f}) {
    int i = 0;
    for(const vec3 q : scatter(22, {-4, 4}, {-6, 10.0f + row * 6}, 8 + row)) p.push_back({.shape = box({-110 + i++ * 11 + q.x, y, 7}, {6, 5, 14 + q.y}), .color = far[int(q.z * 3.99f)]});
    row++;
  }
  for(const vec3 q : scatter(350, {6, 40}, {-4, 32}, 9)) // 瓦礫
    p.push_back({.shape = box({q.x, q.y, 0.1f}, {0.2f + q.z, 0.3f + q.z * 0.5f, 0.2f + q.z * 0.3f}), .color = {0.22f, 0.14f, 0.09f}, .yaw = q.z * 3});
  trees(p, 60, {-25, 4}, {8, 44}, 2.5f, {0.055f, 0.105f, 0.035f});
  p.push_back({.shape = ellipsoid({20, 165, 0}, {200, 90, 60}), .color = {0.86f, 0.90f, 0.85f}, .haze = 0.008f}); // 大気の霞
  return s;
}

static Shot haboob() {
  Shot s{.name = "phoenix-haboob-duststorm"};
  s.domain = {84, 66.5f, 44};
  s.res = 192, s.fps = 30, s.duration = 7.5f, s.substeps = 1, s.timeScale = 1;
  s.camera = {.position = {42, -29.5f, 9}, .target = {42, 34.5f, 17}, .vfov = 36, .width = 960, .height = 540};
  s.cfg.burnRate = 0, s.cfg.coolingRate = 0, s.cfg.tempDiss = 0.3f, s.cfg.densDiss = 0.012f, s.cfg.densDissCore = 3, s.air.sootWeight = 0.02f, s.air.turbulence = 1, s.air.turbScale = 7, s.cfg.vorticityEps = 1.2f,
      s.air.buoyancy = 0.03f, s.air.wind = {0, -2.8f, 0}, s.air.windRate = 0.25f, s.cfg.spongeCells = 3;
  s.sources = {
      {.shape = ellipsoid({6, 60.7f, 13.2f}, {14, 7.2f, 24}), .t1 = 0.01f, .density = 0.65f, .velocity = {0, -3.22f, 0.3f}, .noise = 0.15f, .breakup = 0.08f, .noiseScale = 9, .seed = 151,
          .set = true},
      {.shape = ellipsoid({6, 62.5f, 10.8f}, {14, 4, 16.8f}), .density = 1.45f, .velocity = {0, -3.91f, 0.3f}, .velRate = 3, .noise = 0.18f, .breakup = 0.12f, .noiseScale = 10, .seed = 171,
          .churn = 0.2f, .flicker = 0.08f},
      {.shape = ellipsoid({17, 59.65f, 14.3f}, {14, 4.8f, 26}), .t1 = 0.01f, .density = 0.65f, .velocity = {0, -3.64f, 0.3f}, .noise = 0.15f, .breakup = 0.08f, .noiseScale = 9, .seed = 152,
          .set = true},
      {.shape = ellipsoid({17, 62.5f, 11.7f}, {14, 4, 18.2f}), .density = 1.45f, .velocity = {0, -4.42f, 0.3f}, .velRate = 3, .noise = 0.18f, .breakup = 0.12f, .noiseScale = 10, .seed = 172,
          .churn = 0.2f, .flicker = 0.08f},
      {.shape = ellipsoid({27, 60.7f, 13.475f}, {14, 6.6f, 24.5f}), .t1 = 0.01f, .density = 0.65f, .velocity = {0, -3.08f, 0.3f}, .noise = 0.15f, .breakup = 0.08f, .noiseScale = 9, .seed = 153,
          .set = true},
      {.shape = ellipsoid({27, 62.5f, 11.025f}, {14, 4, 17.15f}), .density = 1.45f, .velocity = {0, -3.74f, 0.3f}, .velRate = 3, .noise = 0.18f, .breakup = 0.12f, .noiseScale = 10, .seed = 173,
          .churn = 0.2f, .flicker = 0.08f},
      {.shape = ellipsoid({37, 60, 12.65f}, {14, 5.4f, 23}), .t1 = 0.01f, .density = 0.65f, .velocity = {0, -3.5f, 0.3f}, .noise = 0.15f, .breakup = 0.08f, .noiseScale = 9, .seed = 154, .set = true},
      {.shape = ellipsoid({37, 62.5f, 10.35f}, {14, 4, 16.1f}), .density = 1.45f, .velocity = {0, -4.25f, 0.3f}, .velRate = 3, .noise = 0.18f, .breakup = 0.12f, .noiseScale = 10, .seed = 174,
          .churn = 0.2f, .flicker = 0.08f},
      {.shape = ellipsoid({48, 61.05f, 11.55f}, {14, 7.2f, 21}), .t1 = 0.01f, .density = 0.65f, .velocity = {0, -2.94f, 0.3f}, .noise = 0.15f, .breakup = 0.08f, .noiseScale = 9, .seed = 155,
          .set = true},
      {.shape = ellipsoid({48, 62.5f, 9.45f}, {14, 4, 14.7f}), .density = 1, .velocity = {0, -3.57f, 0.3f}, .velRate = 3, .noise = 0.18f, .breakup = 0.12f, .noiseScale = 10, .seed = 175,
          .churn = 0.2f, .flicker = 0.08f},
      {.shape = ellipsoid({58, 60.35f, 10.45f}, {14, 4.8f, 19}), .t1 = 0.01f, .density = 0.65f, .velocity = {0, -3.36f, 0.3f}, .noise = 0.15f, .breakup = 0.08f, .noiseScale = 9, .seed = 156,
          .set = true},
      {.shape = ellipsoid({58, 62.5f, 8.55f}, {14, 4, 13.3f}), .density = 1, .velocity = {0, -4.08f, 0.3f}, .velRate = 3, .noise = 0.18f, .breakup = 0.12f, .noiseScale = 10, .seed = 176,
          .churn = 0.2f, .flicker = 0.08f},
      {.shape = ellipsoid({68, 61.4f, 9.075f}, {14, 6, 16.5f}), .t1 = 0.01f, .density = 0.65f, .velocity = {0, -3.01f, 0.3f}, .noise = 0.15f, .breakup = 0.08f, .noiseScale = 9, .seed = 157,
          .set = true},
      {.shape = ellipsoid({68, 62.5f, 7.425f}, {14, 4, 11.55f}), .density = 1, .velocity = {0, -3.655f, 0.3f}, .velRate = 3, .noise = 0.18f, .breakup = 0.12f, .noiseScale = 10, .seed = 177,
          .churn = 0.2f, .flicker = 0.08f},
      {.shape = ellipsoid({78, 60.7f, 8.25f}, {14, 5.4f, 15}), .t1 = 0.01f, .density = 0.65f, .velocity = {0, -3.36f, 0.3f}, .noise = 0.15f, .breakup = 0.08f, .noiseScale = 9, .seed = 158,
          .set = true},
      {.shape = ellipsoid({78, 62.5f, 6.75f}, {14, 4, 10.5f}), .density = 1, .velocity = {0, -4.08f, 0.3f}, .velRate = 3, .noise = 0.18f, .breakup = 0.12f, .noiseScale = 10, .seed = 178,
          .churn = 0.2f, .flicker = 0.08f},
      {.shape = ellipsoid({54, 53.5f, 3.5f}, {10.4f, 6.4f, 8}), .t1 = 0.01f, .density = 1.2f, .velocity = {0, -3, 0.5f}, .noise = 0.25f, .breakup = 0.2f, .noiseScale = 4, .seed = 195, .set = true},
      {.shape = ellipsoid({54, 55.5f, 2.1f}, {8, 3, 5.6f}), .t1 = 5, .density = 1.4f, .temperature = 4, .velocity = {0, -3.4f, 1.6f}, .velRate = 3, .noise = 0.4f, .breakup = 0.4f, .noiseScale = 3.5f,
          .seed = 198, .churn = 0.8f, .fadeOut = 1, .move = {0, -2.4f, 0}},
      {.shape = ellipsoid({62, 51.5f, 2.5f}, {7.8f, 4.8f, 6}), .t1 = 0.01f, .density = 1.2f, .velocity = {0, -3, 0.5f}, .noise = 0.25f, .breakup = 0.2f, .noiseScale = 4, .seed = 196, .set = true},
      {.shape = ellipsoid({62, 53.5f, 1.5f}, {6, 3, 4.2f}), .t1 = 5, .density = 1.4f, .temperature = 4, .velocity = {0, -3.4f, 1.6f}, .velRate = 3, .noise = 0.4f, .breakup = 0.4f, .noiseScale = 3.5f,
          .seed = 199, .churn = 0.8f, .fadeOut = 1, .move = {0, -2.4f, 0}},
      {.shape = ellipsoid({73, 54.5f, 2}, {6.5f, 4, 5}), .t1 = 0.01f, .density = 1.2f, .velocity = {0, -3, 0.5f}, .noise = 0.25f, .breakup = 0.2f, .noiseScale = 4, .seed = 197, .set = true},
      {.shape = ellipsoid({73, 56.5f, 1.2f}, {5, 3, 3.5f}), .t1 = 5, .density = 1.4f, .temperature = 4, .velocity = {0, -3.4f, 1.6f}, .velRate = 3, .noise = 0.4f, .breakup = 0.4f, .noiseScale = 3.5f,
          .seed = 200, .churn = 0.8f, .fadeOut = 1, .move = {0, -2.4f, 0}},
  };
  // 見た目
  Look l = dust();
  l.ramps = {{2, 3.0f, 17.0f, {0.82f, 0.55f, 0.38f}}}, l.densityScale = 0.085f, l.albedo = vec3(0.96f, 0.80f, 0.68f), l.anisotropy = 0.1f, l.stepScale = 2.0f, l.look = "AgX - High Contrast",
  l.exposure = -0.05f;
  s.visual.look = l;
  s.visual.sky  = {.altocumulus = true};
  s.visual.suns = {{.direction = {0.72f, -0.62f, 0.30f}, .strength = 6.5f, .color = {1.0f, 0.70f, 0.48f}, .angle = 2.0f}};
  const vec3 walls[] = {{0.012f, 0.006f, 0.004f}, {0.022f, 0.012f, 0.008f}, {0.006f, 0.005f, 0.005f}, {0.032f, 0.022f, 0.016f}};
  auto& p = s.visual.props;
  p.push_back({.shape = plane({42, 66.5f, 0}, {3000, 3000}), .color = {0.022f, 0.013f, 0.009f}, .noise = 0.4f, .noiseScale = 4.0f});
  const auto size = scatter(450, {0.8f, 2.2f}, {1.6f, 3.5f}, 51);
  int i = 0;
  for(const vec3 q : scatter(450, {-30, 114}, {-6, 96}, 5)) { // 市街
    const vec3 d = size[i++];
    p.push_back({.shape = box({q.x, q.y, d.x / 2}, {1.8f + 2.7f * q.z, d.y, d.x}), .color = walls[int(d.z * 3.99f)]});
  }
  trees(p, 400, {-30, 114}, {-10, 96}, 2.6f, {0.012f, 0.014f, 0.006f});
  p.push_back({.shape = box({-133, 146.5f, 35}, {254, 240, 70}), .color = {0.80f, 0.50f, 0.30f}, .haze = 0.012f}); // 遠景の霞
  p.push_back({.shape = box({50, 386.5f, 13}, {1300, 560, 26}), .color = {0.90f, 0.68f, 0.48f}, .haze = 0.004f});
  p.push_back({.shape = ellipsoid({52, 36.5f, 0}, {7, 2, 7.5f}), .color = walls[2]}); // 低い岩山
  for(const vec3 q : {vec3(34.5f, -3.5f, 6.6f), vec3(47.5f, 0.5f, 5.8f), vec3(49, -0.5f, 4.8f), vec3(31, 6.5f, 5.2f), vec3(56.5f, -1.5f, 5.4f), vec3(38.5f, -7.5f, 7.9f), vec3(40.6f, -6.5f, 7.2f)}) { // ヤシ
    p.push_back({.shape = rod({q.x, q.y, 0}, {q.x, q.y, q.z}, 0.1f), .color = {0.03f, 0.018f, 0.01f}});
    p.push_back({.shape = ellipsoid({q.x, q.y, q.z}, {1.4f, 1.4f, 0.45f}), .color = {0.012f, 0.016f, 0.006f}});
  }
  // 前線より先に漂う砂塵 (流体計算には含まれない描画上の演出)。時間とともに濃くする
  p.push_back({.shape = box({20, 34.5f, 24}, {110, 10, 48}), .color = {0.6f, 0.38f, 0.22f}, .hazeKeys = {{1.5f, 0.004f}, {7.5f, 0.03f}}});
  return s;
}

static Shot coolingTowers() {
  Shot s{.name = "rugeley-cooling-towers-dust"};
  s.domain = {60, 60, 45};
  s.res = 192, s.fps = 30, s.duration = 7.5f, s.substeps = 2, s.timeScale = 1;
  s.camera = {.position = {30, -40, 1.75f}, .target = {30, 30, 10.3f}, .vfov = 34, .width = 960, .height = 540};
  s.cfg.burnRate = 0, s.cfg.coolingRate = 0, s.cfg.tempDiss = 0.25f, s.cfg.densDiss = 0.07f, s.cfg.densDissCore = 3, s.air.sootWeight = 0.45f, s.air.turbulence = 4.5f, s.air.turbScale = 3, s.cfg.vorticityEps = 9,
      s.air.buoyancy = 0.033f, s.air.wind = {3, -0.3f, 0}, s.air.windRate = 0.25f;
  s.sources = {
      {.shape = ring({18.7f, 40, 1.3f}, {4.8f, 1.6f, 1.4f}), .t0 = 0.9f, .t1 = 4.1f, .density = 3.6f, .temperature = 2, .expansion = 0.8f, .velocity = {0.4f, -0.2f, 0.5f}, .radial = 9, .noise = 0.6f,
          .breakup = 0.8f, .noiseScale = 2.2f, .seed = 120, .churn = 0.8f, .fadeOut = 1},
      {.shape = cylinder({16.9f, 39.7f, 19.6f}, {1.7f, 1.7f, 1.6f}), .t0 = 0.85f, .t1 = 2.6f, .density = 4.2f, .temperature = 16, .velocity = {4.5f, -0.4f, 11}, .velRate = 6, .noise = 0.7f,
          .breakup = 0.85f, .noiseScale = 1.4f, .seed = 130, .churn = 2, .fadeIn = 0.2f, .fadeOut = 0.6f, .move = {0.6f, 0, -6}},
      {.shape = cylinder({20.4f, 40.5f, 19.6f}, {1.7f, 1.7f, 1.6f}), .t0 = 1.1f, .t1 = 2.725f, .density = 4.2f, .temperature = 16, .velocity = {3, -0.4f, 8.5f}, .velRate = 6, .noise = 0.7f,
          .breakup = 0.85f, .noiseScale = 1.4f, .seed = 140, .churn = 2, .fadeIn = 0.2f, .fadeOut = 0.6f, .move = {0.6f, 0, -6}},
      {.shape = cylinder({18.9f, 38.7f, 19.6f}, {1.7f, 1.7f, 1.6f}), .t0 = 1.35f, .t1 = 2.85f, .density = 4.2f, .temperature = 16, .velocity = {1.5f, -0.4f, 6}, .velRate = 6, .noise = 0.7f,
          .breakup = 0.85f, .noiseScale = 1.4f, .seed = 150, .churn = 2, .fadeIn = 0.2f, .fadeOut = 0.6f, .move = {0.6f, 0, -6}},
      {.shape = cylinder({18.7f, 40, 10.45f}, {3.4f, 3.4f, 2.5f}), .t0 = 2.1f, .t1 = 3.7f, .density = 2.8f, .temperature = 8, .velocity = {3, -1.5f, 2.5f}, .velRate = 4, .noise = 0.7f,
          .breakup = 0.85f, .noiseScale = 1.5f, .seed = 170, .churn = 1.6f, .fadeOut = 0.8f},
      {.shape = cylinder({18.7f, 40, 5}, {3.2f, 3.2f, 2.5f}), .t0 = 3.1f, .t1 = 4.9f, .density = 1.7f, .temperature = 16, .velocity = {2, -0.2f, 5}, .velRate = 3, .noise = 0.7f, .breakup = 0.85f,
          .noiseScale = 1.8f, .seed = 140, .churn = 1.2f, .fadeOut = 1},
      {.shape = box({18.7f, 35.5f, 0.9f}, {5.5f, 2.5f, 0.9f}), .t0 = 1.7f, .t1 = 3.5f, .density = 2.6f, .temperature = 1, .expansion = 0.4f, .velocity = {-3, -4.5f, 0.6f}, .velRate = 3,
          .noise = 0.7f, .breakup = 0.85f, .noiseScale = 1.8f, .seed = 180, .churn = 1.2f, .fadeIn = 0.3f, .fadeOut = 0.8f},
      {.shape = cylinder({18.7f, 40, 19.5f}, {3, 3, 0.9f}), .t0 = 0.05f, .t1 = 0.9f, .density = 1.1f, .temperature = 8, .velocity = {1, 0, 2.2f}, .velRate = 3, .noise = 0.7f, .breakup = 0.85f,
          .noiseScale = 1.2f, .seed = 185, .churn = 1.5f, .fadeOut = 0.3f},
      {.shape = cylinder({20.2f, 38, 5}, {1.6f, 1.6f, 1.6f}), .t0 = 3.6f, .t1 = 4.4f, .density = 13, .temperature = 20, .velocity = {7, -0.5f, 30}, .velRate = 12, .noise = 0.6f, .breakup = 0.8f,
          .noiseScale = 0.9f, .seed = 200, .churn = 2.5f, .fadeIn = 0.1f, .fadeOut = 0.3f},
      {.shape = cylinder({17.2f, 38, 5}, {1.6f, 1.6f, 1.6f}), .t0 = 3.9f, .t1 = 4.7f, .density = 13, .temperature = 20, .velocity = {4, -0.5f, 25}, .velRate = 12, .noise = 0.6f, .breakup = 0.8f,
          .noiseScale = 0.9f, .seed = 210, .churn = 2.5f, .fadeIn = 0.1f, .fadeOut = 0.3f},
      {.shape = ring({9, 50, 1.3f}, {4.8f, 1.6f, 1.4f}), .t0 = 1.5f, .t1 = 4.7f, .density = 3.6f, .temperature = 2, .expansion = 0.8f, .velocity = {0.4f, -0.2f, 0.5f}, .radial = 9, .noise = 0.6f,
          .breakup = 0.8f, .noiseScale = 2.2f, .seed = 121, .churn = 0.8f, .fadeOut = 1},
      {.shape = cylinder({7.2f, 49.7f, 19.6f}, {1.7f, 1.7f, 1.6f}), .t0 = 1.45f, .t1 = 3.2f, .density = 4.2f, .temperature = 16, .velocity = {4.5f, -0.4f, 11}, .velRate = 6, .noise = 0.7f,
          .breakup = 0.85f, .noiseScale = 1.4f, .seed = 131, .churn = 2, .fadeIn = 0.2f, .fadeOut = 0.6f, .move = {0.6f, 0, -6}},
      {.shape = cylinder({10.7f, 50.5f, 19.6f}, {1.7f, 1.7f, 1.6f}), .t0 = 1.7f, .t1 = 3.325f, .density = 4.2f, .temperature = 16, .velocity = {3, -0.4f, 8.5f}, .velRate = 6, .noise = 0.7f,
          .breakup = 0.85f, .noiseScale = 1.4f, .seed = 141, .churn = 2, .fadeIn = 0.2f, .fadeOut = 0.6f, .move = {0.6f, 0, -6}},
      {.shape = cylinder({9.2f, 48.7f, 19.6f}, {1.7f, 1.7f, 1.6f}), .t0 = 1.95f, .t1 = 3.45f, .density = 4.2f, .temperature = 16, .velocity = {1.5f, -0.4f, 6}, .velRate = 6, .noise = 0.7f,
          .breakup = 0.85f, .noiseScale = 1.4f, .seed = 151, .churn = 2, .fadeIn = 0.2f, .fadeOut = 0.6f, .move = {0.6f, 0, -6}},
      {.shape = cylinder({9, 50, 10.45f}, {3.4f, 3.4f, 2.5f}), .t0 = 2.7f, .t1 = 4.3f, .density = 2.8f, .temperature = 8, .velocity = {3, -1.5f, 2.5f}, .velRate = 4, .noise = 0.7f, .breakup = 0.85f,
          .noiseScale = 1.5f, .seed = 171, .churn = 1.6f, .fadeOut = 0.8f},
      {.shape = cylinder({9, 50, 5}, {3.2f, 3.2f, 2.5f}), .t0 = 3.7f, .t1 = 5.5f, .density = 1.7f, .temperature = 16, .velocity = {2, -0.2f, 5}, .velRate = 3, .noise = 0.7f, .breakup = 0.85f,
          .noiseScale = 1.8f, .seed = 141, .churn = 1.2f, .fadeOut = 1},
      {.shape = box({9, 45.5f, 0.9f}, {5.5f, 2.5f, 0.9f}), .t0 = 2.3f, .t1 = 4.1f, .density = 2.6f, .temperature = 1, .expansion = 0.4f, .velocity = {-2, -4.5f, 0.6f}, .velRate = 3, .noise = 0.7f,
          .breakup = 0.85f, .noiseScale = 1.8f, .seed = 181, .churn = 1.2f, .fadeIn = 0.3f, .fadeOut = 0.8f},
      {.shape = cylinder({9, 50, 19.5f}, {3, 3, 0.9f}), .t0 = 0.15f, .t1 = 1.5f, .density = 1.1f, .temperature = 8, .velocity = {1, 0, 2.2f}, .velRate = 3, .noise = 0.7f, .breakup = 0.85f,
          .noiseScale = 1.2f, .seed = 186, .churn = 1.5f, .fadeOut = 0.3f},
      {.shape = cylinder({10.5f, 48, 5}, {1.6f, 1.6f, 1.6f}), .t0 = 4.2f, .t1 = 5, .density = 13, .temperature = 20, .velocity = {7, -0.5f, 30}, .velRate = 12, .noise = 0.6f, .breakup = 0.8f,
          .noiseScale = 0.9f, .seed = 201, .churn = 2.5f, .fadeIn = 0.1f, .fadeOut = 0.3f},
      {.shape = cylinder({7.5f, 48, 5}, {1.6f, 1.6f, 1.6f}), .t0 = 4.5f, .t1 = 5.3f, .density = 13, .temperature = 20, .velocity = {4, -0.5f, 25}, .velRate = 12, .noise = 0.6f, .breakup = 0.8f,
          .noiseScale = 0.9f, .seed = 211, .churn = 2.5f, .fadeIn = 0.1f, .fadeOut = 0.3f},
      {.shape = ring({32, 50, 1.3f}, {4.8f, 1.6f, 1.4f}), .t0 = 2, .t1 = 5.2f, .density = 3.6f, .temperature = 2, .expansion = 0.8f, .velocity = {0.4f, -0.2f, 0.5f}, .radial = 9, .noise = 0.6f,
          .breakup = 0.8f, .noiseScale = 2.2f, .seed = 122, .churn = 0.8f, .fadeOut = 1},
      {.shape = cylinder({30.2f, 49.7f, 18.6f}, {1.7f, 1.7f, 1.6f}), .t0 = 1.95f, .t1 = 3.7f, .density = 4.2f, .temperature = 16, .velocity = {4.5f, -0.4f, 11}, .velRate = 6, .noise = 0.7f,
          .breakup = 0.85f, .noiseScale = 1.4f, .seed = 132, .churn = 2, .fadeIn = 0.2f, .fadeOut = 0.6f, .move = {0.6f, 0, -6}},
      {.shape = cylinder({33.7f, 50.5f, 18.6f}, {1.7f, 1.7f, 1.6f}), .t0 = 2.2f, .t1 = 3.825f, .density = 4.2f, .temperature = 16, .velocity = {3, -0.4f, 8.5f}, .velRate = 6, .noise = 0.7f,
          .breakup = 0.85f, .noiseScale = 1.4f, .seed = 142, .churn = 2, .fadeIn = 0.2f, .fadeOut = 0.6f, .move = {0.6f, 0, -6}},
      {.shape = cylinder({32.2f, 48.7f, 18.6f}, {1.7f, 1.7f, 1.6f}), .t0 = 2.45f, .t1 = 3.95f, .density = 4.2f, .temperature = 16, .velocity = {1.5f, -0.4f, 6}, .velRate = 6, .noise = 0.7f,
          .breakup = 0.85f, .noiseScale = 1.4f, .seed = 152, .churn = 2, .fadeIn = 0.2f, .fadeOut = 0.6f, .move = {0.6f, 0, -6}},
      {.shape = cylinder({32, 50, 9.9f}, {3.4f, 3.4f, 2.5f}), .t0 = 3.2f, .t1 = 4.8f, .density = 2.8f, .temperature = 8, .velocity = {3, -1.5f, 2.5f}, .velRate = 4, .noise = 0.7f, .breakup = 0.85f,
          .noiseScale = 1.5f, .seed = 172, .churn = 1.6f, .fadeOut = 0.8f},
      {.shape = cylinder({32, 50, 5}, {3.2f, 3.2f, 2.5f}), .t0 = 4.2f, .t1 = 6, .density = 1.7f, .temperature = 16, .velocity = {2, -0.2f, 5}, .velRate = 3, .noise = 0.7f, .breakup = 0.85f,
          .noiseScale = 1.8f, .seed = 142, .churn = 1.2f, .fadeOut = 1},
      {.shape = box({32, 45.5f, 0.9f}, {5.5f, 2.5f, 0.9f}), .t0 = 2.8f, .t1 = 4.6f, .density = 2.6f, .temperature = 1, .expansion = 0.4f, .velocity = {1, -4.5f, 0.6f}, .velRate = 3, .noise = 0.7f,
          .breakup = 0.85f, .noiseScale = 1.8f, .seed = 182, .churn = 1.2f, .fadeIn = 0.3f, .fadeOut = 0.8f},
      {.shape = cylinder({32, 50, 18.5f}, {3, 3, 0.9f}), .t0 = 0.25f, .t1 = 2, .density = 1.1f, .temperature = 8, .velocity = {1, 0, 2.2f}, .velRate = 3, .noise = 0.7f, .breakup = 0.85f,
          .noiseScale = 1.2f, .seed = 187, .churn = 1.5f, .fadeOut = 0.3f},
      {.shape = cylinder({33.5f, 48, 5}, {1.6f, 1.6f, 1.6f}), .t0 = 4.7f, .t1 = 5.5f, .density = 13, .temperature = 20, .velocity = {7, -0.5f, 30}, .velRate = 12, .noise = 0.6f, .breakup = 0.8f,
          .noiseScale = 0.9f, .seed = 202, .churn = 2.5f, .fadeIn = 0.1f, .fadeOut = 0.3f},
      {.shape = cylinder({30.5f, 48, 5}, {1.6f, 1.6f, 1.6f}), .t0 = 5, .t1 = 5.8f, .density = 13, .temperature = 20, .velocity = {4, -0.5f, 25}, .velRate = 12, .noise = 0.6f, .breakup = 0.8f,
          .noiseScale = 0.9f, .seed = 212, .churn = 2.5f, .fadeIn = 0.1f, .fadeOut = 0.3f},
      {.shape = ring({41.5f, 30, 1.3f}, {4.8f, 1.6f, 1.4f}), .t0 = 2.4f, .t1 = 5.6f, .density = 3.6f, .temperature = 2, .expansion = 0.8f, .velocity = {0.4f, -0.2f, 0.5f}, .radial = 9, .noise = 0.6f,
          .breakup = 0.8f, .noiseScale = 2.2f, .seed = 123, .churn = 0.8f, .fadeOut = 1},
      {.shape = cylinder({39.7f, 29.7f, 21.6f}, {1.7f, 1.7f, 1.6f}), .t0 = 2.35f, .t1 = 4.1f, .density = 4.2f, .temperature = 16, .velocity = {4.5f, -0.4f, 11}, .velRate = 6, .noise = 0.7f,
          .breakup = 0.85f, .noiseScale = 1.4f, .seed = 133, .churn = 2, .fadeIn = 0.2f, .fadeOut = 0.6f, .move = {0.6f, 0, -6}},
      {.shape = cylinder({43.2f, 30.5f, 21.6f}, {1.7f, 1.7f, 1.6f}), .t0 = 2.6f, .t1 = 4.225f, .density = 4.2f, .temperature = 16, .velocity = {3, -0.4f, 8.5f}, .velRate = 6, .noise = 0.7f,
          .breakup = 0.85f, .noiseScale = 1.4f, .seed = 143, .churn = 2, .fadeIn = 0.2f, .fadeOut = 0.6f, .move = {0.6f, 0, -6}},
      {.shape = cylinder({41.7f, 28.7f, 21.6f}, {1.7f, 1.7f, 1.6f}), .t0 = 2.85f, .t1 = 4.35f, .density = 4.2f, .temperature = 16, .velocity = {1.5f, -0.4f, 6}, .velRate = 6, .noise = 0.7f,
          .breakup = 0.85f, .noiseScale = 1.4f, .seed = 153, .churn = 2, .fadeIn = 0.2f, .fadeOut = 0.6f, .move = {0.6f, 0, -6}},
      {.shape = cylinder({41.5f, 30, 11.55f}, {3.4f, 3.4f, 2.5f}), .t0 = 3.6f, .t1 = 5.2f, .density = 2.8f, .temperature = 8, .velocity = {3, -1.5f, 2.5f}, .velRate = 4, .noise = 0.7f,
          .breakup = 0.85f, .noiseScale = 1.5f, .seed = 173, .churn = 1.6f, .fadeOut = 0.8f},
      {.shape = cylinder({41.5f, 30, 5}, {3.2f, 3.2f, 2.5f}), .t0 = 4.6f, .t1 = 6.4f, .density = 1.7f, .temperature = 16, .velocity = {2, -0.2f, 5}, .velRate = 3, .noise = 0.7f, .breakup = 0.85f,
          .noiseScale = 1.8f, .seed = 143, .churn = 1.2f, .fadeOut = 1},
      {.shape = box({41.5f, 25.5f, 0.9f}, {5.5f, 2.5f, 0.9f}), .t0 = 3.2f, .t1 = 5, .density = 2.6f, .temperature = 1, .expansion = 0.4f, .velocity = {3, -4.5f, 0.6f}, .velRate = 3, .noise = 0.7f,
          .breakup = 0.85f, .noiseScale = 1.8f, .seed = 183, .churn = 1.2f, .fadeIn = 0.3f, .fadeOut = 0.8f},
      {.shape = cylinder({41.5f, 30, 21.5f}, {3, 3, 0.9f}), .t0 = 0.35f, .t1 = 2.4f, .density = 1.1f, .temperature = 8, .velocity = {1, 0, 2.2f}, .velRate = 3, .noise = 0.7f, .breakup = 0.85f,
          .noiseScale = 1.2f, .seed = 188, .churn = 1.5f, .fadeOut = 0.3f},
      {.shape = cylinder({43, 28, 5}, {1.6f, 1.6f, 1.6f}), .t0 = 5.1f, .t1 = 5.9f, .density = 13, .temperature = 20, .velocity = {7, -0.5f, 30}, .velRate = 12, .noise = 0.6f, .breakup = 0.8f,
          .noiseScale = 0.9f, .seed = 203, .churn = 2.5f, .fadeIn = 0.1f, .fadeOut = 0.3f},
      {.shape = cylinder({40, 28, 5}, {1.6f, 1.6f, 1.6f}), .t0 = 5.4f, .t1 = 6.2f, .density = 13, .temperature = 20, .velocity = {4, -0.5f, 25}, .velRate = 12, .noise = 0.6f, .breakup = 0.8f,
          .noiseScale = 0.9f, .seed = 213, .churn = 2.5f, .fadeIn = 0.1f, .fadeOut = 0.3f},
  };
  s.obstacles = {
      {.shape = tower({18.7f, 40, 9.5f}, {12, 12, 19}), .collapseStart = 0.7f, .collapseDuration = 3, .sink = 0.85f, .tilt = -5},
      {.shape = tower({9, 50, 9.5f}, {12, 12, 19}), .collapseStart = 1.3f, .collapseDuration = 3, .sink = 0.85f, .tilt = 6},
      {.shape = tower({32, 50, 9}, {12, 12, 18}), .collapseStart = 1.8f, .collapseDuration = 3, .sink = 0.85f, .tilt = -5},
      {.shape = tower({41.5f, 30, 10.5f}, {12, 12, 21}), .collapseStart = 2.2f, .collapseDuration = 3, .sink = 0.85f, .tilt = 6},
  };
  s.particles = {
      {.type = Emit::Debris, .count = 140, .t = 1.2f, .center = {18.7f, 40, 6}, .radius = 3.5f, .speedMin = 1, .speedMax = 7, .up = 0.2f, .sizeMin = 0.12f, .sizeMax = 0.6f, .lifeMin = 1,
          .lifeMax = 3},
      {.type = Emit::Debris, .count = 60, .t = 1.3f, .center = {18.7f, 40, 14.25f}, .radius = 3, .speedMin = 3, .speedMax = 11, .up = 0.7f, .sizeMin = 0.08f, .sizeMax = 0.3f, .lifeMin = 1.5f,
          .lifeMax = 3.5f, .trails = 8, .trailDensity = 3.5f, .trailRadius = 0.45f, .trailTime = 1.2f},
      {.type = Emit::Debris, .count = 140, .t = 1.8f, .center = {9, 50, 6}, .radius = 3.5f, .speedMin = 1, .speedMax = 7, .up = 0.2f, .sizeMin = 0.12f, .sizeMax = 0.6f, .lifeMin = 1, .lifeMax = 3},
      {.type = Emit::Debris, .count = 60, .t = 1.9f, .center = {9, 50, 14.25f}, .radius = 3, .speedMin = 3, .speedMax = 11, .up = 0.7f, .sizeMin = 0.08f, .sizeMax = 0.3f, .lifeMin = 1.5f,
          .lifeMax = 3.5f, .trails = 8, .trailDensity = 3.5f, .trailRadius = 0.45f, .trailTime = 1.2f},
      {.type = Emit::Debris, .count = 140, .t = 2.3f, .center = {32, 50, 6}, .radius = 3.5f, .speedMin = 1, .speedMax = 7, .up = 0.2f, .sizeMin = 0.12f, .sizeMax = 0.6f, .lifeMin = 1, .lifeMax = 3},
      {.type = Emit::Debris, .count = 60, .t = 2.4f, .center = {32, 50, 13.5f}, .radius = 3, .speedMin = 3, .speedMax = 11, .up = 0.7f, .sizeMin = 0.08f, .sizeMax = 0.3f, .lifeMin = 1.5f,
          .lifeMax = 3.5f, .trails = 8, .trailDensity = 3.5f, .trailRadius = 0.45f, .trailTime = 1.2f},
      {.type = Emit::Debris, .count = 140, .t = 2.7f, .center = {41.5f, 30, 6}, .radius = 3.5f, .speedMin = 1, .speedMax = 7, .up = 0.2f, .sizeMin = 0.12f, .sizeMax = 0.6f, .lifeMin = 1,
          .lifeMax = 3},
      {.type = Emit::Debris, .count = 60, .t = 2.8f, .center = {41.5f, 30, 15.75f}, .radius = 3, .speedMin = 3, .speedMax = 11, .up = 0.7f, .sizeMin = 0.08f, .sizeMax = 0.3f, .lifeMin = 1.5f,
          .lifeMax = 3.5f, .trails = 8, .trailDensity = 3.5f, .trailRadius = 0.45f, .trailTime = 1.2f},
  };
  // 見た目
  Look l = dust();
  l.ramps = {{2, 4.0f, 13.0f, {0.72f, 0.68f, 0.66f}}}, l.densityScale = 1.15f, l.albedo = vec3(0.95f, 0.87f, 0.83f), l.densityCut = 0.06f, l.bounces = 4, l.debrisColor = vec3(0.18f, 0.15f, 0.13f);
  s.visual.look = l;
  s.visual.sky  = {.zenith = {0.78f, 0.82f, 0.90f}, .horizon = {0.98f, 0.99f, 1.0f}, .strength = 1.5f, .clouds = 0.7f, .cloudColor = {0.74f, 0.77f, 0.83f}, .cloudScale = 1.8f};
  s.visual.suns = {{.direction = {0.3f, -0.5f, 0.8f}, .strength = 1.0f, .angle = 40.0f}};
  auto& p = s.visual.props;
  p.push_back({.shape = plane({0, 60, 0}, {900, 900}), .color = {0.022f, 0.038f, 0.014f}, .rough = 0.85f, .noise = 0.55f, .noiseScale = 1.4f});
  p.push_back({.shape = box({41, -20, 0.02f}, {21, 56, 0.04f}), .color = {0.09f, 0.095f, 0.11f}, .rough = 0.08f}); // 濡れた道路
  for(const Obstacle& o : s.obstacles) { // 冷却塔は obstacles の値で沈んで傾く
    const float w = o.shape.size.x, h = o.shape.size.z;
    p.push_back({.shape = cylinder({o.shape.center.x, o.shape.center.y, h / 2}, {w, w, h}), .color = {0.23f, 0.165f, 0.14f}, .top = 0.62f, .collapse = collapseOf(o)});
  }
  const vec3 colors[] = {{0.008f, 0.015f, 0.05f}, {0.006f, 0.006f, 0.008f}, {0.06f, 0.008f, 0.012f}, {0.01f, 0.035f, 0.14f}, {0.012f, 0.07f, 0.08f}, {0.22f, 0.08f, 0.11f}, {0.16f, 0.17f, 0.2f}};
  int i = 0;
  for(const vec3 q : scatter(45, {20, 34}, {-32, -24}, 2)) { // 群衆
    const float h = 1.55f + 0.3f * q.z;
    p.push_back({.shape = cylinder({q.x, q.y, h * 0.25f}, {0.28f, 0.28f, h * 0.5f}), .color = DARK});
    p.push_back({.shape = cylinder({q.x, q.y, h * 0.66f}, {0.44f, 0.3f, h * 0.34f}), .color = colors[i++ % 7]});
    p.push_back({.shape = sphere({q.x, q.y, h * 0.92f}, 0.12f), .color = {0.33f, 0.18f, 0.12f}});
  }
  for(const vec3 q : scatter(260, {33, 62}, {-12, 14}, 6)) { // 右手の樹林
    const float h = (q.x - 30) * 0.35f * (0.6f + 0.5f * q.z);
    p.push_back({.shape = ellipsoid({q.x, q.y, h * 0.55f}, {1.3f, 1.3f, h * 0.55f}), .color = q.z < 0.5f ? vec3(0.055f, 0.10f, 0.038f) : vec3(0.034f, 0.066f, 0.034f)});
  }
  trees(p, 120, {-70, 28}, {62, 90}, 6, {0.055f, 0.10f, 0.038f});
  p.push_back({.shape = rod({15.6f, 0, 0}, {15.6f, 0, 9}, 0.09f), .color = {0.16f, 0.17f, 0.18f}, .metal = 0.8f}); // 街灯
  p.push_back({.shape = box({15.9f, 0, 9}, {0.75f, 0.25f, 0.16f}), .color = {0.16f, 0.17f, 0.18f}});
  return s;
}

// ── D: 爆発試験 ──────────────────────────────────────────────────
static Shot underwaterEruption() {
  Shot s{.name = "swordfish-underwater-eruption"};
  s.domain = {1300, 728, 560};
  s.res = 400, s.fps = 30, s.duration = 8, s.substeps = 4, s.timeScale = 1;
  s.camera = {.position = {650, -1172, 14}, .target = {650, 428, 116}, .vfov = 26.5f, .width = 800, .height = 600};
  s.lagrangian.parcelSubsteps = 1;
  s.lagrangian.parcels = {
      {.turbulence = 32, .turbScale = 55, .fade = 0.25f,
        .emitters = {
          {.type = detail::ParcelEmitter::Dome, .t = 0, .duration = 0.25f, .count = 3200000, .jets = 22000, .origin = {650, 368, 0}, .originSize = {480, 0, 0}, .radialPow = 0.68f, .falloff = 2,
              .profilePow = 1.7f, .speed = {16, 154}, .lump = 0.34f, .lumpSize = 60, .radialSpeed = 26, .jitter = 0.14f, .thickness = 0.085f, .along = 0.92f, .alongPow = 1, .blob = 7,
              .drag = 0.0056f, .life = {12, 18}, .weight = 1},
          {.type = detail::ParcelEmitter::Jet, .t = 0.25f, .duration = 0.6f, .count = 40000, .jets = 60, .origin = {650, 368, 40}, .originSize = {35, 35, 10}, .speed = {118, 148}, .jitter = 0.08f,
              .thickness = 0.02f, .along = 0.8f, .alongPow = 1, .blob = 2, .drag = 0.0058f, .life = {9, 14}, .weight = 0.7f, .dir = {0, 0, 1}, .spread = 0.12f},
          {.type = detail::ParcelEmitter::Ring, .t = 0.6f, .duration = 3, .count = 500000, .jets = 700, .origin = {650, 368, 1}, .originSize = {200, 200, 20}, .speed = {30, 120}, .thickness = 0.06f,
              .along = 0.9f, .blob = 8, .drag = 0.012f, .life = {10, 14}, .weight = 0.8f, .up = 0.14f},
        }},
  };
  // 見た目
  s.visual.look = {.exposure = 0.0f, .glare = 0.1f, .stepScale = 1.8f, .bounces = 6, .volumeBounces = 6, .view = "Standard"};
  s.visual.sky  = {.zenith = {0.14f, 0.23f, 0.40f}, .horizon = {0.36f, 0.50f, 0.62f}, .clouds = 0.65f, .cloudColor = {0.30f, 0.37f, 0.48f}, .cloudScale = 2.2f};
  s.visual.suns = {{.direction = {-0.25f, -0.8f, 0.55f}, .strength = 4.6f, .color = {0.95f, 0.98f, 1.0f}}};
  auto& p = s.visual.props;
  p.push_back({.shape = plane({0, 728, 0}, {60000, 60000}), .sea = true});
  for(const vec3 a : {vec3(575, -132, 95), vec3(735, -112, 50)}) { // 艦 (x, y, 長さ)。水柱の手前
    p.push_back({.shape = box({a.x, a.y, a.z * 0.03f}, {a.z, a.z * 0.11f, a.z * 0.06f}), .color = {0.015f, 0.02f, 0.03f}});
    p.push_back({.shape = box({a.x - a.z * 0.05f, a.y, a.z * 0.095f}, {a.z * 0.3f, a.z * 0.07f, a.z * 0.07f}), .color = {0.015f, 0.02f, 0.03f}});
  }
  for(const vec3 q : scatter(70, {590, 710}, {-1030, -900}, 6)) p.push_back({.shape = ellipsoid({q.x, q.y, 0}, {1 + 4 * q.z, 0.6f, 0.2f + 0.3f * q.z}), .color = {0.45f, 0.52f, 0.6f}}); // 白波
  s.visual.parcels = {{.densityScale = 0.2f, .anisotropy = 0.0f, .densityCut = 0.03f, .bounces = 10, .albedo = vec3(0.965f, 0.997f, 1.0f)}};
  return s;
}

static Shot buildingBlast() {
  Shot s{.name = "building-blast-debris"};
  s.domain = {22, 22, 17};
  s.res = 192, s.fps = 30, s.duration = 5, s.substeps = 2, s.timeScale = 0.4f;
  s.camera = {.position = {11, -5, 3.2f}, .target = {11, 12, 4.6f}, .vfov = 36, .width = 960, .height = 540};
  s.cfg.burnRate = 4, s.cfg.ignitionK = 250, s.cfg.heatK = 1900, s.cfg.maxTempK = 2000, s.cfg.sootYield = 1.1f, s.cfg.expansionRate = 0.4f, s.cfg.coolingRate = 0.55f, s.cfg.tempDiss = 0.15f, s.cfg.densDiss = 0.14f,
      s.cfg.densDissCore = 3, s.air.sootWeight = 0.5f, s.air.turbulence = 11, s.air.turbScale = 1.4f, s.cfg.vorticityEps = 8, s.air.buoyancy = 0.012f;
  s.sources = {
      {.shape = box({7, 13, 1.6f}, {1.1f, 0.5f, 1.3f}), .t1 = 0.14f, .fuel = 2, .temperature = 1500, .velocity = {0, -6, 0.5f}, .velRate = 10, .noise = 0.3f, .seed = 191},
      {.shape = box({15.2f, 12.7f, 1.8f}, {1.2f, 0.4f, 1.5f}), .t0 = 0.2f, .t1 = 0.42f, .fuel = 0.9f, .temperature = 1600, .velocity = {2, -9, 0.5f}, .velRate = 10, .noise = 0.4f, .breakup = 0.6f,
          .noiseScale = 0.6f, .seed = 193, .churn = 5},
      {.shape = box({9, 12, 0.9f}, {3.5f, 0.7f, 0.9f}), .t0 = 0.85f, .t1 = 1.3f, .fuel = 1.2f, .temperature = 1500, .velocity = {-1, -4, 1}, .velRate = 6, .noise = 0.6f, .breakup = 0.8f,
          .noiseScale = 0.8f, .seed = 196, .churn = 4},
      {.shape = ellipsoid({11, 11.5f, 2.5f}, {4.8f, 1.8f, 2.4f}), .t0 = 1.05f, .t1 = 1.5f, .fuel = 3.6f, .temperature = 1800, .expansion = 3.2f, .velocity = {0, -6, 3}, .radial = 8, .velRate = 5,
          .noise = 0.6f, .breakup = 0.6f, .noiseScale = 1.2f, .seed = 194, .churn = 4},
      {.shape = box({11, 11, 0.3f}, {6, 1.5f, 0.3f}), .t0 = 1.4f, .density = 0.3f, .fuel = 1.2f, .temperature = 900, .velocity = {0, 0, 2}, .noise = 0.4f, .breakup = 0.9f, .noiseScale = 0.6f,
          .seed = 195, .churn = 4},
      {.shape = box({2.6f, 9.4f, 0.2f}, {0.5f, 0.45f, 0.2f}), .t0 = 1.5f, .fuel = 0.9f, .temperature = 1300, .noise = 0.5f, .breakup = 0.9f, .noiseScale = 0.45f, .seed = 197, .churn = 5},
      {.shape = box({5.4f, 8.4f, 0.2f}, {0.65f, 0.45f, 0.2f}), .t0 = 1.54f, .fuel = 0.9f, .temperature = 1300, .noise = 0.5f, .breakup = 0.9f, .noiseScale = 0.45f, .seed = 198, .churn = 5},
      {.shape = box({8.2f, 9.8f, 0.2f}, {0.8f, 0.45f, 0.2f}), .t0 = 1.58f, .fuel = 0.9f, .temperature = 1300, .noise = 0.5f, .breakup = 0.9f, .noiseScale = 0.45f, .seed = 199, .churn = 5},
      {.shape = box({12.6f, 8.6f, 0.2f}, {0.5f, 0.45f, 0.2f}), .t0 = 1.62f, .fuel = 0.9f, .temperature = 1300, .noise = 0.5f, .breakup = 0.9f, .noiseScale = 0.45f, .seed = 200, .churn = 5},
      {.shape = box({15.6f, 9.6f, 0.2f}, {0.65f, 0.45f, 0.2f}), .t0 = 1.66f, .fuel = 0.9f, .temperature = 1300, .noise = 0.5f, .breakup = 0.9f, .noiseScale = 0.45f, .seed = 201, .churn = 5},
      {.shape = box({18.4f, 8.8f, 0.2f}, {0.8f, 0.45f, 0.2f}), .t0 = 1.7f, .fuel = 0.9f, .temperature = 1300, .noise = 0.5f, .breakup = 0.9f, .noiseScale = 0.45f, .seed = 202, .churn = 5},
  };
  s.obstacles = {
      {.shape = box({11, 16.5f, 5}, {13, 6, 10})},
      {.shape = box({11, 17, 11.5f}, {8, 4, 3})},
      {.shape = box({5.5f, 12.7f, 2}, {0.5f, 1.8f, 4})},
      {.shape = box({8.5f, 12.7f, 2}, {0.5f, 1.8f, 4})},
      {.shape = box({13.5f, 12.7f, 2}, {0.5f, 1.8f, 4})},
      {.shape = box({16.8f, 12.7f, 2}, {0.5f, 1.8f, 4})},
  };
  s.particles = {
      {.type = Emit::Debris, .count = 250, .t = 0.33f, .center = {11, 12, 1.8f}, .radius = 1.8f, .speedMin = 4, .speedMax = 20, .dir = {0, -1, 0.35f}, .spread = 0.8f, .sizeMin = 0.03f,
          .sizeMax = 0.12f, .lifeMin = 1, .lifeMax = 3},
      {.type = Emit::Spark, .count = 700, .t = 2.3f, .center = {8, 10, 0.6f}, .radius = 5, .speedMin = 0.5f, .speedMax = 5, .up = 0.5f, .drag = 1.2f, .sizeMin = 0.025f, .sizeMax = 0.07f,
          .lifeMin = 1, .lifeMax = 2.7f},
      {.type = Emit::Spark, .count = 900, .t = 1.15f, .center = {11, 11.5f, 2}, .radius = 2.5f, .speedMin = 5, .speedMax = 22, .up = 0.4f, .sizeMin = 0.02f, .sizeMax = 0.05f, .lifeMin = 0.4f,
          .lifeMax = 1.6f},
  };
  s.lagrangian.parcelRes = 176;
  s.lagrangian.parcelSubsteps = 2;
  s.lagrangian.bodyBreak = 6;
  s.lagrangian.bodyCollisions = true;
  s.lagrangian.parcels = {
      {.turbulence = 1.2f, .turbScale = 0.7f, .gravity = 6, .fade = 0.5f,
        .emitters = {
          {.type = detail::ParcelEmitter::Jet, .t = 0.3f, .duration = 0.45f, .count = 200000, .jets = 35, .origin = {6.6f, 12.4f, 2.2f}, .originSize = {0.6f, 0.3f, 0.6f}, .speed = {12, 36},
              .jitter = 0.2f, .thickness = 0.07f, .along = 0.9f, .alongPow = 1, .blob = 0.35f, .drag = 0.16f, .life = {1.6f, 3}, .weight = 1.2f, .dir = {-0.75f, -0.35f, 0.8f}, .spread = 0.22f},
          {.type = detail::ParcelEmitter::Jet, .t = 0.36f, .duration = 0.45f, .count = 200000, .jets = 40, .origin = {11.6f, 12.3f, 2.6f}, .originSize = {0.6f, 0.3f, 0.6f}, .speed = {12, 36},
              .jitter = 0.2f, .thickness = 0.07f, .along = 0.9f, .alongPow = 1, .blob = 0.35f, .drag = 0.16f, .life = {1.6f, 3}, .weight = 1.2f, .dir = {0.65f, -0.45f, 0.85f}, .spread = 0.2f},
          {.type = detail::ParcelEmitter::Jet, .t = 0.45f, .duration = 0.6f, .count = 50000, .jets = 60, .origin = {7.5f, 12.2f, 1}, .originSize = {0.6f, 0.3f, 0.6f}, .speed = {5, 16}, .jitter = 0.2f,
              .thickness = 0.05f, .along = 0.9f, .alongPow = 1, .blob = 0.25f, .drag = 0.16f, .life = {1.6f, 3}, .weight = 0.8f, .dir = {-0.2f, -1, 0.2f}, .spread = 0.6f},
          {.type = detail::ParcelEmitter::Jet, .t = 0.5f, .duration = 0.6f, .count = 40000, .jets = 60, .origin = {13, 12.2f, 1}, .originSize = {0.6f, 0.3f, 0.6f}, .speed = {5, 16}, .jitter = 0.2f,
              .thickness = 0.05f, .along = 0.9f, .alongPow = 1, .blob = 0.25f, .drag = 0.16f, .life = {1.6f, 3}, .weight = 0.8f, .dir = {0.15f, -1, 0.25f}, .spread = 0.6f},
        }},
      {.turbulence = 2.2f, .turbScale = 0.45f, .gravity = -0.6f, .fade = 0.5f,
        .emitters = {
          {.type = detail::ParcelEmitter::Jet, .t = 0.45f, .duration = 0.7f, .count = 300000, .jets = 110, .origin = {16.3f, 11, 0.8f}, .originSize = {0.9f, 0.4f, 0.5f}, .speed = {2, 26},
              .jitter = 0.3f, .thickness = 0.13f, .along = 0.1f, .alongPow = 1, .blob = 0.55f, .drag = 0.3f, .life = {2, 3.5f}, .weight = 2.4f, .dir = {-0.06f, -0.22f, 1}, .spread = 0.2f},
          {.type = detail::ParcelEmitter::Jet, .t = 0.4f, .duration = 0.6f, .count = 30000, .jets = 40, .origin = {6, 12.2f, 1.2f}, .originSize = {0.6f, 0.3f, 0.6f}, .speed = {3, 10}, .jitter = 0.2f,
              .thickness = 0.05f, .along = 0.9f, .alongPow = 1, .blob = 0.25f, .drag = 0.4f, .life = {1.6f, 3}, .weight = 0.6f, .dir = {-0.3f, -0.8f, 0.5f}, .spread = 0.5f},
        }},
  };
  s.lagrangian.bodies = {
      {.center = {6, 11.92857f, 1.72f}, .size = {0.14f, 0.08f, 3.4f}, .rho = 550, .release = 0.2479886f, .kind = 0, .velocity = {2.545264f, -6.047048f, 2.39695f}, .spread = 0.3f, .spin = 5,
          .rotation = {0, 22, 0}},
      {.center = {7.3f, 12.0892f, 1.62f}, .size = {0.14f, 0.08f, 3.2f}, .rho = 550, .release = 0.2455954f, .kind = 0, .velocity = {0.779296f, -3.564741f, 3.378931f}, .spread = 0.3f, .spin = 5,
          .split = {1, 1, 2}, .rotation = {0, -8, 0}},
      {.center = {9.4f, 12.1456f, 1.82f}, .size = {0.14f, 0.08f, 3.6f}, .rho = 550, .release = 0.2604822f, .kind = 0, .velocity = {1.160631f, -8.893161f, 1.125641f}, .spread = 0.3f, .spin = 5,
          .rotation = {0, -17, 0}},
      {.center = {12.6f, 11.80765f, 1.67f}, .size = {0.14f, 0.08f, 3.3f}, .rho = 550, .release = 0.2507781f, .kind = 0, .velocity = {-2.055035f, -6.170288f, 1.045002f}, .spread = 0.3f, .spin = 5,
          .split = {1, 1, 2}, .rotation = {0, 19, 0}},
      {.center = {14.9f, 12.08587f, 1.52f}, .size = {0.14f, 0.08f, 3}, .rho = 550, .release = 0.2320972f, .kind = 0, .velocity = {-2.819504f, -5.643187f, 2.391803f}, .spread = 0.3f, .spin = 5,
          .rotation = {0, -10, 0}},
      {.center = {16, 11.88853f, 1.42f}, .size = {0.14f, 0.08f, 2.8f}, .rho = 550, .release = 0.2520146f, .kind = 0, .velocity = {-0.001361f, -5.743979f, 2.987349f}, .spread = 0.3f, .spin = 5,
          .split = {1, 1, 2}, .rotation = {0, 7, 0}},
      {.center = {5.2f, 11.60141f, 1.52f}, .size = {0.14f, 0.08f, 3}, .rho = 550, .release = 0.2697846f, .kind = 0, .velocity = {2.041293f, -4.891663f, 3.123429f}, .spread = 0.3f, .spin = 5,
          .split = {1, 1, 2}, .rotation = {0, -4, 0}},
      {.center = {10.3f, 12.02658f, 1.57f}, .size = {0.14f, 0.08f, 3.1f}, .rho = 550, .release = 0.2235112f, .kind = 0, .velocity = {1.597727f, -8.079502f, 2.201199f}, .spread = 0.3f, .spin = 5,
          .split = {1, 1, 2}, .rotation = {0, 6, 0}},
      {.center = {13.9f, 11.62518f, 1.62f}, .size = {0.14f, 0.08f, 3.2f}, .rho = 550, .release = 0.2623655f, .kind = 0, .velocity = {-2.99673f, -8.461632f, 1.629152f}, .spread = 0.3f, .spin = 5,
          .split = {1, 1, 2}, .rotation = {0, -3, 0}},
      {.center = {9.4f, 12.65f, 1.6f}, .size = {1.2f, 0.1f, 3.1f}, .rho = 250, .release = 0.3f, .kind = 1, .velocity = {-2, -6, 1.5f}, .spread = 0.05f, .spin = 0.6f},
      {.center = {12.2f, 12.65f, 1.6f}, .size = {1.2f, 0.1f, 3.1f}, .rho = 250, .release = 0.34f, .kind = 1, .velocity = {0.5f, -3.2f, 0.5f}, .spread = 0.05f, .spin = 0.6f},
      {.center = {14.4f, 12.65f, 1.6f}, .size = {1.2f, 0.1f, 3.1f}, .rho = 250, .release = 0.42f, .kind = 1, .velocity = {1.5f, -4, 1}, .spread = 0.05f, .spin = 0.6f},
      {.count = 70, .center = {7, 12.4f, 1.8f}, .region = {2.4f, 0.4f, 2.6f}, .size = {0.1f, 0.05f, 0.8f}, .sizeMax = glm::vec3{0.18f, 0.09f, 2.6f}, .rho = 500, .release = 0.26f,
          .releaseSpread = 0.3f, .kind = 0, .velocity = {-4, -9, 5}, .spread = 0.45f, .spin = 9, .randomRotation = true, .hidden = true},
      {.count = 80, .center = {11.4f, 12.4f, 2}, .region = {2.8f, 0.4f, 2.8f}, .size = {0.1f, 0.05f, 0.6f}, .sizeMax = glm::vec3{0.18f, 0.09f, 2.4f}, .rho = 500, .release = 0.34f,
          .releaseSpread = 0.3f, .kind = 0, .velocity = {2, -9, 7}, .spread = 0.45f, .spin = 9, .randomRotation = true, .hidden = true},
      {.count = 90, .center = {11, 11.8f, 1.6f}, .region = {9, 0.8f, 2.5f}, .size = {0.08f, 0.06f, 0.5f}, .sizeMax = glm::vec3{0.14f, 0.1f, 2}, .blastCenter = glm::vec3{11, 14, 0.8f}, .rho = 500,
          .release = 1.12f, .releaseSpread = 0.25f, .kind = 2, .velocity = {0, -6, 4}, .spread = 0.45f, .spin = 10, .blast = 2600, .randomRotation = true, .hidden = true},
      {.count = 260, .center = {11, 12.4f, 2.2f}, .region = {9, 0.3f, 3.5f}, .size = {0.05f, 0.04f, 0.05f}, .sizeMax = glm::vec3{0.28f, 0.16f, 0.22f}, .rho = 2200, .release = 0.3f,
          .releaseSpread = 0.2f, .kind = 3, .velocity = {0, -10, 5}, .spread = 0.55f, .spin = 10, .randomRotation = true, .hidden = true},
  };
  // 見た目
  s.visual.look = {.densityScale = 4.0f, .emission = 14.0f, .flameEmission = 2.2f, .tempBias = 850.0f, .glare = 0.3f, .stepScale = 1.8f, .bounces = 2, .albedo = vec3(0.33f, 0.31f, 0.28f), .view = "Standard"};
  s.visual.sky  = {.zenith = {0.24f, 0.27f, 0.27f}, .horizon = {0.50f, 0.52f, 0.50f}, .clouds = 0.55f, .cloudColor = {0.30f, 0.32f, 0.33f}, .cloudScale = 1.6f};
  s.visual.suns = {{.direction = {0.45f, -0.65f, 0.6f}, .strength = 1.8f, .color = {0.95f, 0.96f, 1.0f}, .angle = 20.0f}};
  const vec3 conc(0.145f, 0.14f, 0.10f);
  auto& p = s.visual.props;
  p.push_back({.shape = plane({0, 0, 0}, {4000, 4000}), .color = {0.17f, 0.11f, 0.065f}, .noise = 0.4f, .noiseScale = 3.0f});
  // 建物: 本体・下屋・柱・窓
  p.push_back({.shape = box({11, 16.2f, 8.25f}, {12.8f, 5.6f, 8.7f}), .color = conc});
  p.push_back({.shape = box({11, 17, 2}, {12.8f, 4.4f, 4}), .color = DARK});
  p.push_back({.shape = box({11, 13, 4.2f}, {12.6f, 1.7f, 0.55f}), .color = conc});
  for(const auto& [c, d] : std::initializer_list<std::pair<vec2, vec3>>{{{3.0f, 15}, {3.4f, 3.6f, 5.8f}}, {{0.3f, 14}, {2.2f, 2.0f, 3.2f}}, {{18.5f, 14}, {2.0f, 2.6f, 4.4f}}})
    p.push_back({.shape = box(vec3(c, d.z / 2), d), .color = conc});
  for(float x : {5.5f, 8.5f, 13.5f, 16.8f}) p.push_back({.shape = box({x, 12.7f, 2}, {0.5f, 1.8f, 4}), .color = conc});
  for(float x : {13.6f, 14.4f})
    for(float z : {6.2f, 7.4f, 8.6f}) p.push_back({.shape = box({x, 13.38f, z}, {0.55f, 0.02f, 0.8f}), .color = {0.22f, 0.23f, 0.2f}});
  p.push_back({.shape = rod({5.2f, 15.5f, 12.6f}, {3.6f, 15.5f, 17}, 0.09f), .color = DARK});
  p.push_back({.shape = cylinder({20.3f, 9, 0.85f}, {0.4f, 0.4f, 1.7f}), .color = {0.55f, 0.57f, 0.55f}}); // 人
  for(const vec3 q : scatter(150, {1, 21}, {4, 12}, 2)) p.push_back({.shape = sphere({q.x, q.y, 0}, 0.03f + 0.11f * q.z), .color = {0.16f, 0.14f, 0.11f}});
  trees(p, 70, {-45, 75}, {44, 60}, 4.5f, {0.028f, 0.05f, 0.016f});
  s.visual.shake       = {{0.1f, 0.006f, 5.0f, 40.0f}, {1.2f, 0.01f, 3.0f, 23.0f}};
  s.visual.exposureAdd = {{1.12f, 0.0f}, {1.32f, 1.3f}, {1.47f, 1.3f}, {2.0f, 0.0f}}; // 火球がカメラを覆う瞬間の露出オーバー
  s.visual.lights      = {{.position = {7.0f, 13.4f, 1.6f}, .color = {1.0f, 0.5f, 0.15f}, .radius = 0.4f, .energy = {{0, 900}, {0.3f, 0}}},
                          {.position = {11, 10, 3}, .color = {1.0f, 0.42f, 0.1f}, .radius = 2.0f, .energy = {{1.05f, 0}, {1.25f, 9000}, {1.5f, 9000}, {3.5f, 800}}}};
  s.visual.bodyColors  = {{0.17f, 0.105f, 0.052f}, {0.035f, 0.13f, 0.13f}, {0.05f, 0.028f, 0.015f}, {0.13f, 0.12f, 0.095f}};
  s.visual.parcels     = {{.densityScale = 2.6f, .anisotropy = 0.25f, .densityCut = 0.02f, .bounces = 2, .albedo = vec3(0.30f, 0.29f, 0.255f)},
                          {.densityScale = 3.0f, .anisotropy = 0.2f, .densityCut = 0.02f, .bounces = 4, .albedo = vec3(0.85f, 0.85f, 0.83f)}};
  return s;
}

static const std::pair<const char*, Shot (*)()> SHOTS[] = {
    {"ground_explosion_refloop", groundExplosion},     {"moab-dust-ring", moabDustRing},
    {"castle-bravo-mushroom", castleBravo},            {"bam-castor-bleve", bamCastor},
    {"slowmo-petrol-fireball", slowmoPetrol},          {"arff-fuel-fire-iwakuni", arffFuelFire},
    {"ul-fsri-room-flashover", roomFlashover},         {"usfs-prescribed-burn-line", prescribedBurn},
    {"hna-building-implosion-dust", buildingImplosion}, {"phoenix-haboob-duststorm", haboob},
    {"rugeley-cooling-towers-dust", coolingTowers},    {"swordfish-underwater-eruption", underwaterEruption},
    {"building-blast-debris", buildingBlast},
};

constexpr uint32_t SEED = 7; // 液滴・破片・粒子の乱数

/// --set key=value
static void setValue(Shot& s, const std::string& key, float v) {
  static const std::pair<const char*, float PyroConfig::*> CONFIG[] = {{"burn_rate", &PyroConfig::burnRate}, {"ignition_k", &PyroConfig::ignitionK}, {"heat_k", &PyroConfig::heatK}, {"max_temp_k", &PyroConfig::maxTempK}, {"soot_yield", &PyroConfig::sootYield}, {"expansion", &PyroConfig::expansionRate}, {"flame_gain", &PyroConfig::flameGain}, {"flame_decay", &PyroConfig::flameDecay}, {"mixing", &PyroConfig::mixing}, {"cooling", &PyroConfig::coolingRate}, {"cooling_soot", &PyroConfig::coolingSoot}, {"temp_diss", &PyroConfig::tempDiss}, {"dens_diss", &PyroConfig::densDiss}, {"dens_diss_core", &PyroConfig::densDissCore}, {"fuel_diss", &PyroConfig::fuelDiss}, {"sponge_rate", &PyroConfig::spongeRate}, {"strat_lapse", &PyroConfig::stratLapse}, {"strat_height", &PyroConfig::stratHeight}, {"upres_turb", &PyroConfig::upresTurb}, {"upres_rate", &PyroConfig::upresRate}, {"upres_shell", &PyroConfig::upresShell}, {"rad_opacity", &PyroConfig::radOpacity}, {"rad_length", &PyroConfig::radLength}, {"confinement_max", &PyroConfig::confinementMax}, {"max_speed", &PyroConfig::maxSpeed}, {"vorticity", &PyroConfig::vorticityEps}};
  static const std::pair<const char*, float Air::*> AIR[] = {{"buoyancy", &Air::buoyancy}, {"buoyancy_sat_k", &Air::buoyancySat}, {"soot_weight", &Air::sootWeight}, {"turbulence", &Air::turbulence}, {"turb_scale", &Air::turbScale}, {"turb_evolve", &Air::turbEvolve}, {"wind_rate", &Air::windRate}, {"wind_shear", &Air::windShear}, {"swirl", &Air::swirl}, {"swirl_radius", &Air::swirlRadius}, {"swirl_height", &Air::swirlHeight}, {"swirl_inflow", &Air::swirlInflow}, {"swirl_updraft", &Air::swirlUpdraft}, {"swirl_rate", &Air::swirlRate}, {"lift", &Air::lift}, {"lift_height", &Air::liftHeight}, {"lift_max_vel", &Air::liftMaxVel}};
  for(const auto& [name, field] : CONFIG)
    if(key == name) {
      s.cfg.*field = v;
      return;
    }
  for(const auto& [name, field] : AIR)
    if(key == name) {
      s.air.*field = v;
      return;
    }
  if(key == "duration") s.duration = v;
  else if(key == "fps") s.fps = int(v);
  else if(key == "time_scale") s.timeScale = v;
  else if(key == "substeps") s.substeps = int(v);
  else if(key == "sponge_cells") s.cfg.spongeCells = int(v);
  else if(key == "mg_cycles") s.cfg.mgCycles = int(v);
  else if(key == "upres") s.cfg.upres = int(v);
  else if(key == "upres_every") s.upresEvery = int(v);
  else if(key == "maccormack") s.cfg.macCormack = v != 0.0f;
  else if(key == "multigrid") s.cfg.multigrid = v != 0.0f;
  else throw std::runtime_error("--set: 未知の項目 " + key);
}

struct Args : public argparse::Args {
  std::string& shot      = kwarg("shot", "shot の名前 (--list で一覧)").set_default(std::string(""));
  bool& list             = flag("list", "shot の一覧を表示する");
  std::string& out       = kwarg("out", "出力ディレクトリ (既定 out/pyro/<shot>)").set_default(std::string(""));
  int& res               = kwarg("res", "最長軸のセル数 (0 = shot の値)").set_default(0);
  float& res_scale       = kwarg("res-scale", "shot の解像度に掛ける係数").set_default(1.0f);
  int& frames            = kwarg("frames", "出力フレーム数 (0 = shot の duration*fps)").set_default(0);
  int& substeps          = kwarg("substeps", "1 出力フレームあたりのステップ数 (0 = shot の値)").set_default(0);
  int& output_every      = kwarg("output-every", "何フレームごとに書き出すか").set_default(1);
  std::string& set       = kwarg("set", "shot の値の上書き 'key=value,...' (PyroConfig と力の項目 (snake_case)、vorticity、duration/fps/time_scale/substeps)").set_default(std::string(""));
  bool& no_maccormack    = flag("no-maccormack", "移流をセミラグランジュにする");
  bool& no_multigrid     = flag("no-multigrid", "圧力解法を Red-Black GS にする");
  int& pressure_iters    = kwarg("pressure-iters", "--no-multigrid のときの sweep 回数").set_default(40);
  bool& no_turbulence    = flag("no-turbulence", "curl noise 乱流を切る");
  bool& no_vorticity     = flag("no-vorticity", "渦度閉じ込めを切る");
  bool& no_particles     = flag("no-particles", "破片・火花・水しぶきを切る");
  bool& no_output        = flag("no-output", "体積を書き出さない (速度計測用)");
  bool& no_parcels       = flag("no-parcels", "液滴・土砂の塊 (shot の parcels) を切る");
  bool& no_bodies        = flag("no-bodies", "剛体の破片 (shot の bodies) を切る");
  bool& no_body_collide  = flag("no-body-collisions", "剛体の破片どうしの衝突 (shot の body_collisions) を切る");
  bool& no_body_break    = flag("no-body-break", "剛体の破片が折れる処理 (shot の body_break) を切る");
  bool& no_upres         = flag("no-upres", "2 倍解像度のスカラー (physics の upres) を切る");
  bool& velocity         = flag("velocity", "速度も書き出す (モーションブラー用)");
  bool& report_residual  = flag("report-residual", "最後に圧力ポアソン残差と発散の RMS を表示する");
};

// ── 時間変化する Emitter ───────────────────────────────────────────
// size の意味は Shape の説明を参照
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

static TimedSource timedSource(const Source& j) {
  TimedSource s;
  switch(j.shape.kind) {
  case Kind::Box: s.emitter = std::make_shared<AABBEmitter>(); break;
  case Kind::Cylinder: s.emitter = std::make_shared<EllipseEmitter>(); break;
  case Kind::Ring: s.emitter = std::make_shared<RingEmitter>(); break;
  case Kind::Ellipsoid: s.emitter = std::make_shared<EllipsoidEmitter>(); break;
  case Kind::Sphere: s.emitter = std::make_shared<SphereEmitter>(); break;
  default: throw std::runtime_error("source にできない形状");
  }
  Emitter& e       = *s.emitter;
  e.step_count     = 0; // 放出期間は t0 / t1 で決める
  e.setValue       = j.set;
  e.temperature    = j.temperature;
  e.inflowVelocity = j.velocity;
  e.radialSpeed    = j.radial;
  e.velRate        = j.velRate >= 0.0f ? j.velRate : (j.velocity != glm::vec3(0.0f) || j.radial != 0.0f ? 6.0f : 0.0f);
  e.noise = j.noise, e.breakup = j.breakup, e.noiseScale = j.noiseScale;
  s.center = j.shape.center, s.size = j.shape.size;
  s.density = j.density, s.fuel = j.fuel, s.expansion = j.expansion, s.seed = j.seed;
  s.t0 = j.t0, s.t1 = j.t1, s.fadeIn = j.fadeIn, s.fadeOut = j.fadeOut;
  s.move = j.move, s.grow = j.grow, s.growDecay = j.growDecay, s.churn = j.churn, s.flicker = j.flicker;
  return s;
}

// ── 障害物 ──────────────────────────────────────────────────────
static float boxSdf(glm::vec3 p, glm::vec3 c, glm::vec3 h) {
  const glm::vec3 d = glm::abs(p - c) - h;
  return glm::length(glm::max(d, glm::vec3(0.0f))) + std::min(std::max(d.x, std::max(d.y, d.z)), 0.0f);
}

static float obstacleSdf(const Obstacle& o, glm::vec3 p, float t, float cell) {
  glm::vec3 c = o.shape.center, h = o.shape.kind == Kind::Sphere ? o.shape.size : o.shape.size * 0.5f;
  if(o.collapseStart >= 0.0f && t > o.collapseStart) {
    float u = std::clamp((t - o.collapseStart) / o.collapseDuration, 0.0f, 1.0f);
    u *= u; // 重力落下に近い加速
    const float bottom = c.z - h.z;
    h.z *= 1.0f - o.sink * u;
    c.z = bottom + h.z;
  }
  if(o.shape.kind == Kind::Cylinder || o.shape.kind == Kind::Tower) {
    const glm::vec2 d(p.x - c.x, p.y - c.y);
    float radius = h.x;
    if(o.shape.kind == Kind::Tower) { // 冷却塔: 腰がくびれた回転面
      const float u = std::clamp((p.z - (c.z - h.z)) / (2.0f * h.z), 0.0f, 1.0f);
      radius        = h.x * (0.60f + 0.40f * std::pow(std::abs(u - 0.75f) / 0.75f, 2.0f));
    }
    const glm::vec2 q(glm::length(d) - radius, std::abs(p.z - c.z) - h.z);
    return glm::length(glm::max(q, glm::vec2(0.0f))) + std::min(std::max(q.x, q.y), 0.0f);
  }
  if(o.shape.kind == Kind::Sphere) return glm::length(p - c) - h.x;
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
int main(int argc, char* argv[]) {
  auto args = argparse::parse<Args>(argc, argv);
  try {
    if(args.list || args.shot.empty()) {
      for(const auto& [name, make] : SHOTS) std::printf("%s\n", name);
      if(!args.list) std::fprintf(stderr, "--shot <名前> を指定する\n");
      return args.list ? 0 : 1;
    }
    const auto* found = std::find_if(std::begin(SHOTS), std::end(SHOTS), [&](const auto& e) { return args.shot == e.first; });
    if(found == std::end(SHOTS)) throw std::runtime_error("未知の shot: " + args.shot);
    Shot shot              = found->second();
    const std::string name = shot.name;

    // --set の上書き
    {
      std::stringstream ss(args.set);
      std::string kv;
      while(std::getline(ss, kv, ',')) {
        const size_t eq = kv.find('=');
        if(eq != std::string::npos) setValue(shot, kv.substr(0, eq), std::stof(kv.substr(eq + 1)));
      }
    }

    const glm::vec3 domain = shot.domain;
    const float maxAxis    = std::max({domain.x, domain.y, domain.z});
    int res                = args.res > 0 ? args.res : int(std::lround(shot.res * args.res_scale));
    const float cell       = maxAxis / float(res);
    const float fps        = float(shot.fps);
    const float timeScale  = shot.timeScale;
    const int substeps     = args.substeps > 0 ? args.substeps : std::max(1, shot.substeps);
    const int frames       = args.frames > 0 ? args.frames : int(std::lround(shot.duration * fps));
    const float frameDt    = timeScale / fps;
    const float dt         = frameDt / float(substeps);
    const std::string out  = args.out.empty() ? "out/pyro/" + name : args.out;
    fs::create_directories(out);

    std::vector<detail::Box> solids; // 剛体の破片がぶつかる固定の箱
    for(const Obstacle& o : shot.obstacles)
      if(o.solid && o.bodySolid && o.shape.kind == Kind::Box) solids.push_back({o.shape.center, o.shape.size * 0.5f});
    detail::System lagr; // shot に parcels / bodies があるときだけ使う
    lagr.init(shot.lagrangian, solids, float(shot.res), domain, SEED, !args.no_parcels, !args.no_bodies, !args.no_body_collide, !args.no_body_break);
    // 前回の実行の出力が残っていると、切った要素が描かれてしまう
    for(const auto& e : fs::directory_iterator(out)) {
      const std::string f = e.path().filename().string();
      if(!args.no_output && (f.starts_with("parcels") || f.starts_with("bodies_"))) fs::remove(e.path());
    }

    const auto tStart = Clock::now();
    // 描画スクリプトが読む情報
    auto writeShotJson = [&](glm::uvec3 grid, float cellSize, int outputEvery) {
      JsonObj o;
      o.add("name", name).add("fps", shot.fps).add("time_scale", timeScale).add("frames", frames).add("substeps", substeps).add("output_every", outputEvery);
      o.add("grid", std::vector<int>{int(grid.x), int(grid.y), int(grid.z)}).add("cell", cellSize);
      o.raw("camera", JsonObj().add("position", shot.camera.position).add("target", shot.camera.target).add("vfov", shot.camera.vfov).add("resolution", std::vector<int>{shot.camera.width, shot.camera.height}).str());
      o.add("visual", shot.visual);
      std::ofstream(out + "/shot.json") << o.str() << "\n";
    };
    if(shot.sources.empty() && !lagr.empty()) { // 流体を解かない shot (液滴だけ): GPU を使わない
      writeShotJson(lagr.parcels.n, cell, 1);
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
      char buf[600];
      std::snprintf(buf, sizeof(buf), "{\"shot\":\"%s\",\"grid\":[%u,%u,%u],\"frames\":%d,\"substeps\":%d,\"ms_per_step_median\":%.3f,\"sim_seconds\":%.3f,\"write_seconds\":%.3f,\"total_seconds\":%.3f,\"gpu_buffer_mb\":0,\"ram_peak_mb\":%.1f}\n",
                    name.c_str(), g.x, g.y, g.z, frames, substeps, total * 1e3 / (frames * substeps), stepSec, writeSec, total, ru.ru_maxrss / 1024.0);
      std::ofstream(out + "/stats.json") << buf;
      std::printf("%s", buf);
      return 0;
    }
    HeadlessCtx ctx;
    ctx.init();

    PyroEngine engine;
    // 軸ごとのセル数を 8 の倍数にそろえる (出力タイルが端数にならないように)
    const glm::uvec3 cells = glm::uvec3(glm::ceil(domain / cell / 8.0f - 1e-3f)) * 8u;
    engine.cellSize        = cell;
    engine.domainSize      = glm::vec3(cells) * cell * (1.0f - 1e-6f);
    // 2 倍解像度のスカラー出力は確保前に決める (速度の出力とは併用しない)
    PyroConfig cfg = shot.cfg;
    if(args.velocity || args.no_upres) cfg.upres = 1;
    // 高解像度場は出力にしか使わないので、既定では 1 出力フレームに 1 回だけ移流する
    cfg.upresEvery = shot.upresEvery > 0 ? shot.upresEvery : substeps;
    cfg.macCormack = !args.no_maccormack && cfg.macCormack;
    cfg.multigrid  = !args.no_multigrid && cfg.multigrid;
    cfg.combustion = cfg.burnRate > 0.0f;
    cfg.cooling    = cfg.coolingRate > 0.0f;
    cfg.radEscape  = cfg.radOpacity > 0.0f;
    cfg.stratify   = cfg.stratLapse != 0.0f;
    cfg.pressureIters = args.pressure_iters;
    if(args.no_vorticity) cfg.vorticityEps = 0.0f;
    cfg.vorticity = cfg.vorticityEps > 0.0f;
    engine.config = cfg;
    engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADER_DIR);

    // 力: 浮力 (登録済み) の係数と、乱流・風・旋回・揚力
    const Air& air                        = shot.air;
    engine.buoyancyForce()->alpha         = air.buoyancy;
    engine.buoyancyForce()->beta          = air.sootWeight;
    engine.buoyancyForce()->saturation    = air.buoyancySat;
    if(air.turbulence > 0.0f && !args.no_turbulence) {
      auto f      = std::make_shared<SmokeTurbulenceForce>();
      f->strength = air.turbulence, f->scale = air.turbScale, f->evolve = air.turbEvolve;
      engine.addForce(f);
    }
    if(air.windRate > 0.0f) {
      auto f      = std::make_shared<WindDragForce>();
      f->velocity = air.wind, f->rate = air.windRate, f->shearHeight = air.windShear;
      engine.addForce(f);
    }
    if(air.swirl != 0.0f) {
      auto f    = std::make_shared<SwirlForce>();
      f->center = domain * glm::vec3(0.5f, 0.5f, 0.0f);
      f->speed = air.swirl, f->radius = air.swirlRadius, f->height = air.swirlHeight, f->inflow = air.swirlInflow, f->updraft = air.swirlUpdraft, f->rate = air.swirlRate;
      engine.addForce(f);
    }
    if(air.lift > 0.0f) {
      auto f   = std::make_shared<LiftForce>();
      f->accel = air.lift, f->height = air.liftHeight, f->maxVel = air.liftMaxVel;
      engine.addForce(f);
    }

    std::vector<TimedSource> sources;
    for(const Source& j : shot.sources) sources.push_back(timedSource(j));
    std::vector<Obstacle> obstacles;
    for(const Obstacle& o : shot.obstacles)
      if(o.solid) obstacles.push_back(o);
    std::vector<Emit> emits;
    if(!args.no_particles) emits = shot.particles;
    for(Emit& e : emits)
      if(e.drag < 0.0f) e.drag = e.type == Emit::Spark ? 1.5f : 0.15f;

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
        glm::vec3 half = (o.shape.kind == Kind::Sphere ? o.shape.size : o.shape.size * 0.5f) + glm::vec3(3.0f * cell);
        if(o.yaw != 0.0f) half.x = half.y = glm::length(glm::vec2(half.x, half.y)); // 回転した分を含む範囲
        const glm::ivec3 lo  = glm::max(glm::ivec3(glm::floor((o.shape.center - half) / cell)), glm::ivec3(0));
        const glm::ivec3 hi  = glm::min(glm::ivec3(glm::ceil((o.shape.center + half) / cell)), glm::ivec3(n));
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
    std::mt19937 rng(SEED);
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
        d.z = std::abs(d.z) * (1.0f - e.up) + e.up;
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

    // --output-every を指定しなければ shot の値 (大きい出力を間引く shot 用)
    const int outputEvery = std::max(1, args.output_every > 1 ? args.output_every : shot.outputEvery);
    writeShotJson(n, cell, outputEvery);

    double simSeconds = 0.0, particleSeconds = 0.0, lagrStepSec = 0.0, lagrWriteSec = 0.0;
    float t = 0.0f;
    std::vector<double> stepMs;
    // "warmup" 秒: 撮影開始時点で既に燃えている火のために、t=0 から燃える火源だけで先に計算する (出力しない)
    if(const float warmup = shot.warmup; warmup > 0.0f) {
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
    char buf[1200];
    std::snprintf(buf, sizeof(buf),
                  "{\"shot\":\"%s\",\"grid\":[%u,%u,%u],\"cell\":%.5f,\"frames\":%d,\"substeps\":%d,\"steps\":%zu,\n"
                  " \"ms_per_step_median\":%.3f,\"ms_per_step_mean\":%.3f,\"sim_seconds\":%.3f,\"write_seconds\":%.3f,\"sdf_seconds\":%.3f,\"particle_seconds\":%.3f,\"lagr_step_seconds\":%.3f,\"lagr_write_seconds\":%.3f,\"total_seconds\":%.3f,\n"
                  " \"gpu_buffer_mb\":%.1f,\"ram_peak_mb\":%.1f,\"output_mb\":%.1f,\"maccormack\":%d,\"multigrid\":%d,\"pressure_residual\":%.5f,\"divergence_rms\":%.5f}\n",
                  name.c_str(), n.x, n.y, n.z, cell, frames, substeps, stepMs.size(), stepMs.empty() ? 0.0 : stepMs[stepMs.size() / 2], stepMs.empty() ? 0.0 : simSeconds * 1e3 / double(stepMs.size()), simSeconds, writeSeconds, sdfSeconds,
                  particleSeconds, lagrStepSec, lagrWriteSec, total, double(vmaStats.total.statistics.allocationBytes - stagingBytes) / 1048576.0, ru.ru_maxrss / 1024.0, bytesWritten / 1048576.0, int(cfg.macCormack), int(cfg.multigrid), residual, divRms);
    std::ofstream(out + "/stats.json") << buf;
    std::printf("%s", buf);

    for(Staging* s : {&stDens, &stTemp, &stFlame, &stVel}) vmaDestroyBuffer(ctx.allocator, s->buf, s->alloc);
    engine.cleanup();
    ctx.cleanup();
  } catch(const std::exception& e) {
    std::fprintf(stderr, "Fatal: %s\n", e.what());
    return 1;
  }
  return 0;
}
