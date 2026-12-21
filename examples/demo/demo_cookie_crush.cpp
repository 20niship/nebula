// ガラスの器に入れたクッキーサンドを乳棒で砕く (MLS-MPM + NACC)。SI 単位の実寸。
// 出力: biscuit_*.nbp (割れていないビスケット) / broken_*.nbp (割れて粘着を失った粒子) / cream_*.nbp と、biscuit/broken と同じ順の
// 色の濃淡 *.shade (粒子ごとに 1 バイト。焼きむらとチョコ片。初期位置から決めて粒子と一緒に動く。描画だけで使い、物性は変えない) と pestle.txt (frame, 先端球の中心, 軸の向き)。
// 末尾の状態は crumbs.bin (demo_cookie_latte がマグへ移す欠片) に書く: u32 粒子数, f32 粒子間隔, 粒子ごとに f32×3 位置 + u32 材料番号。
// 形状はすべて式で定義し、メッシュや画像は使わない。描画はライブラリの外で行う。
#include "Collider.h"
#include "Force.h"
#include "MaterialParams.h"
#include "NbpDump.h"
#include "engine/MPMEngine.h"
#include "helpers/HeadlessCtx.h"

#include <argparse/argparse.hpp>
#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtx/quaternion.hpp>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <random>

struct Args : public argparse::Args {
  std::string& out   = kwarg("out", "output directory").set_default(std::string("out/cookie_crush"));
  int& frames        = kwarg("frames", "output frames").set_default(216);
  float& fps         = kwarg("fps", "output frame rate").set_default(24.0f);
  float& spacing     = kwarg("spacing", "particle spacing [m]").set_default(0.001f);
  float& young       = kwarg("E", "biscuit Young's modulus [Pa] (softer than a real biscuit to keep the time step usable)").set_default(1e6f);
  float& a0          = kwarg("a0", "initial NACC compaction strain (larger = stronger biscuit)").set_default(0.1f);
  float& beta        = kwarg("beta", "NACC tensile/compressive strength ratio").set_default(0.2f);
  float& xi          = kwarg("xi", "NACC hardening coefficient").set_default(3.0f);
  float& friction    = kwarg("M", "NACC critical state slope").set_default(1.2f);
  float& damage      = kwarg("damage", "accumulated plastic strain at which biscuit loses its cohesion").set_default(0.08f);
  float& grain       = kwarg("grain", "size of the strong grains; cracks prefer their boundaries [m]").set_default(0.0075f);
  float& cfl         = kwarg("cfl", "c*dt/dx").set_default(0.3f);
  float& strong      = kwarg("strong", "strength multiplier of the grains (large = grains stay whole and only boundaries break)").set_default(5.0f);
  float& weak        = kwarg("weak", "strength multiplier of the grain boundaries").set_default(0.15f);
  float& boundary    = kwarg("boundary", "thickness of the grain boundaries in units of spacing").set_default(1.1f);
  int& seed          = kwarg("seed", "random seed").set_default(1);
};

// 器: 半径 kR の球を底で平らに切り、赤道から上は円筒。内側が自由空間
static constexpr float kDom = 0.16f, kC = 0.08f, kFloor = 0.02f, kR = 0.062f, kCy = kFloor + 0.7f * kR, kRim = kFloor + 0.075f;
static constexpr float kHeadR = 0.015f, kShaftR = 0.009f, kShaftLen = 0.09f;

static float bowlSdf(const glm::vec3& p) {
  float d = p.y - kFloor;
  if(p.y < kRim) d = std::min(d, kR - glm::length(glm::vec3(p.x - kC, std::min(p.y - kCy, 0.0f), p.z - kC)));
  return d;
}

struct Key { float t, x, y, z; };
// 乳棒を器に入れ始める時刻 [s]。参照映像 (0 s = 1:00) は 1:02 は置いてあるだけで、1:04 には乳棒が器の底まで入っている
static constexpr float kPestleStart = 2.1f;
// 乳棒の先端の軌道: 器の上で待つ → 降りる → 場所を変えて 5 回突く → 壁際から中央へ寄せて塊を割る
static glm::vec3 pestleAt(float time) {
  const float lo = kFloor + kHeadR + 0.004f, hi = kFloor + 0.062f, away = kFloor + 0.13f; // away は積んだクッキーに触れない高さ
  float t = time - kPestleStart - 0.2f;
  if(t < 0.0f) return {kC + 0.028f * glm::smoothstep(-0.2f, 0.0f, t), glm::mix(away, hi, glm::smoothstep(-0.2f, 0.0f, t)), kC};
  static const Key keys[] = {
    {0.0f, 0.028f, 1, 0.000f},   {0.75f, 0.028f, 0, 0.000f},  {1.0f, 0.028f, 1, 0.000f},
    {1.25f, -0.028f, 1, 0.004f}, {1.7f, -0.028f, 0, 0.004f},  {1.95f, -0.028f, 1, 0.004f}, {2.2f, 0.000f, 1, -0.028f},
    {2.65f, 0.000f, 0, -0.028f}, {2.9f, 0.000f, 1, -0.028f},  {3.15f, 0.000f, 1, 0.028f},  {3.6f, 0.000f, 0, 0.028f},
    {3.85f, 0.000f, 1, 0.000f},  {4.3f, 0.000f, 0, 0.000f},
  };
  constexpr int n = int(sizeof(keys) / sizeof(keys[0]));
  t *= 1.25f; // 突きと仕上げを少し速めて、終わりまでに寄せる回数を確保する
  if(t >= keys[n - 1].t) { // 仕上げ: 壁際へ差し込んで中央へ寄せる。壁にもたれた塊を割りながら、欠片を中央へ積む
    constexpr float period = 0.6f;
    const float u = t - keys[n - 1].t;
    const int k   = int(u / period);
    const float s = u / period - float(k), a = 2.399963f * float(k) + 3.14f;
    const glm::vec2 dir(std::cos(a), std::sin(a));
    const float outer = 0.038f, inner = 0.012f;
    const float top = kFloor + 0.066f, low = lo + 0.002f;
    float r, y;
    if(s < 0.35f) { // 上で壁際へ移る (前の位置は中央寄り)
      const float m = glm::smoothstep(0.0f, 0.35f, s);
      r = glm::mix(inner, outer, m), y = top;
    } else if(s < 0.55f) { // 差し込む
      r = outer, y = glm::mix(top, low, glm::smoothstep(0.35f, 0.55f, s));
    } else if(s < 0.85f) { // 中央へ寄せる
      r = glm::mix(outer, inner, glm::smoothstep(0.55f, 0.85f, s)), y = low;
    } else {
      r = inner, y = glm::mix(low, top, glm::smoothstep(0.85f, 1.0f, s));
    }
    return {kC + r * dir.x, y, kC + r * dir.y};
  }
  int i = 0;
  while(t > keys[i + 1].t) i++;
  const Key &a = keys[i], &b = keys[i + 1];
  const float s = glm::smoothstep(0.0f, 1.0f, (t - a.t) / (b.t - a.t));
  return {kC + glm::mix(a.x, b.x, s), glm::mix(a.y > 0.5f ? hi : lo, b.y > 0.5f ? hi : lo, s), kC + glm::mix(a.z, b.z, s)};
}
// 軸は手で握るように傾け、先端の位置に合わせて少し振れる
static glm::vec3 pestleAxis(const glm::vec3& head) { return glm::normalize(glm::vec3(0.45f + 4.0f * (head.x - kC), 1.0f, 0.15f + 4.0f * (head.z - kC))); }

static float asFloat(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

int main(int argc, char* argv[]) {
  auto a = argparse::parse<Args>(argc, argv);
  try {
    const float sp = a.spacing, cell = 2.0f * sp, Vp = sp * sp * sp;
    const float rho = 800.0f, nu = 0.3f;
    std::filesystem::create_directories(a.out);
    std::mt19937 rng(uint32_t(a.seed));
    std::uniform_real_distribution<float> U(0.0f, 1.0f);

    // 材料: 0..2 = 強さの違うビスケットの粒, 3 = 粒の境界 (割れやすい), 4 = クリーム, 5 = 砕けた屑 (粘着なし)
    constexpr uint32_t kWeak = 3, kCream = 4, kCrumb = 5;
    auto biscuit = [&](float strength) {
      MaterialParams m = presetJelly(a.young, nu, rho);
      m.model      = uint32_t(MaterialModel::NACC);
      m.M_friction = a.friction;
      m.q_cohesion = a.beta;
      m.q_max      = a.a0 * strength;
      m.xi         = a.xi;
      m.breakMaterial = kCrumb + 1;
      m.breakStrain   = a.damage * strength;
      return m;
    };
    MaterialParams cream = presetMud(a.young * 0.15f, 0.4f, 900.0f);
    cream.q_cohesion     = 800.0f;
    cream.viscosity      = 5.0f;
    MaterialParams crumb = biscuit(1.0f);
    crumb.q_cohesion     = 0.005f;
    crumb.breakMaterial  = 0;
    const std::vector<MaterialParams> mats{biscuit(1.6f * a.strong), biscuit(1.2f * a.strong), biscuit(0.9f * a.strong), biscuit(a.weak), cream, crumb};

    // ── クッキーサンド 4 個: ビスケット(4.5mm) + クリーム(3mm) + ビスケット ─────────
    std::vector<glm::vec4> pos, vel;
    std::vector<uint8_t> shade;
    struct Cookie { glm::vec3 c, normal; }; // 中心 (器の底の中央から) と面の向き
    const Cookie cookies[] = { // 参照と同じく、器の中で斜めに立てかかった並び
      {{-0.027f, 0.025f, -0.004f}, {0.80f, 0.50f, 0.30f}},
      {{-0.009f, 0.025f, -0.006f}, {0.78f, 0.55f, 0.30f}},
      {{0.0095f, 0.025f, 0.002f}, {0.72f, 0.58f, 0.40f}},
      {{0.039f, 0.036f, 0.004f}, {-0.66f, 0.52f, 0.54f}},
    };
    const float Rc = 0.0225f, tB = 0.0045f, tC = 0.003f, H = 2.0f * tB + tC;
    float minSdf = 1.0f;
    for(const auto& ck : cookies) {
      const glm::quat q = glm::rotation(glm::vec3(0, 1, 0), glm::normalize(ck.normal));
      const glm::vec3 o = glm::vec3(kC, kFloor, kC) + ck.c;
      std::vector<glm::vec3> seeds; // ボロノイの粒
      const int nSeeds = int(3.1416f * Rc * Rc * H / (a.grain * a.grain * a.grain)) + 1;
      while(int(seeds.size()) < nSeeds) {
        const glm::vec3 s((2 * U(rng) - 1) * Rc, (U(rng) - 0.5f) * H, (2 * U(rng) - 1) * Rc);
        if(std::hypot(s.x, s.z) < Rc) seeds.push_back(s);
      }
      std::vector<glm::vec3> chips; // チョコ片 (色だけ)
      while(chips.size() < 26) {
        const glm::vec3 s((2 * U(rng) - 1) * Rc, (U(rng) - 0.5f) * H, (2 * U(rng) - 1) * Rc);
        if(std::hypot(s.x, s.z) < Rc) chips.push_back(s);
      }
      for(float ly = -0.5f * H + 0.5f * sp; ly < 0.5f * H; ly += sp)
        for(float lz = -Rc * 1.05f; lz < Rc * 1.05f; lz += sp)
          for(float lx = -Rc * 1.05f; lx < Rc * 1.05f; lx += sp) {
            const bool isCream = std::fabs(ly) < 0.5f * tC;
            const float th = std::atan2(lz, lx);
            const float rim = isCream ? Rc * 0.9f : Rc * (1.0f + 0.025f * std::cos(28.0f * th)); // ビスケットは波形の縁
            if(std::hypot(lx, lz) > rim) continue;
            const glm::vec3 l(lx + (U(rng) - 0.5f) * 0.5f * sp, ly, lz + (U(rng) - 0.5f) * 0.5f * sp);
            float d1 = 1e9f, d2 = 1e9f;
            size_t i1 = 0;
            for(size_t i = 0; i < seeds.size(); i++) {
              const float d = glm::distance(l, seeds[i]);
              if(d < d1) { d2 = d1; d1 = d; i1 = i; }
              else if(d < d2) d2 = d;
            }
            const uint32_t id = isCream ? kCream : (d2 - d1 < a.boundary * sp ? kWeak : uint32_t(i1 % 3));
            const glm::vec3 w = o + q * l;
            minSdf = std::min(minSdf, bowlSdf(w));
            pos.emplace_back(w, Vp);
            vel.emplace_back(0.0f, 0.0f, 0.0f, asFloat(id));
            // 焼きむら: なめらかな波の重ね合わせ (0..160) と粒ごとのざらつき。チョコ片は 255
            const float wave = std::sin(310.0f * l.x + 1.7f) * std::sin(270.0f * l.z) + std::sin(590.0f * (l.x + l.z)) * std::sin(430.0f * (l.x - l.z) + 700.0f * l.y);
            bool chip = false;
            for(const auto& s : chips) chip = chip || glm::distance(l, s) < 0.0021f;
            shade.push_back(chip ? 255 : uint8_t(std::clamp(70.0f + 35.0f * wave + 50.0f * (U(rng) - 0.5f), 0.0f, 160.0f)));
          }
    }
    std::printf("particles %zu, min distance to bowl %.4f m\n", pos.size(), minSdf);

    const float mu = calcMu(a.young, nu), lam = calcLambda(a.young, nu);
    const float c = std::sqrt((lam + 2.0f * mu) / rho), dtFrame = 1.0f / a.fps;
    const int blocks = int(std::ceil(dtFrame / 0.001f)); // 乳棒の姿勢は 1ms ごとに更新する
    const int sub    = std::max(1, int(std::ceil(dtFrame / blocks / (a.cfl * cell / c))));
    std::printf("c %.1f m/s, %d blocks x %d substeps per frame\n", c, blocks, sub);

    HeadlessCtx ctx;
    ctx.init();
    MPMEngine e;
    e.domainSize   = glm::vec3(kDom);
    e.cellSize     = cell;
    e.maxParticles = uint32_t(pos.size());
    e.setFixedPointScale(2e7f * 0.13f / (rho * Vp)); // 固定小数点の丸めを避けるため粒子質量から決める
    e.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADER_DIR);
    e.numSubsteps = sub;
    e.addForce(GravityForce::FromDirection({0.0f, -1.0f, 0.0f}, 9.8f));
    e.setMaterials(mats);

    LocalMeshSDF grid;
    const uint32_t res = uint32_t(std::round(kDom / cell));
    grid.res      = res;
    grid.cellSize = cell;
    // シェーダは data[i] を localMin + i*cell の値として読むので、セル中心で埋めるなら localMin を半セルずらす
    grid.localMin = glm::vec3(0.5f * cell);
    grid.data.resize(size_t(res) * res * res);
    for(uint32_t z = 0; z < res; z++)
      for(uint32_t y = 0; y < res; y++)
        for(uint32_t x = 0; x < res; x++) grid.data[(size_t(z) * res + y) * res + x] = bowlSdf((glm::vec3(x, y, z) + 0.5f) * cell);
    const uint32_t sdfIdx = e.uploadColliderMeshSDF(grid);
    e.appendParticles(pos, vel);

    std::vector<glm::vec4> bp, bv, cp, cv, kp, kv;
    std::vector<bool> isCream(pos.size());
    for(size_t i = 0; i < pos.size(); i++) {
      uint32_t id;
      std::memcpy(&id, &vel[i].w, 4);
      isCream[i] = id == kCream;
    }
    if(FILE* meta = std::fopen((a.out + "/spacing.txt").c_str(), "w")) { // 描画側が粒子半径を決める
      std::fprintf(meta, "%f\n", sp);
      std::fclose(meta);
    }
    FILE* log = std::fopen((a.out + "/pestle.txt").c_str(), "w");
    const auto t0 = std::chrono::steady_clock::now();
    float t = 0.0f;
    for(int f = 0; f <= a.frames; f++) {
      if(f > 0)
        for(int b = 0; b < blocks; b++) {
          const float dt = dtFrame / blocks;
          const glm::vec3 h = pestleAt(t), v = (pestleAt(t + dt) - h) / dt, ax = pestleAxis(h);
          ColliderSet cols;
          cols.addMeshSDF(sdfIdx, grid, glm::vec3(0.0f), glm::quat(1, 0, 0, 0), {0, 0, 0}, {0, 0, 0}, 0.0f, 0.4f);
          cols.addSphere(h, kHeadR, 0.0f, 0.4f, v);
          cols.addCapsule(h + ax * kHeadR, ax * kShaftLen, kShaftR, 0.0f, 0.2f, v);
          e.setColliders(cols);
          VkCommandBuffer cmd = ctx.beginCmd();
          e.step(cmd, dt);
          ctx.submitCmd(cmd);
          t += dt;
        }
      ctx.readBuffer(e.getPositionBuffer(), 0, pos.data(), pos.size() * sizeof(glm::vec4));
      ctx.readBuffer(e.getVelocityBuffer(), 0, vel.data(), vel.size() * sizeof(glm::vec4));
      bp.clear(); bv.clear(); cp.clear(); cv.clear(); kp.clear(); kv.clear();
      float vmax = 0.0f;
      std::vector<uint8_t> bs, ks;
      for(size_t i = 0; i < pos.size(); i++) {
        uint32_t id;
        std::memcpy(&id, &vel[i].w, 4);
        (isCream[i] ? cp : id == kCrumb ? kp : bp).push_back(pos[i]);
        (isCream[i] ? cv : id == kCrumb ? kv : bv).push_back(vel[i]);
        if(!isCream[i]) (id == kCrumb ? ks : bs).push_back(shade[i]);
        vmax = std::max(vmax, glm::length(glm::vec3(vel[i])));
      }
      char path[512];
      std::snprintf(path, sizeof path, "%s/biscuit_%05d.nbp", a.out.c_str(), f);
      writeNbp(path, bp, bv, glm::vec3(0.0f), glm::vec3(kDom), 1.0f);
      std::snprintf(path, sizeof path, "%s/broken_%05d.nbp", a.out.c_str(), f);
      writeNbp(path, kp, kv, glm::vec3(0.0f), glm::vec3(kDom), 1.0f);
      std::snprintf(path, sizeof path, "%s/cream_%05d.nbp", a.out.c_str(), f);
      writeNbp(path, cp, cv, glm::vec3(0.0f), glm::vec3(kDom), 1.0f);
      for(const auto& [name, data] : {std::pair{"biscuit", &bs}, std::pair{"broken", &ks}}) {
        std::snprintf(path, sizeof path, "%s/%s_%05d.shade", a.out.c_str(), name, f);
        if(FILE* sf = std::fopen(path, "wb")) {
          std::fwrite(data->data(), 1, data->size(), sf);
          std::fclose(sf);
        }
      }
      const glm::vec3 h = pestleAt(t), ax = pestleAxis(h);
      std::fprintf(log, "%d %f %f %f %f %f %f\n", f, h.x, h.y, h.z, ax.x, ax.y, ax.z);
      std::fflush(log);
      std::printf("frame %d/%d  vmax %.2f m/s  %.1fs\n", f, a.frames, vmax, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      std::fflush(stdout);
    }
    std::fclose(log);
    const std::string crumbs = a.out + "/crumbs.bin";
    FILE* cf = std::fopen(crumbs.c_str(), "wb");
    const uint32_t n = uint32_t(pos.size());
    bool ok = cf && std::fwrite(&n, 4, 1, cf) == 1 && std::fwrite(&sp, 4, 1, cf) == 1;
    for(uint32_t i = 0; ok && i < n; i++) ok = std::fwrite(&pos[i], 4, 3, cf) == 3 && std::fwrite(&vel[i].w, 4, 1, cf) == 1;
    if(!ok) throw std::runtime_error("cannot write " + crumbs);
    std::fclose(cf);
    e.cleanup();
    ctx.cleanup();
  } catch(const std::exception& ex) {
    std::fprintf(stderr, "Fatal: %s\n", ex.what());
    return 1;
  }
  return 0;
}
