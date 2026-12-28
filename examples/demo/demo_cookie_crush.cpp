// ガラスの器に入れたクッキーサンドを乳棒で砕く。SI 単位の実寸。
// 既定 (--solver rigid) は事前分割した欠片を結合した剛体 + 接触 (FragmentSolver)。角ばった塊と割れ目が出る。出力は runRigid のコメントを参照。
// --solver mpm は MLS-MPM + NACC (速度場が 1 つなので欠片が曲がって再びくっつく)。以下の出力は mpm の場合。
// 出力: biscuit_*.nbp (割れていないビスケット) / broken_*.nbp (割れて粘着を失った粒子) / cream_*.nbp と、biscuit/broken と同じ順の
// 色の濃淡 *.shade (粒子ごとに 1 バイト。焼きむらとチョコ片。初期位置から決めて粒子と一緒に動く。描画だけで使い、物性は変えない) と pestle.txt (frame, 先端球の中心, 軸の向き)。
// 末尾の状態は crumbs.bin (demo_cookie_latte がマグへ移す欠片) に書く: u32 粒子数, f32 粒子間隔, 粒子ごとに f32×3 位置 + u32 材料番号。
// 形状はすべて式で定義し、メッシュや画像は使わない。描画はライブラリの外で行う。
#include "core/Collider.h"
#include "core/Force.h"
#include "engine/mpm/MaterialParams.h"
#include "NbpDump.h"
#include "engine/fragment/FragmentSolver.h"
#include "engine/mpm/MPMEngine.h"
#include "helpers/HeadlessCtx.h"

#include <argparse/argparse.hpp>
#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtx/quaternion.hpp>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <random>

using namespace nebula;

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
  std::string& solver = kwarg("solver", "rigid = bonded rigid fragments (DEM), mpm = NACC").set_default(std::string("rigid"));
  float& chunk        = kwarg("chunk", "rigid: size of the pre-fractured pieces [m]").set_default(0.0055f);
  float& strength     = kwarg("strength", "rigid: pestle force that breaks a typical bond [N]").set_default(0.6f);
  float& grains       = kwarg("grains", "rigid: fraction of boundary spheres that become loose grains").set_default(0.7f);
  float& powder       = kwarg("powder", "rigid: fraction of loose grains that are split into fine powder (WIP, 0 = off)").set_default(0.0f);
  float& sizevar     = kwarg("sizevar", "rigid: log-normal sigma of the piece size (WIP, 0 = uniform; try 0.7)").set_default(0.0f);
  float& areabond    = kwarg("area-bond", "rigid: scale bond strength by the contact area (WIP, 0 = off)").set_default(0.0f);
  float& grip         = kwarg("grip", "rigid: friction coefficient between pieces").set_default(1.4f);
  float& vlimit       = kwarg("vmax", "rigid: speed limit of the pieces [m/s]").set_default(0.5f);
  float& dem          = kwarg("dem", "rigid: sphere spacing of the contact model [m]").set_default(0.0015f);
};

// 器: 半径 kR の球を底で平らに切り、赤道から上は円筒。内側が自由空間
static constexpr float kDom = 0.16f, kC = 0.08f, kFloor = 0.02f, kR = 0.062f, kCz = kFloor + 0.7f * kR, kRim = kFloor + 0.075f;
static constexpr float kHeadR = 0.015f, kShaftR = 0.009f, kShaftLen = 0.09f;

static float bowlSdf(const glm::vec3& p) {
  float d = p.z - kFloor;
  if(p.z < kRim) d = std::min(d, kR - glm::length(glm::vec3(p.x - kC, p.y - kC, std::min(p.z - kCz, 0.0f))));
  return d;
}

struct Key { float t, x, y, up; }; // 水平位置と、上げる (1) / 突く (0)
// 乳棒を器に入れ始める時刻 [s]。参照映像 (0 s = 1:00) は 1:02 は置いてあるだけで、1:04 には乳棒が器の底まで入っている
static constexpr float kPestleStart = 2.1f;
// 乳棒の先端の軌道: 器の上で待つ → 降りる → 場所を変えて 5 回突く → 壁際から中央へ寄せて塊を割る
static glm::vec3 pestleAt(float time) {
  const float lo = kFloor + kHeadR + 0.004f, hi = kFloor + 0.062f, away = kFloor + 0.13f; // away は積んだクッキーに触れない高さ
  float t = time - kPestleStart - 0.2f;
  if(t < 0.0f) return {kC + 0.028f * glm::smoothstep(-0.2f, 0.0f, t), kC, glm::mix(away, hi, glm::smoothstep(-0.2f, 0.0f, t))};
  static const Key keys[] = {
    {0.0f, 0.028f, 0.000f, 1},   {0.75f, 0.028f, 0.000f, 0},  {1.0f, 0.028f, 0.000f, 1},
    {1.25f, -0.028f, -0.004f, 1}, {1.7f, -0.028f, -0.004f, 0},  {1.95f, -0.028f, -0.004f, 1}, {2.2f, 0.000f, 0.028f, 1},
    {2.65f, 0.000f, 0.028f, 0}, {2.9f, 0.000f, 0.028f, 1},  {3.15f, 0.000f, -0.028f, 1},  {3.6f, 0.000f, -0.028f, 0},
    {3.85f, 0.000f, 0.000f, 1},  {4.3f, 0.000f, 0.000f, 0},
  };
  constexpr int n = int(sizeof(keys) / sizeof(keys[0]));
  t *= 1.25f; // 突きと仕上げを少し速めて、終わりまでに寄せる回数を確保する
  if(t >= keys[n - 1].t) { // 仕上げ: 壁際へ差し込んで中央へ寄せる。壁にもたれた塊を割りながら、欠片を中央へ積む
    constexpr float period = 0.6f;
    const float u = t - keys[n - 1].t;
    const int k   = int(u / period);
    const float s = u / period - float(k), a = 2.399963f * float(k) + 3.14f;
    const glm::vec2 dir(std::cos(a), -std::sin(a));
    const float outer = 0.047f, inner = 0.017f;
    const float top = kFloor + 0.066f, low = lo + 0.002f;
    float r, z;
    if(s < 0.35f) { // 上で壁際へ移る (前の位置は中央寄り)
      const float m = glm::smoothstep(0.0f, 0.35f, s);
      r = glm::mix(inner, outer, m), z = top;
    } else if(s < 0.55f) { // 差し込む
      r = outer, z = glm::mix(top, low, glm::smoothstep(0.35f, 0.55f, s));
    } else if(s < 0.85f) { // 中央へ寄せる
      r = glm::mix(outer, inner, glm::smoothstep(0.55f, 0.85f, s)), z = low;
    } else {
      r = inner, z = glm::mix(low, top, glm::smoothstep(0.85f, 1.0f, s));
    }
    return {kC + r * dir.x, kC + r * dir.y, z};
  }
  int i = 0;
  while(t > keys[i + 1].t) i++;
  const Key &a = keys[i], &b = keys[i + 1];
  const float s = glm::smoothstep(0.0f, 1.0f, (t - a.t) / (b.t - a.t));
  return {kC + glm::mix(a.x, b.x, s), kC + glm::mix(a.y, b.y, s), glm::mix(a.up > 0.5f ? hi : lo, b.up > 0.5f ? hi : lo, s)};
}
// 軸は手で握るように傾け、先端の位置に合わせて少し振れる
static glm::vec3 pestleAxis(const glm::vec3& head) { return glm::normalize(glm::vec3(0.45f + 4.0f * (head.x - kC), -0.15f + 4.0f * (head.y - kC), 1.0f)); }

static float asFloat(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct Cookie { glm::vec3 c, normal; }; // 中心 (器の底の中央から) と面の向き
static const Cookie kCookies[] = {      // 参照と同じく、器の中で斜めに立てかかった並び
  {{-0.027f, 0.004f, 0.025f}, {0.80f, -0.30f, 0.50f}},
  {{-0.009f, 0.006f, 0.025f}, {0.78f, -0.30f, 0.55f}},
  {{0.0095f, -0.002f, 0.025f}, {0.72f, -0.40f, 0.58f}},
  {{0.039f, -0.004f, 0.036f}, {-0.66f, -0.54f, 0.52f}},
};
static constexpr float kRc = 0.0225f, kTB = 0.0045f, kTC = 0.003f, kH = 2.0f * kTB + kTC;

// 事前分割した欠片を結合した剛体として砕く (FragmentSolver)。MPM は使わない。
// 出力: frag_def.txt (クッキーの置き方、欠片の母点、粒。描画側が同じ母点から欠片の形を作る)、frags_*.bin (欠片ごとの剛体変換)、pestle.txt, crumbs.bin
static void runRigid(const Args& a) {
  std::filesystem::remove(a.out + "/pieces.bin");
  const float sp = a.spacing, hs = a.dem, rho = 800.0f;
  std::mt19937 rng(uint32_t(a.seed));
  std::uniform_real_distribution<float> U(0.0f, 1.0f);
  FragmentSolver s;
  s.boundary = [](const glm::vec3& p) { return bowlSdf(p); };
  s.friction = a.grip;
  s.maxSpeed = a.vlimit;
  s.airDrag  = 3.0f;

  FILE* def = std::fopen((a.out + "/frag_def.txt").c_str(), "w");
  if(!def) throw std::runtime_error("cannot write frag_def.txt");
  struct Sample { glm::vec3 l; uint32_t frag; };
  struct CookieData { glm::quat q; glm::vec3 o; std::vector<Sample> samples; std::vector<glm::vec3> chips; };
  std::vector<CookieData> data;
  uint32_t cells = 0, grains = 0;
  auto rimAt = [](const glm::vec3& l, bool cream) { return cream ? kRc * 0.9f : kRc * (1.0f + 0.025f * std::cos(28.0f * std::atan2(l.y, l.x))); };

  for(size_t ci = 0; ci < std::size(kCookies); ci++) {
    CookieData c;
    c.q = glm::rotation(glm::vec3(0, 0, 1), glm::normalize(kCookies[ci].normal));
    c.o = glm::vec3(kC, kC, kFloor) + kCookies[ci].c;
    std::fprintf(def, "cookie %zu %f %f %f %f %f %f %f\n", ci, c.q.w, c.q.x, c.q.y, c.q.z, c.o.x, c.o.y, c.o.z);
    while(c.chips.size() < 26) {
      const glm::vec3 p((2 * U(rng) - 1) * kRc, (2 * U(rng) - 1) * kRc, (U(rng) - 0.5f) * kH);
      if(std::hypot(p.x, p.y) < kRc) c.chips.push_back(p), std::fprintf(def, "chip %zu %f %f %f\n", ci, p.x, p.y, p.z);
    }
    // ビスケット 2 枚のボロノイ分割。母点の高さもずらすので、割れ面は少し傾く
    std::vector<glm::vec3> seeds[2];
    const int nSeeds = int(3.1416f * kRc * kRc / (a.chunk * a.chunk));
    for(int layer = 0; layer < 2; layer++) {
      const float mid = (layer ? 1.0f : -1.0f) * 0.5f * (kTC + kTB);
      // 脆性破壊の欠片は大きさが対数正規的にばらつく。母点ごとに違う間隔を持たせ、大きな塊と細かい欠片を混ぜる
      std::normal_distribution<float> N(0.0f, 0.7f);
      std::vector<float> gap;
      for(int tries = 0; int(seeds[layer].size()) < nSeeds && tries < 20000; tries++) {
        const glm::vec3 p((2 * U(rng) - 1) * kRc, (2 * U(rng) - 1) * kRc, mid + (U(rng) - 0.5f) * kTB);
        const float g = a.sizevar > 0.0f ? a.chunk * std::clamp(std::exp(a.sizevar / 0.7f * N(rng)), 0.35f, 2.2f) : 0.0f;
        bool ok = std::hypot(p.x, p.y) < kRc;
        for(size_t i = 0; i < seeds[layer].size(); i++) ok = ok && std::hypot(p.x - seeds[layer][i].x, p.y - seeds[layer][i].y) > (a.sizevar > 0.0f ? 0.45f * (g + gap[i]) : 0.6f * a.chunk);
        if(ok) seeds[layer].push_back(p), gap.push_back(g);
      }
    }
    // 接触用の球 (間隔 dem)。クリームは下のビスケットの欠片に付いたままにする
    struct Ball { glm::vec3 l; int layer, cell; bool edge; };
    std::vector<Ball> balls;
    const int nz = int(std::round(kH / hs)), nx = int(std::ceil(kRc * 1.03f / hs));
    for(int iz = 0; iz < nz; iz++)
      for(int iy = -nx; iy < nx; iy++)
        for(int ix = -nx; ix < nx; ix++) {
          const glm::vec3 l((ix + 0.5f) * hs, (iy + 0.5f) * hs, -0.5f * kH + (iz + 0.5f) * kH / nz);
          const bool cream = std::fabs(l.z) < 0.5f * kTC;
          if(std::hypot(l.x, l.y) > rimAt(l, cream) - 0.3f * hs) continue;
          const int layer = l.z > 0.5f * kTC ? 1 : 0;
          float d1 = 1e9f, d2 = 1e9f;
          int i1 = 0;
          for(size_t i = 0; i < seeds[layer].size(); i++) {
            const glm::vec3 p = cream ? glm::vec3(seeds[layer][i].x, seeds[layer][i].y, l.z) : seeds[layer][i];
            const float d     = glm::distance(l, p);
            if(d < d1) { d2 = d1; d1 = d; i1 = int(i); }
            else if(d < d2) d2 = d;
          }
          balls.push_back({l, layer, i1, !cream && d2 - d1 < 0.9f * hs});
        }
    // 境界の球の一部は、外れて粉になる粒にする (質量はそのまま)
    std::vector<uint32_t> cellFrag[2];
    std::vector<std::pair<size_t, uint32_t>> loose; // 粒にする球と親の欠片
    for(int layer = 0; layer < 2; layer++)
      for(size_t i = 0; i < seeds[layer].size(); i++) {
        std::vector<glm::vec3> pts;
        std::vector<size_t> mine, out;
        for(size_t b = 0; b < balls.size(); b++)
          if(balls[b].layer == layer && balls[b].cell == int(i)) {
            if(balls[b].edge && U(rng) < a.grains) out.push_back(b);
            else mine.push_back(b), pts.push_back(c.o + c.q * balls[b].l);
          }
        if(pts.empty()) {
          cellFrag[layer].push_back(UINT32_MAX);
          continue;
        }
        const uint32_t f = s.addFragment(pts, 0.5f * hs, rho * hs * hs * hs);
        cellFrag[layer].push_back(f);
        cells++;
        std::fprintf(def, "cell %u %zu %d %zu\n", f, ci, layer, i);
        for(size_t b : mine) c.samples.push_back({balls[b].l, f});
        for(size_t b : out) loose.emplace_back(b, f);
      }
    for(int layer = 0; layer < 2; layer++)
      for(size_t i = 0; i < seeds[layer].size(); i++) std::fprintf(def, "seed %zu %d %zu %f %f %f\n", ci, layer, i, seeds[layer][i].x, seeds[layer][i].y, seeds[layer][i].z);
    // 結合: 球が隣り合う欠片どうし。ビスケットの上下はクリームを挟むので弱め
    std::vector<std::pair<uint32_t, uint32_t>> adj;
    for(size_t i = 0; i < balls.size(); i++)
      for(size_t j = i + 1; j < balls.size(); j++) {
        const uint32_t fa = cellFrag[balls[i].layer][balls[i].cell], fb = cellFrag[balls[j].layer][balls[j].cell];
        const float reach = balls[i].layer == balls[j].layer ? 1.6f * hs : kTC + hs;
        if(fa == fb || fa == UINT32_MAX || fb == UINT32_MAX || glm::distance(balls[i].l, balls[j].l) > reach) continue;
        adj.emplace_back(std::min(fa, fb), std::max(fa, fb));
      }
    std::sort(adj.begin(), adj.end());
    // 結合の強さは割れ面の面積 (隣り合う球の組の数) に比例させる。小さな欠片は先に外れ、広い面でつながる塊は残る
    std::vector<std::pair<std::pair<uint32_t, uint32_t>, int>> faces;
    for(const auto& p : adj) {
      if(faces.empty() || faces.back().first != p) faces.push_back({p, 0});
      faces.back().second++;
    }
    // 面積の平均は同じ層の割れ面だけで取る。クリームを挟む上下の結合は面積によらず一定
    std::vector<uint32_t> layerOf(s.fragmentCount(), 0);
    for(int layer = 0; layer < 2; layer++)
      for(uint32_t f : cellFrag[layer])
        if(f != UINT32_MAX) layerOf[f] = uint32_t(layer);
    float mean = 0.0f;
    int same   = 0;
    for(const auto& [p, n] : faces)
      if(layerOf[p.first] == layerOf[p.second]) mean += float(n), same++;
    mean /= float(std::max(same, 1));
    for(const auto& [p, n] : faces) {
      const float area = a.areabond > 0.0f && layerOf[p.first] == layerOf[p.second] ? std::clamp(float(n) / mean, 0.25f, 2.0f) : 1.0f;
      s.addBond(p.first, p.second, a.strength * area * std::exp(2.4f * (U(rng) - 0.5f)));
    }
    for(const auto& [b, parent] : loose) {
      // 一部は 1 個の粒ではなく細かい粉 4 個に割る (質量は同じ)
      const bool fine = a.powder > 0.0f && U(rng) < a.powder;
      const float r   = fine ? 0.29f * hs : 0.5f * hs;
      for(int k = 0; k < (fine ? 4 : 1); k++) {
        static const glm::vec3 kTet[4] = {{1, 1, 1}, {1, -1, -1}, {-1, 1, -1}, {-1, -1, 1}};
        const glm::vec3 l = balls[b].l + (fine ? 0.21f * hs * kTet[k] : glm::vec3(0.0f));
        const uint32_t f  = s.addFragment({c.o + c.q * l}, r, rho * hs * hs * hs * (fine ? 0.25f : 1.0f));
        s.addBond(parent, f, a.strength * (fine ? 0.5f : 1.0f) * std::exp(2.4f * (U(rng) - 0.5f)));
        c.samples.push_back({l, f});
        std::fprintf(def, "grain %u %zu %f %f %f %f\n", f, ci, r, l.x, l.y, l.z);
        grains++;
      }
    }
    data.push_back(std::move(c));
  }
  std::fclose(def);
  std::printf("rigid: %u pieces, %u grains, dem spacing %.2f mm\n", cells, grains, hs * 1e3f);

  if(FILE* meta = std::fopen((a.out + "/spacing.txt").c_str(), "w")) {
    std::fprintf(meta, "%f\n", sp);
    std::fclose(meta);
  }
  FILE* log = std::fopen((a.out + "/pestle.txt").c_str(), "w");
  const float dtFrame = 1.0f / a.fps;
  const int sub       = int(std::ceil(dtFrame / 5e-5f));
  const float dt      = dtFrame / sub;
  std::printf("rigid steps: %d substeps per frame, %u contact spheres\n", sub, s.sphereCount());
  const auto t0       = std::chrono::steady_clock::now();
  float t             = 0.0f;
  std::vector<float> poses;
  for(int f = 0; f <= a.frames; f++) {
    if(f > 0)
      for(int i = 0; i < sub; i++) {
        const glm::vec3 h = pestleAt(t), v = (pestleAt(t + dt) - h) / dt, ax = pestleAxis(h);
        s.step(dt, {{h, h, kHeadR, v}, {h + ax * kHeadR, h + ax * (kHeadR + kShaftLen), kShaftR, v}});
        t += dt;
      }
    poses.clear();
    for(uint32_t i = 0; i < s.fragmentCount(); i++) {
      glm::quat q;
      glm::vec3 tr;
      s.pose(i, q, tr);
      poses.insert(poses.end(), {q.w, q.x, q.y, q.z, tr.x, tr.y, tr.z, s.isDetached(i) ? 1.0f : (s.isCracked(i) ? 0.5f : 0.0f)});
    }
    char path[512];
    std::snprintf(path, sizeof path, "%s/frags_%05d.bin", a.out.c_str(), f);
    if(FILE* pf = std::fopen(path, "wb")) {
      std::fwrite(poses.data(), 4, poses.size(), pf);
      std::fclose(pf);
    }
    const glm::vec3 h = pestleAt(t), ax = pestleAxis(h);
    std::fprintf(log, "%d %f %f %f %f %f %f\n", f, h.x, h.y, h.z, ax.x, ax.y, ax.z);
    std::fflush(log);
    std::printf("frame %d/%d  broken bonds %u  %.1fs\n", f, a.frames, s.brokenBonds(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::fflush(stdout);
  }
  std::fclose(log);

  // マグへ移す欠片: 粒子間隔 sp の点を、いちばん近い球の欠片と一緒に動かす
  std::vector<glm::vec3> out;
  std::vector<uint32_t> mat, piece, body;
  for(const auto& c : data) {
    for(float lz = -0.5f * kH + 0.5f * sp; lz < 0.5f * kH; lz += sp)
      for(float ly = -kRc * 1.03f; ly < kRc * 1.03f; ly += sp)
        for(float lx = -kRc * 1.03f; lx < kRc * 1.03f; lx += sp) {
          const glm::vec3 l(lx, ly, lz);
          const bool cream = std::fabs(lz) < 0.5f * kTC;
          if(std::hypot(lx, ly) > rimAt(l, cream)) continue;
          const Sample* best = nullptr;
          float bd           = 1e9f;
          for(const auto& sm : c.samples) {
            const glm::vec3 d = sm.l - l;
            if(glm::dot(d, d) < bd) bd = glm::dot(d, d), best = &sm;
          }
          glm::quat q;
          glm::vec3 tr;
          s.pose(best->frag, q, tr);
          out.push_back(q * (c.o + c.q * l) + tr);
          piece.push_back(best->frag);
          body.push_back(s.bodyOf(best->frag));
          mat.push_back(cream ? 4u : (s.isDetached(best->frag) ? 5u : 0u)); // 番号は MPM の経路と同じ (4 = クリーム, 5 = 屑)
        }
  }
  const std::string crumbs = a.out + "/crumbs.bin";
  FILE* cf = std::fopen(crumbs.c_str(), "wb");
  const uint32_t n = uint32_t(out.size());
  bool ok = cf && std::fwrite(&n, 4, 1, cf) == 1 && std::fwrite(&sp, 4, 1, cf) == 1;
  for(uint32_t i = 0; ok && i < n; i++) {
    float id;
    std::memcpy(&id, &mat[i], 4);
    ok = std::fwrite(&out[i], 4, 3, cf) == 3 && std::fwrite(&id, 4, 1, cf) == 1;
  }
  if(!ok) throw std::runtime_error("cannot write " + crumbs);
  std::fclose(cf);
  // crumbs.bin と同じ順の欠片番号と、結合がつながった塊の番号 (demo_cookie_latte が塊のままマグへ移す)
  FILE* pf = std::fopen((a.out + "/pieces.bin").c_str(), "wb");
  if(!pf || std::fwrite(&n, 4, 1, pf) != 1 || std::fwrite(piece.data(), 4, n, pf) != n || std::fwrite(body.data(), 4, n, pf) != n) throw std::runtime_error("cannot write pieces.bin");
  std::fclose(pf);
  std::printf("crumbs: %u particles\n", n);
}

int main(int argc, char* argv[]) {
  auto a = argparse::parse<Args>(argc, argv);
  try {
    if(a.solver == "rigid") {
      std::filesystem::create_directories(a.out);
      runRigid(a);
      return 0;
    }
    // mpm の経路では剛体の出力が残っていると描画とマグへの移し替えが取り違えるので消す
    std::filesystem::remove(a.out + "/pieces.bin");
    std::filesystem::remove(a.out + "/frag_def.txt");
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
    const float Rc = kRc, tC = kTC, H = kH;
    float minSdf = 1.0f;
    for(const auto& ck : kCookies) {
      const glm::quat q = glm::rotation(glm::vec3(0, 0, 1), glm::normalize(ck.normal));
      const glm::vec3 o = glm::vec3(kC, kC, kFloor) + ck.c;
      std::vector<glm::vec3> seeds; // ボロノイの粒
      const int nSeeds = int(3.1416f * Rc * Rc * H / (a.grain * a.grain * a.grain)) + 1;
      while(int(seeds.size()) < nSeeds) {
        const glm::vec3 s((2 * U(rng) - 1) * Rc, (2 * U(rng) - 1) * Rc, (U(rng) - 0.5f) * H);
        if(std::hypot(s.x, s.y) < Rc) seeds.push_back(s);
      }
      std::vector<glm::vec3> chips; // チョコ片 (色だけ)
      while(chips.size() < 26) {
        const glm::vec3 s((2 * U(rng) - 1) * Rc, (2 * U(rng) - 1) * Rc, (U(rng) - 0.5f) * H);
        if(std::hypot(s.x, s.y) < Rc) chips.push_back(s);
      }
      for(float lz = -0.5f * H + 0.5f * sp; lz < 0.5f * H; lz += sp)
        for(float ly = -Rc * 1.05f; ly < Rc * 1.05f; ly += sp)
          for(float lx = -Rc * 1.05f; lx < Rc * 1.05f; lx += sp) {
            const bool isCream = std::fabs(lz) < 0.5f * tC;
            const float th = std::atan2(ly, lx);
            const float rim = isCream ? Rc * 0.9f : Rc * (1.0f + 0.025f * std::cos(28.0f * th)); // ビスケットは波形の縁
            if(std::hypot(lx, ly) > rim) continue;
            const glm::vec3 l(lx + (U(rng) - 0.5f) * 0.5f * sp, ly + (U(rng) - 0.5f) * 0.5f * sp, lz);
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
            const float wave = std::sin(310.0f * l.x + 1.7f) * std::sin(270.0f * l.y) + std::sin(590.0f * (l.x + l.y)) * std::sin(430.0f * (l.x - l.y) + 700.0f * l.z);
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
    e.addForce(GravityForce::FromDirection({0.0f, 0.0f, -1.0f}, 9.8f));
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
