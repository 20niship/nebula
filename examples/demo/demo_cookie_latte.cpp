// 砕いたクッキーを入れたマグに、ミルクを注ぐ → ミルクフォーマーで混ぜる → チョコレートを注ぐ → ホイップを絞る (MLS-MPM, SI 実寸)。
// --shot milk|froth|choco|whip を順に実行する。各ショットは前のショットの末尾状態 (state_<shot>.bin) から始まる。
// milk は demo_cookie_crush の出力 (--crumbs の crumbs.bin) を欠片に分けてマグの底へ置く。
// 出力: <out>/<shot>/{milk,crumb,choco,cream,filling}_%05d.nbp と tool.txt (frame x y z angle active)。描画はライブラリの外で行う。
// 欠片とミルクは別の速度場を持つ (MPMEngine の二相。抗力と静水圧近似の浮力で結合)。--drag 0 で単一の速度場に戻る。
// milk_%05d.conc は milk_*.nbp と同じ順の濃度 (0..255)。欠片から溶け出した細かい粉を模した受動スカラーで、描画の色に使う。
// 状態には位置・速度・材料・濃度だけを保存するので、ショットの境目で変形勾配 F は単位行列に戻る (流体と欠片なので見た目への影響は小さい)。
#include "core/Collider.h"
#include "core/Force.h"
#include "engine/mpm/MaterialParams.h"
#include "NbpDump.h"
#include "engine/fragment/FragmentSolver.h"
#include "engine/mpm/MPMEngine.h"
#include "helpers/HeadlessCtx.h"

#include <argparse/argparse.hpp>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <map>
#include <random>
#include <set>

using namespace nebula;

struct Args : public argparse::Args {
  std::string& shot   = kwarg("shot", "milk | froth | choco | whip");
  std::string& out    = kwarg("out", "output root directory").set_default(std::string("out/cookie_latte"));
  std::string& crumbs = kwarg("crumbs", "output directory of demo_cookie_crush (milk shot only; \"none\" = empty mug)").set_default(std::string("out/cookie_crush"));
  float& seconds      = kwarg("seconds", "shot length [s] (0 = shot default)").set_default(0.0f);
  float& fps          = kwarg("fps", "output frame rate").set_default(24.0f);
  float& spacing      = kwarg("spacing", "particle spacing [m]; must be the same for all shots").set_default(0.001f);
  float& wallSoft     = kwarg("wall-soft", "mug wall: width of the band where the wall condition is blended in [grid cells] (0 = binary wall)").set_default(1.0f);
  float& tension      = kwarg("tension", "liquid surface tension sigma [N/m] (0 = off; water is 0.072, milk about 0.05)").set_default(0.06f);
  float& cfl          = kwarg("cfl", "c*dt/dx").set_default(0.3f);
  float& drag         = kwarg("drag", "crumb/liquid relative velocity relaxation time [s] (0 = single velocity field)").set_default(0.05f);
  float& solidRho     = kwarg("crumb-rho", "crumb density [kg/m^3] (0 = shot default)").set_default(0.0f);
  float& friction     = kwarg("crumb-M", "crumb Drucker-Prager friction M").set_default(0.7f);
  float& cohesion     = kwarg("crumb-cohesion", "crumb cohesion [Pa]").set_default(30.0f);
  float& spray        = kwarg("spray", "milk shot: amount of secondary splash droplets and crumb bits (0 = off)").set_default(1.0f);
  float& separation   = kwarg("separation", "minimum liquid particle distance in units of spacing (0 = off)").set_default(0.8f);
};

// マグ: 上に向かって広がる器 (内半径が底 kRBot → 口 kRTop の円錐台。取っ手は描画側だけ)。render_cookie_latte.py と同じ寸法。
// ドメインは一辺 kDom の立方体で、中心軸は (kC, kC)
static constexpr float kDom = 0.16f, kC = 0.08f, kFloor = 0.012f, kRBot = 0.031f, kRTop = 0.040f, kRim = 0.104f, kWall = 0.004f, kTable = 0.004f;
static constexpr float kAway = 0.148f; // 注ぎ口と工具の待機高さ (画面の外)
static float mugRadius(float z) { return glm::mix(kRBot, kRTop, glm::clamp((z - kFloor) / (kRim - kFloor), 0.0f, 1.0f)); }
enum : uint32_t { MILK = 0, CRUMB, CHOCO, CREAM, FILLING, NMAT };
static const char* kMatName[NMAT] = {"milk", "crumb", "choco", "cream", "filling"};

// 計算上の壁の厚み。格子セルの 1.5 倍より薄いと SDF が壁を表せず粒子が抜けるので、粗い解像度では厚くする
static float gWall = kWall;
static float mugSdf(const glm::vec3& p) {
  if(p.z >= kRim) return 1.0f;
  const float r = std::hypot(p.x - kC, p.y - kC);
  const float ri   = mugRadius(p.z);
  const float wall = std::max(ri - r, r - (ri + gWall)); // 壁の外側は空間 (溢れたものは机に落ちる)
  return r < ri + gWall ? std::min(wall, p.z - kFloor) : wall;
}

static float asFloat(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
static uint32_t asUint(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

// 乳棒で砕いた結果 (crumbs.bin) を欠片ごとに分け、向きを変えてマグの底へ 1 つずつ置く。
// 欠片 = 壊れていないビスケットの連結成分。壊れた屑とクリームは 8 mm 角ごとの塊にする。
// 器の中の位置のまま移すと全体が重なって 1 つの塊になるので、1 つずつ下から詰めて置く
struct Crumbs {
  std::vector<glm::vec3> pos;
  std::vector<uint32_t> mat;
  // 塊のまま移した場合のみ: 粒子の塊番号と、欠片ごとの「砕きの初期座標 → マグ内の座標」の剛体変換 (描画が欠片の形を置くのに使う)
  std::vector<uint32_t> body;
  std::vector<float> pieces; // 欠片ごとに qw qx qy qz tx ty tz detached 塊番号 (粒子が無い欠片は -1)
};
static Crumbs loadCrumbs(const std::string& dir, float sp) {
  const std::string path = dir + "/crumbs.bin";
  FILE* f = std::fopen(path.c_str(), "rb");
  uint32_t n = 0;
  float src = 0.0f;
  if(!f || std::fread(&n, 4, 1, f) != 1 || std::fread(&src, 4, 1, f) != 1) throw std::runtime_error("cannot read " + path);
  std::vector<glm::vec3> p(n);
  std::vector<uint32_t> m(n);
  for(uint32_t i = 0; i < n; i++)
    if(std::fread(&p[i], 4, 3, f) != 3 || std::fread(&m[i], 4, 1, f) != 1) throw std::runtime_error("truncated " + path);
  std::fclose(f);
  constexpr uint32_t kSrcCream = 4, kSrcLoose = 5; // demo_cookie_crush の材料番号

  // 連結成分 (union-find)。壊れていないビスケットだけを近傍どうしでつなぐ
  const float link = 1.4f * src;
  std::vector<uint32_t> parent(n);
  for(uint32_t i = 0; i < n; i++) parent[i] = i;
  auto find = [&](uint32_t i) {
    while(parent[i] != i) i = parent[i] = parent[parent[i]];
    return i;
  };
  std::map<std::array<int, 3>, std::vector<uint32_t>> hash;
  for(uint32_t i = 0; i < n; i++) {
    if(m[i] >= kSrcCream) continue;
    const glm::ivec3 c(glm::floor(p[i] / link));
    for(int z = -1; z <= 1; z++)
      for(int y = -1; y <= 1; y++)
        for(int x = -1; x <= 1; x++) {
          const auto it = hash.find({c.x + x, c.y + y, c.z + z});
          if(it == hash.end()) continue;
          for(uint32_t j : it->second)
            if(glm::distance(p[i], p[j]) < link) parent[find(i)] = find(j);
        }
    hash[{c.x, c.y, c.z}].push_back(i);
  }
  std::map<std::array<int, 4>, std::vector<uint32_t>> groups;
  for(uint32_t i = 0; i < n; i++) {
    if(m[i] < kSrcCream) groups[{0, int(find(i)), 0, 0}].push_back(i);
    else {
      const glm::ivec3 c(glm::floor(p[i] / 0.008f));
      groups[{m[i] == kSrcLoose ? 1 : 2, c.x, c.y, c.z}].push_back(i);
    }
  }
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> U(0.0f, 1.0f);
  std::vector<std::vector<uint32_t>> frags;
  for(auto& [key, g] : groups) {
    // 器の中で触れ合っているだけの欠片も 1 つの連結成分になるので、大きなものは移すときに 1.3 cm 前後の角ばった片 (ボロノイ分割) に割る
    const float volume = float(g.size()) * src * src * src;
    const int parts    = std::max(1, int(volume / (0.013f * 0.013f * 0.013f) + 0.5f));
    std::vector<glm::vec3> seeds;
    for(int k = 0; k < parts; k++) seeds.push_back(p[g[size_t(U(rng) * float(g.size() - 1))]]);
    std::vector<std::vector<uint32_t>> split(static_cast<size_t>(parts));
    for(uint32_t i : g) {
      size_t best = 0;
      for(size_t k = 1; k < seeds.size(); k++)
        if(glm::distance(p[i], seeds[k]) < glm::distance(p[i], seeds[best])) best = k;
      split[best].push_back(i);
    }
    for(auto& s : split)
      if(s.size() >= 4) frags.push_back(std::move(s)); // それ未満は粉なので捨てる
  }
  std::stable_sort(frags.begin(), frags.end(), [](const auto& x, const auto& y) { return x.size() > y.size(); });

  std::set<std::array<int, 3>> occupied;
  Crumbs out;
  for(const auto& g : frags) {
    glm::vec3 center(0.0f);
    for(uint32_t i : g) center += p[i] / float(g.size());
    // 大きい欠片は寝かせ (水平軸まわりの傾きを抑える)、小さい欠片は自由に向ける
    const float tilt = (U(rng) - 0.5f) * (g.size() > 500 ? 0.6f : 3.0f), az = 6.2832f * U(rng);
    const glm::quat q = glm::angleAxis(6.2832f * U(rng), glm::vec3(0, 0, 1)) * glm::angleAxis(tilt, glm::vec3(std::cos(az), std::sin(az), 0));
    // 回した欠片をマグの粒子間隔の格子点にする。体積が変わらないよう、元の粒子に近い順に (粒子数 × 体積比) 個だけ埋める
    std::map<std::array<int, 3>, float> near;
    const float r = src;
    for(uint32_t i : g) {
      const glm::vec3 w = q * (p[i] - center);
      const glm::ivec3 lo(glm::ceil((w - r) / sp)), hi(glm::floor((w + r) / sp));
      for(int z = lo.z; z <= hi.z; z++)
        for(int y = lo.y; y <= hi.y; y++)
          for(int x = lo.x; x <= hi.x; x++) {
            const float d = glm::distance(glm::vec3(x, y, z) * sp, w);
            const auto it = near.try_emplace({x, y, z}, d).first;
            it->second    = std::min(it->second, d);
          }
    }
    std::vector<std::pair<float, std::array<int, 3>>> order;
    for(const auto& [c, d] : near) order.push_back({d, c});
    std::sort(order.begin(), order.end());
    order.resize(std::min(order.size(), size_t(float(g.size()) * std::pow(src / sp, 3.0f) + 0.5f)));
    std::vector<std::array<int, 3>> cells;
    for(const auto& o : order) cells.push_back(o.second);
    if(cells.empty()) continue;
    int minZ = 1 << 20;
    float ext = 0.0f;
    for(const auto& c : cells) minZ = std::min(minZ, c[2]), ext = std::max(ext, std::hypot(float(c[0]), float(c[1])) * sp);
    // ランダムな水平位置をいくつか試し、一番低く置ける所に落とす
    const float reach = std::max(0.0f, kRBot - ext - sp);
    const int cx = int(kC / sp), z0 = int(std::ceil(kFloor / sp)) + 1;
    int bestZ = 1 << 20;
    std::array<int, 3> best{};
    for(int trial = 0; trial < 48; trial++) {
      const float rr = reach * std::sqrt(U(rng)), a = 6.2832f * U(rng);
      const int ox = cx + int(std::round(rr * std::cos(a) / sp)), oy = cx + int(std::round(rr * std::sin(a) / sp));
      auto fits = [&](int oz) {
        size_t overlap = 0;
        const size_t allow = cells.size() / 5; // 凹凸が噛み合うぶんの重なりは許す (重なった格子点の粒子は置かない)
        for(const auto& c : cells) {
          const int x = c[0] + ox, y = c[1] + oy, z = c[2] + oz;
          if(std::hypot((x + 0.5f) * sp - kC, (y + 0.5f) * sp - kC) > mugRadius((z + 0.5f) * sp) - sp) return false;
          if(occupied.count({x, y, z}) && ++overlap > allow) return false;
        }
        return true;
      };
      const int top = std::min(bestZ, int(kRim / sp) - minZ);
      for(int oz = z0 - minZ; oz < top; oz++)
        if(fits(oz)) {
          bestZ = oz;
          best  = {ox, oy, oz};
          break;
        }
    }
    if(bestZ == 1 << 20) continue; // 置けない (マグからはみ出す大きさ)
    const uint32_t src0 = m[g[0]];
    for(const auto& c : cells) {
      const int x = c[0] + best[0], y = c[1] + best[1], z = c[2] + best[2];
      if(!occupied.insert({x, y, z}).second) continue;
      out.pos.push_back((glm::vec3(x, y, z) + 0.5f) * sp);
      out.mat.push_back(src0 == kSrcCream ? FILLING : CRUMB);
    }
  }
  std::printf("crumbs: %zu fragments, %zu particles (largest %zu source particles)\n", frags.size(), out.pos.size(), frags.empty() ? size_t(0) : frags[0].size());
  return out;
}

// 剛体で砕いた欠片 (pieces.bin) を、塊のまま剛体としてマグに落とす。粒子間隔が砕きと同じときだけ使える。
// 塊の形は保たれ、位置と向きは FragmentSolver の落下と接触で決まる
static Crumbs dropPieces(const std::string& dir, float sp) {
  const std::string path = dir + "/crumbs.bin", pieces = dir + "/pieces.bin";
  auto open = [](const std::string& p) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if(!f) throw std::runtime_error("cannot read " + p);
    return f;
  };
  FILE* f = open(path);
  uint32_t n = 0, np = 0;
  float src = 0.0f;
  if(std::fread(&n, 4, 1, f) != 1 || std::fread(&src, 4, 1, f) != 1) throw std::runtime_error("cannot read " + path);
  if(std::fabs(src - sp) > 1e-6f) {
    std::fclose(f);
    return {};
  }
  std::vector<glm::vec3> p(n);
  std::vector<uint32_t> m(n), piece(n), body(n);
  for(uint32_t i = 0; i < n; i++)
    if(std::fread(&p[i], 4, 3, f) != 3 || std::fread(&m[i], 4, 1, f) != 1) throw std::runtime_error("truncated " + path);
  std::fclose(f);
  f = open(pieces);
  if(std::fread(&np, 4, 1, f) != 1 || np != n || std::fread(piece.data(), 4, n, f) != n || std::fread(body.data(), 4, n, f) != n) throw std::runtime_error("truncated " + pieces);
  std::fclose(f);
  // 砕きの最後の欠片の姿勢
  std::vector<float> last;
  std::vector<std::string> frames;
  for(const auto& e : std::filesystem::directory_iterator(dir))
    if(e.path().filename().string().rfind("frags_", 0) == 0) frames.push_back(e.path().string());
  std::sort(frames.begin(), frames.end());
  if(frames.empty()) throw std::runtime_error("no frags_*.bin in " + dir);
  f = open(frames.back());
  for(float v; std::fread(&v, 4, 1, f) == 1;) last.push_back(v);
  std::fclose(f);

  std::map<uint32_t, std::vector<uint32_t>> groups;
  for(uint32_t i = 0; i < n; i++) groups[body[i]].push_back(i);
  std::vector<std::vector<uint32_t>> order;
  for(auto& [k, g] : groups) order.push_back(std::move(g));
  std::stable_sort(order.begin(), order.end(), [](const auto& x, const auto& y) { return x.size() > y.size(); });

  constexpr float hs = 0.0015f; // 接触用の球の間隔
  FragmentSolver s;
  s.boundary = [](const glm::vec3& q) { return mugSdf(q); };
  s.friction = 0.6f;
  s.maxSpeed = 0.6f;
  s.airDrag  = 2.0f;
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> U(0.0f, 1.0f);
  std::set<std::array<int, 3>> occupied;
  auto key = [&](const glm::vec3& q) { return std::array<int, 3>{int(std::floor(q.x / hs)), int(std::floor(q.y / hs)), int(std::floor(q.z / hs))}; };
  struct Placed { glm::quat q; glm::vec3 t; const std::vector<uint32_t>* g; };
  std::vector<Placed> placed;
  for(const auto& g : order) {
    glm::vec3 center(0.0f);
    for(uint32_t i : g) center += p[i] / float(g.size());
    std::map<std::array<int, 3>, glm::vec3> balls; // 間隔 hs の格子で間引いた球
    for(uint32_t i : g) balls.try_emplace(key(p[i]), p[i] - center);
    const float tilt = (U(rng) - 0.5f) * (g.size() > 500 ? 1.2f : 3.0f), az = 6.2832f * U(rng);
    const glm::quat q = glm::angleAxis(6.2832f * U(rng), glm::vec3(0, 0, 1)) * glm::angleAxis(tilt, glm::vec3(std::cos(az), std::sin(az), 0));
    float ext = 0.0f, low = 0.0f;
    std::vector<glm::vec3> pts;
    for(const auto& [c, w] : balls) {
      pts.push_back(q * w);
      ext = std::max(ext, std::hypot(pts.back().x, pts.back().y));
      low = std::min(low, pts.back().z);
    }
    // ランダムな水平位置をいくつか試し、ほかの塊と重ならない一番低い所に置いてから落とす
    const float reach = std::max(0.0f, kRBot - ext - hs);
    glm::vec3 best(kC, kC, 1e9f);
    for(int trial = 0; trial < 24; trial++) {
      const float rr = reach * std::sqrt(U(rng)), a = 6.2832f * U(rng);
      glm::vec3 o(kC + rr * std::cos(a), kC + rr * std::sin(a), kFloor + hs - low);
      for(; o.z < std::min(best.z, kDom - 0.03f); o.z += hs) {
        bool free = true;
        for(const auto& w : pts)
          if(occupied.count(key(o + w))) { free = false; break; }
        if(free) break;
      }
      if(o.z < best.z) best = o;
    }
    for(auto& w : pts) w += best, occupied.insert(key(w));
    s.addFragment(pts, 0.5f * hs, 850.0f * float(g.size()) * sp * sp * sp / float(pts.size()));
    placed.push_back({q, best - q * center, &g});
  }
  constexpr float dt = 5e-5f;
  for(int i = 0; i < int(1.5f / dt); i++) s.step(dt, {});

  Crumbs out;
  out.pieces.assign(last.size() / 8 * 9, 0.0f);
  for(size_t i = 8; i < out.pieces.size(); i += 9) out.pieces[i] = -1.0f;
  for(uint32_t b = 0; b < placed.size(); b++) {
    glm::quat sq;
    glm::vec3 st;
    s.pose(b, sq, st);
    const glm::quat q = sq * placed[b].q;
    const glm::vec3 t = sq * placed[b].t + st; // 砕きの最後の座標 → マグ内の座標
    std::set<uint32_t> ids;
    for(uint32_t i : *placed[b].g) {
      out.pos.push_back(q * p[i] + t);
      out.mat.push_back(m[i] == 4 ? FILLING : CRUMB);
      out.body.push_back(b);
      ids.insert(piece[i]);
    }
    for(uint32_t id : ids) {
      const float* v = &last[8 * size_t(id)];
      const glm::quat q0(v[0], v[1], v[2], v[3]);
      const glm::quat qm = q * q0;
      const glm::vec3 tm = q * glm::vec3(v[4], v[5], v[6]) + t;
      const float row[9] = {qm.w, qm.x, qm.y, qm.z, tm.x, tm.y, tm.z, v[7], float(b)};
      std::copy(row, row + 9, out.pieces.begin() + 9 * size_t(id));
    }
  }
  std::printf("crumbs: %zu chunks dropped as rigid bodies, %zu particles\n", placed.size(), out.pos.size());
  return out;
}

// 注ぎの飛沫と舞う欠片。MPM には表面張力が無く液滴がちぎれないので、二次粒子で足す。
// 液面の近くで速く動いているミルク粒子の位置から、その速さに比例した勢いで飛び出し、弾道で落ちて液面に戻ると消える。
// 本体の計算には力を返さない
struct Spray {
  struct Drop { glm::vec3 p, v; bool crumb; };
  std::vector<Drop> drops;
  std::mt19937 rng{23};

  void step(float dt, float amount, float surface, const std::vector<glm::vec4>& pos, const std::vector<glm::vec4>& vel) {
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    for(auto& d : drops) {
      d.v.z -= 9.8f * dt;
      d.v *= 1.0f - 1.5f * dt;
      d.p += d.v * dt;
      const float r = std::hypot(d.p.x - kC, d.p.y - kC), lim = mugRadius(d.p.z) - 0.0015f;
      if(d.p.z < kRim && r > lim) { // 内壁で跳ね返る
        const glm::vec2 n((d.p.x - kC) / r, (d.p.y - kC) / r);
        d.p.x = kC + n.x * lim, d.p.y = kC + n.y * lim;
        const float vn = d.v.x * n.x + d.v.y * n.y;
        d.v.x -= 1.3f * vn * n.x, d.v.y -= 1.3f * vn * n.y;
      }
    }
    std::erase_if(drops, [&](const Drop& d) { return d.p.z < surface - 0.002f && d.v.z < 0.0f; });
    std::vector<uint32_t> fast;
    for(uint32_t i = 0; i < pos.size(); i++) {
      const uint32_t m = asUint(vel[i].w);
      if((m == MILK || m == CRUMB) && pos[i].z > surface - 0.006f && pos[i].z < surface + 0.004f && glm::length(glm::vec3(vel[i])) > 0.22f) fast.push_back(i);
    }
    const int count = fast.empty() ? 0 : int(amount * std::min(3500.0f, 1.5f * float(fast.size())) * dt);
    for(int k = 0; k < count; k++) {
      const uint32_t i   = fast[size_t(U(rng) * float(fast.size() - 1))];
      const float speed  = std::min(glm::length(glm::vec3(vel[i])), 1.2f), a = 6.2832f * U(rng);
      const float out    = speed * (0.1f + 0.3f * U(rng)), up = speed * (0.35f + 0.8f * U(rng) * U(rng));
      const bool isCrumb = asUint(vel[i].w) == CRUMB;
      drops.push_back({glm::vec3(pos[i]) + glm::vec3(0.0f, 0.0f, 0.002f), {out * std::cos(a), out * std::sin(a), up}, isCrumb});
    }
  }
};

struct Shot {
  const char *name, *prev;
  float seconds;
  int pour;               // 注ぐ材料 (-1 = なし)
  float radius, speed, volume; // ノズル半径 [m], 吐出速度 [m/s], 注ぐ量 [m^3]
  float settle = 0.0f;         // 出力を始める前に流しておく時間 [s] (置いた欠片を落ち着かせる)
  // 欠片の密度 [kg/m^3]。注いだ直後は空気を含んでいて浮き、撹拌の頃には吸水して沈む (吸水の過程そのものは解かず、ショットごとに切り替える)
  float crumbRho = 1150.0f;
  bool chunks = false; // 欠片を弾性体にして塊の形を保つ (吸水して崩れる前。撹拌以降は崩れる粒状体)
  float dissolve = 0.0f, diffuse = 0.0f, settleConc = 0.0f; // 欠片に触れたミルクの色 (溶け出した細かい粉の濃度) が増える速さ、広がる速さ、粉が 1 セル沈む速さ [1/s]
};
static const Shot kShots[] = {
  {"milk", nullptr, 3.0f, MILK, 0.0055f, 1.1f, 150e-6f, 0.5f, 850.0f, true},
  {"froth", "milk", 5.8f, -1, 0, 0, 0, 0.0f, 1250.0f, false, 0.8f, 1.2f, 1.3f},
  {"choco", "froth", 2.5f, CHOCO, 0.006f, 0.45f, 68e-6f, 0.0f, 1250.0f},
  {"whip", "choco", 4.6f, CREAM, 0.0135f, 0.14f, 150e-6f, 0.0f, 1250.0f},
};

struct Tool {
  glm::vec3 p{kC, kC, kAway};
  float angle = 0.0f;
};
// ホイップの絞り方。星形の口金で外周から中心へ巻きながら積み、最後に引き上げて角を立てる。
// 絞る速さが口金の移動より速いので、筋は折り重なってひだになる
static constexpr float kPipeStart = 0.1f, kPipeEnd = 3.5f;
static bool piping(float t) { return t > kPipeStart && t < kPipeEnd; }
// 工具の軌道。milk/choco は注ぎ口、whip は渦を巻いて上がる絞り口、froth はフォーマーの頭
static glm::vec3 toolAt(const std::string& shot, float t, float surface) {
  if(shot == "milk") return {kC + 0.012f * std::cos(2.0f * t), kC - 0.012f * std::sin(2.0f * t), kAway};
  if(shot == "choco") return {kC + 0.012f * std::cos(2.5f * t), kC - 0.012f * std::sin(2.5f * t), kAway};
  if(shot == "whip") {
    const float u      = glm::clamp((t - kPipeStart) / (kPipeEnd - kPipeStart), 0.0f, 1.0f);
    // 前半で口の全面を渦で埋め、後半は内側へ寄せながら積み上げる。周回の間隔は筋の太さより狭くして、隣の筋と融合させる
    const float turns  = 6.2831853f * (3.0f * std::min(u / 0.45f, 1.0f) + 1.6f * glm::clamp((u - 0.45f) / 0.3f, 0.0f, 1.0f) + 1.0f * glm::clamp((u - 0.75f) / 0.25f, 0.0f, 1.0f));
    const float ring   = u < 0.45f ? glm::mix(0.022f, 0.005f, u / 0.45f) : u < 0.75f ? glm::mix(0.020f, 0.012f, (u - 0.45f) / 0.3f) : glm::mix(0.013f, 0.0f, glm::smoothstep(0.75f, 0.92f, u));
    const float wobble = 0.0015f * (1.0f - glm::smoothstep(0.85f, 1.0f, u)); // ひだの凹凸
    const float r      = ring + wobble * std::sin(5.0f * turns);
    const float height = 0.012f + 0.014f * glm::smoothstep(0.45f, 0.75f, u) + 0.016f * glm::smoothstep(0.75f, 0.92f, u) +
                         0.022f * glm::smoothstep(0.92f, 1.0f, u) + 0.5f * wobble * std::cos(5.0f * turns);
    return {kC + r * std::cos(turns), kC - r * std::sin(turns), std::min(surface + height + 0.03f * glm::smoothstep(kPipeEnd, kPipeEnd + 0.6f, t), kAway)};
  }
  const float down = glm::smoothstep(0.0f, 0.4f, t), up = glm::smoothstep(3.3f, 4.3f, t), depth = glm::smoothstep(0.6f, 1.4f, t);
  // 底まで沈め、上下に往復しながら壁寄りを回して全体をかき混ぜる
  const float inZ = glm::mix(kFloor + 0.032f, kFloor + 0.020f - 0.012f * std::cos(5.0f * t), depth);
  return {kC + 0.0145f * std::cos(3.5f * t), kC - 0.0145f * std::sin(3.5f * t), glm::mix(glm::mix(kAway, inZ, down), kAway, up)};
}

int main(int argc, char* argv[]) {
  auto a = argparse::parse<Args>(argc, argv);
  try {
    const Shot* sh = nullptr;
    for(const auto& s : kShots)
      if(a.shot == s.name) sh = &s;
    if(!sh) throw std::runtime_error("unknown shot " + a.shot);
    const float sp = a.spacing, cell = 2.0f * sp, Vp = sp * sp * sp;
    gWall = std::max(kWall, 1.5f * cell);
    const float seconds = a.seconds > 0.0f ? a.seconds : sh->seconds;
    const std::string dir = a.out + "/" + a.shot;
    std::filesystem::create_directories(dir);

    // ── 材料 ─────────────────────────────────────────────────────────────
    MaterialParams milk = presetWater(1030.0f, 1.5e5f); // 音速 12 m/s (注ぎの速さの 10 倍) で体積を保つ
    milk.flipOverride   = 0.6f;
    milk.hardening      = 1.0f; // 圧力は現在の密度から (J の履歴を使うと、すき間のある形のまま固まる)
    const float crumbRho = a.solidRho > 0.0f ? a.solidRho : sh->crumbRho;
    MaterialParams crumb = presetSand(5e4f, 0.3f, crumbRho);
    crumb.q_cohesion     = a.cohesion;
    crumb.M_friction     = a.friction;
    if(sh->chunks) crumb.q_cohesion = 3000.0f; // 粘着の強い砂: 降伏するまで弾性で、欠片の形が残る
    // 溶けたチョコソース: 粘い液体。ミルク (1030) より少し軽くして上に層ができる
    MaterialParams choco = presetWater(960.0f, 1.5e5f);
    choco.viscosity      = 2.0f;
    choco.hardening      = 1.0f;
    MaterialParams cream = presetMud(2e4f, 0.35f, 350.0f); // 降伏応力が高く形を保つ
    cream.M_friction     = 0.3f;
    cream.q_cohesion     = 400.0f;
    cream.viscosity      = 1.0f;
    crumb.flipOverride = cream.flipOverride = 1e-6f;
    choco.flipOverride = 0.3f;
    const std::vector<MaterialParams> mats{milk, crumb, choco, cream, crumb}; // FILLING は欠片と同じ物性 (描画色だけ違う)
    float c = 0.0f;
    for(const auto& m : mats) c = std::max(c, std::sqrt((m.model == uint32_t(MaterialModel::FLUID) ? m.bulkK : m.lambda + 2.0f * m.mu) / m.rho0));

    // ── 初期状態 ─────────────────────────────────────────────────────────
    std::vector<glm::vec4> pos, vel;
    std::vector<float> conc; // 粒子ごとの濃度 (ミルクの色)
    if(sh->prev) {
      const std::string in = a.out + "/state_" + sh->prev + ".bin";
      FILE* f = std::fopen(in.c_str(), "rb");
      uint32_t n = 0;
      if(!f || std::fread(&n, 4, 1, f) != 1) throw std::runtime_error("cannot read " + in);
      pos.resize(n);
      vel.resize(n);
      conc.resize(n);
      if(std::fread(pos.data(), 16, n, f) != n || std::fread(vel.data(), 16, n, f) != n || std::fread(conc.data(), 4, n, f) != n) throw std::runtime_error("truncated " + in);
      std::fclose(f);
    } else {
      Crumbs c0;
      if(a.crumbs != "none" && std::filesystem::exists(a.crumbs + "/pieces.bin")) c0 = dropPieces(a.crumbs, sp);
      if(a.crumbs != "none" && c0.pos.empty()) c0 = loadCrumbs(a.crumbs, sp);
      std::filesystem::remove(dir + "/chunks.bin");
      if(!c0.body.empty()) { // 描画用: 欠片の姿勢と、粒子 (crumb, filling の順) の塊番号と初期位置
        FILE* cf = std::fopen((dir + "/chunks.bin").c_str(), "wb");
        const uint32_t npc = uint32_t(c0.pieces.size() / 9);
        bool ok = cf && std::fwrite(&npc, 4, 1, cf) == 1 && std::fwrite(c0.pieces.data(), 4, c0.pieces.size(), cf) == c0.pieces.size();
        for(const uint32_t mat : {uint32_t(CRUMB), uint32_t(FILLING)}) {
          const uint32_t cnt = uint32_t(std::count(c0.mat.begin(), c0.mat.end(), mat));
          ok                 = ok && std::fwrite(&cnt, 4, 1, cf) == 1;
          for(size_t i = 0; ok && i < c0.pos.size(); i++)
            if(c0.mat[i] == mat) ok = std::fwrite(&c0.body[i], 4, 1, cf) == 1 && std::fwrite(&c0.pos[i], 4, 3, cf) == 3;
        }
        if(!ok) throw std::runtime_error("cannot write chunks.bin");
        std::fclose(cf);
        // 描画が欠片の形を作るための定義
        std::filesystem::copy_file(a.crumbs + "/frag_def.txt", dir + "/frag_def.txt", std::filesystem::copy_options::overwrite_existing);
      }
      for(size_t i = 0; i < c0.pos.size(); i++) {
        pos.emplace_back(c0.pos[i], Vp);
        vel.emplace_back(0.0f, 0.0f, 0.0f, asFloat(c0.mat[i]));
      }
    }
    // 液面の高さ (絞り口の高さに使う): 粒子の z の上位 2%
    float surface = kFloor;
    if(!pos.empty()) {
      std::vector<float> zs;
      for(const auto& p : pos) zs.push_back(p.z);
      std::sort(zs.begin(), zs.end());
      surface = zs[size_t(0.98f * float(zs.size() - 1))];
    }

    // ノズル断面の格子 (1 層分)
    std::vector<glm::vec2> disc;
    for(float y = -sh->radius + 0.5f * sp; y < sh->radius; y += sp)
      for(float x = -sh->radius + 0.5f * sp; x < sh->radius; x += sp) {
        // ホイップの口金は星形 (7 山)。絞り出した筋に縦のひだが残る
        const float r = sh->pour == CREAM ? sh->radius * (0.68f + 0.32f * std::cos(7.0f * std::atan2(y, x))) : sh->radius;
        if(std::hypot(x, y) < r) disc.emplace_back(x, y);
      }
    const uint32_t pourMax = sh->pour < 0 ? 0u : uint32_t(sh->volume / Vp);
    std::printf("shot %s: %zu particles + up to %u poured, c %.1f m/s, surface %.3f\n", sh->name, pos.size(), pourMax, c, surface);

    HeadlessCtx ctx;
    ctx.init();
    MPMEngine e;
    e.domainSize   = glm::vec3(kDom);
    e.cellSize     = cell;
    e.maxParticles = uint32_t(pos.size()) + pourMax;
    e.setFixedPointScale(2e7f * 0.13f / (1030.0f * Vp));
    e.separation     = a.separation * sp;
    e.separationMask = (1u << MILK) | (1u << CHOCO) | (1u << CRUMB) | (1u << FILLING);
    if(a.drag > 0.0f) { // 欠片は別の速度場にして、ミルクの中を沈んだり舞い上がったりできるようにする
      e.solidMask     = (1u << CRUMB) | (1u << FILLING);
      e.dragTime      = a.drag;
      e.phaseFluidRho = 1030.0f;
      e.phaseSolidRho = crumbRho;
      e.dissolveRate  = sh->dissolve;
      e.diffuseRate   = sh->diffuse;
      e.settleRate    = sh->settleConc;
      e.settleFloor   = kFloor;
      e.surfaceTension = a.tension;
    }
    e.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADER_DIR);
    e.flip_ratio = 0.5f; // 旧速度バッファを有効にする (混合率は材料ごと)
    e.addForce(GravityForce::FromDirection({0.0f, 0.0f, -1.0f}, 9.8f));
    e.setMaterials(mats);

    LocalMeshSDF grid;
    const uint32_t res = uint32_t(std::round(kDom / cell));
    grid.res      = res;
    grid.cellSize = cell;
    // シェーダの参照は data[i] を localMin + i*cell の値として読むので、セル中心で埋めるなら localMin を半セルずらす
    grid.localMin = glm::vec3(0.5f * cell);
    grid.data.resize(size_t(res) * res * res);
    for(uint32_t z = 0; z < res; z++)
      for(uint32_t y = 0; y < res; y++)
        for(uint32_t x = 0; x < res; x++) grid.data[(size_t(z) * res + y) * res + x] = mugSdf((glm::vec3(x, y, z) + 0.5f) * cell);
    const uint32_t sdfIdx = e.uploadColliderMeshSDF(grid);
    e.appendParticles(pos, vel);
    e.setConcentration(conc);
    // 前のショットの F・応力・APIC (state_<shot>.f.bin)。あれば変形の状態も引き継ぐ
    if(sh->prev) {
      if(FILE* f = std::fopen((a.out + "/state_" + sh->prev + ".f.bin").c_str(), "rb")) {
        std::vector<std::vector<uint8_t>> state;
        for(const auto& [buf, stride] : e.getStateBuffers()) {
          state.emplace_back(pos.size() * stride);
          if(std::fread(state.back().data(), 1, state.back().size(), f) != state.back().size()) throw std::runtime_error("truncated state f.bin");
        }
        std::fclose(f);
        e.setState(state);
      }
    }

    Spray spray;
    const bool splash   = a.shot == "milk" && a.spray > 0.0f;
    const float dtFrame = 1.0f / a.fps;
    const int blocks    = int(std::ceil(dtFrame / 0.001f)); // 工具と注ぎ口は 1ms ごとに更新
    const int sub       = std::max(1, int(std::ceil(dtFrame / blocks / (a.cfl * cell / c))));
    e.numSubsteps       = sub;
    const int frames    = int(std::round(seconds * a.fps));
    std::printf("%d frames, %d blocks x %d substeps, %d settle frames\n", frames, blocks, sub, int(std::round(sh->settle * a.fps)));

    FILE* log = std::fopen((dir + "/tool.txt").c_str(), "w");
    std::mt19937 jitterRng(11); // 吐出する粒子を少しずらす (格子のまま出すと流れの表面に縞が出る)
    std::uniform_real_distribution<float> jitter(-0.2f * sp, 0.2f * sp);
    const auto t0 = std::chrono::steady_clock::now();
    float t = 0.0f, travelled = 0.0f, angle = 0.0f;
    uint32_t poured = 0;
    bool active = false;
    std::vector<glm::vec4> mp[NMAT], mv[NMAT], np, nv;
    const uint32_t initial = e.liveParticleCount(); // このショットで注いだ数はここからの増分
    const int settleFrames = int(std::round(sh->settle * a.fps)); // f < 0 は出力しない静定 (t も負)
    t                      = -float(settleFrames) * dtFrame;
    // 口金は直下のクリームの頂上より上に保つ。埋まったまま吐出すると、粒子が同じ場所に重なって生まれ、体積が失われる
    float moundTop = 0.0f, rise = 0.0f;
    for(int f = -settleFrames; f <= frames; f++) {
      if(f > -settleFrames)
        for(int b = 0; b < blocks; b++) {
          const float dt = dtFrame / blocks;
          glm::vec3 h = toolAt(a.shot, t, surface), v = (toolAt(a.shot, t + dt, surface) - h) / dt;
          if(a.shot == "whip" && piping(t)) {
            const float target = std::max(0.0f, std::min(moundTop + 0.003f, kAway) - h.z);
            rise += std::clamp(target - rise, -0.03f * dt, 0.08f * dt);
          }
          h.z += rise;
          active = false;
          if(sh->pour >= 0 && t > 0.1f && (sh->pour != CREAM || piping(t)) && poured + disc.size() <= pourMax) {
            active = true;
            // 星形の口金は進みながら少し回す (筋がねじれて重なる)
            const float twist = sh->pour == CREAM ? 4.0f * t : 0.0f, ct = std::cos(twist), st = std::sin(twist);
            // 液体の注ぎは手元の揺れで流量と向きがわずかに脈動する。Rayleigh-Plateau で最も育つ波長 (約 9a) に対応する周波数を含める
            const bool liquid = sh->pour != CREAM;
            const float fr    = 6.2832f * sh->speed / (9.0f * sh->radius);
            const float pulse = liquid ? 1.0f + 0.04f * std::sin(fr * t) + 0.025f * std::sin(0.37f * fr * t + 1.3f) : 1.0f;
            const glm::vec2 sway = liquid ? 0.02f * glm::vec2(std::sin(0.61f * fr * t), std::sin(0.43f * fr * t + 2.0f)) : glm::vec2(0.0f);
            travelled += sh->speed * pulse * dt;
            np.clear();
            nv.clear();
            while(travelled >= sp && poured + disc.size() <= pourMax) {
              travelled -= sp;
              // ホイップは絞り終わりに口を細くして、先のとがった角にする
              const float nozzle = sh->pour == CREAM ? sh->radius * glm::mix(1.0f, 0.25f, glm::smoothstep(kPipeEnd - 0.45f, kPipeEnd, t)) : sh->radius;
              for(const auto& d : disc) {
                if(glm::length(d) > nozzle) continue;
                // 液体は層の間隔いっぱいまでずらす (層のまま落ちると、伸びた流れに輪の縞が残る)
                const float k = sh->pour == CREAM ? 1.0f : 2.5f;
                np.emplace_back(h.x + ct * d.x + st * d.y + jitter(jitterRng), h.y - st * d.x + ct * d.y + jitter(jitterRng), h.z - travelled + k * jitter(jitterRng), Vp);
                nv.emplace_back(sway.x, sway.y, -sh->speed * pulse, asFloat(uint32_t(sh->pour)));
              }
              poured = e.liveParticleCount() - initial + uint32_t(np.size());
            }
            if(!np.empty()) e.appendParticles(np, nv);
          }
          ColliderSet cols;
          cols.addMeshSDF(sdfIdx, grid, glm::vec3(0.0f), glm::quat(1, 0, 0, 0), {0, 0, 0}, {0, 0, 0}, 0.0f, 0.05f, a.wallSoft * cell);
          cols.addPlane({kC, kC, kTable}, {0, 0, 1}, 0.0f, 0.5f);
          if(a.shot == "froth") {
            const float omega = 55.0f * glm::smoothstep(0.3f, 0.6f, t) * (1.0f - glm::smoothstep(2.7f, 3.3f, t)); // 回転を止めてから引き上げる (回したまま抜くと中身が飛び散る)
            const glm::quat q = glm::angleAxis(angle, glm::vec3(0, 0, 1));
            const glm::vec3 w(0.0f, 0.0f, omega);
            cols.addCylinder(h + glm::vec3(0, 0, 0.045f), 0.002f, 0.043f, 0.0f, 0.2f, v, glm::quat(1, 0, 0, 0), w);
            // 4 枚の傾けた羽根。傾きの向きで上下の流れが決まる (この向きだと上下がよく入れ替わり、逆向きはほとんど混ざらない)
            for(int k = 0; k < 4; k++) {
              const glm::quat yaw = q * glm::angleAxis(1.5707963f * float(k), glm::vec3(0, 0, 1));
              const glm::vec3 off = yaw * glm::vec3(0.0075f, 0.0f, 0.0f);
              cols.addBox(h + off, {0.0065f, 0.0013f, 0.0045f}, 0.0f, 0.0f, v + glm::cross(w, off), yaw * glm::angleAxis(-0.7f, glm::vec3(1, 0, 0)), w);
            }
            angle += omega * dt;
          }
          e.setColliders(cols);
          VkCommandBuffer cmd = ctx.beginCmd();
          e.step(cmd, dt);
          ctx.submitCmd(cmd);
          t += dt;
        }
      if(f < 0) continue;
      const uint32_t N = e.liveParticleCount();
      pos.resize(N);
      vel.resize(N);
      if(N) { // 空のマグから始めるときのフレーム 0 は粒子が無い
        ctx.readBuffer(e.getPositionBuffer(), 0, pos.data(), size_t(N) * 16);
        ctx.readBuffer(e.getVelocityBuffer(), 0, vel.data(), size_t(N) * 16);
      }
      if(splash) { // 液面の高さはミルク粒子の z の上位 3%
        std::vector<float> zs;
        for(uint32_t i = 0; i < N; i++)
          if(asUint(vel[i].w) == MILK && pos[i].z < kRim) zs.push_back(pos[i].z);
        if(!zs.empty()) {
          const size_t at = size_t(0.97f * float(zs.size() - 1));
          std::nth_element(zs.begin(), zs.begin() + at, zs.end());
          for(int i = 0; i < 4; i++) spray.step(dtFrame / 4, a.spray, zs[at], pos, vel);
        }
        std::vector<glm::vec4> dp[2], dv[2];
        for(const auto& d : spray.drops) dp[d.crumb].emplace_back(d.p, 0.0f), dv[d.crumb].emplace_back(d.v, 0.0f);
        for(int k = 0; k < 2; k++) {
          char sprayPath[512];
          std::snprintf(sprayPath, sizeof sprayPath, "%s/%s_%05d.nbp", dir.c_str(), k ? "spraycrumb" : "spray", f);
          writeNbp(sprayPath, dp[k], dv[k], glm::vec3(0.0f), glm::vec3(kDom), 1.0f);
        }
      }
      std::vector<float> alpha(2 * size_t(N));
      if(N) ctx.readBuffer(e.getConcentrationBuffer(), 0, alpha.data(), alpha.size() * sizeof(float));
      conc.resize(N);
      std::vector<uint8_t> milkConc; // milk_*.nbp と同じ順
      for(uint32_t m = 0; m < NMAT; m++) mp[m].clear(), mv[m].clear();
      float vmax = 0.0f, ztop[NMAT] = {}, zsum[NMAT] = {};
      uint32_t outside = 0, bad = 0;
      for(uint32_t i = 0; i < N; i++) {
        const uint32_t m = std::min(asUint(vel[i].w), uint32_t(NMAT - 1));
        mp[m].push_back(pos[i]);
        mv[m].push_back(vel[i]);
        conc[i] = alpha[2 * i];
        if(m == MILK) milkConc.push_back(uint8_t(std::clamp(conc[i], 0.0f, 1.0f) * 255.0f + 0.5f));
        const float s = glm::length(glm::vec3(vel[i]));
        if(!std::isfinite(s + pos[i].z)) { bad++; continue; }
        vmax = std::max(vmax, s);
        ztop[m] = std::max(ztop[m], pos[i].z);
        zsum[m] += pos[i].z;
        outside += std::hypot(pos[i].x - kC, pos[i].y - kC) > mugRadius(pos[i].z) + 0.003f || pos[i].z < kFloor - 0.003f;
      }
      char path[512];
      for(uint32_t m = 0; m < NMAT; m++) {
        std::snprintf(path, sizeof path, "%s/%s_%05d.nbp", dir.c_str(), kMatName[m], f);
        writeNbp(path, mp[m], mv[m], glm::vec3(0.0f), glm::vec3(kDom), 1.0f);
      }
      std::snprintf(path, sizeof path, "%s/milk_%05d.conc", dir.c_str(), f);
      if(FILE* cf = std::fopen(path, "wb")) {
        std::fwrite(milkConc.data(), 1, milkConc.size(), cf);
        std::fclose(cf);
      }
      glm::vec3 h = toolAt(a.shot, t, surface);
      if(a.shot == "whip") {
        std::vector<float> zs;
        for(uint32_t i = 0; i < N; i++)
          if(asUint(vel[i].w) == CREAM && std::hypot(pos[i].x - h.x, pos[i].y - h.y) < 0.012f) zs.push_back(pos[i].z);
        moundTop = 0.0f;
        if(zs.size() > 50) {
          const size_t at = size_t(0.97f * float(zs.size() - 1));
          std::nth_element(zs.begin(), zs.begin() + at, zs.end());
          moundTop = zs[at];
        }
      }
      h.z += rise;
      std::fprintf(log, "%d %f %f %f %f %d\n", f, h.x, h.y, h.z, angle, int(active));
      std::fflush(log);
      std::printf("frame %d/%d  n %u  vmax %.2f  outside %u  nan %u ", f, frames, N, vmax, outside, bad);
      for(uint32_t m = 0; m < NMAT; m++)
        if(!mp[m].empty()) std::printf(" %s:%.3f/%.3f", kMatName[m], zsum[m] / float(mp[m].size()), ztop[m]);
      std::printf("  %.1fs\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      std::fflush(stdout);
      if(bad) throw std::runtime_error("diverged");
    }
    std::fclose(log);
    const std::string st = a.out + "/state_" + a.shot + ".bin";
    FILE* f = std::fopen(st.c_str(), "wb");
    const uint32_t n = uint32_t(pos.size());
    if(!f || std::fwrite(&n, 4, 1, f) != 1 || std::fwrite(pos.data(), 16, n, f) != n || std::fwrite(vel.data(), 16, n, f) != n || std::fwrite(conc.data(), 4, n, f) != n) throw std::runtime_error("cannot write " + st);
    std::fclose(f);
    f = std::fopen((a.out + "/state_" + a.shot + ".f.bin").c_str(), "wb");
    if(!f) throw std::runtime_error("cannot write state f.bin");
    for(const auto& [buf, stride] : e.getStateBuffers()) {
      std::vector<uint8_t> data(size_t(n) * stride);
      ctx.readBuffer(buf, 0, data.data(), data.size());
      if(std::fwrite(data.data(), 1, data.size(), f) != data.size()) throw std::runtime_error("cannot write state f.bin");
    }
    std::fclose(f);
    e.cleanup();
    ctx.cleanup();
  } catch(const std::exception& ex) {
    std::fprintf(stderr, "Fatal: %s\n", ex.what());
    return 1;
  }
  return 0;
}
