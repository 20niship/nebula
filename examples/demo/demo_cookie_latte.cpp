// 砕いたクッキーを入れたマグに、ミルクを注ぐ → ミルクフォーマーで混ぜる → チョコレートを注ぐ → ホイップを絞る (MLS-MPM, SI 実寸)。
// --shot milk|froth|choco|whip を順に実行する。各ショットは前のショットの末尾状態 (state_<shot>.bin) から始まる。
// milk は demo_cookie_crush の出力 (--crumbs の crumbs.bin) を欠片に分けてマグの底へ置く。
// 出力: <out>/<shot>/{milk,crumb,choco,cream,filling}_%05d.nbp と tool.txt (frame x y z angle active)。描画はライブラリの外で行う。
// 欠片とミルクは別の速度場を持つ (MPMEngine の二相。抗力と静水圧近似の浮力で結合)。--drag 0 で単一の速度場に戻る。
// milk_%05d.conc は milk_*.nbp と同じ順の濃度 (0..255)。欠片から溶け出した細かい粉を模した受動スカラーで、描画の色に使う。
// 状態には位置・速度・材料・濃度だけを保存するので、ショットの境目で変形勾配 F は単位行列に戻る (流体と欠片なので見た目への影響は小さい)。
#include "Collider.h"
#include "Force.h"
#include "MaterialParams.h"
#include "NbpDump.h"
#include "engine/MPMEngine.h"
#include "helpers/HeadlessCtx.h"

#include <argparse/argparse.hpp>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <map>
#include <random>
#include <set>

struct Args : public argparse::Args {
  std::string& shot   = kwarg("shot", "milk | froth | choco | whip");
  std::string& out    = kwarg("out", "output root directory").set_default(std::string("out/cookie_latte"));
  std::string& crumbs = kwarg("crumbs", "output directory of demo_cookie_crush (milk shot only; \"none\" = empty mug)").set_default(std::string("out/cookie_crush"));
  float& seconds      = kwarg("seconds", "shot length [s] (0 = shot default)").set_default(0.0f);
  float& fps          = kwarg("fps", "output frame rate").set_default(24.0f);
  float& spacing      = kwarg("spacing", "particle spacing [m]; must be the same for all shots").set_default(0.001f);
  float& cfl          = kwarg("cfl", "c*dt/dx").set_default(0.3f);
  float& drag         = kwarg("drag", "crumb/liquid relative velocity relaxation time [s] (0 = single velocity field)").set_default(0.05f);
  float& solidRho     = kwarg("crumb-rho", "crumb density [kg/m^3] (0 = shot default)").set_default(0.0f);
  float& friction     = kwarg("crumb-M", "crumb Drucker-Prager friction M").set_default(0.7f);
  float& cohesion     = kwarg("crumb-cohesion", "crumb cohesion [Pa]").set_default(30.0f);
  float& separation   = kwarg("separation", "minimum liquid particle distance in units of spacing (0 = off)").set_default(0.8f);
};

// マグ: 内半径 kR の円筒 (取っ手は描画側だけ)。ドメインは一辺 kDom の立方体で、中心軸は (kC, kC)
static constexpr float kDom = 0.128f, kC = 0.064f, kFloor = 0.012f, kR = 0.038f, kRim = 0.097f, kWall = 0.006f, kTable = 0.004f;
enum : uint32_t { MILK = 0, CRUMB, CHOCO, CREAM, FILLING, NMAT };
static const char* kMatName[NMAT] = {"milk", "crumb", "choco", "cream", "filling"};

static float mugSdf(const glm::vec3& p) {
  if(p.y >= kRim) return 1.0f;
  const float r = std::hypot(p.x - kC, p.z - kC);
  const float wall = std::max(kR - r, r - (kR + kWall)); // 壁の外側は空間 (溢れたものは机に落ちる)
  return r < kR + kWall ? std::min(wall, p.y - kFloor) : wall;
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
  std::vector<std::vector<uint32_t>> frags;
  for(auto& [key, g] : groups)
    if(g.size() >= 4) frags.push_back(std::move(g)); // それ未満は粉なので捨てる
  std::stable_sort(frags.begin(), frags.end(), [](const auto& x, const auto& y) { return x.size() > y.size(); });

  std::mt19937 rng(7);
  std::uniform_real_distribution<float> U(0.0f, 1.0f);
  std::set<std::array<int, 3>> occupied;
  Crumbs out;
  for(const auto& g : frags) {
    glm::vec3 center(0.0f);
    for(uint32_t i : g) center += p[i] / float(g.size());
    // 大きい欠片は寝かせ (水平軸まわりの傾きを抑える)、小さい欠片は自由に向ける
    const float tilt = (U(rng) - 0.5f) * (g.size() > 500 ? 0.6f : 3.0f), az = 6.2832f * U(rng);
    const glm::quat q = glm::angleAxis(6.2832f * U(rng), glm::vec3(0, 1, 0)) * glm::angleAxis(tilt, glm::vec3(std::cos(az), 0, std::sin(az)));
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
    int minY = 1 << 20;
    float ext = 0.0f;
    for(const auto& c : cells) minY = std::min(minY, c[1]), ext = std::max(ext, std::hypot(float(c[0]), float(c[2])) * sp);
    // ランダムな水平位置をいくつか試し、一番低く置ける所に落とす
    const float reach = std::max(0.0f, kR - ext - sp);
    const int cx = int(kC / sp), y0 = int(std::ceil(kFloor / sp)) + 1;
    int bestY = 1 << 20;
    std::array<int, 3> best{};
    for(int trial = 0; trial < 48; trial++) {
      const float rr = reach * std::sqrt(U(rng)), a = 6.2832f * U(rng);
      const int ox = cx + int(std::round(rr * std::cos(a) / sp)), oz = cx + int(std::round(rr * std::sin(a) / sp));
      auto fits = [&](int oy) {
        size_t overlap = 0;
        const size_t allow = cells.size() / 5; // 凹凸が噛み合うぶんの重なりは許す (重なった格子点の粒子は置かない)
        for(const auto& c : cells) {
          const int x = c[0] + ox, y = c[1] + oy, z = c[2] + oz;
          if(std::hypot((x + 0.5f) * sp - kC, (z + 0.5f) * sp - kC) > kR - sp) return false;
          if(occupied.count({x, y, z}) && ++overlap > allow) return false;
        }
        return true;
      };
      const int top = std::min(bestY, int(kRim / sp) - minY);
      for(int oy = y0 - minY; oy < top; oy++)
        if(fits(oy)) {
          bestY = oy;
          best  = {ox, oy, oz};
          break;
        }
    }
    if(bestY == 1 << 20) continue; // 置けない (マグからはみ出す大きさ)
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

struct Shot {
  const char *name, *prev;
  float seconds;
  int pour;               // 注ぐ材料 (-1 = なし)
  float radius, speed, volume; // ノズル半径 [m], 吐出速度 [m/s], 注ぐ量 [m^3]
  float settle = 0.0f;         // 出力を始める前に流しておく時間 [s] (置いた欠片を落ち着かせる)
  // 欠片の密度 [kg/m^3]。注いだ直後は空気を含んでいて浮き、撹拌の頃には吸水して沈む (吸水の過程そのものは解かず、ショットごとに切り替える)
  float crumbRho = 1150.0f;
  float dissolve = 0.0f, diffuse = 0.0f; // 欠片に触れたミルクの色 (溶け出した細かい粉の濃度) が増える速さと広がる速さ [1/s]
};
static const Shot kShots[] = {
  {"milk", nullptr, 3.0f, MILK, 0.008f, 0.5f, 150e-6f, 0.5f, 850.0f, 0.05f, 0.1f},
  {"froth", "milk", 3.4f, -1, 0, 0, 0, 0.0f, 1150.0f, 2.0f, 1.5f},
  {"choco", "froth", 2.5f, CHOCO, 0.006f, 0.45f, 80e-6f, 0.0f, 1150.0f, 0.05f, 0.05f},
  {"whip", "choco", 3.0f, CREAM, 0.009f, 0.22f, 110e-6f, 0.0f, 1150.0f, 0.0f, 0.02f},
};

struct Tool {
  glm::vec3 p{kC, 0.115f, kC};
  float angle = 0.0f;
};
// 工具の軌道。milk/choco は注ぎ口、whip は渦を巻いて上がる絞り口、froth はフォーマーの頭
static glm::vec3 toolAt(const std::string& shot, float t, float surface) {
  if(shot == "milk") return {kC + 0.008f * std::cos(2.0f * t), 0.115f, kC + 0.008f * std::sin(2.0f * t)};
  if(shot == "choco") return {kC + 0.010f * std::cos(2.5f * t), 0.115f, kC + 0.010f * std::sin(2.5f * t)};
  if(shot == "whip") {
    // 外周から中心へ巻きながら上がる。口金の周速を吐出速度に近づけ、太いまま置かれるようにする
    const float u = std::min(t / 2.6f, 1.0f), r = 0.027f * (1.0f - 0.85f * u), a = 8.0f * t + 4.0f * t * u;
    return {kC + r * std::cos(a), std::min(surface + 0.010f + 0.036f * u, 0.122f), kC + r * std::sin(a)};
  }
  const float down = glm::smoothstep(0.0f, 0.4f, t), up = glm::smoothstep(2.3f, 3.3f, t), depth = glm::smoothstep(0.6f, 1.4f, t);
  // 底まで沈め、上下に往復しながら壁寄りを回して全体をかき混ぜる
  const float inY = glm::mix(kFloor + 0.032f, kFloor + 0.020f - 0.012f * std::cos(5.0f * t), depth);
  return {kC + 0.019f * std::cos(3.5f * t), glm::mix(glm::mix(0.115f, inY, down), 0.115f, up), kC + 0.019f * std::sin(3.5f * t)};
}

int main(int argc, char* argv[]) {
  auto a = argparse::parse<Args>(argc, argv);
  try {
    const Shot* sh = nullptr;
    for(const auto& s : kShots)
      if(a.shot == s.name) sh = &s;
    if(!sh) throw std::runtime_error("unknown shot " + a.shot);
    const float sp = a.spacing, cell = 2.0f * sp, Vp = sp * sp * sp;
    const float seconds = a.seconds > 0.0f ? a.seconds : sh->seconds;
    const std::string dir = a.out + "/" + a.shot;
    std::filesystem::create_directories(dir);

    // ── 材料 ─────────────────────────────────────────────────────────────
    MaterialParams milk = presetWater(1030.0f, 5e4f);
    milk.flipOverride   = 0.6f;
    milk.hardening      = 1.0f; // 圧力は現在の密度から (J の履歴を使うと、すき間のある形のまま固まる)
    const float crumbRho = a.solidRho > 0.0f ? a.solidRho : sh->crumbRho;
    MaterialParams crumb = presetSand(5e4f, 0.3f, crumbRho);
    crumb.q_cohesion     = a.cohesion;
    crumb.M_friction     = a.friction;
    MaterialParams choco = presetMud(3e4f, 0.4f, 700.0f); // 泡立てたチョコ (ムース状): ミルクより軽いので上に層ができる
    choco.M_friction     = 0.01f;
    choco.q_cohesion     = 25.0f;
    choco.viscosity      = 1.5f;
    MaterialParams cream = presetMud(2e4f, 0.35f, 350.0f); // 降伏応力が高く形を保つ
    cream.M_friction     = 0.3f;
    cream.q_cohesion     = 500.0f;
    cream.viscosity      = 1.0f;
    crumb.flipOverride = choco.flipOverride = cream.flipOverride = 1e-6f;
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
      const Crumbs c0 = a.crumbs == "none" ? Crumbs{} : loadCrumbs(a.crumbs, sp);
      for(size_t i = 0; i < c0.pos.size(); i++) {
        pos.emplace_back(c0.pos[i], Vp);
        vel.emplace_back(0.0f, 0.0f, 0.0f, asFloat(c0.mat[i]));
      }
    }
    // 液面の高さ (絞り口の高さに使う): 粒子の y の上位 2%
    float surface = kFloor;
    if(!pos.empty()) {
      std::vector<float> ys;
      for(const auto& p : pos) ys.push_back(p.y);
      std::sort(ys.begin(), ys.end());
      surface = ys[size_t(0.98f * float(ys.size() - 1))];
    }

    // ノズル断面の格子 (1 層分)
    std::vector<glm::vec2> disc;
    for(float z = -sh->radius + 0.5f * sp; z < sh->radius; z += sp)
      for(float x = -sh->radius + 0.5f * sp; x < sh->radius; x += sp) {
        // ホイップの口金は星形 (6 山)。絞り出した筋に角が残る
        const float r = sh->pour == CREAM ? sh->radius * (0.7f + 0.3f * std::cos(6.0f * std::atan2(z, x))) : sh->radius;
        if(std::hypot(x, z) < r) disc.emplace_back(x, z);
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
    }
    e.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADER_DIR);
    e.flip_ratio = 0.5f; // 旧速度バッファを有効にする (混合率は材料ごと)
    e.addForce(GravityForce::FromDirection({0.0f, -1.0f, 0.0f}, 9.8f));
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

    const float dtFrame = 1.0f / a.fps;
    const int blocks    = int(std::ceil(dtFrame / 0.001f)); // 工具と注ぎ口は 1ms ごとに更新
    const int sub       = std::max(1, int(std::ceil(dtFrame / blocks / (a.cfl * cell / c))));
    e.numSubsteps       = sub;
    const int frames    = int(std::round(seconds * a.fps));
    std::printf("%d frames, %d blocks x %d substeps\n", frames, blocks, sub);

    FILE* log = std::fopen((dir + "/tool.txt").c_str(), "w");
    const auto t0 = std::chrono::steady_clock::now();
    float t = 0.0f, travelled = 0.0f, angle = 0.0f;
    uint32_t poured = 0;
    bool active = false;
    std::vector<glm::vec4> mp[NMAT], mv[NMAT], np, nv;
    const int settleFrames = int(std::round(sh->settle * a.fps)); // f < 0 は出力しない静定 (t も負)
    t                      = -float(settleFrames) * dtFrame;
    for(int f = -settleFrames; f <= frames; f++) {
      if(f > -settleFrames)
        for(int b = 0; b < blocks; b++) {
          const float dt = dtFrame / blocks;
          const glm::vec3 h = toolAt(a.shot, t, surface), v = (toolAt(a.shot, t + dt, surface) - h) / dt;
          active = false;
          if(sh->pour >= 0 && t > 0.1f && poured + disc.size() <= pourMax) {
            active = true;
            // 星形の口金は進みながら少し回す (筋がねじれて重なる)
            const float twist = sh->pour == CREAM ? 4.0f * t : 0.0f, ct = std::cos(twist), st = std::sin(twist);
            travelled += sh->speed * dt;
            np.clear();
            nv.clear();
            while(travelled >= sp && poured + disc.size() <= pourMax) {
              travelled -= sp;
              for(const auto& d : disc) {
                np.emplace_back(h.x + ct * d.x - st * d.y, h.y - travelled, h.z + st * d.x + ct * d.y, Vp);
                nv.emplace_back(0.0f, -sh->speed, 0.0f, asFloat(uint32_t(sh->pour)));
              }
              poured += uint32_t(disc.size());
            }
            if(!np.empty()) e.appendParticles(np, nv);
          }
          ColliderSet cols;
          cols.addMeshSDF(sdfIdx, grid, glm::vec3(0.0f), glm::quat(1, 0, 0, 0), {0, 0, 0}, {0, 0, 0}, 0.0f, 0.05f);
          cols.addPlane({kC, kTable, kC}, {0, 1, 0}, 0.0f, 0.5f);
          if(a.shot == "froth") {
            const float omega = 55.0f * glm::smoothstep(0.3f, 0.6f, t) * (1.0f - glm::smoothstep(1.7f, 2.3f, t)); // 回転を止めてから引き上げる (回したまま抜くと中身が飛び散る)
            const glm::quat q = glm::angleAxis(angle, glm::vec3(0, 1, 0));
            const glm::vec3 w(0.0f, omega, 0.0f);
            cols.addCylinder(h + glm::vec3(0, 0.045f, 0), 0.002f, 0.043f, 0.0f, 0.2f, v, glm::quat(1, 0, 0, 0), w);
            // 4 枚の傾けた羽根。回転で液を下へ押し、底から外側へ回り込む上下の流れを作る
            for(int k = 0; k < 4; k++) {
              const glm::quat yaw = q * glm::angleAxis(1.5707963f * float(k), glm::vec3(0, 1, 0));
              const glm::vec3 off = yaw * glm::vec3(0.0075f, 0.0f, 0.0f);
              cols.addBox(h + off, {0.0065f, 0.0045f, 0.0013f}, 0.0f, 0.0f, v + glm::cross(w, off), yaw * glm::angleAxis(0.7f, glm::vec3(1, 0, 0)), w);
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
      std::vector<float> alpha(2 * size_t(N));
      if(N) ctx.readBuffer(e.getConcentrationBuffer(), 0, alpha.data(), alpha.size() * sizeof(float));
      conc.resize(N);
      std::vector<uint8_t> milkConc; // milk_*.nbp と同じ順
      for(uint32_t m = 0; m < NMAT; m++) mp[m].clear(), mv[m].clear();
      float vmax = 0.0f, ytop[NMAT] = {}, ysum[NMAT] = {};
      uint32_t outside = 0, bad = 0;
      for(uint32_t i = 0; i < N; i++) {
        const uint32_t m = std::min(asUint(vel[i].w), uint32_t(NMAT - 1));
        mp[m].push_back(pos[i]);
        mv[m].push_back(vel[i]);
        conc[i] = alpha[2 * i];
        if(m == MILK) milkConc.push_back(uint8_t(std::clamp(conc[i], 0.0f, 1.0f) * 255.0f + 0.5f));
        const float s = glm::length(glm::vec3(vel[i]));
        if(!std::isfinite(s + pos[i].y)) { bad++; continue; }
        vmax = std::max(vmax, s);
        ytop[m] = std::max(ytop[m], pos[i].y);
        ysum[m] += pos[i].y;
        outside += std::hypot(pos[i].x - kC, pos[i].z - kC) > kR + 0.003f || pos[i].y < kFloor - 0.003f;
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
      const glm::vec3 h = toolAt(a.shot, t, surface);
      std::fprintf(log, "%d %f %f %f %f %d\n", f, h.x, h.y, h.z, angle, int(active));
      std::fflush(log);
      std::printf("frame %d/%d  n %u  vmax %.2f  outside %u  nan %u ", f, frames, N, vmax, outside, bad);
      for(uint32_t m = 0; m < NMAT; m++)
        if(!mp[m].empty()) std::printf(" %s:%.3f/%.3f", kMatName[m], ysum[m] / float(mp[m].size()), ytop[m]);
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
    e.cleanup();
    ctx.cleanup();
  } catch(const std::exception& ex) {
    std::fprintf(stderr, "Fatal: %s\n", ex.what());
    return 1;
  }
  return 0;
}
