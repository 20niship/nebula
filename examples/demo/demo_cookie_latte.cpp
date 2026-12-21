// 砕いたクッキーを入れたマグに、ミルクを注ぐ → ミルクフォーマーで混ぜる → チョコレートを注ぐ → ホイップを絞る (MLS-MPM, SI 実寸)。
// --shot milk|froth|choco|whip を順に実行する。各ショットは前のショットの末尾状態 (state_<shot>.bin) から始まる。
// milk は demo_cookie_crush の出力 (--crumbs) の粒子位置を欠片として使う。
// 出力: <out>/<shot>/{milk,crumb,choco,cream}_%05d.nbp と tool.txt (frame x y z angle active)。描画はライブラリの外で行う。
// 状態には位置・速度・材料だけを保存するので、ショットの境目で変形勾配 F は単位行列に戻る (流体と欠片なので見た目への影響は小さい)。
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
#include <set>

struct Args : public argparse::Args {
  std::string& shot   = kwarg("shot", "milk | froth | choco | whip");
  std::string& out    = kwarg("out", "output root directory").set_default(std::string("out/cookie_latte"));
  std::string& crumbs = kwarg("crumbs", "output directory of demo_cookie_crush (milk shot only)").set_default(std::string("out/cookie_crush"));
  float& seconds      = kwarg("seconds", "shot length [s] (0 = shot default)").set_default(0.0f);
  float& fps          = kwarg("fps", "output frame rate").set_default(24.0f);
  float& spacing      = kwarg("spacing", "particle spacing [m]; must be the same for all shots").set_default(0.001f);
  float& cfl          = kwarg("cfl", "c*dt/dx").set_default(0.3f);
};

// マグ: 内半径 kR の円筒 (取っ手は描画側だけ)。ドメインは一辺 kDom の立方体で、中心軸は (kC, kC)
static constexpr float kDom = 0.128f, kC = 0.064f, kFloor = 0.012f, kR = 0.038f, kRim = 0.097f, kWall = 0.006f, kTable = 0.004f;
enum : uint32_t { MILK = 0, CRUMB, CHOCO, CREAM, NMAT };
static const char* kMatName[NMAT] = {"milk", "crumb", "choco", "cream"};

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

// 書きかけでない .nbp の位置。読めなければ false
static bool readNbpPositions(const std::string& path, std::vector<glm::vec3>& out) {
  std::error_code ec;
  const auto size = std::filesystem::file_size(path, ec);
  if(ec) return false;
  FILE* f = std::fopen(path.c_str(), "rb");
  if(!f) return false;
  char magic[4];
  uint32_t n = 0;
  glm::vec3 lo, hi;
  float smax;
  bool ok = std::fread(magic, 1, 4, f) == 4 && std::fread(&n, 4, 1, f) == 1 && std::fread(&lo, 4, 3, f) == 3 && std::fread(&hi, 4, 3, f) == 3 && std::fread(&smax, 4, 1, f) == 1 && size == 36u + size_t(n) * 7u;
  std::vector<uint16_t> q(ok ? size_t(n) * 3 : 0);
  ok = ok && std::fread(q.data(), 2, q.size(), f) == q.size();
  std::fclose(f);
  if(!ok) return false;
  for(uint32_t i = 0; i < n; i++) out.push_back(lo + glm::vec3(q[3 * i], q[3 * i + 1], q[3 * i + 2]) * ((hi - lo) / 65535.0f));
  return true;
}

// 乳棒で砕いた結果 (器: 中心 0.08, 底 0.02) をマグの底へ移し、粒子間隔の格子に間引く (塊の形は残り、重なりは出ない)
static std::vector<glm::vec3> loadCrumbs(const std::string& dir, float sp) {
  for(int f = 2000; f >= 0; f--) {
    char a[512], b[512];
    std::snprintf(a, sizeof a, "%s/biscuit_%05d.nbp", dir.c_str(), f);
    std::snprintf(b, sizeof b, "%s/cream_%05d.nbp", dir.c_str(), f);
    std::vector<glm::vec3> p;
    if(!readNbpPositions(a, p) || !readNbpPositions(b, p)) continue;
    std::printf("crumbs from frame %d\n", f);
    std::set<std::array<int, 3>> cells;
    for(const auto& s : p) {
      const glm::vec3 m(kC + (s.x - 0.08f) * 0.7f, kFloor + (s.y - 0.02f) * 1.2f + 0.002f, kC + (s.z - 0.08f) * 0.7f);
      if(std::hypot(m.x - kC, m.z - kC) < kR - sp && m.y < kRim) cells.insert({int(m.x / sp), int(m.y / sp), int(m.z / sp)});
    }
    std::vector<glm::vec3> out;
    for(const auto& c : cells) out.push_back((glm::vec3(c[0], c[1], c[2]) + 0.5f) * sp);
    return out;
  }
  throw std::runtime_error("no crumbs frame in " + dir);
}

struct Shot {
  const char *name, *prev;
  float seconds;
  int pour;               // 注ぐ材料 (-1 = なし)
  float radius, speed, volume; // ノズル半径 [m], 吐出速度 [m/s], 注ぐ量 [m^3]
};
static const Shot kShots[] = {
  {"milk", nullptr, 3.0f, MILK, 0.008f, 0.5f, 210e-6f},
  {"froth", "milk", 3.0f, -1, 0, 0, 0},
  {"choco", "froth", 2.5f, CHOCO, 0.006f, 0.45f, 90e-6f},
  {"whip", "choco", 3.0f, CREAM, 0.0065f, 0.3f, 80e-6f},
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
    const float u = std::min(t / 2.0f, 1.0f), r = 0.027f * (1.0f - 0.9f * u), a = 9.0f * t;
    return {kC + r * std::cos(a), std::min(surface + 0.012f + 0.035f * u, 0.122f), kC + r * std::sin(a)};
  }
  const float down = glm::smoothstep(0.0f, 0.4f, t), up = glm::smoothstep(2.3f, 2.7f, t), depth = glm::smoothstep(0.6f, 1.4f, t);
  const float inY  = kFloor + 0.030f - 0.014f * depth + 0.004f * std::sin(5.0f * t);
  return {kC + 0.010f * std::cos(3.0f * t), glm::mix(glm::mix(0.115f, inY, down), 0.115f, up), kC + 0.010f * std::sin(3.0f * t)};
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
    MaterialParams crumb = presetSand(5e4f, 0.3f, 1100.0f);
    crumb.q_cohesion     = 300.0f;
    crumb.M_friction     = 1.0f;
    // 沈降速度は入れない: 単一速度場では支える力がなく、欠片が底で厚み 0 の層に潰れた (実測)
    MaterialParams choco = presetMud(3e4f, 0.4f, 1150.0f); // 降伏応力の低い粘塑性体 = とろみのある液
    choco.M_friction     = 0.01f;
    choco.q_cohesion     = 25.0f;
    choco.viscosity      = 1.5f;
    MaterialParams cream = presetMud(2e4f, 0.35f, 350.0f); // 降伏応力が高く形を保つ
    cream.M_friction     = 0.3f;
    cream.q_cohesion     = 500.0f;
    cream.viscosity      = 1.0f;
    crumb.flipOverride = choco.flipOverride = cream.flipOverride = 1e-6f;
    const std::vector<MaterialParams> mats{milk, crumb, choco, cream};
    float c = 0.0f;
    for(const auto& m : mats) c = std::max(c, std::sqrt((m.model == uint32_t(MaterialModel::FLUID) ? m.bulkK : m.lambda + 2.0f * m.mu) / m.rho0));

    // ── 初期状態 ─────────────────────────────────────────────────────────
    std::vector<glm::vec4> pos, vel;
    if(sh->prev) {
      const std::string in = a.out + "/state_" + sh->prev + ".bin";
      FILE* f = std::fopen(in.c_str(), "rb");
      uint32_t n = 0;
      if(!f || std::fread(&n, 4, 1, f) != 1) throw std::runtime_error("cannot read " + in);
      pos.resize(n);
      vel.resize(n);
      if(std::fread(pos.data(), 16, n, f) != n || std::fread(vel.data(), 16, n, f) != n) throw std::runtime_error("truncated " + in);
      std::fclose(f);
    } else {
      for(const auto& p : loadCrumbs(a.crumbs, sp)) {
        pos.emplace_back(p, Vp);
        vel.emplace_back(0.0f, 0.0f, 0.0f, asFloat(CRUMB));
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
      for(float x = -sh->radius + 0.5f * sp; x < sh->radius; x += sp)
        if(std::hypot(x, z) < sh->radius) disc.emplace_back(x, z);
    const uint32_t pourMax = sh->pour < 0 ? 0u : uint32_t(sh->volume / Vp);
    std::printf("shot %s: %zu particles + up to %u poured, c %.1f m/s, surface %.3f\n", sh->name, pos.size(), pourMax, c, surface);

    HeadlessCtx ctx;
    ctx.init();
    MPMEngine e;
    e.domainSize   = glm::vec3(kDom);
    e.cellSize     = cell;
    e.maxParticles = uint32_t(pos.size()) + pourMax;
    e.setFixedPointScale(2e7f * 0.13f / (1030.0f * Vp));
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
    for(int f = 0; f <= frames; f++) {
      if(f > 0)
        for(int b = 0; b < blocks; b++) {
          const float dt = dtFrame / blocks;
          const glm::vec3 h = toolAt(a.shot, t, surface), v = (toolAt(a.shot, t + dt, surface) - h) / dt;
          active = false;
          if(sh->pour >= 0 && t > 0.1f && poured + disc.size() <= pourMax) {
            active = true;
            travelled += sh->speed * dt;
            np.clear();
            nv.clear();
            while(travelled >= sp && poured + disc.size() <= pourMax) {
              travelled -= sp;
              for(const auto& d : disc) {
                np.emplace_back(h.x + d.x, h.y - travelled, h.z + d.y, Vp);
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
            const float omega = 55.0f * glm::smoothstep(0.3f, 0.6f, t) * (1.0f - glm::smoothstep(2.2f, 2.4f, t));
            const glm::quat q = glm::angleAxis(angle, glm::vec3(0, 1, 0));
            const glm::vec3 w(0.0f, omega, 0.0f);
            cols.addCylinder(h + glm::vec3(0, 0.045f, 0), 0.002f, 0.043f, 0.0f, 0.2f, v, glm::quat(1, 0, 0, 0), w);
            cols.addBox(h, {0.012f, 0.0035f, 0.0016f}, 0.0f, 0.3f, v, q, w);
            cols.addBox(h, {0.0016f, 0.0035f, 0.012f}, 0.0f, 0.3f, v, q, w);
            angle += omega * dt;
          }
          e.setColliders(cols);
          VkCommandBuffer cmd = ctx.beginCmd();
          e.step(cmd, dt);
          ctx.submitCmd(cmd);
          t += dt;
        }
      const uint32_t N = e.liveParticleCount();
      pos.resize(N);
      vel.resize(N);
      ctx.readBuffer(e.getPositionBuffer(), 0, pos.data(), size_t(N) * 16);
      ctx.readBuffer(e.getVelocityBuffer(), 0, vel.data(), size_t(N) * 16);
      for(uint32_t m = 0; m < NMAT; m++) mp[m].clear(), mv[m].clear();
      float vmax = 0.0f, ytop[NMAT] = {}, ysum[NMAT] = {};
      uint32_t outside = 0, bad = 0;
      for(uint32_t i = 0; i < N; i++) {
        const uint32_t m = std::min(asUint(vel[i].w), uint32_t(NMAT - 1));
        mp[m].push_back(pos[i]);
        mv[m].push_back(vel[i]);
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
    if(!f || std::fwrite(&n, 4, 1, f) != 1 || std::fwrite(pos.data(), 16, n, f) != n || std::fwrite(vel.data(), 16, n, f) != n) throw std::runtime_error("cannot write " + st);
    std::fclose(f);
    e.cleanup();
    ctx.cleanup();
  } catch(const std::exception& ex) {
    std::fprintf(stderr, "Fatal: %s\n", ex.what());
    return 1;
  }
  return 0;
}
