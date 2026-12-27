// 玄武岩チャネルの波打ち際: demo_seashore (FLIPEngine + 泡) を約2mスケールの岩水路に寄せた版。
// 地形SDFは make_channel.py (Voronoi破断面つき、virtual-tokyo PR #10 の考え方)。泡しきい値は小スケール流速用。
// frames.csv テレメトリ (spray/foam/bubble数・最高水位) を出す。
#include "Collider.h"
#include "Force.h"
#include "NbpDump.h"
#include "engine/FLIPEngine.h"
#include "helpers/HeadlessCtx.h"

#include <argparse/argparse.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>

static const std::string SHADER_DIR_STR = SHADER_DIR;

struct Args : public argparse::Args {
  std::string& out    = kwarg("out", "output directory").set_default(std::string("out/channel"));
  std::string& sdf    = kwarg("sdf", "scene SDF (channel/make_channel.py)").set_default(std::string("out/channel/assets/scene.sdf"));
  float& domain_x     = kwarg("domain-x", "domain X [m] (make_channel.py と一致させる)").set_default(3.8f);
  float& domain_y     = kwarg("domain-y", "domain Y (幅) [m]").set_default(2.6f);
  float& domain_z     = kwarg("domain-z", "domain Z (高さ) [m]").set_default(0.95f);
  float& water        = kwarg("water", "still water level [m]").set_default(0.45f);
  float& spacing      = kwarg("spacing", "particle spacing [m] (cell = 2x). 0.006 ≈ 3.3M particles").set_default(0.006f);
  int& frames         = kwarg("frames", "output frames (60fps。30fps 再生で 450 = 15 秒)").set_default(450);
  float& fps          = kwarg("fps", "output frame rate").set_default(60.0f);
  int& substeps       = kwarg("substeps", "FLIP substeps per output frame (8 では砕波で発散した)").set_default(12);
  int& pressure_iters = kwarg("pressure-iters", "pressure GS iterations (warm start)").set_default(20);
  float& paddle_amp   = kwarg("paddle-amp", "wave paddle amplitude [m]").set_default(0.17f);
  float& paddle_x     = kwarg("paddle-x", "wave paddle rest x [m]").set_default(0.85f);
  float& paddle_omega = kwarg("paddle-omega", "wave paddle angular frequency [rad/s]").set_default(5.0f);
  int& max_diffuse    = kwarg("max-diffuse", "max foam particles").set_default(800000);
  float& foam_rate    = kwarg("foam-rate", "泡の生成係数 (kTa, kWc) [1/s] (0=500)").set_default(0.0f);
  float& foam_delay   = kwarg("foam-delay", "この時刻 [s] まで泡を生成しない (初期の水面ノイズでの誤生成を避ける)").set_default(0.3f);
  float& fp_scale     = kwarg("fp-scale", "fixed-point scale (粒子が小さいので 65536 では量子化誤差が大きい)").set_default(1000000.0f);
  float& density_corr = kwarg("density-correction", "FLIPEngine::densityCorrection (細かい格子で 0.05 にすると dt が小さいぶん効きすぎて発散する)").set_default(0.0f);
  int& warm_start     = kwarg("warm-start", "pressure warm start (0/1)").set_default(1);
};

static float smoothstep01(float t) {
  t = std::clamp(t, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

int main(int argc, char* argv[]) {
  auto a = argparse::parse<Args>(argc, argv);
  try {
    const glm::vec3 DOMAIN_SIZE(a.domain_x, a.domain_y, a.domain_z);
    const float d    = a.spacing;
    const float cell = 2.0f * d;

    // ── 地形 SDF ────────────────────────────────────────────────────────────
    LocalMeshSDF grid;
    {
      FILE* f = std::fopen(a.sdf.c_str(), "rb");
      if(!f) throw std::runtime_error("scene SDF not found: " + a.sdf + " (run channel/make_channel.py)");
      int32_t res;
      float c;
      if(std::fread(&res, 4, 1, f) != 1 || std::fread(&c, 4, 1, f) != 1) throw std::runtime_error("bad SDF header");
      grid.res      = uint32_t(res);
      grid.cellSize = c;
      grid.localMin = glm::vec3(0.5f * c); // 値はセル中心で持つ
      grid.data.resize(size_t(res) * res * res);
      if(std::fread(grid.data.data(), 4, grid.data.size(), f) != grid.data.size()) throw std::runtime_error("bad SDF body");
      std::fclose(f);
    }
    auto sdfAt = [&](glm::vec3 p) {
      const glm::ivec3 i = glm::clamp(glm::ivec3(p / grid.cellSize), glm::ivec3(0), glm::ivec3(int(grid.res) - 1));
      return grid.data[(size_t(i.z) * grid.res + i.y) * grid.res + i.x];
    };

    // ── 初期の水: パドルから岸まで、静水面以下で地形の外側を満たす ────────────────────
    const float restX  = a.paddle_x;
    const float xStart = restX + cell + 2.0f * d;
    std::vector<glm::vec4> pos, vel;
    {
      std::mt19937 rng(1);
      std::uniform_real_distribution<float> J(-0.25f * d, 0.25f * d);
      const float Vp = d * d * d;
      for(float y = 0.5f * d; y < DOMAIN_SIZE.y; y += d)
        for(float x = xStart; x < DOMAIN_SIZE.x - cell; x += d)
          for(float z = 0.5f * d; z < a.water; z += d) {
            const glm::vec3 p(x + J(rng), y + J(rng), z + J(rng));
            if(sdfAt(p) > 0.75f * d) pos.emplace_back(p, Vp);
          }
    }
    vel.assign(pos.size(), glm::vec4(0.0f));
    std::printf("particles: %zu  cell %.3f  grid %ux%ux%u\n", pos.size(), cell, uint32_t(DOMAIN_SIZE.x / cell), uint32_t(DOMAIN_SIZE.y / cell), uint32_t(DOMAIN_SIZE.z / cell));

    HeadlessCtx ctx;
    ctx.init();
    FLIPEngine e;
    e.domainSize          = DOMAIN_SIZE;
    e.cellSize            = cell;
    e.maxParticles        = uint32_t(pos.size() + pos.size() / 8); // 余裕 (パドルによる体積増は無いが粒子の押し出しで過密になっても落ちないように)
    e.maxDiffuseParticles = uint32_t(a.max_diffuse);
    e.foamEnabled         = a.max_diffuse > 0;
    e.pressureIterations  = a.pressure_iters;
    e.pressureWarmStart   = a.warm_start != 0;
    e.densityCorrection   = a.density_corr;  // 圧力を前のサブステップの値から始める (少ない反復で収束する)
    e.reorderParticles    = true;  // 粒子バッファを空間順に並べ替えて P2G/G2P のメモリアクセスを連続にする
    e.reorderInterval     = 4;     // 並べ替えは 4 step に 1 回で足りる (その間の粒子の移動は小さい)
    e.numSubsteps         = 1; // 分割はループ側で行う
    e.setFixedPointScale(a.fp_scale);
    e.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADER_DIR_STR);
    e.addForce(GravityForce::FromDirection({0.0f, 0.0f, -1.0f}, 9.8f)); // Z-up

    FLIPEngine::FoamParams fp; // 岩・砕波での生成を見やすくするため、wave_foam より生成しやすく寿命を長めに
    fp.kTa         = a.foam_rate > 0.0f ? a.foam_rate : 500.0f; // 小スケール用
    fp.kWc         = fp.kTa;
    fp.taLo        = 0.08f;
    fp.taHi        = 0.5f;
    fp.wcLo        = 0.03f;
    fp.wcHi        = 0.30f;
    fp.keLo        = 0.05f;
    fp.keHi        = 0.5f;
    fp.lifetimeMin = 1.5f;
    fp.lifetimeMax = 3.5f;
    e.setFoamParams(fp);

    // 前面は restX + cell。背後は壁まで届く厚い板にする (薄い板だと水が裏へ抜け、挟まれて圧力が発散する)
    const float halfX = 0.25f;
    const glm::vec3 paddleHalf(halfX, DOMAIN_SIZE.y * 0.5f, DOMAIN_SIZE.z * 0.5f), paddleRest(restX + cell - halfX, DOMAIN_SIZE.y * 0.5f, DOMAIN_SIZE.z * 0.5f);
    const uint32_t sdfIdx = e.uploadColliderMeshSDF(grid);
    auto setColliders = [&](float t) {
      const float ramp = smoothstep01(t / 0.6f); // 0.6 秒で立ち上げ
      const float dx = a.paddle_amp * ramp * std::sin(a.paddle_omega * t), vx = a.paddle_amp * ramp * a.paddle_omega * std::cos(a.paddle_omega * t);
      ColliderSet cols;
      cols.addMeshSDF(sdfIdx, grid, glm::vec3(0.0f), glm::quat(1.0f, 0.0f, 0.0f, 0.0f), {0, 0, 0}, {0, 0, 0}, 0.0f, 0.3f);
      cols.addBox(paddleRest + glm::vec3(dx, 0.0f, 0.0f), paddleHalf, 0.0f, 0.0f, glm::vec3(vx, 0.0f, 0.0f));
      e.setColliders(cols);
    };
    setColliders(0.0f);
    e.appendParticles(pos, vel);

    const uint32_t N = e.liveParticleCount(), M = e.maxDiffuseParticles;
    std::filesystem::create_directories(a.out);
    std::vector<glm::vec4> fpos(M), fvel(M);
    std::vector<uint32_t> fkind(M + 1);
    const float dt = 1.0f / a.fps;
    FILE* telem = std::fopen((a.out + "/frames.csv").c_str(), "w");
    std::fprintf(telem, "frame,time,liquid,spray,foam,bubble,max_z\n");
    auto t0        = std::chrono::steady_clock::now();
    for(int f = 0; f <= a.frames; f++) {
      if(f > 0) {
        e.foamEnabled = a.max_diffuse > 0 && f * dt >= a.foam_delay;
        // パドルはサブステップごとに動かす (出力フレーム単位だと 1 回の移動が 1 セル近くになる)
        for(int sub = 0; sub < a.substeps; sub++) {
          setColliders((float(f - 1) + float(sub + 1) / float(a.substeps)) * dt);
          VkCommandBuffer cmd = ctx.beginCmd();
          e.step(cmd, dt / float(a.substeps));
          ctx.submitCmd(cmd);
        }
      }
      ctx.readBuffer(e.getPositionBuffer(), 0, pos.data(), size_t(N) * sizeof(glm::vec4));
      ctx.readBuffer(e.getVelocityBuffer(), 0, vel.data(), size_t(N) * sizeof(glm::vec4));
      char path[512];
      std::snprintf(path, sizeof path, "%s/frame_%05d.nbp", a.out.c_str(), f);
      writeNbp(path, pos, vel, glm::vec3(0.0f), DOMAIN_SIZE, 4.0f);
      size_t nFoam = 0;
      std::vector<uint8_t> lk;
      if(M > 0) {
        ctx.readBuffer(e.getFoamPositionBuffer(), 0, fpos.data(), size_t(M) * sizeof(glm::vec4));
        ctx.readBuffer(e.getFoamKindBuffer(), 0, fkind.data(), size_t(M) * sizeof(uint32_t));
        std::vector<glm::vec4> lp;
        for(uint32_t i = 0; i < M; i++)
          if(fkind[i] != 0 && fpos[i].w > 0.0f) {
            lp.push_back(fpos[i]);
            lk.push_back(uint8_t(fkind[i]));
          }
        nFoam = lp.size();
        std::snprintf(path, sizeof path, "%s/foam_%05d.nbf", a.out.c_str(), f);
        writeNbf(path, lp, lk, glm::vec3(0.0f), DOMAIN_SIZE);
      }
      {
        size_t nKind[4] = {0, 0, 0, 0};
        for(uint8_t k : lk) nKind[k < 4 ? k : 0]++;
        float maxZ = 0.0f;
        for(auto& p : pos) maxZ = std::max(maxZ, p.z);
        std::fprintf(telem, "%d,%.4f,%u,%zu,%zu,%zu,%.4f\n", f, f * dt, N, nKind[1], nKind[2], nKind[3], maxZ);
        std::fflush(telem);
      }
      std::printf("frame %d/%d  foam %zu  %.1fs elapsed\n", f, a.frames, nFoam, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      std::fflush(stdout);
    }
    e.cleanup();
    ctx.cleanup();
  } catch(const std::exception& ex) {
    std::fprintf(stderr, "Fatal: %s\n", ex.what());
    return 1;
  }
  return 0;
}
