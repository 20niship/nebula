// MPM単体テスト
// セクション1-2: CPU-onlyテスト (形状関数、構成式)
// セクション2-6: GPUテスト (P2G/GridUpdate/G2P/統合)
#include "core/Emitter.h"
#include "core/Force.h"
#include "engine/mpm/MPMEngine.h"
#include "helpers/HeadlessCtx.h"
#include "helpers/MPMHarness.h"
#include <cmath>
#include <cstring>
#include <doctest/doctest.h>
#include <glm/glm.hpp>
#include <random>
#include <string>
#include <vector>

using namespace nebula;

static const std::string SHADERS = SHADER_DIR;

// ═══════════════════════════════════════════════════════════════════════════
// CPU テスト — GPU不要の純粋な数学関数テスト
// ═══════════════════════════════════════════════════════════════════════════

// ── B-spline 補間関数 (mpm_common.glslと同一実装) ────────────────────────────

static float bspline2(float d) {
  float ad = std::abs(d);
  if(ad < 0.5f) return 0.75f - ad * ad;
  if(ad < 1.5f) {
    float t = 1.5f - ad;
    return 0.5f * t * t;
  }
  return 0.0f;
}

static float bspline2g(float d) {
  float ad = std::abs(d);
  if(ad < 0.5f) return -2.0f * d;
  if(ad < 1.5f) return (d < 0.0f ? 1.0f : -1.0f) * (1.5f - ad);
  return 0.0f;
}

// ── 対角変形勾配 F=diag(a,b,c) に対するHencky応力の解析解 ───────────────────
// SVDが自明 (U=V=I) なので直接計算できる
static glm::mat3 henckyStressDiag(float a, float b, float c, float mu, float lam) {
  float sa = std::max(std::abs(a), 1e-6f);
  float sb = std::max(std::abs(b), 1e-6f);
  float sc = std::max(std::abs(c), 1e-6f);
  float ea = std::log(sa), eb = std::log(sb), ec = std::log(sc);
  float trE = ea + eb + ec;
  float kx  = lam * trE + 2.0f * mu * ea;
  float ky  = lam * trE + 2.0f * mu * eb;
  float kz  = lam * trE + 2.0f * mu * ec;
  // U=I なので τ = diag(kx, ky, kz)
  return glm::mat3(kx, 0.0f, 0.0f, 0.0f, ky, 0.0f, 0.0f, 0.0f, kz);
}

// ─────────────────────────────────────────────────────────────────────────────
// テスト1-1: 形状関数の総和 (Partition of Unity)
// 任意のセル内座標で 27ノードの重み合計が 1.0 になること
// ─────────────────────────────────────────────────────────────────────────────
TEST_CASE("MPM Shape - 1-1: Partition of Unity") {
  const float h = 1.25f;
  // セル内の代表的な位置オフセット (セルサイズh未満)
  const std::vector<float> offsets = {0.1f, 0.3f, 0.6f, 0.9f, 1.1f};

  for(float ox : offsets)
    for(float oy : offsets)
      for(float oz : offsets) {
        // 粒子位置: セル2の内部に配置
        float xp = (2.0f + ox) * h;
        float yp = (2.0f + oy) * h;
        float zp = (2.0f + oz) * h;

        // G2Pシェーダーと同一のステンシルベース計算
        int basex = int(std::floor(xp / h)) - 1;
        int basey = int(std::floor(yp / h)) - 1;
        int basez = int(std::floor(zp / h)) - 1;

        float sumW = 0.0f;
        for(int iz = 0; iz < 3; ++iz)
          for(int iy = 0; iy < 3; ++iy)
            for(int ix = 0; ix < 3; ++ix) {
              // ノードセンター座標: (nijk + 0.5) * h
              float nx = (basex + ix + 0.5f) * h;
              float ny = (basey + iy + 0.5f) * h;
              float nz = (basez + iz + 0.5f) * h;
              float dx = (xp - nx) / h;
              float dy = (yp - ny) / h;
              float dz = (zp - nz) / h;
              sumW += bspline2(dx) * bspline2(dy) * bspline2(dz);
            }
        CHECK(std::abs(sumW - 1.0f) < 1e-5f);
      }
}

// ─────────────────────────────────────────────────────────────────────────────
// テスト1-2: 形状関数の勾配の総和 = 0
// 内力が相殺するために必要な性質
// ─────────────────────────────────────────────────────────────────────────────
TEST_CASE("MPM Shape - 1-2: Gradient Sum = 0") {
  const float h                    = 1.25f;
  const std::vector<float> offsets = {0.2f, 0.5f, 0.8f, 1.2f};

  for(float ox : offsets)
    for(float oy : offsets)
      for(float oz : offsets) {
        float xp = (3.0f + ox) * h;
        float yp = (3.0f + oy) * h;
        float zp = (3.0f + oz) * h;

        int basex = int(std::floor(xp / h)) - 1;
        int basey = int(std::floor(yp / h)) - 1;
        int basez = int(std::floor(zp / h)) - 1;

        float sumDwx = 0.0f, sumDwy = 0.0f, sumDwz = 0.0f;
        for(int iz = 0; iz < 3; ++iz)
          for(int iy = 0; iy < 3; ++iy)
            for(int ix = 0; ix < 3; ++ix) {
              float nx = (basex + ix + 0.5f) * h;
              float ny = (basey + iy + 0.5f) * h;
              float nz = (basez + iz + 0.5f) * h;
              float dx = (xp - nx) / h;
              float dy = (yp - ny) / h;
              float dz = (zp - nz) / h;
              float wx = bspline2(dx), wy = bspline2(dy), wz = bspline2(dz);
              sumDwx += bspline2g(dx) * wy * wz;
              sumDwy += wx * bspline2g(dy) * wz;
              sumDwz += wx * wy * bspline2g(dz);
            }
        CHECK(std::abs(sumDwx) < 1e-5f);
        CHECK(std::abs(sumDwy) < 1e-5f);
        CHECK(std::abs(sumDwz) < 1e-5f);
      }
}

// ─────────────────────────────────────────────────────────────────────────────
// テスト5-1: 構成式 — 変形なし (F=I) → 応力ゼロ
// ─────────────────────────────────────────────────────────────────────────────
TEST_CASE("MPM Constitutive - 5-1: Identity F => zero stress") {
  const float mu  = 5000.0f;
  const float lam = 11538.0f;
  // F = diag(1,1,1): Hencky歪み ε = log(1) = 0 → 応力 = 0
  glm::mat3 tau = henckyStressDiag(1.0f, 1.0f, 1.0f, mu, lam);
  for(int col = 0; col < 3; ++col)
    for(int row = 0; row < 3; ++row) CHECK(std::abs(tau[col][row]) < 1e-4f);
}

// ─────────────────────────────────────────────────────────────────────────────
// テスト5-2: 構成式 — 均一圧縮 (F=0.9*I) → 負の対角応力、零の非対角
// ─────────────────────────────────────────────────────────────────────────────
TEST_CASE("MPM Constitutive - 5-2: Uniform compression => negative diagonal stress") {
  const float mu  = 5000.0f;
  const float lam = 11538.0f;
  glm::mat3 tau   = henckyStressDiag(0.9f, 0.9f, 0.9f, mu, lam);

  // 対角成分が負 (圧縮反力)
  CHECK(tau[0][0] < -1.0f);
  CHECK(tau[1][1] < -1.0f);
  CHECK(tau[2][2] < -1.0f);
  // 等方圧縮なので各成分が等しい
  CHECK(std::abs(tau[0][0] - tau[1][1]) < 1.0f);
  CHECK(std::abs(tau[1][1] - tau[2][2]) < 1.0f);
  // 非対角成分がゼロ
  CHECK(std::abs(tau[0][1]) < 1e-4f);
  CHECK(std::abs(tau[0][2]) < 1e-4f);
  CHECK(std::abs(tau[1][2]) < 1e-4f);
  // 理論値: τ_xx = λ*trε + 2μ*ε_xx = λ*3*log(0.9) + 2μ*log(0.9) = (3λ+2μ)*log(0.9)
  float expected = (3.0f * lam + 2.0f * mu) * std::log(0.9f);
  CHECK(std::abs(tau[0][0] - expected) < std::abs(expected) * 0.01f);
}

// ─────────────────────────────────────────────────────────────────────────────
// Emitter::sample() — GPU不要の純粋なCPUサンプリングテスト (issue #12: MPM/Fluid
// 共通の Emitter クラスに対する初のユニットテスト。従来 Source/AABBSource/
// SphereSource/EllipseSource には一切テストが無かった)
// ─────────────────────────────────────────────────────────────────────────────
TEST_CASE("Emitter - AABBEmitter samples land inside the box bounds") {
  AABBEmitter e;
  e.center = {1.0f, 2.0f, 3.0f};
  e.size   = {2.0f, 4.0f, 6.0f}; // 全辺長

  std::mt19937 rng{42};
  const glm::vec3 half = e.size * 0.5f;
  for(int i = 0; i < 500; i++) {
    glm::vec3 p = e.sample(rng);
    CHECK(std::abs(p.x - e.center.x) <= half.x + 1e-5f);
    CHECK(std::abs(p.y - e.center.y) <= half.y + 1e-5f);
    CHECK(std::abs(p.z - e.center.z) <= half.z + 1e-5f);
  }
}

TEST_CASE("Emitter - SphereEmitter samples land inside the sphere radius") {
  SphereEmitter e;
  e.center = {0.0f, 0.0f, 0.0f};
  e.radius = 2.5f;

  std::mt19937 rng{42};
  double sumR = 0.0;
  const int N = 500;
  for(int i = 0; i < N; i++) {
    glm::vec3 p = e.sample(rng);
    float r     = glm::length(p - e.center);
    CHECK(r <= e.radius + 1e-4f);
    sumR += r;
  }
  // 体積一様分布 (r^3 に比例) であれば平均半径は半径の75%程度になり、
  // 境界付近に偏った実装 (例: r一様分布のバグ) にはならないはず
  double meanR = sumR / N;
  CHECK(meanR > e.radius * 0.5);
  CHECK(meanR < e.radius * 0.95);
}

TEST_CASE("Emitter - EllipseEmitter samples land inside the ellipse and at fixed Z") {
  EllipseEmitter e;
  e.center = {1.0f, -2.0f, 5.0f};
  e.semiA  = 3.0f;
  e.semiB  = 1.5f;

  std::mt19937 rng{42};
  for(int i = 0; i < 500; i++) {
    glm::vec3 p = e.sample(rng);
    float dx    = p.x - e.center.x;
    float dy    = p.y - e.center.y;
    CHECK((dx * dx) / (e.semiA * e.semiA) + (dy * dy) / (e.semiB * e.semiB) <= 1.0f + 1e-5f);
    CHECK(p.z == doctest::Approx(e.center.z));
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// GPU テスト — Vulkan コンピュートシェーダーを使用するテスト
// main.cpp で gpuOk が false の場合はすべてスキップ
// ═══════════════════════════════════════════════════════════════════════════

// ─────────────────────────────────────────────────────────────────────────────
// テスト2-1: P2G 質量・運動量保存
// 1粒子でP2Gを実行し、グリッド全体の質量/運動量の合計を確認する
// ─────────────────────────────────────────────────────────────────────────────
TEST_CASE("MPM GPU - 2-1: P2G mass and momentum conservation") {
  HeadlessCtx ctx;
  ctx.init();

  // gridRes=8, worldSize=10.0, cellSize=1.25
  MPMHarness sim;
  sim.init(ctx, 8, 10.0f, SHADERS, 1);

  // 1粒子: pos=(5.0,5.0,5.0), vel=(2.0,-1.0,0.0)
  // rho0=1.0, Vp=1.5 → mass = rho0 * Vp = 1.5
  MPMHarness::Particle p;
  p.pos = {5.0f, 5.0f, 5.0f};
  p.Vp  = 1.5f;
  p.vel = {2.0f, -1.0f, 0.0f};
  p.F   = glm::mat3(1.0f); // F=I → tau=0 (応力項の寄与なし)
  p.tau = glm::mat3(0.0f);
  sim.uploadParticles({p});

  auto pc = sim.makePC(0.001f, 1.0f /*rho0*/, 5000.0f, 11538.0f, 0.0f);
  sim.runZeroGrid(pc);
  sim.runP2G(pc);

  // グリッド全体の質量合計 = m_p = rho0 * Vp = 1.5
  float totalMass = sim.sumGridMass();
  CHECK(std::abs(totalMass - 1.5f) < 1e-3f);

  // グリッド全体の運動量合計 = m_p * v_p = (3.0, -1.5, 0.0)
  glm::vec3 totalMom = sim.sumGridMom();
  CHECK(std::abs(totalMom.x - 3.0f) < 1e-2f);
  CHECK(std::abs(totalMom.y - -1.5f) < 1e-2f);
  CHECK(std::abs(totalMom.z - 0.0f) < 1e-2f);

  sim.cleanup();
  ctx.cleanup();
}

// ─────────────────────────────────────────────────────────────────────────────
// テスト3-1: GridUpdate — 重力による一様加速
// ─────────────────────────────────────────────────────────────────────────────
TEST_CASE("MPM GPU - 3-1: Grid update with gravity") {
  HeadlessCtx ctx;
  ctx.init();

  MPMHarness sim;
  sim.init(ctx, 8, 10.0f, SHADERS, 1);

  const uint32_t NC = sim.totalCells();
  // Morton(4,4,4): 境界から離れた内部ノード
  uint32_t targetMorton = mpmMortonEncode(4, 4, 4);

  std::vector<glm::vec4> gridMom(NC, glm::vec4(0.0f));
  std::vector<float> gridMass(NC, 0.0f);
  gridMass[targetMorton] = 1.0f; // mass=1.0, mom=(0,0,0)
  sim.uploadGrid(gridMom, gridMass, true);

  // gravity=-9.8, dt=0.01 → v.z = 0/1.0 + (-9.8)*0.01 = -0.098
  auto pc = sim.makePC(0.01f, 1000.0f, 5000.0f, 11538.0f, -9.8f);
  sim.runGridUpdate(pc);

  glm::vec3 v = sim.readGridVel(targetMorton);
  CHECK(std::abs(v.x - 0.0f) < 1e-4f);
  CHECK(std::abs(v.y - 0.0f) < 1e-4f);
  CHECK(std::abs(v.z - -0.098f) < 1e-4f);

  sim.cleanup();
  ctx.cleanup();
}

// ─────────────────────────────────────────────────────────────────────────────
// テスト3-2: GridUpdate — 壁境界条件 (法線速度のゼロ化)
// シェーダー: ijk.x <= 1 && v.x < 0 → v.x = 0 (自由滑り境界)
// ─────────────────────────────────────────────────────────────────────────────
TEST_CASE("MPM GPU - 3-2: Grid update wall boundary condition") {
  HeadlessCtx ctx;
  ctx.init();

  MPMHarness sim;
  sim.init(ctx, 8, 10.0f, SHADERS, 1);

  const uint32_t NC = sim.totalCells();
  // Morton(1,4,4): x-左壁 (ijk.x=1, 境界条件が適用)
  uint32_t wallMorton = mpmMortonEncode(1, 4, 4);

  std::vector<glm::vec4> gridMom(NC, glm::vec4(0.0f));
  std::vector<float> gridMass(NC, 0.0f);
  gridMass[wallMorton] = 1.0f;
  gridMom[wallMorton]  = glm::vec4(-5.0f, 2.0f, 0.0f, 0.0f); // v=(-5,2,0)
  sim.uploadGrid(gridMom, gridMass, true);

  // gravity=0 で境界条件のみを確認
  auto pc = sim.makePC(0.01f, 1000.0f, 5000.0f, 11538.0f, 0.0f);
  sim.runGridUpdate(pc);

  glm::vec3 v = sim.readGridVel(wallMorton);
  // 法線方向 (x<0 → 壁への向き) はゼロ化される
  CHECK(std::abs(v.x - 0.0f) < 1e-4f);
  // 接線方向は保持される
  CHECK(std::abs(v.y - 2.0f) < 1e-4f);
  CHECK(std::abs(v.z - 0.0f) < 1e-4f);

  sim.cleanup();
  ctx.cleanup();
}

// ─────────────────────────────────────────────────────────────────────────────
// テスト4-1: G2P — 一様速度場 → 粒子速度が格子速度と一致
// すべての近傍ノードが同じ速度を持つ場合、重み付き平均 = その速度
// ─────────────────────────────────────────────────────────────────────────────
TEST_CASE("MPM GPU - 4-1: G2P uniform velocity field") {
  HeadlessCtx ctx;
  ctx.init();

  MPMHarness sim;
  sim.init(ctx, 8, 10.0f, SHADERS, 1);

  const uint32_t NC = sim.totalCells();
  const float h     = sim.cellSize(); // 1.25

  // 粒子: pos=(5.1,5.1,5.1) (セル境界を避けた内部点)
  MPMHarness::Particle p;
  p.pos = {5.1f, 5.1f, 5.1f};
  p.Vp  = 1.0f;
  p.vel = {0.0f, 0.0f, 0.0f};
  p.F   = glm::mat3(1.0f);
  p.tau = glm::mat3(0.0f);
  sim.uploadParticles({p});

  // G2Pステンシルベース: floor(5.1/1.25) - 1 = 4 - 1 = 3
  int basex = int(std::floor(5.1f / h)) - 1; // = 3
  int basey = int(std::floor(5.1f / h)) - 1;
  int basez = int(std::floor(5.1f / h)) - 1;

  // 27個のステンシルノードに一様速度を設定
  const glm::vec3 UNIFORM_VEL = {1.5f, 3.0f, 0.0f};
  std::vector<glm::vec4> gridMom(NC, glm::vec4(0.0f));
  std::vector<float> gridMass(NC, 0.0f);
  for(int iz = 0; iz < 3; ++iz)
    for(int iy = 0; iy < 3; ++iy)
      for(int ix = 0; ix < 3; ++ix) {
        int nx = basex + ix, ny = basey + iy, nz = basez + iz;
        if(nx < 0 || ny < 0 || nz < 0 || nx >= int(sim.gridRes()) || ny >= int(sim.gridRes()) || nz >= int(sim.gridRes())) continue;
        uint32_t m  = mpmMortonEncode(uint32_t(nx), uint32_t(ny), uint32_t(nz));
        gridMass[m] = 1.0f;
        // GridUpdate後に速度がgridMomに格納される仕様のため直接速度を設定
        gridMom[m] = glm::vec4(UNIFORM_VEL, 0.0f);
      }
  sim.uploadGrid(gridMom, gridMass);

  auto pc = sim.makePC(0.001f, 1000.0f, 5000.0f, 11538.0f, 0.0f);
  sim.runG2P(pc);

  // 一様速度場なので粒子速度 = 格子速度
  glm::vec4 vel = sim.readParticleVel(0);
  CHECK(std::abs(vel.x - UNIFORM_VEL.x) < 1e-3f);
  CHECK(std::abs(vel.y - UNIFORM_VEL.y) < 1e-3f);
  CHECK(std::abs(vel.z - UNIFORM_VEL.z) < 1e-3f);

  sim.cleanup();
  ctx.cleanup();
}

// ─────────────────────────────────────────────────────────────────────────────
// テスト6-1: 統合テスト — フルステップ50回でNaNなし・境界内保持
// 8粒子を中央に配置し重力下でシミュレーション
// ─────────────────────────────────────────────────────────────────────────────
TEST_CASE("MPM GPU - 6-1: Full step 50 iterations, no NaN, in bounds") {
  HeadlessCtx ctx;
  ctx.init();

  MPMHarness sim;
  sim.init(ctx, 16, 10.0f, SHADERS, 8);

  // 2×2×2 = 8粒子を中央上部に配置
  const float spacing = 0.3f;
  const float cx = 5.0f, cy = 7.0f, cz = 5.0f;
  std::vector<MPMHarness::Particle> particles(8);
  int idx = 0;
  for(int iz = 0; iz < 2; ++iz)
    for(int iy = 0; iy < 2; ++iy)
      for(int ix = 0; ix < 2; ++ix, ++idx) {
        particles[idx].pos = {cx + (ix - 0.5f) * spacing, cy + (iy - 0.5f) * spacing, cz + (iz - 0.5f) * spacing};
        particles[idx].Vp  = spacing * spacing * spacing;
        particles[idx].vel = {0.0f, 0.0f, 0.0f};
        particles[idx].F   = glm::mat3(1.0f);
        particles[idx].tau = glm::mat3(0.0f);
      }
  sim.uploadParticles(particles);

  auto pc          = sim.makePC(1.0f / (60.0f * 4.0f), 1000.0f, 1e4f, 2.3e4f, -9.8f);
  pc.particleCount = 8;

  const float margin = sim.cellSize() * 1.5f;
  const float lo     = 0.0f + margin;
  const float hi     = 10.0f - margin;

  for(int step = 0; step < 50; ++step) {
    // 毎ステップCPU側でハッシュグリッドを再構築
    std::vector<MPMHarness::Particle> cur(8);
    for(int i = 0; i < 8; ++i) {
      glm::vec4 pos = sim.readParticlePos(i);
      cur[i].pos    = glm::vec3(pos);
      cur[i].Vp     = pos.w;
    }
    sim.runFullStep(pc);
  }

  bool anyNaN       = false;
  bool anyOutBounds = false;
  for(int i = 0; i < 8; ++i) {
    glm::vec4 pos = sim.readParticlePos(i);
    glm::vec4 vel = sim.readParticleVel(i);
    if(std::isnan(pos.x) || std::isnan(pos.y) || std::isnan(pos.z) || std::isnan(vel.x) || std::isnan(vel.y) || std::isnan(vel.z)) anyNaN = true;
    if(pos.x < lo || pos.x > hi || pos.y < lo || pos.y > hi || pos.z < lo || pos.z > hi) anyOutBounds = true;
  }
  CHECK(!anyNaN);
  CHECK(!anyOutBounds);

  sim.cleanup();
  ctx.cleanup();
}

// ─────────────────────────────────────────────────────────────────────────────
// テスト6-2: 統合テスト — 1粒子の等速直線運動 (グリッド境界をまたぐ)
// 1粒子PICは速度を完全に保存するため、グリッド境界をまたいでも速度が変わらない
// ─────────────────────────────────────────────────────────────────────────────
TEST_CASE("MPM GPU - 6-2: Single particle constant velocity (grid crossing)") {
  HeadlessCtx ctx;
  ctx.init();

  MPMHarness sim;
  sim.init(ctx, 8, 10.0f, SHADERS, 1);

  // 1粒子: x=4.2 から速度(1.0,0,0)で移動
  // セル境界は 5.0*1.25=6.25 付近を通過
  MPMHarness::Particle p;
  p.pos = {4.2f, 5.0f, 5.0f};
  p.Vp  = 1.0f;
  p.vel = {1.0f, 0.0f, 0.0f};
  p.F   = glm::mat3(1.0f);
  p.tau = glm::mat3(0.0f);
  sim.uploadParticles({p});

  const float dt    = 0.01f;
  const float initX = 4.2f;
  const float velX  = 1.0f;
  auto pc           = sim.makePC(dt, 1.0f, 5000.0f, 11538.0f, 0.0f);
  pc.particleCount  = 1;

  for(int step = 0; step < 20; ++step) {
    glm::vec4 curPos = sim.readParticlePos(0);
    MPMHarness::Particle cur;
    cur.pos = glm::vec3(curPos);
    cur.Vp  = curPos.w;
    sim.runFullStep(pc);

    // 各ステップで速度が保持されていること (1粒子PICは正確)
    glm::vec4 vel = sim.readParticleVel(0);
    CHECK(std::abs(vel.x - velX) < 1e-3f);
    CHECK(std::abs(vel.y - 0.0f) < 1e-3f);
  }

  // 最終位置の確認: x ≈ 4.2 + 20 * 0.01 * 1.0 = 4.4
  glm::vec4 finalPos = sim.readParticlePos(0);
  float expectedX    = initX + 20.0f * dt * velX;
  CHECK(std::abs(finalPos.x - expectedX) < 0.05f);

  sim.cleanup();
  ctx.cleanup();
}

// ═══════════════════════════════════════════════════════════════════════════
// より複雑なテスト (7-1〜7-4) — 物理的不変量・速度勾配・境界条件
// ═══════════════════════════════════════════════════════════════════════════

// ─────────────────────────────────────────────────────────────────────────────
// テスト7-1: フルパイプライン重力 — 1ステップ後に粒子速度 = g*dt
//
// 根拠: 1粒子(v=0, tau=0) → P2G後グリッド速度=0 → GridUpdate後v_g.z=g*dt
//       → G2P(PIC)で全ノード同じ速度 → v_particle.z = g*dt (誤差ゼロ)
// ─────────────────────────────────────────────────────────────────────────────
TEST_CASE("MPM GPU Advanced - 7-1: Full pipeline gravity acceleration (1 step)") {
  HeadlessCtx ctx;
  ctx.init();
  MPMHarness sim;
  sim.init(ctx, 8, 10.0f, SHADERS, 1);

  const float h = sim.cellSize();
  MPMHarness::Particle p;
  p.pos = {5.0f, 5.0f, 5.0f};
  p.Vp  = h * h * h;
  p.vel = {0.0f, 0.0f, 0.0f};
  p.F   = glm::mat3(1.0f);
  p.tau = glm::mat3(0.0f);
  sim.uploadParticles({p});

  const float dt      = 0.01f;
  const float gravity = -9.8f;
  auto pc             = sim.makePC(dt, 1000.0f, 5000.0f, 11538.0f, gravity);
  pc.particleCount    = 1;

  sim.runFullStep(pc);

  // v_p.z = g*dt (PICなので全近傍ノードが同じ速度を持ち誤差なし)
  const float expected_vz = gravity * dt;
  glm::vec4 vel           = sim.readParticleVel(0);
  CHECK(std::abs(vel.x) < 1e-4f);
  CHECK(std::abs(vel.y) < 1e-4f);
  CHECK(std::abs(vel.z - expected_vz) < 1e-4f);

  // 位置: x_new = x_old + dt * v_new
  glm::vec4 pos = sim.readParticlePos(0);
  CHECK(std::abs(pos.x - 5.0f) < 1e-4f);
  CHECK(std::abs(pos.y - 5.0f) < 1e-4f);
  CHECK(std::abs(pos.z - (5.0f + dt * expected_vz)) < 1e-4f);

  sim.cleanup();
  ctx.cleanup();
}

// ─────────────────────────────────────────────────────────────────────────────
// テスト7-2: G2P速度勾配によるF行列更新
//
// 設定: v_x = A*(xi.x - xp.x), v_y=v_z=0 をグリッドに設定
// B-splineの線形完全性 sum_i (xi-xp)*dw_i.x = 1 より:
//   速度勾配 L_xx = A, その他 = 0
//   F_new = (I + dt*L)*I = diag(1+A*dt, 1, 1)
// ─────────────────────────────────────────────────────────────────────────────
TEST_CASE("MPM GPU Advanced - 7-2: G2P velocity gradient updates F matrix") {
  HeadlessCtx ctx;
  ctx.init();
  MPMHarness sim;
  sim.init(ctx, 8, 10.0f, SHADERS, 1);

  const float h = sim.cellSize();

  MPMHarness::Particle p;
  p.pos = {5.0f, 5.0f, 5.0f};
  p.Vp  = 1.0f;
  p.vel = {0.0f, 0.0f, 0.0f};
  p.F   = glm::mat3(1.0f);
  p.tau = glm::mat3(0.0f);
  sim.uploadParticles({p});

  // 速度場 v_x = A*(xi.x - xp.x) を27ノードに設定 (xp.x=5.0)
  // v_y = v_z = 0
  const float A  = 10.0f;
  const float dt = 0.01f;
  const int base = int(std::floor(5.0f / h)) - 1; // = 3

  const uint32_t NC = sim.totalCells();
  std::vector<glm::vec4> gridMom(NC, glm::vec4(0.0f));
  std::vector<float> gridMass(NC, 0.0f);

  for(int iz = 0; iz < 3; ++iz)
    for(int iy = 0; iy < 3; ++iy)
      for(int ix = 0; ix < 3; ++ix) {
        int nx = base + ix, ny = base + iy, nz = base + iz;
        if(nx < 0 || ny < 0 || nz < 0 || nx >= int(sim.gridRes()) || ny >= int(sim.gridRes()) || nz >= int(sim.gridRes())) continue;
        uint32_t m  = mpmMortonEncode(uint32_t(nx), uint32_t(ny), uint32_t(nz));
        float xi_x  = (nx + 0.5f) * h;
        gridMom[m]  = glm::vec4(A * (xi_x - 5.0f), 0.0f, 0.0f, 0.0f);
        gridMass[m] = 1.0f;
      }
  sim.uploadGrid(gridMom, gridMass);

  auto pc          = sim.makePC(dt, 1000.0f, 5000.0f, 11538.0f, 0.0f);
  pc.particleCount = 1;
  sim.runG2P(pc);

  // F[0][0] (col=0, row=0) = 1 + A*dt = 1.1
  glm::mat3 F = sim.readParticleF(0);
  CHECK(std::abs(F[0][0] - (1.0f + A * dt)) < 2e-3f);
  CHECK(std::abs(F[1][1] - 1.0f) < 1e-4f);
  CHECK(std::abs(F[2][2] - 1.0f) < 1e-4f);
  // 非対角 = 0 (速度場がx方向にのみ依存)
  CHECK(std::abs(F[0][1]) < 1e-4f);
  CHECK(std::abs(F[1][0]) < 1e-4f);
  CHECK(std::abs(F[0][2]) < 1e-4f);
  CHECK(std::abs(F[2][0]) < 1e-4f);

  // F_new=diag(1.1,1,1): x方向に伸び→ trε>0 → 体積膨張→ 全方向正の応力
  // τ_xx = λ*trε + 2μ*log(1.1) > τ_yy = λ*trε (x方向の追加引張り分だけ大きい)
  glm::mat3 tau = sim.readParticleStress(0);
  CHECK(tau[0][0] > 0.0f);               // 引張り応力 (正)
  CHECK(tau[1][1] > 0.0f);               // 体積膨張で全方向正
  CHECK(tau[0][0] > tau[1][1] + 100.0f); // x方向がy,zより顕著に大きい (差≈953)
  CHECK(std::abs(tau[0][1]) < 1.0f);     // 非対角は小さい

  sim.cleanup();
  ctx.cleanup();
}

// ─────────────────────────────────────────────────────────────────────────────
// テスト7-3: 複数粒子フルステップ — 運動量保存 (外力なし, tau=0)
//
// 根拠 (PIC): sum_p(m_p*v_p_new) = sum_g(m_g*v_g) = sum_g(P2G_mom_g) = sum_p(m_p*v_p_old)
//             ただし tau=0 (応力項なし), 境界なし, 重力なし が前提
// ─────────────────────────────────────────────────────────────────────────────
TEST_CASE("MPM GPU Advanced - 7-3: Multi-particle momentum conservation (no gravity, tau=0)") {
  HeadlessCtx ctx;
  ctx.init();
  MPMHarness sim;
  sim.init(ctx, 8, 10.0f, SHADERS, 4);

  // 4粒子: 境界から離れた位置、スケールアップ後も境界フリー
  // 各粒子が異なる軸方向に運動し、正反対の組で合計ゼロ
  const float rho0 = 1.0f;
  std::vector<MPMHarness::Particle> particles(4);
  // p0: x正向き, p1: x負向き (対称)
  particles[0].pos = {4.0f, 5.0f, 5.0f};
  particles[0].vel = {2.0f, 0.0f, 0.0f};
  particles[1].pos = {6.0f, 5.0f, 5.0f};
  particles[1].vel = {-2.0f, 0.0f, 0.0f};
  // p2: y正向き, p3: y負向き (対称)
  particles[2].pos = {5.0f, 4.0f, 5.0f};
  particles[2].vel = {0.0f, 2.0f, 0.0f};
  particles[3].pos = {5.0f, 6.0f, 5.0f};
  particles[3].vel = {0.0f, -2.0f, 0.0f};
  for(auto& pt : particles) {
    pt.Vp  = 0.3f;
    pt.F   = glm::mat3(1.0f);
    pt.tau = glm::mat3(0.0f);
  }
  sim.uploadParticles(particles);

  // 初期総運動量 p0+p1のx: 0, p2+p3のy: 0, z: 0 → 合計(0,0,0)
  const float mass        = rho0 * 0.3f;
  const glm::vec3 initMom = glm::vec3(0.0f); // 対称配置なので

  auto pc          = sim.makePC(0.01f, rho0, 5000.0f, 11538.0f, 0.0f);
  pc.particleCount = 4;

  sim.runFullStep(pc);

  // 各粒子の速度を読み取り総運動量を計算
  glm::vec3 totalMom(0.0f);
  for(uint32_t i = 0; i < 4; ++i) {
    glm::vec4 vel = sim.readParticleVel(i);
    totalMom += mass * glm::vec3(vel);
  }
  // tau=0・重力なし・境界なしのPICは運動量保存 → 誤差 < 1e-3
  CHECK(std::abs(totalMom.x - initMom.x) < 1e-3f);
  CHECK(std::abs(totalMom.y - initMom.y) < 1e-3f);
  CHECK(std::abs(totalMom.z - initMom.z) < 1e-3f);

  sim.cleanup();
  ctx.cleanup();
}

// ─────────────────────────────────────────────────────────────────────────────
// テスト7-4: 壁境界衝突 — 粒子が境界を超えず速度が反転またはゼロに
//
// 1粒子を左壁に向けて高速で発射。グリッドのfree-slip境界でv.xが減衰し、
// G2Pの位置クランプで粒子が境界外に出ないことを検証する。
// ─────────────────────────────────────────────────────────────────────────────
TEST_CASE("MPM GPU Advanced - 7-4: Wall boundary clamps particle position and velocity") {
  HeadlessCtx ctx;
  ctx.init();
  MPMHarness sim;
  sim.init(ctx, 8, 10.0f, SHADERS, 1);

  const float h      = sim.cellSize(); // 1.25
  const float margin = h * 1.5f;       // 1.875
  const float lo_x   = 0.0f + margin;

  // 左壁方向に高速発射
  MPMHarness::Particle p;
  p.pos = {2.5f, 5.0f, 5.0f};
  p.Vp  = h * h * h;
  p.vel = {-5.0f, 0.0f, 0.0f};
  p.F   = glm::mat3(1.0f);
  p.tau = glm::mat3(0.0f);
  sim.uploadParticles({p});

  auto pc          = sim.makePC(0.01f, 1000.0f, 1e4f, 2.3e4f, 0.0f);
  pc.particleCount = 1;

  // 30ステップで左壁に当たるはず (2.5 - 1.875) / 5 ≈ 0.125s = 12.5 steps)
  for(int step = 0; step < 30; ++step) {
    glm::vec4 curPos = sim.readParticlePos(0);
    MPMHarness::Particle cur;
    cur.pos = glm::vec3(curPos);
    cur.Vp  = curPos.w;
    cur.F   = sim.readParticleF(0);
    cur.tau = sim.readParticleStress(0);
    sim.runFullStep(pc);

    // 毎ステップ位置が境界内であること
    glm::vec4 pos = sim.readParticlePos(0);
    CHECK(pos.x >= lo_x - 1e-4f); // クランプされているはず
  }

  // 最終的に速度xは非負 (壁でゼロまたは反転)
  glm::vec4 finalVel = sim.readParticleVel(0);
  CHECK(finalVel.x >= -0.5f); // 大きな負のx速度は持たないはず
  CHECK(!std::isnan(finalVel.x));
  CHECK(!std::isnan(finalVel.y));
  CHECK(!std::isnan(finalVel.z));

  sim.cleanup();
  ctx.cleanup();
}

// ── 直方体(非立方体)ドメイン — 短辺軸の境界クランプ (issue #46) ────────────────
// MPMHarness は常に立方体ドメイン前提のため、このテストはMPMEngineを直接使いdomainSizeをY軸だけ短い偏平ドメインにしてG2Pの境界クランプ(mpm_g2p.comp)を検証する。
TEST_CASE("MPM GPU - 8-1: rectangular (non-cube) domain clamps particle to the short axis boundary") {
  HeadlessCtx ctx;
  ctx.init();

  MPMEngine engine;
  engine.maxParticles = 4;
  engine.domainSize   = glm::vec3(20.0f, 5.0f, 20.0f); // Y 軸だけ短い偏平ドメイン
  engine.cellSize     = 1.25f;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);

  const float Vp = engine.cellSize * engine.cellSize * engine.cellSize;
  // ドメイン中央付近から Y 方向へ高速発射 (X/Z 方向には力を加えない)
  std::vector<glm::vec4> pos = {glm::vec4(10.0f, 2.5f, 10.0f, Vp)};
  std::vector<glm::vec4> vel = {glm::vec4(0.0f, 50.0f, 0.0f, 0.0f)};
  engine.appendParticles(pos, vel);

  const float dt = 1.0f / 60.0f;
  for(int f = 0; f < 30; ++f) {
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, dt);
    ctx.submitCmd(cmd);
  }

  glm::vec4 p{};
  ctx.readBuffer(engine.getPositionBuffer(), 0, &p, sizeof(p));

  // Y 軸は短いドメイン (5m) の境界でクランプされているはず。
  // もし誤って X/Z 側の 20m がクランプ境界に使われていれば p.y はここまで到達しない。
  CHECK(!std::isnan(p.y));
  CHECK(p.y <= engine.domainSize.y);
  CHECK(p.y > engine.domainSize.y * 0.3f);
  // X/Z には力を加えていないため、ほぼ初期位置に留まっているはず。
  CHECK(std::abs(p.x - 10.0f) < 2.0f);
  CHECK(std::abs(p.z - 10.0f) < 2.0f);

  engine.cleanup();
  ctx.cleanup();
}

// ── メッシュSDFコライダー — 通常Boxコライダーとの比較 + 回転対応検証 ────────────

// 1辺2*halfExtentの立方体を12三角形(MeshTriangle)で構成。手組みの巻き順だけでは外向き統一できないため、原点中心の凸形状という前提で法線が重心と逆向き(内向き)なら反転する
static std::vector<MeshTriangle> makeCubeTris(float halfExtent) {
  glm::vec3 v[8];
  for(int i = 0; i < 8; ++i) v[i] = glm::vec3((i & 1) ? halfExtent : -halfExtent, (i & 2) ? halfExtent : -halfExtent, (i & 4) ? halfExtent : -halfExtent);
  int idx[12][3] = {
    {0, 1, 3}, {0, 3, 2}, {4, 7, 5}, {4, 6, 7}, {0, 4, 5}, {0, 5, 1}, {2, 3, 7}, {2, 7, 6}, {0, 2, 6}, {0, 6, 4}, {1, 5, 7}, {1, 7, 3},
  };
  std::vector<MeshTriangle> tris;
  for(auto& f : idx) {
    MeshTriangle t;
    t.v[0]             = v[f[0]];
    t.v[1]             = v[f[1]];
    t.v[2]             = v[f[2]];
    glm::vec3 n        = glm::normalize(glm::cross(t.v[1] - t.v[0], t.v[2] - t.v[0]));
    glm::vec3 centroid = (t.v[0] + t.v[1] + t.v[2]) / 3.0f;
    if(glm::dot(n, centroid) < 0.0f) n = -n;
    t.n = n;
    tris.push_back(t);
  }
  return tris;
}

// 初期化済みengineに落下粒子群+コライダーを設定し重力下でnFrames進めて最終位置を返す(メッシュSDFはアップロード先engineに紐づくためengineは呼び出し側でinit済みのものを渡す)
static std::vector<glm::vec4> dropOntoCollider(HeadlessCtx& ctx, MPMEngine& engine, const ColliderSet& cols, glm::vec3 dropCenter, int nFrames = 90) {
  auto gravity = GravityForce::FromDirection({0.0f, 0.0f, -1.0f}, 9.8f);
  engine.addForce(gravity);
  engine.setColliders(cols);

  const float Vp = engine.cellSize * engine.cellSize * engine.cellSize;
  std::vector<glm::vec4> pos, vel;
  for(int ix = -1; ix <= 1; ++ix)
    for(int iy = -1; iy <= 1; ++iy) {
      pos.push_back(glm::vec4(dropCenter.x + ix * 0.3f, dropCenter.y + iy * 0.3f, dropCenter.z, Vp));
      vel.push_back(glm::vec4(0.0f));
    }
  engine.appendParticles(pos, vel);

  const float dt = 1.0f / 60.0f;
  for(int f = 0; f < nFrames; ++f) {
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, dt);
    ctx.submitCmd(cmd);
  }

  std::vector<glm::vec4> out(pos.size());
  ctx.readBuffer(engine.getPositionBuffer(), 0, out.data(), out.size() * sizeof(glm::vec4));
  return out;
}

TEST_CASE("bakeLocalMeshSDF は面積ゼロの三角形があっても外側を内側にしない") {
  auto tris = makeCubeTris(0.5f);
  const glm::vec3 a(1.5f, 0.0f, 0.0f), b(2.0f, 0.0f, 0.0f);
  tris.push_back({glm::normalize(glm::cross(b - a, b - a)), {a, b, b}});
  const LocalMeshSDF grid = bakeLocalMeshSDF(tris, 32);
  size_t wrong = 0;
  for(uint32_t i = 0; i < grid.data.size(); ++i) {
    const glm::vec3 p = grid.localMin + glm::vec3(i % 32, (i / 32) % 32, i / 1024) * grid.cellSize;
    wrong += grid.data[i] < 0.0f && glm::any(glm::greaterThan(glm::abs(p), glm::vec3(0.5f + 1e-4f))) ? 1 : 0;
  }
  CHECK(wrong == 0);
}

TEST_CASE("MPM GPU - 9-1: Mesh SDF collider matches native Box collider (no rotation)") {
  HeadlessCtx ctx;
  ctx.init();

  const glm::vec3 center(5.0f, 5.0f, 3.0f);
  const float halfExtent = 1.0f;
  const glm::vec3 dropCenter(5.0f, 5.0f, 6.0f);

  MPMEngine boxEngine;
  boxEngine.maxParticles = 16;
  boxEngine.domainSize   = glm::vec3(10.0f, 10.0f, 10.0f);
  boxEngine.cellSize     = 0.2f;
  boxEngine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  ColliderSet boxCols;
  boxCols.addBox(center, glm::vec3(halfExtent), 0.1f, 0.3f);
  auto boxResult = dropOntoCollider(ctx, boxEngine, boxCols, dropCenter);
  boxEngine.cleanup();

  LocalMeshSDF grid = bakeLocalMeshSDF(makeCubeTris(halfExtent), 32);
  MPMEngine meshEngine;
  meshEngine.maxParticles = 16;
  meshEngine.domainSize   = glm::vec3(10.0f, 10.0f, 10.0f);
  meshEngine.cellSize     = 0.2f;
  meshEngine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  uint32_t sdfIdx = meshEngine.uploadColliderMeshSDF(grid);
  ColliderSet meshCols;
  meshCols.addMeshSDF(sdfIdx, grid, center, glm::quat(1, 0, 0, 0), {0, 0, 0}, {0, 0, 0}, 0.1f, 0.3f);
  auto meshResult = dropOntoCollider(ctx, meshEngine, meshCols, dropCenter);
  meshEngine.cleanup();

  REQUIRE(boxResult.size() == meshResult.size());
  float maxDiff = 0.0f;
  for(size_t i = 0; i < boxResult.size(); ++i) {
    CHECK(!std::isnan(meshResult[i].z));
    float d = glm::length(glm::vec3(boxResult[i]) - glm::vec3(meshResult[i]));
    maxDiff = std::max(maxDiff, d);
  }
  CHECK(maxDiff < 0.15f); // トライリニア近似と解析boxSDFの差はセルサイズ程度に収まるはず

  ctx.cleanup();
}

// ベイク結果を解析解と突き合わせる。三角形の辺の外側の領域(Ericson の辺BC)で距離と符号を誤ると、回転次第で粒子がすり抜ける
TEST_CASE("Mesh SDF bake matches analytic cube SDF") {
  const float halfExtent = 1.0f;
  for(uint32_t res : {32u, 33u, 48u}) {
    CAPTURE(res);
    const LocalMeshSDF grid = bakeLocalMeshSDF(makeCubeTris(halfExtent), res);
    float maxErr = 0.0f;
    for(uint32_t z = 0; z < res; ++z)
      for(uint32_t y = 0; y < res; ++y)
        for(uint32_t x = 0; x < res; ++x) {
          const glm::vec3 p = grid.localMin + glm::vec3(x, y, z) * grid.cellSize;
          const glm::vec3 q = glm::abs(p) - glm::vec3(halfExtent);
          const float sdf   = glm::length(glm::max(q, glm::vec3(0.0f))) + std::min(std::max(q.x, std::max(q.y, q.z)), 0.0f);
          maxErr            = std::max(maxErr, std::abs(grid.data[(size_t(z) * res + y) * res + x] - sdf));
        }
    CHECK(maxErr < 1e-4f);
  }
}

TEST_CASE("MPM GPU - 9-2: Mesh SDF collider applies rotation (particle rests on rotated face without penetrating)") {
  HeadlessCtx ctx;
  ctx.init();

  const glm::vec3 center(5.0f, 5.0f, 3.0f);
  const float halfExtent = 1.0f;
  // +-45/+-135度の回転はどれも立方体の稜線が中心の真上、高さ center.z + halfExtent*sqrt(2) に来る。向きによらず同じ結果になること
  float deg = 45.0f;
  SUBCASE("+45") { deg = 45.0f; }
  SUBCASE("-45") { deg = -45.0f; }
  SUBCASE("+135") { deg = 135.0f; }
  SUBCASE("-135") { deg = -135.0f; }
  CAPTURE(deg);
  const glm::quat rot(glm::angleAxis(glm::radians(deg), glm::vec3(0.0f, 1.0f, 0.0f)));
  const glm::vec3 dropCenter(5.0f, 5.0f, 6.0f);
  const float expectedTopZ = center.z + halfExtent * std::sqrt(2.0f);

  LocalMeshSDF grid = bakeLocalMeshSDF(makeCubeTris(halfExtent), 32);
  MPMEngine engine;
  engine.maxParticles = 16;
  engine.domainSize   = glm::vec3(10.0f, 10.0f, 10.0f);
  engine.cellSize     = 0.2f;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  uint32_t sdfIdx = engine.uploadColliderMeshSDF(grid);
  ColliderSet cols;
  cols.addMeshSDF(sdfIdx, grid, center, rot, {0, 0, 0}, {0, 0, 0}, 0.1f, 0.3f);
  auto result = dropOntoCollider(ctx, engine, cols, dropCenter);
  engine.cleanup();

  glm::quat invRot = glm::conjugate(rot);
  for(const auto& p4 : result) {
    CHECK(!std::isnan(p4.z));
    // 稜線の高さで受け止められている
    CHECK(p4.z > expectedTopZ - 0.15f);
    CHECK(p4.z < expectedTopZ + 0.15f);
    glm::vec3 localP = invRot * (glm::vec3(p4) - center);
    glm::vec3 q      = glm::abs(localP) - glm::vec3(halfExtent);
    float sdf        = glm::length(glm::max(q, glm::vec3(0.0f))) + std::min(std::max(q.x, std::max(q.y, q.z)), 0.0f);
    CHECK(sdf > -0.05f); // 回転コライダーのローカル空間で見て貫通していない(許容はネイティブ箱の 9-3 と同じ)
    CHECK(sdf < 0.2f);   // 表面近くで静止している(浮いていない)
  }

  ctx.cleanup();
}

TEST_CASE("MPM GPU - 9-3: Native Box collider applies rotation (particle rests on rotated face without penetrating)") {
  HeadlessCtx ctx;
  ctx.init();

  const glm::vec3 center(5.0f, 5.0f, 3.0f);
  const float halfExtent = 1.0f;
  const glm::quat rot(glm::angleAxis(glm::radians(45.0f), glm::vec3(0.0f, 1.0f, 0.0f)));
  const glm::vec3 dropCenter(5.0f, 5.0f, 6.0f);
  const float expectedTopZ = center.z + halfExtent * std::sqrt(2.0f);

  MPMEngine engine;
  engine.maxParticles = 16;
  engine.domainSize   = glm::vec3(10.0f, 10.0f, 10.0f);
  engine.cellSize     = 0.2f;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  ColliderSet cols;
  cols.addBox(center, glm::vec3(halfExtent), 0.1f, 0.3f, {0, 0, 0}, rot, {0, 0, 0});
  auto result = dropOntoCollider(ctx, engine, cols, dropCenter);
  engine.cleanup();

  glm::quat invRot = glm::conjugate(rot);
  for(const auto& p4 : result) {
    CHECK(!std::isnan(p4.z));
    CHECK(p4.z > expectedTopZ - 0.15f);
    CHECK(p4.z < expectedTopZ + 0.15f);
    glm::vec3 localP = invRot * (glm::vec3(p4) - center);
    glm::vec3 q      = glm::abs(localP) - glm::vec3(halfExtent);
    float sdf        = glm::length(glm::max(q, glm::vec3(0.0f))) + std::min(std::max(q.x, std::max(q.y, q.z)), 0.0f);
    CHECK(sdf > -0.05f); // 解析SDF(グリッド近似なし)なので9-2よりタイトな許容誤差でよい
    CHECK(sdf < 0.2f);
  }

  ctx.cleanup();
}

TEST_CASE("MPM GPU - 9-4: Native Cylinder collider (flat cap, no rotation) holds particle without penetrating") {
  HeadlessCtx ctx;
  ctx.init();

  const glm::vec3 center(5.0f, 5.0f, 3.0f);
  const float radius     = 1.0f;
  const float halfHeight = 1.0f;
  const glm::vec3 dropCenter(5.0f, 5.0f, 6.0f);
  const float expectedTopZ = center.z + halfHeight;

  MPMEngine engine;
  engine.maxParticles = 16;
  engine.domainSize   = glm::vec3(10.0f, 10.0f, 10.0f);
  engine.cellSize     = 0.2f;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  ColliderSet cols;
  cols.addCylinder(center, radius, halfHeight, 0.1f, 0.3f);
  auto result = dropOntoCollider(ctx, engine, cols, dropCenter);
  engine.cleanup();

  for(const auto& p4 : result) {
    CHECK(!std::isnan(p4.z));
    CHECK(p4.z > expectedTopZ - 0.15f);
    CHECK(p4.z < expectedTopZ + 0.15f);
    glm::vec3 localP = glm::vec3(p4) - center;
    float r          = glm::length(glm::vec2(localP.x, localP.y));
    glm::vec2 q      = glm::vec2(r - radius, std::abs(localP.z) - halfHeight);
    float sdf        = std::min(std::max(q.x, q.y), 0.0f) + glm::length(glm::max(q, glm::vec2(0.0f)));
    CHECK(sdf > -0.05f);
    CHECK(sdf < 0.2f);
  }

  ctx.cleanup();
}

TEST_CASE("MPM GPU - 9-5: Native Cylinder collider applies rotation (lying on its side)") {
  HeadlessCtx ctx;
  ctx.init();

  const glm::vec3 center(5.0f, 5.0f, 3.0f);
  const float radius     = 1.0f;
  const float halfHeight = 1.0f;
  // ローカルZ軸(円柱の軸)をワールドX軸へ倒す(横倒し)。円柱の"上"は中心+半径の高さになる
  const glm::quat rot(glm::angleAxis(glm::radians(90.0f), glm::vec3(0.0f, 1.0f, 0.0f)));
  const glm::vec3 dropCenter(5.0f, 5.0f, 6.0f);
  const float expectedTopZ = center.z + radius;

  MPMEngine engine;
  engine.maxParticles = 16;
  engine.domainSize   = glm::vec3(10.0f, 10.0f, 10.0f);
  engine.cellSize     = 0.2f;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  ColliderSet cols;
  cols.addCylinder(center, radius, halfHeight, 0.1f, 0.3f, {0, 0, 0}, rot, {0, 0, 0});
  auto result = dropOntoCollider(ctx, engine, cols, dropCenter);
  engine.cleanup();

  glm::quat invRot = glm::conjugate(rot);
  for(const auto& p4 : result) {
    CHECK(!std::isnan(p4.z));
    CHECK(p4.z > expectedTopZ - 0.15f);
    CHECK(p4.z < expectedTopZ + 0.15f);
    glm::vec3 localP = invRot * (glm::vec3(p4) - center);
    float r          = glm::length(glm::vec2(localP.x, localP.y));
    glm::vec2 q      = glm::vec2(r - radius, std::abs(localP.z) - halfHeight);
    float sdf        = std::min(std::max(q.x, q.y), 0.0f) + glm::length(glm::max(q, glm::vec2(0.0f)));
    CHECK(sdf > -0.05f);
    CHECK(sdf < 0.2f);
  }

  ctx.cleanup();
}

// ── アクティブ領域 (粒子が触れるノードの AABB だけをゼロクリア/更新) と P2G の共有メモリタイル集約は、
// 従来の全セル処理/直接 atomicAdd と厳密に同じ結果になる (固定小数点の整数加算なので順序に依存しない) ────────────────
namespace {
std::vector<glm::vec4> runFixedScene(bool activeBox, uint32_t p2gGroup, bool shuffled, bool sortParticles = true, int gridLayout = 0) {
  HeadlessCtx ctx;
  ctx.init();
  MPMEngine engine;
  engine.domainSize    = glm::vec3(8.0f); // 40^3 セル (2 のべき乗でない: Morton の立方体は 64^3)
  engine.cellSize      = 0.2f;
  engine.maxParticles  = 4096;
  engine.activeGridBox = activeBox;
  engine.p2gGroupSize  = p2gGroup;
  engine.sortParticles = sortParticles;
  engine.forceGridLayout = gridLayout;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  engine.numSubsteps = 10;
  engine.addForce(GravityForce::FromDirection({0.0f, 0.0f, -1.0f}, 9.8f));
  ColliderSet cols;
  cols.addPlane({4.0f, 4.0f, 0.0f}, {0, 0, 1}, 0.0f, 0.3f);
  engine.setColliders(cols);

  const float h  = 0.1f;
  const float Vp = h * h * h;
  std::vector<glm::vec4> pos, vel;
  for(int iz = 0; iz < 10; ++iz)
    for(int iy = 0; iy < 20; ++iy)
      for(int ix = 0; ix < 20; ++ix) {
        const float jx = 0.013f * float((ix * 7 + iy * 3 + iz) % 5);
        pos.push_back(glm::vec4(3.0f + ix * h + jx, 3.0f + iy * h, 1.0f + iz * h, Vp));
        vel.push_back(glm::vec4(0.3f, -0.2f, 0.0f, 0.0f));
      }
  if(shuffled) { // 並びが空間的にばらける場合 (共有タイルが使えず直接加算に落ちる経路)
    for(size_t i = 0; i < pos.size(); ++i) {
      const size_t j = (i * 2654435761u) % pos.size();
      std::swap(pos[i], pos[j]);
      std::swap(vel[i], vel[j]);
    }
  }
  engine.appendParticles(pos, vel);
  for(int f = 0; f < 20; ++f) {
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, 1.0f / 60.0f);
    ctx.submitCmd(cmd);
  }
  std::vector<glm::vec4> out(pos.size() * 2);
  ctx.readBuffer(engine.getPositionBuffer(), 0, out.data(), pos.size() * sizeof(glm::vec4));
  ctx.readBuffer(engine.getVelocityBuffer(), 0, out.data() + pos.size(), pos.size() * sizeof(glm::vec4));
  engine.cleanup();
  ctx.cleanup();
  return out;
}
} // namespace

TEST_CASE("MPM GPU - 10-1: active grid box + P2G tile aggregation + particle ordering and Morton/linear grid layouts are bit-identical to the full-grid / direct-atomic path") {
  for(bool shuffled : {false, true}) {
    const auto ref = runFixedScene(/*activeBox=*/false, /*p2gGroup=*/256, shuffled, /*sortParticles=*/false); // 全セル処理・並べ替えなし
    struct Cfg { bool box; uint32_t wg; bool sort; int layout; }; // layout: 0=自動 (この 40^3 格子は Morton の確保が実セルの 4 倍なので線形)、1=線形、2=Morton
    for(const Cfg& cfg : {Cfg{true, 64, false, 0}, Cfg{true, 128, true, 0}, Cfg{false, 128, true, 0}, Cfg{true, 256, true, 0}, Cfg{true, 32, true, 0}, Cfg{true, 128, true, 1}, Cfg{true, 128, true, 2}, Cfg{false, 256, false, 2}}) {
      const auto got = runFixedScene(cfg.box, cfg.wg, shuffled, cfg.sort, cfg.layout);
      REQUIRE(got.size() == ref.size());
      size_t diff = 0;
      for(size_t i = 0; i < ref.size(); ++i)
        if(std::memcmp(&ref[i], &got[i], sizeof(glm::vec4)) != 0) ++diff;
      CHECK(diff == 0);
    }
    // 重力で落下・床で停止していること (自明な結果ではない)
    float minZ = 1e9f;
    for(size_t i = 0; i < ref.size() / 2; ++i) minZ = std::min(minZ, ref[i].z);
    CHECK(std::isfinite(minZ));
    CHECK(minZ < 1.0f);
  }
}

// ── 粒子の離散化 (MPMEngine::separation) ─────────────────────────────────────
TEST_CASE("MPM Separation - 近すぎる粒子の組は最小距離まで離れ、対象外の材料は動かない") {
  HeadlessCtx ctx;
  ctx.init();
  MPMEngine e;
  e.domainSize         = glm::vec3(4.0f);
  e.cellSize           = 0.25f;
  e.maxParticles       = 4;
  e.separation         = 0.1f;
  e.separationInterval = 1;
  e.separationMask     = 1u; // material 0 だけ
  e.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  e.numSubsteps = 20;

  float other;
  const uint32_t id = 1;
  std::memcpy(&other, &id, 4);
  const float Vp = 1e-3f;
  e.appendParticles({{2.0f, 2.0f, 2.0f, Vp}, {2.02f, 2.0f, 2.0f, Vp}, {1.0f, 2.0f, 2.0f, Vp}, {1.02f, 2.0f, 2.0f, Vp}},
                    {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, other}, {0, 0, 0, other}});
  VkCommandBuffer cmd = ctx.beginCmd();
  e.step(cmd, 1e-3f);
  ctx.submitCmd(cmd);

  std::vector<glm::vec4> pos(4);
  ctx.readBuffer(e.getPositionBuffer(), 0, pos.data(), sizeof(glm::vec4) * 4);
  CHECK(glm::distance(glm::vec3(pos[0]), glm::vec3(pos[1])) == doctest::Approx(0.1f).epsilon(0.02));
  CHECK(glm::distance(glm::vec3(pos[2]), glm::vec3(pos[3])) == doctest::Approx(0.02f).epsilon(0.02));
  e.cleanup();
  ctx.cleanup();
}

// ── 密度ベースの流体圧力 (MaterialParams::hardening > 0) と二相 (MPMEngine::solidMask) ──
namespace {
// 一辺 n 粒子の立方体を center に置く。spacing が粒子の体積 sp^3 の 1 辺より小さければ圧縮状態
void addBlock(std::vector<glm::vec4>& pos, std::vector<glm::vec4>& vel, glm::vec3 center, int n, float spacing, float sp, uint32_t mat) {
  float w;
  std::memcpy(&w, &mat, 4);
  for(int z = 0; z < n; z++)
    for(int y = 0; y < n; y++)
      for(int x = 0; x < n; x++) {
        pos.emplace_back(center + (glm::vec3(x, y, z) - 0.5f * float(n - 1)) * spacing, sp * sp * sp);
        vel.emplace_back(0.0f, 0.0f, 0.0f, w);
      }
}
std::vector<glm::vec4> run(MPMEngine& e, HeadlessCtx& ctx, int steps, float dt) {
  for(int i = 0; i < steps; i++) {
    VkCommandBuffer cmd = ctx.beginCmd();
    e.step(cmd, dt);
    ctx.submitCmd(cmd);
  }
  std::vector<glm::vec4> pos(e.liveParticleCount());
  ctx.readBuffer(e.getPositionBuffer(), 0, pos.data(), pos.size() * sizeof(glm::vec4));
  return pos;
}
} // namespace

TEST_CASE("MPM Fluid - 密度ベースの圧力は圧縮を押し戻し、引張は持たない") {
  HeadlessCtx ctx;
  ctx.init();
  const float h = 0.1f, sp = 0.05f;
  MaterialParams water = presetWater(1000.0f, 1e4f);
  water.hardening      = 1.0f;
  // 静止長の 0.6 倍に詰めた塊は広がる。外向きの速度を持つまばらな塊は引き戻されない
  auto extent = [&](float spacing, float outward, float densityOnly = 1.0f) {
    water.hardening = densityOnly;
    MPMEngine e;
    e.domainSize   = glm::vec3(3.2f);
    e.cellSize     = h;
    e.maxParticles = 1000;
    e.setFixedPointScale(1e7f);
    e.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
    e.setMaterials({water});
    e.numSubsteps = 20;
    e.flip_ratio  = -1.0f; // APIC: PIC は膨張の速度場を数十ステップで散逸させる
    std::vector<glm::vec4> pos, vel;
    addBlock(pos, vel, glm::vec3(1.6f), 8, spacing, sp, 0);
    for(size_t i = 0; i < pos.size(); i++) vel[i] = glm::vec4((glm::vec3(pos[i]) - 1.6f) * outward, vel[i].w);
    e.appendParticles(pos, vel);
    float r = 0.0f;
    for(const auto& p : run(e, ctx, 20, 2e-3f)) r += glm::length(glm::vec3(p) - 1.6f) / 512.0f;
    float r0 = 0.0f;
    for(const auto& p : pos) r0 += glm::length(glm::vec3(p) - 1.6f) / 512.0f;
    e.cleanup();
    return r / r0;
  };
  CHECK(extent(0.6f * sp, 0.0f) > 1.05f);
  const float free = extent(sp, 1.0f);
  CHECK(free > 1.02f);                      // 0.04 s で約 4% 広がる速度が残る
  CHECK(free > extent(sp, 1.0f, 0.0f));     // 履歴の J を使う流体は引張で引き戻す
  ctx.cleanup();
}

TEST_CASE("MPM TwoPhase - 流体に浸かった固体は密度が小さければ浮き、大きければ沈む") {
  HeadlessCtx ctx;
  ctx.init();
  const float h = 0.1f, sp = 0.05f;
  // 固体の重心と流体の重心の高さの差の変化 (正 = 固体が相対的に上がった)
  auto rise = [&](float rhoS) {
    MPMEngine e;
    e.domainSize    = {1.0f, 1.0f, 1.6f}; // 壁は端の 2 セルなので内側は一辺 0.6 m
    e.cellSize      = h;
    e.maxParticles  = 8000;
    e.solidMask     = 1u << 1;
    e.dragTime      = 0.1f;
    e.phaseFluidRho = 1000.0f;
    e.phaseSolidRho = rhoS;
    e.setFixedPointScale(1e6f); // 既定の 65536 では 1 粒子の運動量が丸められて速度が積算されない
    e.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
    MaterialParams water = presetWater(1000.0f, 2e4f), grain = presetSand(1e4f, 0.3f, rhoS);
    water.hardening = 1.0f;
    e.setMaterials({water, grain});
    e.numSubsteps = 20;
    e.addForce(GravityForce::FromDirection({0.0f, 0.0f, -1.0f}, 9.8f));
    std::vector<glm::vec4> pos, vel;
    addBlock(pos, vel, {0.5f, 0.5f, 0.5f}, 12, sp, sp, 0); // 床の上の水
    const size_t nWater = pos.size();
    addBlock(pos, vel, {0.5f, 0.5f, 0.45f}, 4, sp, sp, 1); // その中の固体
    e.appendParticles(pos, vel);
    const auto out = run(e, ctx, 100, 2e-3f);
    float d = 0.0f;
    for(size_t i = 0; i < out.size(); i++) d += (out[i].z - pos[i].z) * (i < nWater ? -1.0f / float(nWater) : 1.0f / float(out.size() - nWater));
    e.cleanup();
    return d;
  };
  CHECK(rise(500.0f) > 0.01f);
  CHECK(rise(2000.0f) < -0.01f);
  ctx.cleanup();
}

TEST_CASE("MPM TwoPhase - 濃度の沈降は床に溜まり、上を薄くする") {
  HeadlessCtx ctx;
  ctx.init();
  const float h = 0.1f, sp = 0.05f;
  MPMEngine e;
  e.domainSize    = {1.0f, 1.0f, 1.6f};
  e.cellSize      = h;
  e.maxParticles  = 4000;
  e.solidMask     = 1u << 1;
  e.phaseFluidRho = 1000.0f;
  e.settleRate    = 2.0f;
  e.settleFloor   = 0.2f; // 壁は端の 2 セル
  e.setFixedPointScale(1e6f);
  e.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  MaterialParams water = presetWater(1000.0f, 2e4f);
  water.hardening      = 1.0f;
  e.setMaterials({water});
  e.numSubsteps = 20;
  e.addForce(GravityForce::FromDirection({0.0f, 0.0f, -1.0f}, 9.8f));
  std::vector<glm::vec4> pos, vel;
  addBlock(pos, vel, {0.5f, 0.5f, 0.5f}, 12, sp, sp, 0); // 床の上の水 (高さ 0.2..0.8)
  e.appendParticles(pos, vel);
  e.setConcentration(std::vector<float>(pos.size(), 0.4f));
  const auto out = run(e, ctx, 100, 5e-3f);
  std::vector<float> alpha(2 * out.size());
  ctx.readBuffer(e.getConcentrationBuffer(), 0, alpha.data(), alpha.size() * sizeof(float));
  float bottom = 0.0f, top = 0.0f;
  int nb = 0, nt = 0;
  for(size_t i = 0; i < out.size(); i++) {
    if(out[i].z < 0.3f) bottom += alpha[2 * i], nb++;
    if(out[i].z > 0.65f) top += alpha[2 * i], nt++;
  }
  REQUIRE(nb > 0);
  REQUIRE(nt > 0);
  CHECK(bottom / float(nb) > 0.55f);
  CHECK(top / float(nt) < 0.25f);
  e.cleanup();
  ctx.cleanup();
}

// 軟らかい弾性体の塊は、重力で自由落下しても発散しない。
// svd3 が返す U, V が転置のままだと、主軸が座標軸からずれた微小な変形で応力の向きが逆回転し、APIC でも FLIP でも指数的に発散した
TEST_CASE("MPM Elastic - 軟らかい弾性体の塊は自由落下しても発散しない") {
  HeadlessCtx ctx;
  ctx.init();
  struct Case { float flip, E, nu; };
  for(const Case c : {Case{-1.0f, 5e4f, 0.3f}, Case{-1.0f, 5e4f, 0.45f}, Case{0.5f, 5e4f, 0.3f}, Case{0.0f, 5e4f, 0.3f}}) {
    const float sp = 0.001f, h = 0.002f, dt = 1.25e-5f;
    MPMEngine e;
    e.domainSize   = glm::vec3(0.08f);
    e.cellSize     = h;
    e.maxParticles = 2000;
    e.setFixedPointScale(2.5e12f); // 粒子 1 個の応力の力積が丸められて消えない細かさ
    e.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
    e.flip_ratio = c.flip;
    MaterialParams jelly = presetJelly(c.E, c.nu, 850.0f);
    jelly.flipOverride   = 1e-6f;
    e.setMaterials({jelly});
    e.numSubsteps = 1;
    e.addForce(GravityForce::FromDirection({0.0f, 0.0f, -1.0f}, 9.8f));
    std::vector<glm::vec4> pos, vel;
    addBlock(pos, vel, {0.04f, 0.04f, 0.04f}, 10, sp, sp, 0);
    e.appendParticles(pos, vel);
    const int steps = int(0.02f / dt);
    for(int i = 0; i < steps; i++) {
      VkCommandBuffer cmd = ctx.beginCmd();
      e.step(cmd, dt);
      ctx.submitCmd(cmd);
    }
    std::vector<glm::vec4> v(e.liveParticleCount());
    ctx.readBuffer(e.getVelocityBuffer(), 0, v.data(), v.size() * sizeof(glm::vec4));
    float vmax = 0.0f;
    for(const auto& q : v) vmax = std::max(vmax, glm::length(glm::vec3(q)));
    CHECK(vmax < 0.25f); // 自由落下の速さは 9.8 * 0.02 = 0.196 m/s
    e.cleanup();
  }
  ctx.cleanup();
}

// 表面張力: 無重力で浮かべた水の立方体は、σ > 0 なら角が丸まって中心へ縮む。σ = 0 (既定) なら従来どおり縮まない
TEST_CASE("MPM SurfaceTension - 水の立方体の角は表面張力で中心へ引かれる") {
  HeadlessCtx ctx;
  ctx.init();
  const float h = 0.1f, sp = 0.05f;
  auto cornerRadius = [&](float sigma) {
    MPMEngine e;
    e.domainSize     = {1.6f, 1.6f, 1.6f};
    e.cellSize       = h;
    e.maxParticles   = 4000;
    e.surfaceTension = sigma;
    e.setFixedPointScale(1e6f);
    e.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
    MaterialParams water = presetWater(1000.0f, 2e4f);
    water.hardening      = 1.0f;
    e.setMaterials({water});
    e.numSubsteps = 1;
    std::vector<glm::vec4> pos, vel;
    addBlock(pos, vel, glm::vec3(0.8f), 12, sp, sp, 0);
    e.appendParticles(pos, vel);
    const auto out = run(e, ctx, 150, 2e-3f);
    float r = 0.0f;
    for(const auto& p : out) r = std::max(r, glm::length(glm::vec3(p) - 0.8f));
    e.cleanup();
    return r;
  };
  const float r0 = cornerRadius(0.0f), r1 = cornerRadius(200.0f);
  std::printf("surface tension: corner radius sigma=0 %.4f  sigma=200 %.4f\n", r0, r1);
  CHECK(r1 < r0 - 0.02f);
  ctx.cleanup();
}

// 表面張力の占有率ステンシルは界面節点の ±2 セルを読む。アクティブ領域 (粒子が触れる節点の AABB) の
// 外側はゼロクリアされないので、領域が縮んだ履歴があると古い gridMass / PHASE_VOL が残る。
// 領域外は今サブステップでは粒子が触れていない = 質量 0 なので、全セル処理とビット一致しなければならない
TEST_CASE("MPM SurfaceTension - アクティブ領域の外の古い格子質量を読まない (全セル処理とビット一致)") {
  HeadlessCtx ctx;
  ctx.init();
  const float h = 0.1f, sp = 0.05f;
  // 大きな塊を 1 ステップ回して格子に質量を残し、粒子を入れ替えて小さい塊にする (領域が縮む履歴)
  auto scene = [&](bool activeBox, uint32_t solidMask) {
    MPMEngine e;
    e.domainSize     = {1.6f, 1.6f, 1.6f};
    e.cellSize       = h;
    e.maxParticles   = 4000;
    e.activeGridBox  = activeBox;
    e.solidMask      = solidMask; // 二相では占有率に PHASE_VOL を読む (そちらも領域外は古い値が残る)
    e.surfaceTension = 200.0f;
    e.setFixedPointScale(1e6f);
    e.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
    MaterialParams water = presetWater(1000.0f, 2e4f);
    water.hardening      = 1.0f;
    e.setMaterials({water, presetSand(1e4f, 0.3f, 1500.0f)});
    e.numSubsteps = 1;
    std::vector<glm::vec4> pos, vel;
    addBlock(pos, vel, glm::vec3(0.8f), 12, sp, sp, 0);
    e.appendParticles(pos, vel);
    run(e, ctx, 1, 2e-3f);
    e.resetParticles();
    pos.clear();
    vel.clear();
    addBlock(pos, vel, glm::vec3(0.8f), 8, sp, sp, 0);
    e.appendParticles(pos, vel);
    std::vector<glm::vec4> out = run(e, ctx, 10, 2e-3f);
    out.resize(pos.size() * 2);
    ctx.readBuffer(e.getVelocityBuffer(), 0, out.data() + pos.size(), pos.size() * sizeof(glm::vec4));
    e.cleanup();
    return out;
  };
  for(uint32_t solidMask : {0u, 1u << 1}) {
    const auto active = scene(true, solidMask);
    const auto full   = scene(false, solidMask);
    const auto repeat = scene(true, solidMask); // 履歴・バッファ確保の順序に依らず同じ結果になる
    REQUIRE(active.size() == full.size());
    size_t diff = 0;
    float maxDiff = 0.0f;
    for(size_t i = 0; i < active.size(); ++i) {
      if(std::memcmp(&active[i], &full[i], sizeof(glm::vec4)) != 0) ++diff;
      for(int k = 0; k < 4; ++k) maxDiff = std::max(maxDiff, std::abs(active[i][k] - full[i][k]));
    }
    std::printf("surface tension active-box vs full-grid (solidMask=%u): diff %zu/%zu max %.6g\n", solidMask, diff, active.size(), double(maxDiff));
    CHECK(diff == 0);
    CHECK(std::memcmp(active.data(), repeat.data(), active.size() * sizeof(glm::vec4)) == 0);
  }
  ctx.cleanup();
}

// ── シェーダの機能フラグ (MPMFeatures.h): 自動判定・上書き・結果の同一性 ──────────────
namespace {
struct FeatScene {
  uint32_t solidMask = 0;
  float dissolve = 0.0f, surfaceTension = 0.0f;
  std::vector<MaterialParams> mats;
  uint32_t forceOn = 0, forceOff = 0;
  float softBand = -1.0f; // >= 0 ならメッシュ SDF コライダー (箱) を足す
};
// 戻り値: step 後の粒子の位置。activeOut に step 後のコンパイル済み機能を返す
std::vector<glm::vec4> runFeatScene(HeadlessCtx& ctx, const FeatScene& sc, uint32_t& activeOut, int steps = 30) {
  const float h = 0.1f, sp = 0.05f;
  MPMEngine e;
  e.domainSize       = {1.6f, 1.6f, 1.6f};
  e.cellSize         = h;
  e.maxParticles     = 4000;
  e.solidMask        = sc.solidMask;
  e.dissolveRate     = sc.dissolve;
  e.surfaceTension   = sc.surfaceTension;
  e.featuresForceOn  = sc.forceOn;
  e.featuresForceOff = sc.forceOff;
  e.setFixedPointScale(1e6f);
  e.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  if(!sc.mats.empty()) e.setMaterials(sc.mats);
  e.numSubsteps = 5;
  e.addForce(GravityForce::FromDirection({0.0f, -1.0f, 0.0f}, 9.8f));
  if(sc.softBand >= 0.0f) {
    // 床の近くに置いた箱 (形はテスト用の小さな立方体メッシュ SDF)
    LocalMeshSDF grid;
    grid.res      = 8;
    grid.cellSize = 0.05f;
    grid.localMin = glm::vec3(-0.2f);
    grid.data.assign(8 * 8 * 8, 0.0f);
    for(uint32_t z = 0; z < 8; z++)
      for(uint32_t y = 0; y < 8; y++)
        for(uint32_t x = 0; x < 8; x++) {
          const glm::vec3 q = grid.localMin + (glm::vec3(x, y, z) + 0.5f) * grid.cellSize;
          grid.data[x + 8 * (y + 8 * z)] = glm::length(glm::max(glm::abs(q) - 0.1f, 0.0f)) + std::min(std::max(std::abs(q.x) - 0.1f, std::max(std::abs(q.y) - 0.1f, std::abs(q.z) - 0.1f)), 0.0f);
        }
    const uint32_t idx = e.uploadColliderMeshSDF(grid);
    ColliderSet cols;
    cols.addMeshSDF(idx, grid, {0.8f, 0.25f, 0.8f}, glm::quat(1, 0, 0, 0), {0, 0, 0}, {0, 0, 0}, 0.1f, 0.3f, sc.softBand);
    e.setColliders(cols);
  }
  std::vector<glm::vec4> pos, vel;
  addBlock(pos, vel, {0.8f, 0.8f, 0.8f}, 8, sp, sp, 0);
  addBlock(pos, vel, {0.8f, 0.8f, 1.1f}, 4, sp, sp, sc.mats.size() > 1 ? 1u : 0u);
  e.appendParticles(pos, vel);
  const auto out = run(e, ctx, steps, 2e-3f);
  activeOut      = e.activeFeatures();
  e.cleanup();
  return out;
}
bool sameBits(const std::vector<glm::vec4>& a, const std::vector<glm::vec4>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(glm::vec4)) == 0; }
} // namespace

TEST_CASE("MPM Features - 設定・材料・コライダーから使う機能を自動で判定する") {
  HeadlessCtx ctx;
  ctx.init();
  uint32_t f = 0;
  runFeatScene(ctx, {}, f, 1);
  CHECK((f & ~MPMFeature::kModels) == MPMFeature::kDefaultOn); // 何も使わなければ J 補正 (従来から常時有効) だけ
  MaterialParams water = presetWater(1000.0f, 1e4f);
  runFeatScene(ctx, {0, 0, 0, {water}}, f, 1);
  CHECK((f & ~MPMFeature::kModels) == MPMFeature::kDefaultOn);
  MaterialParams nacc = presetJelly(), brk = presetSand();
  nacc.model = uint32_t(MaterialModel::NACC);
  nacc.M_friction = 1.0f; nacc.q_cohesion = 0.2f; nacc.q_max = 0.01f; nacc.xi = 3.0f;
  runFeatScene(ctx, {0, 0, 0, {water, nacc}}, f, 1);
  CHECK((f & ~MPMFeature::kModels) == (MPMFeature::kDefaultOn | MPMFeature::NACC));
  nacc.breakMaterial = 1;
  runFeatScene(ctx, {0, 0, 0, {water, nacc}}, f, 1);
  CHECK((f & ~MPMFeature::kModels) == (MPMFeature::kDefaultOn | MPMFeature::NACC | MPMFeature::BREAK));
  water.hardening = 1.0f;
  water.flipOverride = 0.5f;
  water.settleSpeed = 0.1f;
  runFeatScene(ctx, {0, 0, 0, {water}}, f, 1);
  CHECK((f & ~MPMFeature::kModels) == (MPMFeature::kDefaultOn | MPMFeature::FLUID_DENSITY_ONLY | MPMFeature::MAT_FLIP | MPMFeature::MAT_SETTLE));
  runFeatScene(ctx, {1u << 1}, f, 1);
  CHECK((f & ~MPMFeature::kModels) == (MPMFeature::kDefaultOn | MPMFeature::TWO_PHASE));
  runFeatScene(ctx, {1u << 1, 1.0f}, f, 1);
  CHECK((f & ~MPMFeature::kModels) == (MPMFeature::kDefaultOn | MPMFeature::TWO_PHASE | MPMFeature::CONCENTRATION));
  runFeatScene(ctx, {0, 0, 200.0f}, f, 1);
  CHECK((f & ~MPMFeature::kModels) == (MPMFeature::kDefaultOn | MPMFeature::SURFACE_TENSION));
  runFeatScene(ctx, {0, 0, 0, {}, 0, 0, 0.0f}, f, 1);
  CHECK((f & ~MPMFeature::kModels) == (MPMFeature::kDefaultOn | MPMFeature::G2P_COLLIDER)); // softBand = 0 は従来どおり
  runFeatScene(ctx, {0, 0, 0, {}, 0, 0, 0.05f}, f, 1);
  CHECK((f & ~MPMFeature::kModels) == (MPMFeature::kDefaultOn | MPMFeature::SOFTBAND | MPMFeature::G2P_COLLIDER));
  // 上書き
  runFeatScene(ctx, {0, 0, 0, {}, MPMFeature::NACC | MPMFeature::SURFACE_TENSION, 0}, f, 1);
  CHECK((f & ~MPMFeature::kModels) == (MPMFeature::kDefaultOn | MPMFeature::NACC | MPMFeature::SURFACE_TENSION));
  runFeatScene(ctx, {0, 0, 0, {}, 0, MPMFeature::FLUID_J_CLAMP}, f, 1);
  CHECK((f & ~MPMFeature::kModels) == 0u);
  runFeatScene(ctx, {0, 0, 200.0f, {}, 0, MPMFeature::SURFACE_TENSION}, f, 1); // Off が自動判定に勝つ
  CHECK((f & ~MPMFeature::kModels) == MPMFeature::kDefaultOn);
  ctx.cleanup();
}

TEST_CASE("MPM Features - 使わない機能を全部有効にしても結果はビット一致 (機能 on/off の両方が従来と同じ挙動)") {
  HeadlessCtx ctx;
  ctx.init();
  MaterialParams water = presetWater(1000.0f, 1e4f), jelly = presetJelly(1e4f, 0.3f, 1000.0f), sand = presetSand();
  uint32_t fa = 0, fb = 0;
  // 流体 + 弾性 + 砂: どの機能も使わないシーン。自動 (最小) と全機能有効で同じ結果になる
  FeatScene base{0, 0, 0, {water, jelly, sand}};
  const auto a = runFeatScene(ctx, base, fa);
  FeatScene all = base;
  all.forceOn   = MPMFeature::kAll;
  const auto b  = runFeatScene(ctx, all, fb);
  CHECK((fa & ~MPMFeature::kModels) == MPMFeature::kDefaultOn);
  CHECK(fb == MPMFeature::kAll);
  CHECK(sameBits(a, b));
  // 二相・濃度・表面張力を使うシーンでは、使わない NACC/BREAK/SOFTBAND 等を足しても同一
  FeatScene tp{1u << 2, 1.0f, 100.0f, {water, jelly, sand}};
  tp.mats[0].hardening = 1.0f;
  const auto c = runFeatScene(ctx, tp, fa);
  FeatScene tp2 = tp;
  tp2.forceOn   = MPMFeature::kAll;
  const auto d  = runFeatScene(ctx, tp2, fb);
  CHECK((fa & ~MPMFeature::kModels) == (MPMFeature::kDefaultOn | MPMFeature::TWO_PHASE | MPMFeature::CONCENTRATION | MPMFeature::SURFACE_TENSION | MPMFeature::FLUID_DENSITY_ONLY));
  CHECK(sameBits(c, d));
  ctx.cleanup();
}

TEST_CASE("MPM Features - 機能を外すとその機能の挙動が無くなり、入れると戻る (NACC / J 補正 / 二相)") {
  HeadlessCtx ctx;
  ctx.init();
  MaterialParams water = presetWater(1000.0f, 1e4f), nacc = presetJelly(1e4f, 0.3f, 1000.0f);
  nacc.model      = uint32_t(MaterialModel::NACC);
  nacc.M_friction = 1.0f; nacc.q_cohesion = 0.2f; nacc.q_max = 0.01f; nacc.xi = 3.0f;
  uint32_t fa, fb;
  // NACC: 自動 (有効) と強制 off (弾性として動く) で結果が変わる
  const auto a = runFeatScene(ctx, {0, 0, 0, {water, nacc}}, fa, 60);
  const auto b = runFeatScene(ctx, {0, 0, 0, {water, nacc}, 0, MPMFeature::NACC}, fb, 60);
  CHECK((fa & MPMFeature::NACC) != 0u);
  CHECK((fb & MPMFeature::NACC) == 0u);
  CHECK(!sameBits(a, b));
  // 二相: 固体の材料 (slot 1) が別の格子で動くかどうか
  MaterialParams sand = presetSand(1e4f, 0.3f, 1500.0f);
  water.hardening = 1.0f;
  const auto c = runFeatScene(ctx, {1u << 1, 0, 0, {water, sand}}, fa, 60);
  const auto d = runFeatScene(ctx, {1u << 1, 0, 0, {water, sand}, 0, MPMFeature::TWO_PHASE}, fb, 60);
  CHECK((fa & MPMFeature::TWO_PHASE) != 0u);
  CHECK((fb & MPMFeature::TWO_PHASE) == 0u);
  CHECK(!sameBits(c, d));
  // J 補正: off は補正なしの従来の J
  water.hardening = 0.0f;
  const auto e1 = runFeatScene(ctx, {0, 0, 0, {water}}, fa, 60);
  const auto e2 = runFeatScene(ctx, {0, 0, 0, {water}, 0, MPMFeature::FLUID_J_CLAMP}, fb, 60);
  CHECK((fa & MPMFeature::FLUID_J_CLAMP) != 0u);
  CHECK((fb & MPMFeature::FLUID_J_CLAMP) == 0u);
  CHECK(e1.size() == e2.size()); // off でも動く (結果の差は密度が詰まるシーンで出る。ここでは機能の有無とコンパイルを確認)
  ctx.cleanup();
}

TEST_CASE("MPM Features - 起動後に必要になった機能は次の step() でパイプラインを作り直して有効になる") {
  HeadlessCtx ctx;
  ctx.init();
  MPMEngine e;
  e.domainSize   = {1.6f, 1.6f, 1.6f};
  e.cellSize     = 0.1f;
  e.maxParticles = 4000;
  e.setFixedPointScale(1e6f);
  e.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  CHECK(e.activeFeatures() == 0u); // パイプラインは最初の step() で作る (init の後の設定を全部見てから 1 回だけコンパイル)
  std::vector<glm::vec4> pos, vel;
  addBlock(pos, vel, {0.8f, 0.8f, 0.8f}, 6, 0.05f, 0.05f, 0);
  e.appendParticles(pos, vel);
  run(e, ctx, 2, 2e-3f);
  CHECK((e.activeFeatures() & ~MPMFeature::kModels) == MPMFeature::kDefaultOn);
  e.surfaceTension = 100.0f; // 実行中に変更
  run(e, ctx, 2, 2e-3f);
  CHECK((e.activeFeatures() & ~MPMFeature::kModels) == (MPMFeature::kDefaultOn | MPMFeature::SURFACE_TENSION));
  MaterialParams nacc = presetJelly();
  nacc.model = uint32_t(MaterialModel::NACC);
  e.setMaterials({nacc});
  run(e, ctx, 2, 2e-3f);
  CHECK((e.activeFeatures() & ~MPMFeature::kModels) == (MPMFeature::kDefaultOn | MPMFeature::SURFACE_TENSION | MPMFeature::NACC));
  e.surfaceTension = 0.0f; // 自動判定は増える方向だけ (作り直しを繰り返さない)
  run(e, ctx, 1, 2e-3f);
  CHECK((e.activeFeatures() & ~MPMFeature::kModels) == (MPMFeature::kDefaultOn | MPMFeature::SURFACE_TENSION | MPMFeature::NACC));
  e.featuresForceOff = MPMFeature::SURFACE_TENSION | MPMFeature::NACC; // 明示の Off は外せる
  run(e, ctx, 1, 2e-3f);
  CHECK((e.activeFeatures() & ~MPMFeature::kModels) == MPMFeature::kDefaultOn);
  e.cleanup();
  ctx.cleanup();
}

TEST_CASE("MPM Features - 使う材料モデルだけがコンパイルされる") {
  HeadlessCtx ctx;
  ctx.init();
  uint32_t f = 0;
  runFeatScene(ctx, {0, 0, 0, {presetWater()}}, f, 1);
  CHECK((f & MPMFeature::kModels) == MPMFeature::MODEL_FLUID);
  runFeatScene(ctx, {0, 0, 0, {presetJelly(), presetSand()}}, f, 1);
  CHECK((f & MPMFeature::kModels) == (MPMFeature::MODEL_ELASTIC | MPMFeature::MODEL_DP));
  runFeatScene(ctx, {0, 0, 0, {presetMud(), presetPowder()}}, f, 1);
  CHECK((f & MPMFeature::kModels) == (MPMFeature::MODEL_MUD | MPMFeature::MODEL_DP));
  runFeatScene(ctx, {0, 0, 0, {presetWater()}, 0, MPMFeature::MODEL_FLUID}, f, 1);
  CHECK((f & MPMFeature::kModels) == 0u);
  ctx.cleanup();
}
