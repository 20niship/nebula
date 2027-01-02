// Pyro (グリッドベース煙・火炎) 単体テスト
// PyroEngine の公開 API (init/step/addEmitter/setColliderSDF/getXxxBuffer) が
// HeadlessCtx 上でそのままテストハーネスとして使えるため、専用 Harness は作らない。
#include "core/MeshSDF.h" 
#include "engine/pyro/PyroEngine.h"
#include "helpers/HeadlessCtx.h"
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <glm/glm.hpp>
#include <string>
#include <vector>

using namespace nebula;

static const std::string SHADERS = SHADER_DIR;

// ═══════════════════════════════════════════════════════════════════════════
// 1: 浮力 — 高温セルの速度が+Z方向に増加する
// ═══════════════════════════════════════════════════════════════════════════
TEST_CASE("Pyro GPU - 1-1: Buoyancy drives net upward velocity") {
  HeadlessCtx ctx;
  ctx.init();

  PyroEngine engine;
  engine.domainSize = glm::vec3(10.0f);
  engine.cellSize   = 10.0f / 16.0f;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  engine.buoyancyForce()->alpha = 2.0f;
  engine.buoyancyForce()->beta = 0.0f;
  engine.config.vorticityEps = 0.0f;
  engine.config.pressureIters = 20;

  auto heat             = std::make_shared<SphereEmitter>();
  heat->center          = {5.0f, 5.0f, 5.0f};
  heat->radius          = 1.5f;
  heat->temperature = 8.0f;
  heat->step_count      = 0;
  engine.addEmitter(heat);

  const float dt = 1.0f / 60.0f;
  for(int i = 0; i < 20; i++) {
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, dt);
    ctx.submitCmd(cmd);
  }

  const uint32_t NC = engine.totalCells();
  std::vector<glm::vec4> vel(NC);
  ctx.readBuffer(engine.getVelocityBuffer(), 0, vel.data(), NC * sizeof(glm::vec4));

  double sumVz = 0.0;
  for(auto& v : vel) {
    CHECK(std::isfinite(v.z));
    sumVz += v.z;
  }
  CHECK(sumVz / double(NC) > 0.0);

  engine.cleanup();
  ctx.cleanup();
}

// ═══════════════════════════════════════════════════════════════════════════
// 2: 圧力投影後、開放領域でdivergenceがほぼ0になる
// ═══════════════════════════════════════════════════════════════════════════
TEST_CASE("Pyro GPU - 2-1: Pressure projection keeps interior divergence small") {
  HeadlessCtx ctx;
  ctx.init();

  PyroEngine engine;
  engine.domainSize = glm::vec3(10.0f);
  engine.cellSize   = 10.0f / 16.0f;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  engine.buoyancyForce()->alpha = 3.0f;
  engine.config.pressureIters = 30;

  auto src             = std::make_shared<SphereEmitter>();
  src->center          = {5.0f, 5.0f, 2.0f};
  src->radius          = 1.5f;
  src->temperature = 6.0f;
  src->step_count      = 0;
  engine.addEmitter(src);

  const float dt = 1.0f / 60.0f;
  for(int i = 0; i < 30; i++) {
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, dt);
    ctx.submitCmd(cmd);
  }

  const uint32_t G  = engine.gridRes().x;
  const uint32_t NC = engine.totalCells();
  std::vector<glm::vec4> velLinear(NC);
  ctx.readBuffer(engine.getVelocityBuffer(), 0, velLinear.data(), NC * sizeof(glm::vec4));

  auto sampleVel = [&](int x, int y, int z) -> glm::vec3 {
    x = std::clamp(x, 0, int(G) - 1);
    y = std::clamp(y, 0, int(G) - 1);
    z = std::clamp(z, 0, int(G) - 1);
    return glm::vec3(velLinear[engine.cellIndex(uint32_t(x), uint32_t(y), uint32_t(z))]);
  };

  const float h = engine.cellSize;
  float maxDiv  = 0.0f;
  // 境界・source近傍を避けた内部領域のみチェック
  for(int x = 4; x < 12; x++)
    for(int y = 4; y < 12; y++)
      for(int z = 4; z < 12; z++) {
        float div = 0.5f * ((sampleVel(x + 1, y, z).x - sampleVel(x - 1, y, z).x) + (sampleVel(x, y + 1, z).y - sampleVel(x, y - 1, z).y) + (sampleVel(x, y, z + 1).z - sampleVel(x, y, z - 1).z)) / h;
        maxDiv    = std::max(maxDiv, std::abs(div));
      }
  // 投影が機能していれば内部領域の発散はおおむね小さく収まる
  // (Red-Black Gauss-Seidel の粗い近似解のため厳密な0ではなく、桁違いの破綻がないことを確認する)
  CHECK(maxDiv < 1.0f);

  engine.cleanup();
  ctx.cleanup();
}

// ═══════════════════════════════════════════════════════════════════════════
// 3: 障害物SDF内部で速度がゼロ化される
// ═══════════════════════════════════════════════════════════════════════════
TEST_CASE("Pyro GPU - 3-1: Obstacle SDF zeroes velocity inside solid") {
  HeadlessCtx ctx;
  ctx.init();

  PyroEngine engine;
  engine.domainSize = glm::vec3(10.0f);
  engine.cellSize   = 10.0f / 16.0f;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  engine.buoyancyForce()->alpha = 3.0f;

  const uint32_t G       = engine.gridRes().x;
  const float h          = engine.cellSize;
  const glm::vec3 center = {5.0f, 5.0f, 5.0f};
  const float radius     = 2.0f;

  std::vector<float> sdf(engine.totalCells());
  for(uint32_t z = 0; z < G; z++)
    for(uint32_t y = 0; y < G; y++)
      for(uint32_t x = 0; x < G; x++) {
        glm::vec3 p                       = (glm::vec3(x, y, z) + 0.5f) * h;
        sdf[engine.cellIndex(x, y, z)] = glm::length(p - center) - radius;
      }
  engine.setColliderSDF(sdf);

  // 障害物のすぐ下から強い上向きの流れを注入し、障害物へ向かわせる
  auto src             = std::make_shared<SphereEmitter>();
  src->center          = {5.0f, 5.0f, 2.0f};
  src->radius          = 1.0f;
  src->inflowVelocity  = {0.0f, 0.0f, 6.0f};
  src->velRate         = 5.0f;
  src->temperature = 6.0f;
  src->step_count      = 0;
  engine.addEmitter(src);

  const float dt = 1.0f / 60.0f;
  for(int i = 0; i < 15; i++) {
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, dt);
    ctx.submitCmd(cmd);
  }

  // 障害物中心セルの速度は常にゼロ化されているはず
  glm::vec4 v{};
  ctx.readBuffer(engine.getVelocityBuffer(), engine.cellIndex(G / 2, G / 2, G / 2) * sizeof(glm::vec4), &v, sizeof(v));
  CHECK(glm::length(glm::vec3(v)) == doctest::Approx(0.0f).epsilon(1e-5));

  engine.cleanup();
  ctx.cleanup();
}

// ═══════════════════════════════════════════════════════════════════════════
// 4: Emitter放出でdensity/fuelが対象領域内のみ増加する
// ═══════════════════════════════════════════════════════════════════════════
TEST_CASE("Pyro GPU - 4-1: Emitter emission increases density only near emitter") {
  HeadlessCtx ctx;
  ctx.init();

  PyroEngine engine;
  engine.domainSize = glm::vec3(10.0f);
  engine.cellSize   = 10.0f / 16.0f;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  engine.buoyancyForce()->alpha = 0.0f;
  engine.buoyancyForce()->beta = 0.0f;
  engine.config.vorticityEps = 0.0f;

  auto src         = std::make_shared<SphereEmitter>();
  src->center      = {2.0f, 2.0f, 2.0f};
  src->radius      = 1.0f;
  src->densityRate = 5.0f;
  src->step_count  = 0;
  engine.addEmitter(src);

  VkCommandBuffer cmd = ctx.beginCmd();
  engine.step(cmd, 1.0f / 60.0f);
  ctx.submitCmd(cmd);

  float densNear = 0.0f, densFar = 0.0f;
  ctx.readBuffer(engine.getDensityBuffer(), engine.cellIndex(3, 3, 3) * sizeof(float), &densNear, sizeof(float));
  ctx.readBuffer(engine.getDensityBuffer(), engine.cellIndex(14, 14, 14) * sizeof(float), &densFar, sizeof(float));

  CHECK(densNear > 0.0f);
  CHECK(densFar == doctest::Approx(0.0f).epsilon(1e-6));

  engine.cleanup();
  ctx.cleanup();
}

// ═══════════════════════════════════════════════════════════════════════════
// 5: 燃焼 — fuel減少・temperature上昇・flame加算が発生する
// ═══════════════════════════════════════════════════════════════════════════
TEST_CASE("Pyro GPU - 5-1: Combustion consumes fuel, raises temperature, emits flame") {
  HeadlessCtx ctx;
  ctx.init();

  PyroEngine engine;
  engine.domainSize = glm::vec3(10.0f);
  engine.cellSize   = 10.0f / 16.0f;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  engine.buoyancyForce()->alpha = 0.0f;
  engine.buoyancyForce()->beta = 0.0f;
  engine.config.vorticityEps = 0.0f;
  engine.config.dissipation = false;
  engine.config.cooling     = false;
  engine.config.ignitionK   = 0.3f;
  engine.config.burnRate    = 3.0f;
  engine.config.heatK       = 5.0f;
  engine.config.sootYield   = 1.0f;
  engine.config.flameGain   = 2.0f;

  auto src             = std::make_shared<SphereEmitter>();
  src->center          = {5.0f, 5.0f, 5.0f};
  src->radius          = 1.0f;
  src->fuelRate        = 10.0f;
  src->temperature = 10.0f;
  src->step_count      = 3; // 3フレームだけ放出、その後は燃焼のみ進行
  engine.addEmitter(src);

  const uint32_t G    = engine.gridRes().x;
  const uint32_t code = engine.cellIndex(G / 2, G / 2, G / 2);
  const float dt      = 1.0f / 60.0f;

  for(int i = 0; i < 3; i++) {
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, dt);
    ctx.submitCmd(cmd);
  }
  float fuelAfterEmit = 0.0f;
  ctx.readBuffer(engine.getFuelBuffer(), code * sizeof(float), &fuelAfterEmit, sizeof(float));

  for(int i = 0; i < 15; i++) {
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, dt);
    ctx.submitCmd(cmd);
  }
  float fuelLater = 0.0f, temp = 0.0f, flame = 0.0f;
  ctx.readBuffer(engine.getFuelBuffer(), code * sizeof(float), &fuelLater, sizeof(float));
  ctx.readBuffer(engine.getTemperatureBuffer(), code * sizeof(float), &temp, sizeof(float));
  ctx.readBuffer(engine.getFlameBuffer(), code * sizeof(float), &flame, sizeof(float));

  CHECK(fuelAfterEmit > 0.0f);
  CHECK(fuelLater < fuelAfterEmit);
  CHECK(temp > engine.config.ignitionK);
  CHECK(flame > 0.0f);

  engine.cleanup();
  ctx.cleanup();
}

// ═══════════════════════════════════════════════════════════════════════════
// 6: 直方体(非立方体)ドメイン — 解像度導出とGPUシミュレーションの安定性
// ═══════════════════════════════════════════════════════════════════════════
TEST_CASE("Pyro CPU - 6-1: Non-cubic domain derives per-axis gridRes correctly") {
  // gridRes()/totalCells() はホスト側計算のみで init() 不要
  PyroEngine engine;
  engine.domainSize = {20.0f, 20.0f, 4.0f};
  engine.cellSize   = 20.0f / 32.0f; // = 0.625

  const glm::uvec3 res = engine.gridRes();
  CHECK(res.x == 32);
  CHECK(res.y == 32);
  CHECK(res.z == 7); // ceil(4/0.625) = ceil(6.4) = 7
  // 線形配置: バッファ数 = 実セル数 (穴なし)
  CHECK(engine.totalCells() == res.x * res.y * res.z);
}

TEST_CASE("Pyro GPU - 6-2: Non-cubic domain simulation stays finite inside the real cell bounds") {
  HeadlessCtx ctx;
  ctx.init();

  PyroEngine engine;
  engine.domainSize = {20.0f, 20.0f, 4.0f}; // 高さ (Z) の薄いドメイン
  engine.cellSize   = 20.0f / 32.0f;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  engine.buoyancyForce()->alpha = 2.0f;
  engine.config.pressureIters = 20;

  auto heat             = std::make_shared<SphereEmitter>();
  heat->center          = {10.0f, 10.0f, 2.0f};
  heat->radius          = 1.0f;
  heat->temperature = 8.0f;
  heat->step_count      = 0;
  engine.addEmitter(heat);

  const float dt = 1.0f / 60.0f;
  for(int i = 0; i < 20; i++) {
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, dt);
    ctx.submitCmd(cmd);
  }

  const glm::uvec3 realRes = engine.gridRes();
  const uint32_t NC        = engine.totalCells();
  std::vector<glm::vec4> vel(NC);
  ctx.readBuffer(engine.getVelocityBuffer(), 0, vel.data(), NC * sizeof(glm::vec4));

  // 実セル範囲内(パディング領域を除く)のみ検証: CLAMP_CELL の per-axis 化により、
  // 短い Z 軸の境界(z=realRes.z-1)付近でもパディング領域の未定義値が混入しないはず。
  bool allFinite = true;
  float maxAbsV  = 0.0f;
  for(uint32_t z = 0; z < realRes.z; z++)
    for(uint32_t y = 0; y < realRes.y; y++)
      for(uint32_t x = 0; x < realRes.x; x++) {
        glm::vec4 v = vel[engine.cellIndex(x, y, z)];
        if(!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) allFinite = false;
        maxAbsV = std::max({maxAbsV, std::abs(v.x), std::abs(v.y), std::abs(v.z)});
      }
  CHECK(allFinite);
  CHECK(maxAbsV < 1000.0f);

  engine.cleanup();
  ctx.cleanup();
}

// ═══════════════════════════════════════════════════════════════════════════
// 7: 回転する剛体コライダー (z 軸まわりの一定角速度) — SDF の焼き直しと壁面速度
// ═══════════════════════════════════════════════════════════════════════════
TEST_CASE("Pyro GPU - 7-1: Rotating collider moves with the angle and imposes wall velocity omega x r") {
  HeadlessCtx ctx;
  ctx.init();

  PyroEngine engine;
  engine.domainSize = {16.0f, 16.0f, 8.0f};
  engine.cellSize   = 0.25f;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  engine.config.pressureIters = 10;

  // ローカル SDF: 回転中心から (2,0,3) にある半径 1 の球。節点間隔 0.1、範囲 [-4,4]x[-4,4]x[0,6]
  const glm::uvec3 lres(81, 81, 61);
  const float lcell = 0.1f;
  const glm::vec3 lmin(-4.0f, -4.0f, 0.0f);
  std::vector<float> local(size_t(lres.x) * lres.y * lres.z);
  for(uint32_t k = 0; k < lres.z; k++)
    for(uint32_t j = 0; j < lres.y; j++)
      for(uint32_t i = 0; i < lres.x; i++) local[size_t(i) + lres.x * (j + size_t(lres.y) * k)] = glm::length(lmin + glm::vec3(i, j, k) * lcell - glm::vec3(2.0f, 0.0f, 3.0f)) - 1.0f;

  const float omega = 1.0f, dt = 0.1f;
  PyroEngine::RigidBodyState body;
  body.position        = {8.0f, 8.0f, 0.0f};
  body.angularVelocity = {0.0f, 0.0f, omega}; // z 軸まわりの回転
  engine.setMovingCollider(local, lres, lcell, lmin, body);

  const int steps = 5;
  for(int i = 0; i < steps; i++) {
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, dt);
    ctx.submitCmd(cmd);
  }
  CHECK(2.0f * std::atan2(engine.colliderState().rotation.z, engine.colliderState().rotation.w) == doctest::Approx(steps * omega * dt).epsilon(1e-4)); // 0.5 rad

  // 最後のステップは角度 (steps-1)*omega*dt = 0.4 で焼き直されている
  const float th = (steps - 1) * omega * dt;
  const glm::vec3 center(8.0f + 2.0f * std::cos(th), 8.0f + 2.0f * std::sin(th), 3.0f); // R(th) * (2,0,0)
  const glm::ivec3 c = glm::ivec3(center / engine.cellSize);

  float sdfHere = 0.0f, sdfOld = 0.0f;
  ctx.readBuffer(engine.getColliderSDFBuffer(), engine.cellIndex(c.x, c.y, c.z) * sizeof(float), &sdfHere, sizeof(float));
  // 角度 0 の球 (中心 (10,8,3)) の内側 (中心から 0.9) だが、0.4 rad 回った球 (中心から 1.3) の外側になる点
  const glm::ivec3 c0 = glm::ivec3(glm::vec3(10.9f, 8.0f, 3.0f) / engine.cellSize);
  ctx.readBuffer(engine.getColliderSDFBuffer(), engine.cellIndex(c0.x, c0.y, c0.z) * sizeof(float), &sdfOld, sizeof(float));
  CHECK(sdfHere < -0.5f); // 球の中心付近 (半径 1)
  CHECK(sdfOld > 0.0f);   // 回転前の位置は外側になっている

  glm::vec4 v{};
  ctx.readBuffer(engine.getVelocityBuffer(), engine.cellIndex(c.x, c.y, c.z) * sizeof(glm::vec4), &v, sizeof(v));
  // 壁面速度 omega * (-r.y, r.x, 0)。r は回転軸からの水平変位 (2cos th, 2 sin th)
  CHECK(v.x == doctest::Approx(omega * (-2.0f * std::sin(th))).epsilon(0.2));
  CHECK(v.y == doctest::Approx(omega * (2.0f * std::cos(th))).epsilon(0.2));
  CHECK(std::abs(v.z) < 0.3f);

  engine.cleanup();
  ctx.cleanup();
}

// ═══════════════════════════════════════════════════════════════════════════
// 8: 場の取捨 (メモリ節約) — 速度場のみで動く
// ═══════════════════════════════════════════════════════════════════════════
TEST_CASE("Pyro GPU - 8-1: velocity-only fields give the same velocity field as with scalars (no buoyancy)") {
  auto run = [](bool scalars, std::vector<glm::vec4>& vel) {
    HeadlessCtx ctx;
    ctx.init();
    PyroEngine engine;
    engine.domainSize = {8.0f, 4.0f, 4.0f};
    engine.cellSize   = 0.25f;
    engine.config.scalars    = scalars;
    engine.config.combustion = false;
    engine.config.vorticity  = false;
    engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
    engine.buoyancyForce()->alpha = 0.0f;
    engine.buoyancyForce()->beta = 0.0f;
    engine.config.pressureIters = 20;
    auto fan            = std::make_shared<AABBEmitter>();
    fan->center         = {1.0f, 2.0f, 2.0f};
    fan->size           = {1.0f, 3.0f, 3.0f};
    fan->inflowVelocity = {5.0f, 0.0f, 0.0f};
    fan->velRate        = 5.0f;
    engine.addEmitter(fan);
    for(int i = 0; i < 10; i++) {
      VkCommandBuffer cmd = ctx.beginCmd();
      engine.step(cmd, 0.05f);
      ctx.submitCmd(cmd);
    }
    vel.resize(engine.totalCells());
    ctx.readBuffer(engine.getVelocityBuffer(), 0, vel.data(), vel.size() * sizeof(glm::vec4));
    engine.cleanup();
    ctx.cleanup();
  };
  std::vector<glm::vec4> a, b;
  run(true, a);
  run(false, b);
  REQUIRE(a.size() == b.size());
  float maxDiff = 0.0f, maxV = 0.0f;
  for(size_t i = 0; i < a.size(); i++) {
    maxDiff = std::max(maxDiff, glm::length(glm::vec3(a[i]) - glm::vec3(b[i])));
    maxV    = std::max(maxV, glm::length(glm::vec3(a[i])));
  }
  CHECK(maxV > 0.1f); // 風が実際に流れている
  CHECK(maxDiff < 1e-4f);
}

TEST_CASE("Pyro GPU - 7-2: Moving collider with arbitrary rotation axis and translation") {
  HeadlessCtx ctx;
  ctx.init();

  PyroEngine engine;
  engine.domainSize = {16.0f, 16.0f, 12.0f};
  engine.cellSize   = 0.25f;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  engine.config.pressureIters = 10;

  // ローカル SDF: 原点から (2,0,0) にある半径 0.8 の球。節点間隔 0.1、範囲 [-4,4]^3
  const glm::uvec3 lres(81, 81, 81);
  const float lcell = 0.1f;
  const glm::vec3 lmin(-4.0f);
  std::vector<float> local(size_t(lres.x) * lres.y * lres.z);
  for(uint32_t k = 0; k < lres.z; k++)
    for(uint32_t j = 0; j < lres.y; j++)
      for(uint32_t i = 0; i < lres.x; i++) local[size_t(i) + lres.x * (j + size_t(lres.y) * k)] = glm::length(lmin + glm::vec3(i, j, k) * lcell - glm::vec3(2.0f, 0.0f, 0.0f)) - 0.8f;

  // 斜めの軸 (1,1,0)/sqrt2 まわりに 1 rad/s で回しつつ、(0.5, 0, 0) m/s で並進する
  PyroEngine::RigidBodyState s;
  s.position        = {6.0f, 8.0f, 5.0f};
  s.angularVelocity = glm::normalize(glm::vec3(1.0f, 1.0f, 0.0f)) * 1.0f;
  s.linearVelocity  = {0.5f, 0.0f, 0.0f};
  engine.setMovingCollider(local, lres, lcell, lmin, s, true);

  const float dt = 0.1f;
  const int steps = 6;
  for(int i = 0; i < steps; i++) {
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, dt);
    ctx.submitCmd(cmd);
  }
  // 最後のステップは (steps-1) 回積分した姿勢・位置で焼き直されている
  const float t = (steps - 1) * dt;
  const glm::vec3 axis = glm::normalize(glm::vec3(1.0f, 1.0f, 0.0f));
  const glm::quat q    = glm::angleAxis(1.0f * t, axis);
  const glm::vec3 pos  = s.position + s.linearVelocity * t;
  const glm::vec3 center = pos + q * glm::vec3(2.0f, 0.0f, 0.0f); // 球の中心の世界座標
  const glm::ivec3 c = glm::ivec3(center / engine.cellSize);

  float sdfHere = 0.0f;
  ctx.readBuffer(engine.getColliderSDFBuffer(), engine.cellIndex(c.x, c.y, c.z) * sizeof(float), &sdfHere, sizeof(float));
  CHECK(sdfHere < -0.4f);

  // 壁面速度 = linVel + omega x (p - pos)。セル中心での値と比べる
  glm::vec4 v{};
  ctx.readBuffer(engine.getVelocityBuffer(), engine.cellIndex(c.x, c.y, c.z) * sizeof(glm::vec4), &v, sizeof(v));
  const glm::vec3 pc = (glm::vec3(c) + 0.5f) * engine.cellSize;
  const glm::vec3 expect = s.linearVelocity + glm::cross(s.angularVelocity, pc - pos);
  CHECK(v.x == doctest::Approx(expect.x).epsilon(0.05).scale(1.0));
  CHECK(v.y == doctest::Approx(expect.y).epsilon(0.05).scale(1.0));
  CHECK(v.z == doctest::Approx(expect.z).epsilon(0.05).scale(1.0));
  CHECK(std::abs(expect.z) > 0.3f); // 斜め軸なので z 成分も出る (z 軸まわりだけの実装では 0)

  // 回転後の姿勢 (クォータニオン) と位置が積分されている
  const auto& st = engine.colliderState();
  CHECK(st.position.x == doctest::Approx(s.position.x + 0.5f * steps * dt).epsilon(1e-4));
  CHECK(glm::length(st.rotation) == doctest::Approx(1.0f).epsilon(1e-4));

  engine.cleanup();
  ctx.cleanup();
}

// 圧力・発散は赤黒の色ごとに連続した配列 (色優先レイアウト、shaders/pyro/pyro_common.glsl の pyroRBIndex) に置く。
// GPU の圧力場を、CPU で同じ赤黒 Gauss-Seidel を実行した結果と全セルで比較する (幅が奇数でも偶数でも、添字が 1 つでも違えば一致しない)。
// 障害物なし・開境界なし・初期圧力 0 の 1 ステップなので、CPU 側は div (GPU が計算したもの) と赤黒 GS だけで再現できる。
namespace {
void checkPressureMatchesCpuRedBlack(glm::uvec3 res, int iters) {
  HeadlessCtx ctx;
  ctx.init();
  PyroEngine engine;
  const float h     = 0.25f;
  engine.domainSize = glm::vec3(res) * h - glm::vec3(1e-3f); // gridRes() = ceil(domainSize / cellSize) = res
  engine.cellSize   = h;
  engine.config.multigrid        = false;
  engine.config.openBoundaryMask = 0;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  REQUIRE(engine.gridRes() == res);
  engine.buoyancyForce()->alpha = 3.0f;
  engine.config.pressureIters = iters;

  auto heat             = std::make_shared<SphereEmitter>();
  heat->center          = glm::vec3(res) * h * 0.5f;
  heat->radius          = 0.8f;
  heat->temperature = 8.0f;
  heat->step_count      = 0;
  engine.addEmitter(heat);
  VkCommandBuffer cmd = ctx.beginCmd();
  engine.step(cmd, 1.0f / 60.0f);
  ctx.submitCmd(cmd);

  const uint32_t half   = (res.x + 1) / 2;
  const uint32_t stride = half * res.y * res.z; // 色ごとの要素数
  auto rb = [&](uint32_t x, uint32_t y, uint32_t z) { return ((x + y + z) & 1u) * stride + (y + res.y * z) * half + (x >> 1); };
  std::vector<float> pGpu(2 * stride), divRb(2 * stride);
  ctx.readBuffer(engine.getPressureBuffer(), 0, pGpu.data(), pGpu.size() * sizeof(float));
  ctx.readBuffer(engine.getDivergenceBuffer(), 0, divRb.data(), divRb.size() * sizeof(float));

  // CPU 参照: 線形配置の赤黒 GS (近傍は範囲外ならクランプ = 自セル、pyro_pressure_gs.comp と同じ式・同じ加算順)
  std::vector<float> p(size_t(res.x) * res.y * res.z, 0.0f);
  auto lin = [&](uint32_t x, uint32_t y, uint32_t z) { return size_t(x) + size_t(res.x) * (y + size_t(res.y) * z); };
  auto at  = [&](int x, int y, int z) { return p[lin(uint32_t(std::clamp(x, 0, int(res.x) - 1)), uint32_t(std::clamp(y, 0, int(res.y) - 1)), uint32_t(std::clamp(z, 0, int(res.z) - 1)))]; };
  for(int it = 0; it < iters; ++it)
    for(uint32_t color = 0; color < 2; ++color)
      for(uint32_t z = 0; z < res.z; ++z)
        for(uint32_t y = 0; y < res.y; ++y)
          for(uint32_t x = 0; x < res.x; ++x) {
            if(((x + y + z) & 1u) != color) continue;
            const int ix = int(x), iy = int(y), iz = int(z);
            p[lin(x, y, z)] = (divRb[rb(x, y, z)] + at(ix + 1, iy, iz) + at(ix - 1, iy, iz) + at(ix, iy + 1, iz) + at(ix, iy - 1, iz) + at(ix, iy, iz + 1) + at(ix, iy, iz - 1)) / 6.0f;
          }

  float maxAbs = 0.0f, maxErr = 0.0f;
  for(uint32_t z = 0; z < res.z; ++z)
    for(uint32_t y = 0; y < res.y; ++y)
      for(uint32_t x = 0; x < res.x; ++x) {
        maxAbs = std::max(maxAbs, std::abs(p[lin(x, y, z)]));
        maxErr = std::max(maxErr, std::abs(p[lin(x, y, z)] - pGpu[rb(x, y, z)]));
      }
  engine.cleanup();
  ctx.cleanup();
  INFO("grid " << res.x << "x" << res.y << "x" << res.z << " max|p|=" << maxAbs << " max err=" << maxErr);
  CHECK(maxAbs > 0.0f);
  CHECK(maxErr <= 1e-5f * maxAbs);
}
} // namespace

TEST_CASE("Pyro GPU - 9-1: red-black GS in the colour-major pressure layout matches a CPU reference (odd and even widths)") {
  for(glm::uvec3 res : {glm::uvec3(32, 16, 16), glm::uvec3(31, 16, 17), glm::uvec3(33, 15, 16), glm::uvec3(8, 8, 8)}) checkPressureMatchesCpuRedBlack(res, 12);
}

// ═══════════════════════════════════════════════════════════════════════════
// 浮力の向きは固定軸ではなく BuoyancyForce::up で決まる
// ═══════════════════════════════════════════════════════════════════════════
TEST_CASE("Pyro GPU - Buoyancy follows the force's up vector") {
  HeadlessCtx ctx;
  ctx.init();

  PyroEngine engine;
  engine.domainSize = glm::vec3(10.0f);
  engine.cellSize   = 10.0f / 16.0f;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  engine.buoyancyForce()->alpha = 2.0f;
  engine.buoyancyForce()->beta = 0.0f;
  engine.config.vorticityEps = 0.0f;
  engine.config.pressureIters = 20;
  engine.buoyancyForce()->up = {1.0f, 0.0f, 0.0f};

  auto heat             = std::make_shared<SphereEmitter>();
  heat->center          = {5.0f, 5.0f, 5.0f};
  heat->radius          = 1.5f;
  heat->temperature = 8.0f;
  heat->step_count      = 0;
  engine.addEmitter(heat);

  for(int i = 0; i < 10; i++) {
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, 1.0f / 60.0f);
    ctx.submitCmd(cmd);
  }

  const uint32_t NC = engine.totalCells();
  std::vector<glm::vec4> vel(NC);
  ctx.readBuffer(engine.getVelocityBuffer(), 0, vel.data(), NC * sizeof(glm::vec4));
  glm::dvec3 sum(0.0);
  for(auto& v : vel) sum += glm::dvec3(v.x, v.y, v.z);
  CHECK(sum.x > 0.0);
  CHECK(sum.x > 10.0 * std::abs(sum.z));

  engine.cleanup();
  ctx.cleanup();
}

// cleanup() した同じインスタンスを init() し直せること (colliderSDF の番号などを持ち越さない)
TEST_CASE("Pyro - the same instance can be re-initialised after cleanup") {
  HeadlessCtx ctx;
  ctx.init();
  PyroEngine engine;
  engine.domainSize = glm::vec3(1.0f);
  engine.cellSize   = 1.0f / 16.0f;
  for(int round = 0; round < 2; round++) {
    engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADER_DIR);
    engine.setColliderSDF(std::vector<float>(engine.totalCells(), 1.0f));
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, 1.0f / 30.0f);
    ctx.submitCmd(cmd);
    engine.cleanup();
  }
  ctx.cleanup();
}

// ═══════════════════════════════════════════════════════════════════════════
// 煙・炎向けの Force (WindDrag / Swirl / Lift / SmokeTurbulence) が向きのパラメータに従う
// ═══════════════════════════════════════════════════════════════════════════
namespace {
// 中央の球に煙を出して 1 秒進めた速度場を返す
std::vector<glm::vec4> runWithForce(const std::shared_ptr<Force>& force, PyroEngine& engine) {
  HeadlessCtx ctx;
  ctx.init();
  engine.domainSize = glm::vec3(8.0f);
  engine.cellSize   = 0.5f;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  engine.setForces({force});
  auto src         = std::make_shared<SphereEmitter>();
  src->center      = glm::vec3(4.0f);
  src->radius      = 3.0f;
  src->densityRate = 5.0f;
  src->step_count  = 0;
  engine.addEmitter(src);
  for(int i = 0; i < 10; i++) {
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, 0.1f);
    ctx.submitCmd(cmd);
  }
  std::vector<glm::vec4> vel(engine.totalCells());
  ctx.readBuffer(engine.getVelocityBuffer(), 0, vel.data(), vel.size() * sizeof(glm::vec4));
  engine.cleanup();
  ctx.cleanup();
  return vel;
}
glm::dvec3 meanVel(const std::vector<glm::vec4>& vel) {
  glm::dvec3 sum(0.0);
  for(const auto& v : vel) sum += glm::dvec3(v.x, v.y, v.z);
  return sum / double(vel.size());
}
} // namespace

TEST_CASE("Pyro GPU - smoke forces follow their direction parameters") {
  SUBCASE("wind drag") {
    auto f      = std::make_shared<WindDragForce>();
    f->velocity = {0.0f, -2.0f, 0.0f};
    f->rate     = 4.0f;
    PyroEngine e;
    const glm::dvec3 m = meanVel(runWithForce(f, e));
    CHECK(m.y < -0.1);
    CHECK(std::abs(m.x) < 0.1 * -m.y);
  }
  SUBCASE("swirl about a tilted axis") {
    auto f    = std::make_shared<SwirlForce>();
    f->center = glm::vec3(4.0f);
    f->axis   = {1.0f, 0.0f, 0.0f};
    f->speed  = 2.0f;
    f->radius = 1.5f;
    f->height = 6.0f;
    PyroEngine e;
    const auto vel = runWithForce(f, e);
    double along = 0.0, around = 0.0; // 軸まわりの循環 (rad x axis の向き)
    for(uint32_t z = 0; z < e.gridRes().z; z++)
      for(uint32_t y = 0; y < e.gridRes().y; y++)
        for(uint32_t x = 4; x < e.gridRes().x; x++) {
          const glm::vec3 p = (glm::vec3(x, y, z) + 0.5f) * e.cellSize - glm::vec3(4.0f);
          const glm::vec3 d(0.0f, p.y, p.z);
          if(glm::length(d) > 2.5f) continue;
          const glm::vec3 v(vel[e.cellIndex(x, y, z)]);
          around += glm::dot(v, glm::cross(glm::normalize(d), f->axis));
          along += std::abs(v.x);
        }
    CHECK(around > 0.0);
    CHECK(around > along);
  }
  SUBCASE("lift along -x") {
    auto f    = std::make_shared<LiftForce>();
    f->up     = {-1.0f, 0.0f, 0.0f};
    f->accel  = 3.0f;
    f->height = 8.0f;
    PyroEngine e;
    CHECK(meanVel(runWithForce(f, e)).x < -0.01);
  }
  SUBCASE("smoke turbulence") {
    auto f      = std::make_shared<SmokeTurbulenceForce>();
    f->strength = 5.0f;
    PyroEngine e;
    double energy = 0.0;
    for(const auto& v : runWithForce(f, e)) energy += double(glm::dot(glm::vec3(v), glm::vec3(v)));
    CHECK(std::isfinite(energy));
    CHECK(energy > 0.1);
  }
}

TEST_CASE("Pyro - buffer-changing flags cannot change after init") {
  HeadlessCtx ctx;
  ctx.init();
  PyroEngine engine;
  engine.domainSize = glm::vec3(1.0f);
  engine.cellSize   = 1.0f / 16.0f;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  engine.config.macCormack = false;
  VkCommandBuffer cmd      = ctx.beginCmd();
  CHECK_THROWS(engine.step(cmd, 1.0f / 60.0f));
  ctx.submitCmd(cmd);
  engine.cleanup();
  ctx.cleanup();
}

// ═══════════════════════════════════════════════════════════════════════════
// MacCormack 移流が障害物の壁面で速度を増やし続けないこと
// ═══════════════════════════════════════════════════════════════════════════
TEST_CASE("Pyro GPU - MacCormack stays bounded when a blast hits a collider") {
  HeadlessCtx ctx;
  ctx.init();

  PyroEngine engine;
  engine.domainSize = glm::vec3(10.0f);
  engine.cellSize   = 10.0f / 64.0f;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);

  // 脚などの細い部分がある低ポリの牛 (examples/pyro_cow_blast と同じ配置)
  const auto cow = loadBinarySTL(std::string(ASSET_DIR) + "/cow_obstacle.stl");
  engine.setColliderSDF(buildMeshSDF(cow, engine.gridRes(), engine.totalCells(), engine.cellSize, false));

  auto blast            = std::make_shared<AABBEmitter>();
  blast->center         = {0.8f, 5.0f, 2.0f};
  blast->size           = {1.0f, 3.0f, 3.0f};
  blast->inflowVelocity = {18.0f, 0.0f, 0.0f};
  blast->velRate        = 20.0f;
  blast->densityRate    = 60.0f;
  blast->step_count     = 6;
  engine.addEmitter(blast);

  for(int i = 0; i < 180; i++) {
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, 1.0f / 60.0f);
    ctx.submitCmd(cmd);
  }

  std::vector<glm::vec4> vel(engine.totalCells());
  ctx.readBuffer(engine.getVelocityBuffer(), 0, vel.data(), vel.size() * sizeof(glm::vec4));
  float maxSpeed = 0.0f;
  for(const auto& v : vel) maxSpeed = std::max(maxSpeed, glm::length(glm::vec3(v)));
  INFO("max speed " << maxSpeed);
  CHECK(maxSpeed < 36.0f); // 入力した初速の 2 倍を超えない

  engine.cleanup();
  ctx.cleanup();
}

// ═══════════════════════════════════════════════════════════════════════════
// 決定性: 同じシナリオを 2 回実行して場がビット一致すること
// explosion_mg_upres 型 (radEscape: post が近傍密度を読む) と
// fire_mixing 型 (mixing 燃焼: combustion が近傍燃料を読む) は、近傍読みが
// in-place 書き込みと競合して実行ごとに結果が変わっていた。
// 近傍はパス前スナップショットから読むよう直した。
// ═══════════════════════════════════════════════════════════════════════════
namespace {

struct DeterminismScenario {
  const char* name;
  glm::vec3 domain;
  glm::uvec3 grid;
  float dt;
  bool macCormack;
  float burnRate, mixing, vorticityEps;
  bool radEscape, obstacle, wind;
  int emitters;
};

uint64_t fnv1aBytes(const void* data, size_t bytes) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h    = 1469598103934665603ull;
  for(size_t i = 0; i < bytes; i++) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

// シナリオを 7 step 実行し、全場の生データとチェックサムを返す
std::vector<std::pair<std::string, std::vector<float>>> runDeterminismScenario(HeadlessCtx& ctx, const DeterminismScenario& sc) {
  const float cell = sc.domain.x / float(sc.grid.x);
  PyroEngine engine;
  engine.domainSize = glm::vec3(sc.grid) * cell * (1.0f - 1e-6f);
  engine.cellSize   = cell;
  PyroConfig& c     = engine.config;
  c.scalars = c.vorticity = c.combustion = c.expansion = c.multigrid = true;
  c.macCormack  = sc.macCormack;
  c.upres       = 2;
  c.burnRate    = sc.burnRate;
  c.mixing      = sc.mixing;
  c.vorticityEps = sc.vorticityEps;
  c.radEscape   = sc.radEscape;
  c.radOpacity  = sc.radEscape ? 14.0f : 0.0f;
  c.radLength   = 0.35f;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);

  auto turb       = std::make_shared<SmokeTurbulenceForce>();
  turb->strength = 8.0f, turb->scale = 0.8f, turb->evolve = 1.0f;
  engine.addForce(turb);
  if(sc.wind) {
    auto wind       = std::make_shared<WindDragForce>();
    wind->velocity  = {0.5f, 0.0f, 0.0f}, wind->rate = 0.5f;
    engine.addForce(wind);
  }
  const glm::uvec3 n = engine.gridRes();
  if(sc.obstacle) {
    std::vector<float> sdf(size_t(n.x) * n.y * n.z, 1e6f);
    const glm::vec3 c0 = glm::vec3(n) * cell * glm::vec3(0.5f, 0.5f, 0.25f);
    const float r      = float(n.x) * cell * 0.16f;
    const glm::vec3 bc = glm::vec3(n) * cell * glm::vec3(0.72f, 0.3f, 0.18f);
    const glm::vec3 bh = glm::vec3(n) * cell * glm::vec3(0.10f, 0.18f, 0.18f);
    for(uint32_t z = 0; z < n.z; z++)
      for(uint32_t y = 0; y < n.y; y++)
        for(uint32_t x = 0; x < n.x; x++) {
          const glm::vec3 p = (glm::vec3(x, y, z) + 0.5f) * cell;
          float d           = glm::length(p - c0) - r;
          const glm::vec3 q = glm::abs(p - bc) - bh;
          d                 = std::min(d, glm::length(glm::max(q, glm::vec3(0.0f))) + std::min(std::max(q.x, std::max(q.y, q.z)), 0.0f));
          sdf[x + size_t(n.x) * (y + size_t(n.y) * z)] = d;
        }
    engine.setColliderSDF(sdf);
  }
  for(int i = 0; i < sc.emitters; i++) {
    auto e              = std::make_shared<SphereEmitter>();
    e->step_count       = 0;
    e->center           = sc.domain * glm::vec3(0.35f + 0.15f * float(i), 0.5f, 0.12f + 0.05f * float(i));
    e->radius           = sc.domain.x * (0.05f + 0.02f * float(i));
    e->inflowVelocity   = {0.0f, 0.0f, 4.0f};
    e->radialSpeed      = 2.0f;
    e->velRate          = 6.0f;
    e->densityRate      = 1.2f;
    e->fuelRate         = 1.5f;
    e->temperature      = 1200.0f;
    e->noise            = 0.35f;
    e->breakup          = 0.7f;
    e->noiseScale       = 0.5f;
    e->seed             = float(11 + i);
    e->expansion        = 0.4f;
    engine.addEmitter(e);
  }
  for(int i = 0; i < 7; i++) {
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, sc.dt);
    ctx.submitCmd(cmd);
  }

  const size_t NC  = engine.totalCells();
  const size_t NRB = size_t(2) * ((n.x + 1) / 2) * n.y * n.z;
  const size_t NH  = NC * 8;
  std::vector<std::pair<std::string, std::vector<float>>> fields;
  auto read = [&](const char* name, VkBuffer buf, size_t floats) {
    std::vector<float> v(floats);
    ctx.readBuffer(buf, 0, v.data(), floats * sizeof(float));
    fields.emplace_back(name, std::move(v));
  };
  read("vel", engine.getVelocityBuffer(), NC * 4);
  read("pres", engine.getPressureBuffer(), NRB);
  read("div", engine.getDivergenceBuffer(), NRB);
  read("dens", engine.getDensityBuffer(), NC);
  read("temp", engine.getTemperatureBuffer(), NC);
  read("fuel", engine.getFuelBuffer(), NC);
  read("flame", engine.getFlameBuffer(), NC);
  read("outDens", engine.getOutputDensityBuffer(), NH);
  read("outTemp", engine.getOutputTemperatureBuffer(), NH);
  read("outFlame", engine.getOutputFlameBuffer(), NH);
  engine.cleanup();
  return fields;
}

} // namespace

TEST_CASE("Pyro GPU - determinism: explosion (radEscape) and fire (mixing) scenarios are bit-identical across two runs") {
  HeadlessCtx ctx;
  ctx.init();
  const DeterminismScenario scenarios[] = {
      {"explosion_mg_upres", {12, 12, 16}, {64, 64, 80}, 1.0f / 90.0f, true, 3.5f, 0.0f, 10.0f, true, false, false, 3},
      {"fire_mixing", {18, 12, 9}, {96, 64, 48}, 1.0f / 60.0f, false, 2.0f, 0.95f, 20.0f, false, true, true, 4},
  };
  for(const auto& sc : scenarios) {
    const auto run1 = runDeterminismScenario(ctx, sc);
    const auto run2 = runDeterminismScenario(ctx, sc);
    REQUIRE(run1.size() == run2.size());
    for(size_t i = 0; i < run1.size(); i++) {
      const uint64_t h1 = fnv1aBytes(run1[i].second.data(), run1[i].second.size() * sizeof(float));
      const uint64_t h2 = fnv1aBytes(run2[i].second.data(), run2[i].second.size() * sizeof(float));
      INFO(std::string(sc.name) << " field " << run1[i].first);
      CHECK(h1 == h2);
      CHECK(run1[i].second.size() == run2[i].second.size());
      CHECK(std::memcmp(run1[i].second.data(), run2[i].second.data(), run1[i].second.size() * sizeof(float)) == 0);
    }
  }
  ctx.cleanup();
}

// ═══════════════════════════════════════════════════════════════════════════
// 疎 upres (sparseUpres): 容量十分で密 upres とビット一致、決定性、
// 容量超過の検出、確保量の照合。既定 off では従来どおり密場が返る。
// ═══════════════════════════════════════════════════════════════════════════
namespace {

struct SparseRun {
  std::vector<std::vector<float>> out; // 密度・温度・炎 (密展開)
  PyroEngine::SparseUpresInfo info;
  PyroEngine::SparseUpresStats stats;
  bool outputThrew = false;
};

SparseRun runSparseScenario(HeadlessCtx& ctx, bool sparse, float capacity, glm::uvec3 grid = {40, 40, 48}, int steps = 8) {
  PyroEngine engine;
  const float cell  = 0.2f;
  engine.domainSize = glm::vec3(grid) * cell * (1.0f - 1e-6f);
  engine.cellSize   = cell;
  PyroConfig& c     = engine.config;
  c.upres           = 2;
  c.sparseUpres     = sparse;
  c.sparseUpresCapacity = capacity;
  c.upresExact      = true; // 密と疎をビット一致で比べるため丸めをそろえる
  c.radEscape       = true;
  c.radOpacity      = 14.0f;
  c.radLength       = 0.35f;
  c.upresShell      = 2.0f; // 表面放射冷却の近傍読みも疎経路を通す
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS);
  for(int i = 0; i < 2; i++) {
    auto e              = std::make_shared<SphereEmitter>();
    e->step_count       = 0;
    e->center           = engine.domainSize * glm::vec3(0.4f + 0.2f * float(i), 0.5f, 0.15f);
    e->radius           = 0.5f + 0.2f * float(i);
    e->inflowVelocity   = {0.0f, 0.0f, 4.0f};
    e->radialSpeed      = 2.0f;
    e->velRate          = 6.0f;
    e->densityRate      = 1.2f;
    e->fuelRate         = 1.5f;
    e->temperature      = 1200.0f;
    e->noise            = 0.35f;
    e->breakup          = 0.7f;
    e->expansion        = 0.4f;
    engine.addEmitter(e);
  }
  for(int i = 0; i < steps; i++) {
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, 1.0f / 60.0f);
    ctx.submitCmd(cmd);
  }
  SparseRun run;
  run.info  = engine.sparseUpresInfo();
  run.stats = engine.sparseUpresStats();
  try {
    (void)engine.getOutputDensityBuffer();
  } catch(const std::runtime_error&) {
    run.outputThrew = true;
  }
  VkCommandBuffer cmd                 = ctx.beginCmd();
  const PyroEngine::OutputBuffers buf = engine.materializeOutput(cmd);
  ctx.submitCmd(cmd);
  const size_t NH = size_t(engine.totalCells()) * 8;
  for(VkBuffer b : {buf.density, buf.temperature, buf.flame}) {
    std::vector<float> v(NH);
    ctx.readBuffer(b, 0, v.data(), NH * sizeof(float));
    run.out.push_back(std::move(v));
  }
  engine.cleanup();
  return run;
}

} // namespace

TEST_CASE("Pyro GPU - sparse upres: bit-identical to dense at full capacity, deterministic, overflow detected") {
  HeadlessCtx ctx;
  ctx.init();

  // 既定 off: 疎表現は無く、密場がそのまま返る
  const SparseRun dense = runSparseScenario(ctx, false, 0.35f);
  CHECK(!dense.info.enabled);
  CHECK(!dense.outputThrew);
  CHECK(dense.stats.overflowBricks == 0);

  // 容量 1.0 (全 brick 確保): 密 upres とビット一致
  const SparseRun full = runSparseScenario(ctx, true, 1.0f);
  CHECK(full.info.enabled);
  CHECK(full.outputThrew); // sparse on で getOutput* は例外 (materialize 必須)
  CHECK(full.info.capacityBricks == full.info.totalBricks);
  CHECK(full.stats.overflowBricks == 0);
  CHECK(full.stats.activeBricks == full.stats.neededBricks);
  REQUIRE(full.out.size() == dense.out.size());
  for(size_t i = 0; i < dense.out.size(); i++) {
    CHECK(full.out[i].size() == dense.out[i].size());
    CHECK(std::memcmp(full.out[i].data(), dense.out[i].data(), dense.out[i].size() * sizeof(float)) == 0);
  }

  // 既定容量 0.35 を 2 回: materialize した出力の checksum が一致 (決定性)
  const SparseRun sparse1 = runSparseScenario(ctx, true, 0.35f);
  const SparseRun sparse2 = runSparseScenario(ctx, true, 0.35f);
  CHECK(sparse1.stats.neededBricks == sparse2.stats.neededBricks);
  CHECK(sparse1.stats.activeBricks == sparse2.stats.activeBricks);
  CHECK(sparse1.stats.overflowBricks == sparse2.stats.overflowBricks);
  for(size_t i = 0; i < sparse1.out.size(); i++) {
    CHECK(fnv1aBytes(sparse1.out[i].data(), sparse1.out[i].size() * sizeof(float)) ==
          fnv1aBytes(sparse2.out[i].data(), sparse2.out[i].size() * sizeof(float)));
    CHECK(std::memcmp(sparse1.out[i].data(), sparse2.out[i].data(), sparse1.out[i].size() * sizeof(float)) == 0);
  }
  // 容量が足りていれば密ともビット一致する
  if(sparse1.stats.overflowBricks == 0) {
    for(size_t i = 0; i < dense.out.size(); i++)
      CHECK(std::memcmp(sparse1.out[i].data(), dense.out[i].data(), dense.out[i].size() * sizeof(float)) == 0);
  }

  // 確保量の照合: pool 6 本 + map/list/scan 等の式どおりで、密 192 B/cell より小さい
  const uint64_t cap = sparse1.info.capacityBricks, nb = sparse1.info.totalBricks;
  CHECK(cap == uint32_t(std::ceil(0.35 * double(nb))));
  uint32_t blockSums = 16;
  for(uint32_t n = uint32_t(nb); n > 256u; n = (n + 255u) / 256u) blockSums += (n + 255u) / 256u;
  const uint64_t expected = 6 * cap * 512 * 4 + 2 * nb * 4 + nb * 4 * 2 + cap * 4 * 3 + uint64_t(blockSums) * 4 + 12 * 4;
  CHECK(sparse1.info.allocatedBytes == expected);
  const double sparseBpc = double(sparse1.info.allocatedBytes) / double(40 * 40 * 48);
  CHECK(sparseBpc < 192.0);
  MESSAGE("sparse upres: bricks needed/active/total = " << sparse1.stats.neededBricks << "/" << sparse1.stats.activeBricks << "/" << nb
          << " overflow=" << sparse1.stats.overflowBricks << " allocated=" << sparseBpc << " B/cell (dense hi fields 192)");

  // 奇数格子 (部分 brick) + brick の解放/再利用が起きる長さでもビット一致
  // (保持 brick の slot は不変なので active slot は先頭に詰まらない)
  const SparseRun denseOdd  = runSparseScenario(ctx, false, 1.0f, {45, 45, 56}, 10);
  const SparseRun sparseOdd = runSparseScenario(ctx, true, 1.0f, {45, 45, 56}, 10);
  CHECK(sparseOdd.stats.overflowBricks == 0);
  for(size_t i = 0; i < denseOdd.out.size(); i++)
    CHECK(std::memcmp(sparseOdd.out[i].data(), denseOdd.out[i].data(), denseOdd.out[i].size() * sizeof(float)) == 0);

  // 容量超過: 小さい容量では overflow が検出でき、active は容量に張り付く
  const SparseRun tiny = runSparseScenario(ctx, true, 0.01f);
  CHECK(tiny.stats.overflowBricks > 0);
  CHECK(tiny.stats.activeBricks == tiny.info.capacityBricks);
  CHECK(tiny.stats.neededBricks == tiny.stats.activeBricks + tiny.stats.overflowBricks);

  ctx.cleanup();
}
