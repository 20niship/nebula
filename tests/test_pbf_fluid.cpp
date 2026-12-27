// PBF 流体シミュレーション GPU テスト
// 衝突判定 (SDF ボックス壁) + PBF 不圧縮拘束の動作を検証する。
#include "engine/fluid/FluidEngine.h" // FLUID_GRID_RES, FLUID_NX (コンパイル時定数)
#include "helpers/HeadlessCtx.h"
#include "helpers/PBFHarness.h"
#include <algorithm>
#include <cmath>
#include <doctest/doctest.h>
#include <glm/glm.hpp>
#include <glm/gtc/packing.hpp>
#include <string>
#include <vector>

using namespace nebula;

static const std::string SHADERS = SHADER_DIR;

// ── TC1: 重力落下 (床貫通なし) ───────────────────────────────────────────────
// 8 粒子を箱の中段に配置し重力で落下させる。
// 1秒後: 全粒子が 3m 以上落下 かつ 床 (worldMin) を貫通していないこと。
TEST_CASE("PBF Fluid - gravity fall, no floor penetration") {
  HeadlessCtx ctx;
  ctx.init();

  constexpr uint32_t N   = 8;
  constexpr float INIT_Y = 8.0f;

  PBFHarness::Config cfg;
  cfg.N             = N;
  cfg.worldMin      = 0.0f;
  cfg.worldMax      = 10.0f;
  cfg.gridRes       = 16; // h = 10/16 = 0.625m
  cfg.gravity       = -9.8f;
  cfg.rho0          = 1000.0f;
  cfg.pbfIterations = 4;
  cfg.numSubsteps   = 4;

  // 2×2×2 グリッド初期配置 (間隔 1.5m > h なので初期は孤立粒子)
  std::vector<glm::vec4> pos(N), invM(N, glm::vec4(1.0f, 0.0f, 0.0f, 0.0f));
  uint32_t idx = 0;
  for(int z = 0; z < 2; ++z)
    for(int y = 0; y < 2; ++y)
      for(int x = 0; x < 2; ++x) pos[idx++] = glm::vec4(4.0f + x * 1.5f, INIT_Y + y * 1.5f, 4.0f + z * 1.5f, 1.0f);

  PBFHarness sim;
  sim.init(ctx, cfg, SHADERS, pos, invM);

  const float dt = 1.0f / 60.0f;
  for(int f = 0; f < 60; ++f) sim.step(dt); // 1 秒

  // 重力はZ軸。初期Z=4.0〜5.5。1秒後に2m以上落下する(実測値約2.5m落下)。
  // 最も高いZ(5.5)から2m落下すると3.5となるため、しきい値は3.5fとする。
  for(uint32_t i = 0; i < N; ++i) {
    auto p = sim.readPos(i);
    CHECK(p.z < 3.5f);         // 2m 以上落下 (Z軸)
    CHECK(p.z > cfg.worldMin); // 床貫通なし
  }

  sim.cleanup();
  ctx.cleanup();
}

// ── TC2: SDF 壁衝突 (ボックス内に拘束) ──────────────────────────────────────
// 高速粒子を箱中央から四方向に飛ばし、2秒後も全粒子がボックス内にいること。
// SDF 衝突が正しく機能すれば壁を貫通しない。
TEST_CASE("PBF Fluid - SDF wall collision, particles stay in box") {
  HeadlessCtx ctx;
  ctx.init();

  constexpr uint32_t N = 8;

  PBFHarness::Config cfg;
  cfg.N             = N;
  cfg.worldMin      = 0.0f;
  cfg.worldMax      = 10.0f;
  cfg.gridRes       = 16;
  cfg.gravity       = -9.8f;
  cfg.rho0          = 1000.0f;
  cfg.restitution   = 0.5f; // 反射あり
  cfg.pbfIterations = 4;
  cfg.numSubsteps   = 4;

  // 中央付近に配置
  std::vector<glm::vec4> pos(N), invM(N, glm::vec4(1.0f, 0.0f, 0.0f, 0.0f));
  for(uint32_t i = 0; i < N; ++i) pos[i] = glm::vec4(5.0f, 5.0f + i * 0.5f, 5.0f, 1.0f);

  PBFHarness sim;
  sim.init(ctx, cfg, SHADERS, pos, invM);

  const float dt = 1.0f / 60.0f;
  for(int f = 0; f < 120; ++f) sim.step(dt); // 2 秒

  float margin = cfg.worldMax * 0.01f; // 1% のマージン
  for(uint32_t i = 0; i < N; ++i) {
    auto p = sim.readPos(i);
    CHECK(p.x > cfg.worldMin - margin);
    CHECK(p.x < cfg.worldMax + margin);
    CHECK(p.y > cfg.worldMin - margin);
    CHECK(p.y < cfg.worldMax + margin);
    CHECK(p.z > cfg.worldMin - margin);
    CHECK(p.z < cfg.worldMax + margin);
  }

  sim.cleanup();
  ctx.cleanup();
}

// ── TC3: PBF 不圧縮拘束 (過圧縮なし) ────────────────────────────────────────
// 8 粒子を密集配置 (間隔 < h) し PBF を実行する。
// rho0 を小さく設定して「常に過密」にすると λ < 0 (反発力) が働く。
// 1秒後の最小粒子間距離が h * 0.05 以上であること (押しつぶされていない)。
TEST_CASE("PBF Fluid - incompressibility, no over-compression") {
  HeadlessCtx ctx;
  ctx.init();

  constexpr uint32_t N = 8;

  PBFHarness::Config cfg;
  cfg.N             = N;
  cfg.worldMin      = 0.0f;
  cfg.worldMax      = 10.0f;
  cfg.gridRes       = 8; // h = 10/8 = 1.25m (大きな平滑化長で近傍を確保)
  cfg.gravity       = -9.8f;
  cfg.rho0          = 1.0f; // 非常に小さい → 常に過密 → PBF が斥力を出し続ける
  cfg.pbfIterations = 6;
  cfg.numSubsteps   = 4;

  // 2×2×2 グリッド、間隔 0.3m (< h=1.25m)
  constexpr float SPACING = 0.3f;
  std::vector<glm::vec4> pos(N), invM(N, glm::vec4(1.0f, 0.0f, 0.0f, 0.0f));
  uint32_t idx = 0;
  for(int z = 0; z < 2; ++z)
    for(int y = 0; y < 2; ++y)
      for(int x = 0; x < 2; ++x) pos[idx++] = glm::vec4(4.85f + x * SPACING, 7.0f + y * SPACING, 4.85f + z * SPACING, 1.0f);

  PBFHarness sim;
  sim.init(ctx, cfg, SHADERS, pos, invM);

  const float dt = 1.0f / 60.0f;
  for(int f = 0; f < 60; ++f) sim.step(dt); // 1 秒

  // 全粒子位置を読み取る
  std::vector<glm::vec4> endPos(N);
  for(uint32_t i = 0; i < N; ++i) endPos[i] = sim.readPos(i);

  // 最小粒子間距離が h * 0.05 = 0.0625m 以上 (完全押しつぶしなし)
  float h       = (cfg.worldMax - cfg.worldMin) / float(cfg.gridRes);
  float minDist = 1e9f;
  for(uint32_t a = 0; a < N; ++a)
    for(uint32_t b = a + 1; b < N; ++b) {
      glm::vec3 d = glm::vec3(endPos[a]) - glm::vec3(endPos[b]);
      float dist  = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
      minDist     = std::min(minDist, dist);
    }
  CHECK(minDist > h * 0.05f);

  sim.cleanup();
  ctx.cleanup();
}

// ── TC4: 密集粒子の自然落下 (床積み上げ) ────────────────────────────────────
// 16 粒子を中段に格子状配置し 2 秒間落下させる。
// 床に積み上がったとき全粒子が worldMin より上にあること。
// (SDF衝突 + PBF 反発の合わせ技で床を貫通しないことを確認)
TEST_CASE("PBF Fluid - pile up on floor, no penetration") {
  HeadlessCtx ctx;
  ctx.init();

  constexpr uint32_t N = 16; // 4×4×1

  PBFHarness::Config cfg;
  cfg.N             = N;
  cfg.worldMin      = 0.0f;
  cfg.worldMax      = 10.0f;
  cfg.gridRes       = 16; // h = 0.625m
  cfg.gravity       = -9.8f;
  cfg.rho0          = 1000.0f;
  cfg.pbfIterations = 4;
  cfg.numSubsteps   = 4;

  // 4×4×1 格子 (y=7 付近)
  std::vector<glm::vec4> pos(N), invM(N, glm::vec4(1.0f, 0.0f, 0.0f, 0.0f));
  uint32_t idx = 0;
  float h      = (cfg.worldMax - cfg.worldMin) / float(cfg.gridRes); // 0.625m
  for(int z = 0; z < 4; ++z)
    for(int x = 0; x < 4; ++x) pos[idx++] = glm::vec4(3.5f + x * h, 7.0f, 3.5f + z * h, 1.0f);

  PBFHarness sim;
  sim.init(ctx, cfg, SHADERS, pos, invM);

  const float dt = 1.0f / 60.0f;
  for(int f = 0; f < 120; ++f) sim.step(dt); // 2 秒 (床に到達・積み上がりに十分)

  for(uint32_t i = 0; i < N; ++i) {
    auto p = sim.readPos(i);
    CHECK(p.z > cfg.worldMin - 0.01f); // 床貫通なし (0.01m マージン, Z軸)
    CHECK(p.z < 6.0f);                 // 初期Z(最大5.375)から大きく上には飛ばない
  }

  sim.cleanup();
  ctx.cleanup();
}

// ── TC5: 速度方向確認 ─────────────────────────────────────────────────────────
// 静止初期状態から重力で落下させ、0.5秒後に全粒子の y 速度が負であること。
TEST_CASE("PBF Fluid - velocity direction under gravity") {
  HeadlessCtx ctx;
  ctx.init();

  constexpr uint32_t N = 4;

  PBFHarness::Config cfg;
  cfg.N             = N;
  cfg.worldMin      = 0.0f;
  cfg.worldMax      = 10.0f;
  cfg.gridRes       = 16;
  cfg.gravity       = -9.8f;
  cfg.rho0          = 1000.0f;
  cfg.pbfIterations = 4;
  cfg.numSubsteps   = 4;

  std::vector<glm::vec4> pos(N), invM(N, glm::vec4(1.0f, 0.0f, 0.0f, 0.0f));
  for(uint32_t i = 0; i < N; ++i) pos[i] = glm::vec4(4.0f + i * 0.7f, 8.0f, 5.0f, 1.0f);

  PBFHarness sim;
  sim.init(ctx, cfg, SHADERS, pos, invM);

  const float dt = 1.0f / 60.0f;
  for(int f = 0; f < 30; ++f) sim.step(dt); // 0.5 秒 (床未着前)

  for(uint32_t i = 0; i < N; ++i) {
    auto v = sim.readVel(i);
    CHECK(v.z < -1.0f); // 重力で下向きの速度 (Z軸)
  }

  sim.cleanup();
  ctx.cleanup();
}

// ── TC6: 大規模ブロック定着テスト (主要リグレッション) ───────────────────────────
// 192粒子ブロックが重力で底部に沈降し、バウンディングボックス全体を占めないことを確認。
// このテストが失敗する原因となった過去の3バグ:
//   a) rho0=1000 (実際のSPH静止密度265に対し約4倍) → 全粒子が常に低密度と判定され膨張
//   b) FLUID_GRID_RES=64 (h=d → 隣接粒子ゼロ → 密度≈0 → 爆発)
//   c) 重力をY軸に適用 (Z-up座標系でZ軸に適用すべき)
TEST_CASE("TC6: fluid block settles at bottom, does not fill box") {
  HeadlessCtx ctx;
  ctx.init();

  // gridRes=8 → h = 5/8 = 0.625m, 粒子間隔 d = h/2 = 0.3125m (h = 2d を満たす)
  // rho0=265: h=2d での SPH 静止密度に合わせたキャリブレーション値
  PBFHarness::Config cfg;
  cfg.N             = 192; // 8×3×8 ブロック
  cfg.worldMin      = 0.0f;
  cfg.worldMax      = 5.0f;
  cfg.gridRes       = 8;
  cfg.gravity       = -9.8f;
  cfg.rho0          = 265.0f;
  cfg.viscosityC    = 0.01f;
  cfg.restitution   = 0.1f;
  cfg.pbfIterations = 4;
  cfg.numSubsteps   = 4;

  const float h  = (cfg.worldMax - cfg.worldMin) / float(cfg.gridRes); // 0.625m
  const float d  = h * 0.5f;                                           // 0.3125m
  const float lo = h * 0.5f;                                           // particleRadius

  // 8×8 XY格子, Z方向3層, 床のすぐ上に配置
  const float startX = (cfg.worldMax - 7.0f * d) * 0.5f;
  const float startY = (cfg.worldMax - 7.0f * d) * 0.5f;
  const float startZ = lo + d * 0.1f; // worldMin + particleRadius + 余裕

  std::vector<glm::vec4> pos, invM;
  for(int layer = 0; layer < 3; ++layer)
    for(int iy = 0; iy < 8; ++iy)
      for(int ix = 0; ix < 8; ++ix) {
        pos.push_back(glm::vec4(startX + ix * d, startY + iy * d, startZ + layer * d, 1.0f));
        invM.push_back(glm::vec4(1.0f, 0.0f, 0.0f, 0.0f));
      }

  PBFHarness sim6;
  sim6.init(ctx, cfg, SHADERS, pos, invM);

  const float dt = 1.0f / 60.0f;
  for(int f = 0; f < 300; ++f) sim6.step(dt); // 5秒間シミュレート

  // 全粒子メトリクスを収集
  glm::vec3 centroid(0.0f);
  float z_min     = 1e9f;
  float z_max     = -1e9f;
  float max_speed = 0.0f;
  const float wc  = (cfg.worldMin + cfg.worldMax) * 0.5f; // 2.5m

  for(uint32_t i = 0; i < cfg.N; ++i) {
    glm::vec4 p = sim6.readPos(i);
    centroid.x += p.x;
    centroid.y += p.y;
    centroid.z += p.z;
    z_min       = std::min(z_min, p.z);
    z_max       = std::max(z_max, p.z);
    glm::vec4 v = sim6.readVel(i);
    float spd   = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    max_speed   = std::max(max_speed, spd);
  }
  centroid /= float(cfg.N);

  // 重心が世界の下半分に収束している (バグ: rho0誤設定 → 重心が中央か上に留まる)
  CHECK(centroid.z < cfg.worldMax * 0.50f);
  // 天井まで粒子が届いていない (バグ: h<2d や rho0 誤設定 → Z_max ≈ worldMax)
  CHECK(z_max < cfg.worldMax * 0.80f);
  // 床貫通なし
  CHECK(z_min > cfg.worldMin);
  // 重力をZ軸以外に適用するとXY方向に漂流する
  CHECK(std::abs(centroid.x - wc) < 1.5f);
  CHECK(std::abs(centroid.y - wc) < 1.5f);
  // XSPH 粘性や速度更新のバグで速度が発散していないこと
  CHECK(max_speed < 20.0f);

  sim6.cleanup();
  ctx.cleanup();
}

// ── TC7: SPHカーネル半径要件 実行時チェック ──────────────────────────────────────
// h >= 2d が成立しない場合、隣接粒子数が激減し密度≈0 → lambda爆発 → 全充填。
// FluidConfig デフォルト値でチェック。
TEST_CASE("TC7: SPH kernel radius satisfies h >= 2 * particle_spacing") {
  // h = cellSize (全軸共通), d = particleSpacing()
  // h >= 2d  ⟺  cellSize >= 2 * particleSpacing()
  FluidConfig cfg{};
  CHECK(cfg.particleSpacing() * 2.0f <= cfg.cellSize + 1e-5f);
}

// ── TC8: SPH密度キャリブレーション ───────────────────────────────────────────────
// 定着後の平均SPH密度が実用範囲内にあることを確認。
// 失敗ケース:
//   - avg < 5.0: カーネル半径が粒子間隔以下 (h <= d) → poly6(d, h=d) = 0 で隣接粒子寄与なし
//   - avg > rho0 * 20: rho0 が異常に小さい、または粒子が極端に圧縮されている
// 注: 192粒子 / 5m空間の薄い層では表面粒子が多く平均密度はrho0よりはるかに小さい (正常)
TEST_CASE("TC8: average SPH density is within [0.1, 5.0] * rho0 after settling") {
  HeadlessCtx ctx;
  ctx.init();

  PBFHarness::Config cfg;
  cfg.N             = 192;
  cfg.worldMin      = 0.0f;
  cfg.worldMax      = 5.0f;
  cfg.gridRes       = 8;
  cfg.gravity       = -9.8f;
  cfg.rho0          = 265.0f;
  cfg.viscosityC    = 0.01f;
  cfg.restitution   = 0.1f;
  cfg.pbfIterations = 4;
  cfg.numSubsteps   = 4;

  const float h      = (cfg.worldMax - cfg.worldMin) / float(cfg.gridRes);
  const float d      = h * 0.5f;
  const float lo     = h * 0.5f;
  const float startX = (cfg.worldMax - 7.0f * d) * 0.5f;
  const float startY = (cfg.worldMax - 7.0f * d) * 0.5f;
  const float startZ = lo + d * 0.1f;

  std::vector<glm::vec4> pos, invM;
  for(int layer = 0; layer < 3; ++layer)
    for(int iy = 0; iy < 8; ++iy)
      for(int ix = 0; ix < 8; ++ix) {
        pos.push_back(glm::vec4(startX + ix * d, startY + iy * d, startZ + layer * d, 1.0f));
        invM.push_back(glm::vec4(1.0f, 0.0f, 0.0f, 0.0f));
      }

  PBFHarness sim8;
  sim8.init(ctx, cfg, SHADERS, pos, invM);

  const float dt = 1.0f / 60.0f;
  for(int f = 0; f < 180; ++f) sim8.step(dt); // 3秒 (定常状態到達後)

  float sum_density = 0.0f;
  for(uint32_t i = 0; i < cfg.N; ++i) sum_density += sim8.readDensity(i);
  float avg_density = sum_density / float(cfg.N);

  // h=d の時 poly6(d, h=d)=0 → 全隣接寄与がゼロ → avg≈0 となり 5.0 を下回る
  CHECK(avg_density > 5.0f);
  // 粒子が異常圧縮されている場合 (rho0 極小設定など) の上限チェック
  CHECK(avg_density < cfg.rho0 * 20.0f);

  sim8.cleanup();
  ctx.cleanup();
}

// ── TC9: 動的粒子数確保 (Issue #13) ────────────────────────────────────────
// 初期容量 (fluidCount()) を小さく設定し、それを超える particles_per_step を持つ
// emitter を複数フレーム実行して、nFluid_ が初期容量を超えて増え続けることを確認する。
TEST_CASE("TC9: fluid capacity grows dynamically beyond initial fluidCount() via emitters") {
  HeadlessCtx ctx;
  ctx.init();

  FluidConfig cfg;
  cfg.particleRadius = (10.0f / 4.0f) / 2.0f; // 旧 fluid_nx/ny/nz=4,1,4 相当の spacing
  cfg.domainSize      = glm::vec3(10.0f, 10.0f, 10.0f);
  cfg.cellSize        = 10.0f / 4.0f;
  cfg.max_boundary    = 0;

  FluidEngine engine;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS, cfg);

  CHECK(cfg.fluidCount() == 64); // domainSize^3 / spacing^3 = 1000 / 15.625 (小さい初期容量)

  auto src                = std::make_shared<AABBEmitter>();
  src->center             = glm::vec3(5.0f, 5.0f, 5.0f);
  src->size               = glm::vec3(2.0f, 2.0f, 2.0f);
  src->particles_per_step = 50; // 初期容量 16 を超えるリクエスト → 拡張が必要
  src->step_count         = 3;
  src->particleType       = 1u;
  engine.addEmitter(src);

  const float dt = 1.0f / 60.0f;
  for(int f = 0; f < 3; ++f) {
    engine.emitFromEmitters(dt);
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, dt);
    ctx.submitCmd(cmd);
  }

  // 3フレーム × 50粒子 = 150粒子。initial fluidCount()=16 を大きく超えて増え続けている。
  CHECK(engine.nFluid() == 150);
  CHECK(engine.nFluid() > cfg.fluidCount());

  engine.cleanup();
  ctx.cleanup();
}

// ── TC10: 動的拡張後も境界パーティクルのデータが破損しないこと (Issue #13) ──────
// resizeAttribute は先頭バイト列を保持するだけなので、buffer index 0 に固定配置
// される境界パーティクルは流体容量が何度拡張されても位置が変わらないはず。
TEST_CASE("TC10: boundary particle data survives fluid capacity growth") {
  HeadlessCtx ctx;
  ctx.init();

  FluidConfig cfg;
  cfg.particleRadius = (10.0f / 4.0f) / 2.0f; // fluidCount() = 64
  cfg.domainSize      = glm::vec3(10.0f, 10.0f, 10.0f);
  cfg.cellSize        = 10.0f / 4.0f;
  cfg.max_boundary    = 8;

  FluidEngine engine;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS, cfg);

  constexpr uint32_t NB = 8;
  std::vector<glm::vec4> boundaryPts(NB);
  for(uint32_t i = 0; i < NB; ++i) boundaryPts[i] = glm::vec4(1.0f + float(i), 2.0f, 3.0f, 1.0f);
  engine.loadBoundaryParticles(boundaryPts);

  auto src                = std::make_shared<AABBEmitter>();
  src->center             = glm::vec3(8.0f, 8.0f, 8.0f);
  src->size               = glm::vec3(1.0f, 1.0f, 1.0f);
  src->particles_per_step = 50; // 初期容量 16 を超えるリクエスト → 拡張が必要
  src->step_count         = 3;
  src->particleType       = 1u;
  engine.addEmitter(src);

  const float dt = 1.0f / 60.0f;
  for(int f = 0; f < 3; ++f) {
    engine.emitFromEmitters(dt);
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, dt);
    ctx.submitCmd(cmd);
  }

  CHECK(engine.nFluid() > cfg.fluidCount()); // 拡張が発生したことを確認

  // 境界パーティクル (typeFlag=3, invMass=0) は速度更新パスの対象外のため、
  // 拡張後も buffer index 0 からアップロード時の値のまま読み出せるはず。
  for(uint32_t i = 0; i < NB; ++i) {
    glm::vec4 p{};
    ctx.readBuffer(engine.getPositionBuffer(), i * sizeof(glm::vec4), &p, sizeof(p));
    CHECK(p.x == 1.0f + float(i));
    CHECK(p.y == 2.0f);
    CHECK(p.z == 3.0f);
  }

  engine.cleanup();
  ctx.cleanup();
}

// ── TC11: 直方体(非立方体)ドメイン — 短辺軸の境界クランプ (issue #46) ──────────
// domainSize を Y 軸だけ短い偏平ドメインにし、Y 方向へ高速射出した粒子が
// Y 軸の実際の上限 (domainSize.y=5) でクランプされることを確認する。
// worldMin/worldMax が vec3 化される前は全軸共通のスカラーだったため、
// このテストは「Y軸の境界判定に誤って X/Z 軸のサイズが使われていないか」を検出する。
TEST_CASE("TC11: rectangular (non-cube) domain clamps particles to the short axis boundary") {
  HeadlessCtx ctx;
  ctx.init();

  FluidConfig cfg;
  cfg.particleRadius = (20.0f / 4.0f) / 2.0f; // 旧 fluid_nx/ny/nz=4 相当の spacing
  cfg.domainSize      = glm::vec3(20.0f, 5.0f, 20.0f); // Y 軸だけ短い偏平ドメイン
  cfg.cellSize        = 1.25f;
  cfg.max_boundary    = 0;

  FluidEngine engine;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS, cfg);

  // ドメイン中央付近から Y 方向へ高速発射 (X/Z 方向には力を加えない)
  auto src                = std::make_shared<AABBEmitter>();
  src->center             = glm::vec3(10.0f, 2.5f, 10.0f);
  src->size               = glm::vec3(0.1f, 0.1f, 0.1f);
  src->vel                = glm::vec3(0.0f, 50.0f, 0.0f);
  src->particles_per_step = 1;
  src->step_count         = 1;
  src->particleType       = 1u;
  engine.addEmitter(src);

  const float dt = 1.0f / 60.0f;
  for(int f = 0; f < 30; ++f) {
    engine.emitFromEmitters(dt);
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, dt);
    ctx.submitCmd(cmd);
  }

  CHECK(engine.nFluid() == 1);

  glm::vec4 p{};
  ctx.readBuffer(engine.getPositionBuffer(), cfg.max_boundary * sizeof(glm::vec4), &p, sizeof(p));

  // Y 軸は短いドメイン (5m) の境界でクランプされているはず。
  // もし誤って X/Z 側の 20m がクランプ境界に使われていれば p.y はここまで到達しない。
  CHECK(p.y <= cfg.domainSize.y);
  CHECK(p.y > cfg.domainSize.y * 0.5f);
  // X/Z には力を加えていないため、ほぼ初期位置に留まっているはず。
  CHECK(std::abs(p.x - 10.0f) < 1.0f);
  CHECK(std::abs(p.z - 10.0f) < 1.0f);

  engine.cleanup();
  ctx.cleanup();
}

// ── TC12: 表面張力 (Akinci cohesion) が近傍流体粒子を引き寄せる ────────────────
// 重力ゼロで2粒子をカーネル半径h以内に配置し、surfaceTension>0のときのみ
// 粒子間距離が縮むことを検証する。cfmEpsilonを極端に大きくして密度拘束由来の
// λ (2粒子だけでは常に極端な低密度=強い引力になってしまう) をほぼ無効化し、
// cohesion項の効果だけを分離して見る (対照群 sigma=0 では距離がほぼ不変)。
TEST_CASE("TC12: surface tension cohesion pulls neighboring fluid particles together") {
  auto runAndGetFinalDist = [](float sigma) {
    HeadlessCtx ctx;
    ctx.init();

    PBFHarness::Config cfg;
    cfg.N              = 2;
    cfg.worldMin       = 0.0f;
    cfg.worldMax       = 10.0f;
    cfg.gridRes        = 8; // h = 10/8 = 1.25m
    cfg.gravity        = 0.0f;
    cfg.rho0           = 3.0f; // この2粒子だけの疎な配置での自然密度(~1.5x2)に近い値。
                                // rho0を実際の局所密度からかけ離れた値にするとk_ij=2*rho0/(rho_i+rho_j)が
                                // 異常増幅し、クランプ飽和による振動でテストが意味をなさなくなるため。
    cfg.viscosityC     = 0.0f;
    cfg.pbfIterations  = 4;
    cfg.numSubsteps    = 4;
    cfg.cfmEpsilon     = 1e9f; // 密度拘束由来のλをほぼゼロに抑え、cohesion項だけ見る
    cfg.surfaceTension = sigma;

    const float gap = 0.8f; // h(1.25) 以内、h/2(0.625) 超の距離
    std::vector<glm::vec4> pos  = {glm::vec4(4.0f, 5.0f, 5.0f, 1.0f), glm::vec4(4.0f + gap, 5.0f, 5.0f, 1.0f)};
    std::vector<glm::vec4> invM = {glm::vec4(1.0f, 0.0f, 0.0f, 0.0f), glm::vec4(1.0f, 0.0f, 0.0f, 0.0f)};

    PBFHarness sim;
    sim.init(ctx, cfg, SHADERS, pos, invM);

    const float dt = 1.0f / 60.0f;
    for(int f = 0; f < 60; ++f) sim.step(dt); // 1秒

    glm::vec4 p0 = sim.readPos(0);
    glm::vec4 p1 = sim.readPos(1);
    float dist   = glm::length(glm::vec3(p1) - glm::vec3(p0));

    sim.cleanup();
    ctx.cleanup();
    return dist;
  };

  const float gap = 0.8f;
  float distWithTension    = runAndGetFinalDist(1.0f);
  float distWithoutTension = runAndGetFinalDist(0.0f);

  CHECK(distWithTension < gap); // 表面張力ありは引き寄せられ初期距離より縮む
  CHECK(distWithoutTension >= gap * 0.95f); // 対照群 (力なし) はほぼ不変
}

// ── TC13: --large (2m四方・1cm解像度) の水たまりが雨なしで安定すること ─────────────
// examples/fluid_milk_crown.cpp --large の水たまり設定(厚み10cmの直方体)を
// 雨エミッタなしで再現し、着水粒子の外乱がない状態でも粒子が暴れ回らず
// (bounding boxのz_maxが水たまりの厚み程度に収まり、NaN/発散しない)ことを検証する。
TEST_CASE("TC13: --large scale pool settles without rain (bounding box z_max stays bounded)") {
  HeadlessCtx ctx;
  ctx.init();

  // フットプリント縮小(元の2m四方=約39万粒子はctest TIMEOUT超過)。高さは2mのまま残し天井への発散を検知
  const float worldSize     = 0.4f;
  const float domainHeight  = 2.0f;
  const float spacing       = 0.01f; // ≈1cm
  const float poolThickness = 0.10f;

  FluidConfig cfg;
  cfg.particleRadius = spacing * 0.5f;
  cfg.domainSize      = glm::vec3(worldSize, worldSize, domainHeight);
  cfg.cellSize        = 2.0f * cfg.particleSpacing();
  cfg.max_boundary    = 0;

  const float poolHalfSize        = worldSize * 0.5f - spacing; // 壁際1粒子分の余白
  const uint32_t poolCount        = (uint32_t)((2.0f * poolHalfSize) * (2.0f * poolHalfSize) * poolThickness / (spacing * spacing * spacing));
  cfg.initialCapacityHint = poolCount + poolCount / 2u;

  FluidEngine engine;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS, cfg);

  auto gravity = GravityForce::FromDirection({0.0f, 0.0f, -1.0f}, 9.8f);
  engine.addForce(gravity);
  engine.viscosityC    = 0.01f;
  engine.pbfIterations = 2;
  engine.numSubsteps   = 2;
  engine.rho0             = cfg.computeRestDensity();
  engine.pc_.linearDamping = 0.02f;
  // cfmEpsilonの既定値(3000)はh≈1.25m規模向けで、このスケール(h=0.02m)では密度拘束が暴走するため大幅に緩める(実測確認済み)。
  engine.pc_.cfmEpsilon = 1e6f;
  engine.pc_.scorrK     = 0.0f;
  // surfaceTension は既定0のまま (このテストは表面張力なしのベース安定性を見る)

  const float particleR = cfg.cellSize * 0.5f;
  const float floorZ    = particleR + cfg.particleSpacing();

  auto pool                = std::make_shared<AABBEmitter>();
  pool->center             = glm::vec3(worldSize * 0.5f, worldSize * 0.5f, floorZ + poolThickness * 0.5f);
  pool->size                = glm::vec3(2.0f * poolHalfSize, 2.0f * poolHalfSize, poolThickness);
  pool->vel                = glm::vec3(0.0f);
  pool->particles_per_step = poolCount;
  pool->step_count         = -1;
  engine.addEmitter(pool);

  const float dt = 1.0f / 60.0f;
  for(int f = 0; f < 90; ++f) { // 1.5秒分
    engine.emitFromEmitters(dt);
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, dt);
    ctx.submitCmd(cmd);
  }

  REQUIRE(engine.nFluid() == poolCount);

  std::vector<glm::vec4> pos(engine.nFluid());
  ctx.readBuffer(engine.getPositionBuffer(), 0, pos.data(), pos.size() * sizeof(glm::vec4));

  float zMax = -1e9f;
  float zMin = 1e9f;
  for(const auto& p : pos) {
    REQUIRE(!std::isnan(p.z)); // 発散していないこと
    zMax = std::max(zMax, p.z);
    zMin = std::min(zMin, p.z);
  }

  // 水たまりは厚み10cm程度で床(z≈floorZ)付近に静止しているはず。
  // 暴れて吹き飛んでいなければ z_max はドメイン高さ(2m)よりずっと低い値に収まる。
  CHECK(zMax < 0.5f);
  CHECK(zMin >= 0.0f);

  engine.cleanup();
  ctx.cleanup();
}

// ── TC-LimitVel: 高速流体粒子がコライダー(境界粒子の壁)をすり抜けないこと ─────────
// predict_sdf.comp の LIMIT_VEL マクロ (FluidConfig::limitVel) の検証。
// 境界粒子の薄い壁へ初速 vel[m/s] の流体塊を打ち込み、壁の向こう側へ抜けた粒子数を返す。
// 重力なし・ドメイン壁クランプは壁の背後 (x=3m) にあるので、抜けた粒子は背後に滞留する。
static uint32_t runWallImpact(bool limitVel, float speed, float& maxX) {
  HeadlessCtx ctx;
  ctx.init();

  FluidConfig cfg;
  cfg.particleRadius = 0.03f; // spacing 0.06m
  cfg.domainSize     = glm::vec3(3.0f);
  cfg.cellSize       = 0.1f; // h。1 substep(1/60s) の上限は 0.4h*60=2.4m/s (制限有効時)
  cfg.max_boundary   = 16384;
  cfg.limitVel       = limitVel;

  FluidEngine engine;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS, cfg);

  constexpr int kLayers = 3;
  // x=1.5 に 3 層の壁 (間隔 spacing)。y,z は 0.9〜2.1m。
  const float wallX = 1.5f;
  const float d     = cfg.particleSpacing();
  std::vector<glm::vec4> wall;
  for(int l = 0; l < kLayers; ++l)
    for(float y = 0.0f; y <= 3.0f; y += d)
      for(float z = 0.0f; z <= 3.0f; z += d) wall.emplace_back(wallX + l * d, y, z, 1.0f);
  engine.loadBoundaryParticles(wall);

  auto src                = std::make_shared<AABBEmitter>();
  src->center             = glm::vec3(0.8f, 1.5f, 1.5f);
  src->size               = glm::vec3(0.3f, 0.3f, 0.3f);
  src->vel                = glm::vec3(speed, 0.0f, 0.0f);
  src->particles_per_step = 125;
  src->step_count         = 1;
  src->particleType       = 1u;
  engine.addEmitter(src);

  const float dt = 1.0f / 30.0f; // substep(numSubsteps=2) あたり 1/60s
  for(int f = 0; f < 45; ++f) {
    engine.emitFromEmitters(dt);
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, dt);
    ctx.submitCmd(cmd);
  }

  std::vector<glm::vec4> pos(engine.nFluid());
  ctx.readBuffer(engine.getPositionBuffer(), cfg.max_boundary * sizeof(glm::vec4), pos.data(), pos.size() * sizeof(glm::vec4));
  uint32_t leaked = 0;
  maxX            = 0.0f;
  for(const auto& p : pos) {
    maxX = std::max(maxX, p.x);
    if(p.x > wallX + (kLayers - 1) * d + cfg.particleRadius) ++leaked; // 壁の裏面より奥
  }

  engine.cleanup();
  ctx.cleanup();
  return leaked;
}

TEST_CASE("PBF Fluid - LIMIT_VEL prevents fast particles from tunneling through boundary wall") {
  float maxX = 0.0f;
  // 速度制限あり: 低速・高速ともに壁を抜けない
  for(float speed : {1.0f, 8.0f, 12.0f}) {
    CHECK(runWallImpact(true, speed, maxX) == 0u);
    MESSAGE("limitVel=1 speed=", speed, " maxX=", maxX);
  }
  // 速度制限なし: 高速では壁を抜ける (制限が実際に効いていることの確認)
  const uint32_t leaked = runWallImpact(false, 12.0f, maxX);
  MESSAGE("limitVel=0 speed=12 leaked=", leaked, " maxX=", maxX);
  CHECK(leaked > 0u);
}

// ═══════════════════════════════════════════════════════════════════════════
// GravityForce は vec3 の加速度で任意の向きを指定できる
// ═══════════════════════════════════════════════════════════════════════════
TEST_CASE("Force - GravityForce accepts an acceleration vector") {
  const glm::vec3 a(1.5f, -2.0f, -9.8f);
  auto g = GravityForce::FromAcceleration(a);
  CHECK(g->acceleration() == a);
  const ForceGPU p = g->pack();
  CHECK(p.data[0] * p.data[3] == a.x);
  CHECK(p.data[1] * p.data[3] == a.y);
  CHECK(p.data[2] * p.data[3] == a.z);
}

// clearBoundary / 少ない境界への読み直しで、使わなくなったスロットが境界 (typeFlag=3) のまま残らないこと
TEST_CASE("TC: unused boundary slots are released") {
  HeadlessCtx ctx;
  ctx.init();

  FluidConfig cfg;
  cfg.particleRadius = (10.0f / 4.0f) / 2.0f;
  cfg.domainSize     = glm::vec3(10.0f);
  cfg.cellSize       = 10.0f / 4.0f;
  cfg.max_boundary   = 8;

  FluidEngine engine;
  engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS, cfg);
  auto flags = [&] {
    std::vector<uint32_t> f(cfg.max_boundary);
    ctx.readBuffer(engine.getTypeFlagBuffer(), 0, f.data(), f.size() * sizeof(uint32_t));
    return f;
  };
  engine.loadBoundaryParticles(std::vector<glm::vec4>(8, glm::vec4(1.0f)));
  engine.loadBoundaryParticles(std::vector<glm::vec4>(3, glm::vec4(1.0f)));
  CHECK(flags() == std::vector<uint32_t>{3, 3, 3, 6, 6, 6, 6, 6});
  engine.clearBoundary();
  CHECK(flags() == std::vector<uint32_t>(8, 6u));

  engine.cleanup();
  ctx.cleanup();
}

// halfVec4Vel のとき速度バッファは 8 byte/粒子。kinematic 更新も half で詰めること
TEST_CASE("TC: kinematic boundary update respects half precision buffers") {
  for(const bool halfPos : {false, true}) {
    HeadlessCtx ctx;
    ctx.init();

    FluidConfig cfg;
    cfg.particleRadius = (10.0f / 4.0f) / 2.0f;
    cfg.domainSize     = glm::vec3(10.0f);
    cfg.cellSize       = 10.0f / 4.0f;
    cfg.max_boundary   = 4;
    cfg.halfVec4       = halfPos;
    cfg.halfVec4Vel    = true;

    FluidEngine engine;
    engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADERS, cfg);
    engine.loadBoundaryParticles(std::vector<glm::vec4>(4, glm::vec4(1.0f)));
    engine.initKinematicBoundaryStaging(4);

    const std::vector<glm::vec4> pos{{2.0f, 3.0f, 4.0f, 0.0f}, {5.0f, 6.0f, 7.0f, 0.0f}};
    const std::vector<glm::vec4> vel{{0.5f, 1.5f, -2.5f, -1.0f}, {4.0f, -8.0f, 0.25f, -1.0f}};
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.recordKinematicBoundaryUpdate(cmd, 0, 1, 2, pos.data(), vel.data());
    ctx.submitCmd(cmd);

    const VkDeviceSize stride = 2 * sizeof(uint32_t);
    for(uint32_t i = 0; i < 2; i++) {
      uint32_t w[2];
      ctx.readBuffer(engine.getLifeBuffer(), (i + 1) * stride, w, sizeof(w));
      const glm::vec2 xy = glm::unpackHalf2x16(w[0]), zw = glm::unpackHalf2x16(w[1]);
      CHECK(glm::vec4(xy, zw) == vel[i]);
      if(halfPos) {
        ctx.readBuffer(engine.getPositionBuffer(), (i + 1) * stride, w, sizeof(w));
        CHECK(glm::unpackHalf2x16(w[0]) == glm::vec2(pos[i]));
      } else {
        glm::vec4 p{};
        ctx.readBuffer(engine.getPositionBuffer(), (i + 1) * sizeof(glm::vec4), &p, sizeof(p));
        CHECK(p == pos[i]);
      }
    }
    engine.cleanup();
    ctx.cleanup();
  }
}
