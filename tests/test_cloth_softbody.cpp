// ClothSceneEngine / SoftBodyEngine のスモークテスト: 同じインスタンスを cleanup() 後に init() し直しても同じ結果になること。
#include "ClothSceneEngine.h"
#include "SoftBodyEngine.h"
#include "helpers/HeadlessCtx.h"
#include <cmath>
#include <doctest/doctest.h>
#include <glm/glm.hpp>
#include <vector>

namespace {
template <class Engine> std::vector<glm::vec4> runAndRead(HeadlessCtx& ctx, Engine& engine, uint32_t n) {
  for(int f = 0; f < 3; f++) {
    VkCommandBuffer cmd = ctx.beginCmd();
    engine.step(cmd, 1.0f / 60.0f);
    ctx.submitCmd(cmd);
  }
  std::vector<glm::vec4> pos(n);
  ctx.readBuffer(engine.getPositionBuffer(), 0, pos.data(), n * sizeof(glm::vec4));
  return pos;
}
} // namespace

TEST_CASE("ClothScene - re-initialised engine reproduces the first run") {
  HeadlessCtx ctx;
  ctx.init();
  ClothMesh mesh;
  mesh.build(8, 0.1f, 5.0f, 5.0f, 5.0f);
  ClothSceneEngine engine;
  const uint32_t off = engine.addCloth(mesh);
  const glm::vec3 p0 = glm::vec3(mesh.positions[0]);
  engine.addConstraint({ClothConstraint::Type::PinAnimated, off, p0});

  std::vector<glm::vec4> first;
  for(int round = 0; round < 2; round++) {
    engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADER_DIR, {10.0f, 10.0f, 10.0f}, 10.0f / 32.0f);
    engine.addForce(GravityForce::FromAcceleration({0.0f, 0.0f, -9.8f}));
    const std::vector<glm::vec4> pos = runAndRead(ctx, engine, mesh.vertexCount());
    for(const glm::vec4& p : pos) REQUIRE(std::isfinite(p.z));
    CHECK(pos.back().z < 5.0f); // 落下している
    if(round == 0)
      first = pos;
    else
      for(size_t i = 0; i < pos.size(); i++) CHECK(glm::distance(glm::vec3(pos[i]), glm::vec3(first[i])) < 1e-3f);
    engine.cleanup();
  }
  ctx.cleanup();
}

TEST_CASE("SoftBody - re-initialised engine reproduces the first run") {
  HeadlessCtx ctx;
  ctx.init();
  SoftBodyEngine engine;
  engine.addInstance({std::string(ASSET_DIR) + "/cube_sb.sb", {5.0f, 5.0f, 5.0f}, 1.0f});

  std::vector<glm::vec4> first;
  for(int round = 0; round < 2; round++) {
    engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool, ctx.computeQueue, SHADER_DIR, {10.0f, 10.0f, 10.0f}, 10.0f / 32.0f);
    engine.addForce(GravityForce::FromAcceleration({0.0f, 0.0f, -9.8f}));
    const std::vector<glm::vec4> pos = runAndRead(ctx, engine, engine.totalParticleCount());
    for(const glm::vec4& p : pos) REQUIRE(std::isfinite(p.z));
    if(round == 0)
      first = pos;
    else
      for(size_t i = 0; i < pos.size(); i++) CHECK(glm::distance(glm::vec3(pos[i]), glm::vec3(first[i])) < 1e-3f);
    engine.cleanup();
  }
  ctx.cleanup();
}
