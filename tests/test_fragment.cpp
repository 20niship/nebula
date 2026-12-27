// FragmentSolver (結合した剛体欠片) のテスト。CPU のみ
#include "engine/fragment/FragmentSolver.h"
#include <doctest/doctest.h>
#include <glm/glm.hpp>
#include <vector>

using namespace nebula;

namespace {
constexpr float kR = 0.001f, kM = 6e-6f;

// 原点 o から 2r 間隔に n×n×n 個の球を並べた立方体
std::vector<glm::vec3> cube(const glm::vec3& o, int n) {
  std::vector<glm::vec3> p;
  for(int z = 0; z < n; z++)
    for(int y = 0; y < n; y++)
      for(int x = 0; x < n; x++) p.push_back(o + 2.0f * kR * glm::vec3(x, y, z));
  return p;
}
glm::vec3 centerOf(const FragmentSolver& s, uint32_t f, const glm::vec3& rest) {
  glm::quat q;
  glm::vec3 t;
  s.pose(f, q, t);
  return q * rest + t;
}
} // namespace

TEST_CASE("Fragment - 床に落ちた欠片は突き抜けずに静止する") {
  FragmentSolver s;
  s.boundary = [](const glm::vec3& p) { return p.z; };
  const uint32_t f = s.addFragment(cube({0.0f, 0.0f, 0.02f}, 3), kR, kM);
  const glm::vec3 c0(0.002f, 0.002f, 0.022f);
  for(int i = 0; i < 20000; i++) s.step(5e-5f, {});
  const glm::vec3 c = centerOf(s, f, c0);
  CHECK(c.z > 0.0025f); // 下の層の球の中心は半径ぶん上
  CHECK(c.z < 0.0036f);
  CHECK(glm::length(s.velocityAt(f, c0)) < 0.01f);
}

TEST_CASE("Fragment - 結合は道具の力が強さを超えたときだけ切れる") {
  for(const float strength : {100.0f, 0.05f}) {
    FragmentSolver s;
    s.boundary = [](const glm::vec3& p) { return p.z; };
    const uint32_t a = s.addFragment(cube({0.0f, 0.0f, kR}, 3), kR, kM), b = s.addFragment(cube({6.0f * kR, 0.0f, kR}, 3), kR, kM);
    s.addBond(a, b, strength);
    // 片方の欠片を上から押す球
    float z = 0.016f;
    for(int i = 0; i < 6000; i++) {
      z = std::max(0.008f, z - 0.05f * 5e-5f);
      s.step(5e-5f, {{{0.002f, 0.002f, z}, {0.002f, 0.002f, z}, 0.004f, {0.0f, 0.0f, z > 0.008f ? -0.05f : 0.0f}}});
    }
    if(strength > 1.0f) {
      CHECK(s.brokenBonds() == 0);
      CHECK(s.bodyOf(a) == s.bodyOf(b));
    } else {
      CHECK(s.brokenBonds() == 1);
      CHECK(s.bodyOf(a) != s.bodyOf(b));
      CHECK(s.isDetached(a));
    }
  }
}

TEST_CASE("Fragment - 欠片どうしの衝突で運動量が保たれ、すり抜けない") {
  FragmentSolver s;
  s.gravity = glm::vec3(0.0f);
  s.airDrag = 0.0f;
  const uint32_t a = s.addFragment(cube({0.0f, 0.0f, 0.0f}, 3), kR, kM), b = s.addFragment(cube({0.012f, 0.0f, 0.0f}, 3), kR, kM);
  const glm::vec3 ca(0.002f), cb(0.014f, 0.002f, 0.002f);
  // 道具で a を b に向けて押し出してから離す
  float x = -0.006f;
  for(int i = 0; i < 4000; i++) {
    x = std::min(x + 0.2f * 5e-5f, 0.0f);
    std::vector<FragmentSolver::Capsule> tool;
    if(i < 600) tool.push_back({{x, 0.002f, 0.002f}, {x, 0.002f, 0.002f}, 0.004f, {0.2f, 0.0f, 0.0f}});
    s.step(5e-5f, tool);
  }
  const glm::vec3 va = s.velocityAt(a, ca), vb = s.velocityAt(b, cb);
  CHECK(centerOf(s, a, ca).x < centerOf(s, b, cb).x - 0.005f);
  CHECK(vb.x > 0.01f);
  const float p = va.x + vb.x;
  for(int i = 0; i < 1000; i++) s.step(5e-5f, {});
  CHECK(s.velocityAt(a, ca).x + s.velocityAt(b, cb).x == doctest::Approx(p).epsilon(0.02));
}
