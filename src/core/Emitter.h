#pragma once

#include <cmath>
#include <cstdint>
#include <glm/glm.hpp>
#include <memory>
#include <random>

namespace nebula {

// ── Emitter 形状種別 (PyroEngine が shaders/pyro/pyro_emit.comp の EMIT_SHAPE に渡す) ──
enum class EmitterShape : uint32_t {
  AABB    = 0u,
  SPHERE  = 1u,
  ELLIPSE = 2u,
  RING      = 3u,
  ELLIPSOID = 4u,
};

// ── Emitter 基底クラス ───────────────────────────────────────────────────
// MPM / Fluid(PBF) / FLIP(MPMEngine::flip_ratio 経由) / Pyro が共有する発生源
// の抽象。各エンジンが実際には使わないフィールドも一律で保持する
// (issue #12: 一部エンジンしか使わない情報でも統一して持たせる方針)。
struct Emitter {
  virtual ~Emitter() = default;

  // ── MPM / Fluid(PBF): 粒子を直接生成する際に使うフィールド ──────────
  glm::vec3 center{0.0f};
  glm::vec3 vel{0.0f};        // 放出粒子の初速(既定0)。emitAlongNormal=true時は速さ(|vel|)としても使う
  glm::vec3 center_vel{0.0f}; // エミッタ自体の移動速度 [m/s]
  int particles_per_step = 1024;
  uint32_t particleType  = 1u;   // MPM: material id / Fluid: 1=流体,4=煙,5=粉体
  float particleVolume   = 0.0f; // MPM放出粒子1個の体積(<=0ならcellSize^3にフォールバック、旧挙動)。放出形状体積/総放出数を指定しないと密度粒子数を増減しても質量が変わらず応力が異常化する(凝集挙動の原因)

  bool emitAlongNormal     = false; // trueで形状表面の外向き法線方向へ|vel|の速さで放出(sample_velocity)
  float velocityRandomness = 0.0f;  // >0で各粒子速度へ[-r,r]^3のランダム摂動を加える[m/s](既定0=無効)

  // ── 寿命(煙などが消える) ─────────────────────────────────────────────────
  float lifetime           = 0.0f; // 粒子寿命[s]。<=0で無限(死なない)。FluidEngineのlifetimeパスが減算し墓場送り
  float lifetimeRandomness = 0.0f; // >0で寿命へ[-r,r]sのランダム摂動(sample_lifetime、下限0.01s)

  // ── Pyro: グリッドセルへ連続注入する際に使うフィールド ──────────────
  glm::vec3 inflowVelocity{0.0f}; // 目標速度 [m/s]
  float velRate     = 0.0f;  // 速度を inflowVelocity + radialSpeed へ寄せる速さ [1/s] (0 で速度を変えない)
  float radialSpeed = 0.0f;  // 中心から外向きの速度 [m/s] (Ring は水平外向き)
  float densityRate = 0.0f;  // 密度の供給量 [1/s]
  float fuelRate    = 0.0f;  // 燃料の供給量 [1/s]
  float temperature = 0.0f;  // 目標温度 (環境からの超過 K)
  float expansion   = 0.0f;  // 発散源 [1/s] (爆風の膨張)
  bool setValue     = false; // true: densityRate / fuelRate / temperature を値そのものとして max で上書き (瞬間バースト)
  float noise       = 0.0f;  // 形状の凹凸 (0..1)
  float breakup     = 0.0f;  // 濃度の斑 (0..1)
  float noiseScale  = 1.0f;  // [m]
  float seed        = 0.0f;

  // ── 共通: 放出継続制御 ───────────────────────────────────────────────
  // 0=無限, -1=最初の1回(MPM/Fluid)/1フレーム(Pyro)のみ, >0=指定回数
  int step_count = -1;

  // MPM/Fluid が使用: 形状内に一様分布する1点を CPU でサンプリングする。
  virtual glm::vec3 sample(std::mt19937& rng) const = 0;
  // Pyro が使用: 形と寸法。寸法の意味は形ごと (AABB: 半辺長, SPHERE: x=半径, ELLIPSE: 半径xy と半高さ,
  // RING: 半径・管の半径・半高さ, ELLIPSOID: 半径)
  virtual EmitterShape shape() const = 0;
  virtual glm::vec3 extent() const   = 0;

  // pos における形状表面の外向き法線。既定は中心からの放射方向(球で厳密、他形状の近似)。
  virtual glm::vec3 surface_normal(const glm::vec3& pos) const {
    const glm::vec3 d = pos - center;
    const float len   = glm::length(d);
    return len > 1e-6f ? d / len : glm::vec3(0.0f, 0.0f, 1.0f);
  }

  // 放出粒子の初速をサンプルする(Fluid(PBF)/MPM の emit で使用)。
  glm::vec3 sample_velocity(const glm::vec3& pos, std::mt19937& rng) const {
    glm::vec3 v = emitAlongNormal ? surface_normal(pos) * glm::length(vel) : vel;
    if(velocityRandomness > 0.0f) {
      std::uniform_real_distribution<float> d(-velocityRandomness, velocityRandomness);
      v += glm::vec3(d(rng), d(rng), d(rng));
    }
    return v;
  }

  // 放出粒子の寿命[s]をサンプルする。lifetime<=0なら-1(無限)を返す。ランダム摂動後は下限0.01s。
  float sample_lifetime(std::mt19937& rng) const {
    if(lifetime <= 0.0f) return -1.0f;
    float l = lifetime;
    if(lifetimeRandomness > 0.0f) {
      std::uniform_real_distribution<float> d(-lifetimeRandomness, lifetimeRandomness);
      l += d(rng);
    }
    return l < 0.01f ? 0.01f : l;
  }
};

// ── AABBEmitter ──────────────────────────────────────────────────────────
struct AABBEmitter final : public Emitter {
  // sample(): 直方体の全辺長 (旧 AABBSource::size と同一単位)。
  // extent() は半辺長を返す。
  glm::vec3 size{1.0f};

  glm::vec3 sample(std::mt19937& rng) const override {
    glm::vec3 half = size * 0.5f;
    std::uniform_real_distribution<float> dx(-half.x, half.x);
    std::uniform_real_distribution<float> dy(-half.y, half.y);
    std::uniform_real_distribution<float> dz(-half.z, half.z);
    return center + glm::vec3(dx(rng), dy(rng), dz(rng));
  }

  // 最も近い面の外向き法線(pos を半辺長で正規化した優勢軸)。
  glm::vec3 surface_normal(const glm::vec3& pos) const override {
    const glm::vec3 half = glm::max(size * 0.5f, glm::vec3(1e-6f));
    const glm::vec3 d    = (pos - center) / half;
    const glm::vec3 a    = glm::abs(d);
    if(a.x >= a.y && a.x >= a.z) return glm::vec3(d.x >= 0.0f ? 1.0f : -1.0f, 0.0f, 0.0f);
    if(a.y >= a.z) return glm::vec3(0.0f, d.y >= 0.0f ? 1.0f : -1.0f, 0.0f);
    return glm::vec3(0.0f, 0.0f, d.z >= 0.0f ? 1.0f : -1.0f);
  }

  EmitterShape shape() const override { return EmitterShape::AABB; }
  glm::vec3 extent() const override { return size * 0.5f; }

  static std::shared_ptr<AABBEmitter> FromAABB(const glm::vec3& min, const glm::vec3& max, const glm::vec3& vel, int particles_per_step) {
    auto e                = std::make_shared<AABBEmitter>();
    e->center             = (min + max) * 0.5f;
    e->size               = max - min;
    e->vel                = vel;
    e->particles_per_step = particles_per_step;
    return e;
  }
};

// ── SphereEmitter ────────────────────────────────────────────────────────
struct SphereEmitter final : public Emitter {
  float radius = 1.0f;

  glm::vec3 sample(std::mt19937& rng) const override {
    std::uniform_real_distribution<float> dr(0.0f, 1.0f);
    std::uniform_real_distribution<float> dtheta(0.0f, 3.14159265f);
    std::uniform_real_distribution<float> dphi(0.0f, 6.28318530f);
    float r     = radius * std::cbrt(dr(rng));
    float theta = dtheta(rng);
    float phi   = dphi(rng);
    return center + glm::vec3(r * std::sin(theta) * std::cos(phi), r * std::sin(theta) * std::sin(phi), r * std::cos(theta));
  }

  EmitterShape shape() const override { return EmitterShape::SPHERE; }
  glm::vec3 extent() const override { return glm::vec3(radius); }

  static std::shared_ptr<SphereEmitter> FromSphere(const glm::vec3& center, float radius, const glm::vec3& vel, int particles_per_step) {
    auto e                = std::make_shared<SphereEmitter>();
    e->center             = center;
    e->radius             = radius;
    e->vel                = vel;
    e->particles_per_step = particles_per_step;
    return e;
  }
};

// ── EllipseEmitter ───────────────────────────────────────────────────────
// 水平面 (XY, Z-up) の楕円。sample() (Fluid 用) は center.z の高さの平たい楕円から粒子を撒き、
// extent() (Pyro 用) は同じ楕円に Z 方向の半高さ halfHeightZ を持たせた楕円柱としてセルへ注入する。
struct EllipseEmitter final : public Emitter {
  float semiA       = 1.0f; // X 方向の半径 [m]
  float semiB       = 1.0f; // Y 方向の半径 [m]
  float halfHeightZ = 0.0f; // Pyro 専用: Z 方向の半高さ [m] (sample() では無視)

  glm::vec3 sample(std::mt19937& rng) const override {
    // rejection sampling: バウンディングボックス内の一様乱数を楕円内に制限
    std::uniform_real_distribution<float> dx(-semiA, semiA);
    std::uniform_real_distribution<float> dy(-semiB, semiB);
    float ex, ey;
    do {
      ex = dx(rng);
      ey = dy(rng);
    } while((ex * ex) / (semiA * semiA) + (ey * ey) / (semiB * semiB) > 1.0f);
    return glm::vec3(center.x + ex, center.y + ey, center.z); // Z は center.z 固定
  }

  EmitterShape shape() const override { return EmitterShape::ELLIPSE; }
  glm::vec3 extent() const override { return {semiA, semiB, halfHeightZ}; }
};

// ── EllipsoidEmitter ─────────────────────────────────────────────────────
struct EllipsoidEmitter final : public Emitter {
  glm::vec3 radii{1.0f};

  glm::vec3 sample(std::mt19937& rng) const override {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    glm::vec3 p;
    do p = glm::vec3(u(rng), u(rng), u(rng));
    while(glm::dot(p, p) > 1.0f);
    return center + p * radii;
  }

  EmitterShape shape() const override { return EmitterShape::ELLIPSOID; }
  glm::vec3 extent() const override { return radii; }
};

// ── RingEmitter ──────────────────────────────────────────────────────────
// 水平面の輪 (軸は Z)。断面は 水平方向 tubeRadius、鉛直方向 halfHeight の楕円。
struct RingEmitter final : public Emitter {
  float radius     = 1.0f;
  float tubeRadius = 0.2f;
  float halfHeight = 0.2f;

  glm::vec3 sample(std::mt19937& rng) const override {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f), a(0.0f, 6.28318530f);
    float x, z;
    do x = u(rng), z = u(rng);
    while(x * x + z * z > 1.0f);
    const float phi = a(rng), r = radius + x * tubeRadius;
    return center + glm::vec3(r * std::cos(phi), r * std::sin(phi), z * halfHeight);
  }

  EmitterShape shape() const override { return EmitterShape::RING; }
  glm::vec3 extent() const override { return {radius, tubeRadius, halfHeight}; }
};

} // namespace nebula
