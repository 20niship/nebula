#pragma once

#include <cassert>
#include <cstdint>
#include <cstring>
#include <glm/glm.hpp>
#include <memory>
#include <string>
#include <vector>

enum class ForceType : uint32_t {
  GRAVITY       = 0u,
  CONSTANT_WIND = 1u,
  TURBULENCE    = 2u,
  NOISE         = 3u,
  Z_CLAMP       = 4u, // 位置制約の実証例 (粒子のz座標を固定する)
  BUOYANCY      = 5u,
};

// GPU 転送用 packed struct (32 bytes = 8 words)。
struct ForceGPU {
  uint16_t type;
  uint16_t affectMask;
  float data[7];
};
static_assert(sizeof(ForceGPU) == 32, "ForceGPU must be 32 bytes");

inline uint32_t ForceAffectTypeFlag(uint32_t typeFlag) { return 1u << typeFlag; }

// Force固有データの変数記述 (GLSL関数の引数リスト自動生成に使う)
struct ForceVar {
  const char* name;
  enum Kind { FLOAT, VEC3, UINT } kind;
  uint32_t offset; // ForceGPU::data[] 内オフセット (float単位)
};

// ── Force 基底クラス ─────────────────────────────────────────────────────────
// 各派生クラスは「GLSL関数本体(テンプレ)を返す関数」と「変数一覧を返す関数」を持ち、動的にGLSLソースを生成
struct Force {
  virtual ~Force() = default;

  virtual ForceType type() const                 = 0;
  virtual const char* glslFunctionSuffix() const = 0;
  virtual std::vector<ForceVar> variables() const { return {}; }

  virtual void packData(float* out) const {}

  // 速度に力を適用するGLSL関数本体 (グローバルスコープ、void main() より前に
  // 挿入される)。本体内では v(inout vec3), forcePos(vec3), forceTypeFlag(uint),
  // dt(float) および variables() で宣言した名前の引数を参照できる。
  // 既定は空文字列 = このForceは速度を変更しない。
  virtual std::string glslApplyVelocity() const { return ""; }

  // 位置制約を適用するGLSL関数本体 (predP計算後、FORCE_AUTOGEN_POST マーカーで呼ばれる)
  virtual std::string glslApplyConstraint() const { return ""; }

  // Turbulence/Noise等の時間発展を持つForceが seed 等を進める。
  virtual void advanceTime(float dt) {}

  uint32_t affectMask = 0u; // 0=全typeFlag対象

  // ForceGPUへの変換
  ForceGPU pack() const {
    ForceGPU g{};
    g.type       = uint16_t(type());
    g.affectMask = uint16_t(affectMask);
    packData(g.data);
    return g;
  }

protected:
  // ForceGPU::data[] は7要素ちょうど(スラック無し)なので範囲外書き込みを assert で検出する。
  static void packFloat(float* out, uint32_t off, float v) {
    assert(off < 7 && "ForceGPU::data[] overflow");
    out[off] = v;
  }
  static void packVec3(float* out, uint32_t off, const glm::vec3& v) {
    assert(off + 2 < 7 && "ForceGPU::data[] overflow");
    out[off]     = v.x;
    out[off + 1] = v.y;
    out[off + 2] = v.z;
  }
  // uint はビットパターンをそのまま書き込む (GLSL側 FORCE_DATA_UINT は
  // uintBitsToFloat変換をしないため、単純代入すると値が壊れる)。
  static void packUint(float* out, uint32_t off, uint32_t v) {
    assert(off < 7 && "ForceGPU::data[] overflow");
    std::memcpy(&out[off], &v, sizeof(uint32_t));
  }
};

// ── GravityForce: 任意方向・強さの重力 (加速度ベクトル = direction * strength) ──
// 座標系は Z-up なので通常の重力は FromAcceleration({0, 0, -9.8f})。向きは自由で、
// affectMask で対象を絞れば上向きの加速度 (煙の上昇など) にも使える。
struct GravityForce final : public Force {
  glm::vec3 direction{0.0f, 0.0f, -1.0f};
  float strength = 9.8f;

  ForceType type() const override { return ForceType::GRAVITY; }
  const char* glslFunctionSuffix() const override { return "gravity"; }

  std::vector<ForceVar> variables() const override { return {{"dir", ForceVar::VEC3, 0}, {"strength", ForceVar::FLOAT, 3}}; }
  void packData(float* out) const override {
    packVec3(out, 0, direction);
    packFloat(out, 3, strength);
  }
  std::string glslApplyVelocity() const override {
    return R"(
void forceApplyVelocity_gravity(inout vec3 v, vec3 forcePos, uint forceTypeFlag, float dt, vec3 dir, float strength) {
    v += dir * strength * dt;
}
)";
  }

  static std::shared_ptr<GravityForce> FromDirection(const glm::vec3& dir, float magnitude) {
    auto f       = std::make_shared<GravityForce>();
    f->direction = dir;
    f->strength  = magnitude;
    return f;
  }

  // 加速度 [m/s^2] をベクトルで直接指定する
  void setAcceleration(const glm::vec3& a) {
    direction = a;
    strength  = 1.0f;
  }
  glm::vec3 acceleration() const { return direction * strength; }
  static std::shared_ptr<GravityForce> FromAcceleration(const glm::vec3& a) {
    auto f = std::make_shared<GravityForce>();
    f->setAcceleration(a);
    return f;
  }
};

// ── BuoyancyForce: 温度と密度による浮力 (Boussinesq 近似) ────────────────────
// up 方向の加速度 = alpha * (T - ambient) - beta * density。
// 温度場と密度場を持つ Engine (PyroEngine) でのみ効き、他の Engine では何もしない
// (force_common.glsl の forceHasThermal が false のまま)。
struct BuoyancyForce final : public Force {
  glm::vec3 up{0.0f, 0.0f, 1.0f}; // 浮く向き (重力の逆)
  float alpha   = 1.2f;           // 温度浮力係数
  float beta    = 0.4f;           // 密度による重さの係数
  float ambient = 0.0f;           // 環境温度

  ForceType type() const override { return ForceType::BUOYANCY; }
  const char* glslFunctionSuffix() const override { return "buoyancy"; }

  std::vector<ForceVar> variables() const override { return {{"up", ForceVar::VEC3, 0}, {"alpha", ForceVar::FLOAT, 3}, {"beta", ForceVar::FLOAT, 4}, {"ambient", ForceVar::FLOAT, 5}}; }
  void packData(float* out) const override {
    packVec3(out, 0, up);
    packFloat(out, 3, alpha);
    packFloat(out, 4, beta);
    packFloat(out, 5, ambient);
  }
  std::string glslApplyVelocity() const override {
    return R"(
void forceApplyVelocity_buoyancy(inout vec3 v, vec3 forcePos, uint forceTypeFlag, float dt, vec3 up, float alpha, float beta, float ambient) {
    if (forceHasThermal) v += up * (dt * (alpha * (forceTemperature - ambient) - beta * forceDensity));
}
)";
  }
};

// ── ConstantWindForce: 任意方向・強さの定常風 ────────────────────────────────
struct ConstantWindForce final : public Force {
  glm::vec3 direction{1.0f, 0.0f, 0.0f};
  float strength = 1.0f;

  ForceType type() const override { return ForceType::CONSTANT_WIND; }
  const char* glslFunctionSuffix() const override { return "wind"; }

  std::vector<ForceVar> variables() const override { return {{"dir", ForceVar::VEC3, 0}, {"strength", ForceVar::FLOAT, 3}}; }
  void packData(float* out) const override {
    packVec3(out, 0, direction);
    packFloat(out, 3, strength);
  }
  std::string glslApplyVelocity() const override {
    return R"(
void forceApplyVelocity_wind(inout vec3 v, vec3 forcePos, uint forceTypeFlag, float dt, vec3 dir, float strength) {
    v += dir * strength * dt;
}
)";
  }

  static std::shared_ptr<ConstantWindForce> FromDirection(const glm::vec3& dir, float magnitude) {
    auto f       = std::make_shared<ConstantWindForce>();
    f->direction = dir;
    f->strength  = magnitude;
    return f;
  }
};

// ── TurbulenceForce: curl-noise による非圧縮的な乱流風 ──────────────────────
struct TurbulenceForce final : public Force {
  float strength   = 1.0f; // 加速度スケール [m/s^2]
  float frequency  = 0.5f; // 空間周波数 [1/m]
  uint32_t octaves = 3u;
  float seed       = 0.0f;
  float speed      = 0.3f; // 時間発展速度 [1/s]

  ForceType type() const override { return ForceType::TURBULENCE; }
  const char* glslFunctionSuffix() const override { return "turbulence"; }

  std::vector<ForceVar> variables() const override {
    return {
      {"strength", ForceVar::FLOAT, 0},
      {"frequency", ForceVar::FLOAT, 1},
      {"octaves", ForceVar::UINT, 2},
      {"seed", ForceVar::FLOAT, 3},
    };
  }
  void packData(float* out) const override {
    packFloat(out, 0, strength);
    packFloat(out, 1, frequency);
    packUint(out, 2, octaves);
    packFloat(out, 3, seed);
  }
  std::string glslApplyVelocity() const override {
    return R"(
void forceApplyVelocity_turbulence(inout vec3 v, vec3 forcePos, uint forceTypeFlag, float dt, float strength, float frequency, uint octaves, float seed) {
    vec3 curl = forceCurlNoise3D(forcePos * frequency + seed, octaves);
    v += curl * strength * dt;
}
)";
  }
  void advanceTime(float dt) override { seed += speed * dt; }
};

// ── NoiseForce: fBm スカラーノイズによる一方向の揺らぎ ───────────────────────
struct NoiseForce final : public Force {
  glm::vec3 direction{0.0f, 0.0f, 1.0f}; // ノイズを乗せる方向 (正規化推奨)
  float strength   = 1.0f;
  float frequency  = 1.0f;
  uint32_t octaves = 1u;
  float seed       = 0.0f;
  float speed      = 0.0f;

  ForceType type() const override { return ForceType::NOISE; }
  const char* glslFunctionSuffix() const override { return "noise"; }

  std::vector<ForceVar> variables() const override {
    return {
      {"dir", ForceVar::VEC3, 0}, {"strength", ForceVar::FLOAT, 3}, {"frequency", ForceVar::FLOAT, 4}, {"octaves", ForceVar::UINT, 5}, {"seed", ForceVar::FLOAT, 6},
    };
  }
  void packData(float* out) const override {
    packVec3(out, 0, direction);
    packFloat(out, 3, strength);
    packFloat(out, 4, frequency);
    packUint(out, 5, octaves);
    packFloat(out, 6, seed);
  }
  std::string glslApplyVelocity() const override {
    return R"(
void forceApplyVelocity_noise(inout vec3 v, vec3 forcePos, uint forceTypeFlag, float dt, vec3 dir, float strength, float frequency, uint octaves, float seed) {
    float n = forceFbmNoise3D(forcePos * frequency + seed, octaves);
    v += dir * (n * strength * dt);
}
)";
  }
  void advanceTime(float dt) override { seed += speed * dt; }
};

// ── ZClampForce: 粒子のz座標を指定値に固定する位置制約 ──────────────────────
struct ZClampForce final : public Force {
  float zValue = 0.0f;

  ForceType type() const override { return ForceType::Z_CLAMP; }
  const char* glslFunctionSuffix() const override { return "zClamp"; }

  std::vector<ForceVar> variables() const override { return {{"zValue", ForceVar::FLOAT, 0}}; }
  void packData(float* out) const override { packFloat(out, 0, zValue); }

  std::string glslApplyConstraint() const override {
    return R"(
void forceApplyConstraint_zClamp(inout vec4 predP, vec4 p, vec3 v, vec3 forcePos, uint forceTypeFlag, float dt, float zValue) {
    predP.z = zValue;
}
)";
  }

  static std::shared_ptr<ZClampForce> At(float z) {
    auto f    = std::make_shared<ZClampForce>();
    f->zValue = z;
    return f;
  }
};
