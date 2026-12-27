#pragma once

#include <cassert>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <glm/glm.hpp>
#include <glm/gtc/packing.hpp>
#include <memory>
#include <string>
#include <vector>

namespace nebula {

enum class ForceType : uint32_t {
  GRAVITY       = 0u,
  CONSTANT_WIND = 1u,
  TURBULENCE    = 2u,
  NOISE         = 3u,
  Z_CLAMP       = 4u, // 位置制約の実証例 (粒子のz座標を固定する)
  BUOYANCY      = 5u,
  SMOKE_TURBULENCE = 6u,
  WIND_DRAG        = 7u,
  SWIRL            = 8u,
  LIFT             = 9u,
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
  // DIR: 単位ベクトルを八面体エンコードで float 1 個分に (GLSL では vec3)。HALF2: 16bit float 2 個で float 1 個分 (GLSL では vec2)
  enum Kind { FLOAT, VEC3, UINT, DIR, HALF2 } kind;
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
  static void packDir(float* out, uint32_t off, const glm::vec3& dir) {
    const float l1 = std::abs(dir.x) + std::abs(dir.y) + std::abs(dir.z);
    const glm::vec3 n = l1 > 0.0f ? dir / l1 : glm::vec3(0.0f, 0.0f, 1.0f);
    glm::vec2 e(n.x, n.y);
    if(n.z < 0.0f) e = (1.0f - glm::abs(glm::vec2(n.y, n.x))) * glm::vec2(n.x >= 0.0f ? 1.0f : -1.0f, n.y >= 0.0f ? 1.0f : -1.0f);
    packUint(out, off, glm::packSnorm2x16(e));
  }
  static void packHalf2(float* out, uint32_t off, float a, float b) { packUint(out, off, glm::packHalf2x16(glm::vec2(a, b))); }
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
// up 方向の加速度 = alpha * T/(1+T/saturation) - beta * min(density, 4)。T は環境温度からの超過分。
// 温度場と密度場を持つ Engine (PyroEngine) でのみ効き、他の Engine では何もしない
// (force_common.glsl の forceHasThermal が false のまま)。
struct BuoyancyForce final : public Force {
  glm::vec3 up{0.0f, 0.0f, 1.0f}; // 浮く向き (重力の逆)
  float alpha      = 0.0335f;     // g / 環境の絶対温度 [m/s^2/K]
  float beta       = 0.3f;        // 密度 1 あたりの下向き加速度 [m/s^2]
  float saturation = 1200.0f;     // 浮力の飽和温度 [K]

  ForceType type() const override { return ForceType::BUOYANCY; }
  const char* glslFunctionSuffix() const override { return "buoyancy"; }

  std::vector<ForceVar> variables() const override { return {{"up", ForceVar::VEC3, 0}, {"alpha", ForceVar::FLOAT, 3}, {"beta", ForceVar::FLOAT, 4}, {"saturation", ForceVar::FLOAT, 5}}; }
  void packData(float* out) const override {
    packVec3(out, 0, up);
    packFloat(out, 3, alpha);
    packFloat(out, 4, beta);
    packFloat(out, 5, saturation);
  }
  std::string glslApplyVelocity() const override {
    return R"(
void forceApplyVelocity_buoyancy(inout vec3 v, vec3 forcePos, uint forceTypeFlag, float dt, vec3 up, float alpha, float beta, float saturation) {
    if (forceHasThermal) v += up * (dt * (alpha * forceTemperature / (1.0 + max(forceTemperature, 0.0) / saturation) - beta * min(forceDensity, 4.0)));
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

// ── 煙・炎向けの Force (温度・密度の場を持つ PyroEngine で効く。向き up / axis は自由な単位ベクトル) ──

// 事前計算した curl noise による乱流。煙・炎のある所にだけ作用し、模様は up の向きに流れる
struct SmokeTurbulenceForce final : public Force {
  float strength = 1.0f; // 加速度 [m/s^2]
  float scale    = 1.0f; // 渦の大きさ [m]
  float evolve   = 1.0f; // 時間変化の速さ
  float time     = 0.0f;
  glm::vec3 up{0.0f, 0.0f, 1.0f};

  ForceType type() const override { return ForceType::SMOKE_TURBULENCE; }
  const char* glslFunctionSuffix() const override { return "smokeTurbulence"; }
  std::vector<ForceVar> variables() const override { return {{"strength", ForceVar::FLOAT, 0}, {"scale", ForceVar::FLOAT, 1}, {"evolve", ForceVar::FLOAT, 2}, {"time", ForceVar::FLOAT, 3}, {"up", ForceVar::DIR, 4}}; }
  void packData(float* out) const override {
    packFloat(out, 0, strength);
    packFloat(out, 1, scale);
    packFloat(out, 2, evolve);
    packFloat(out, 3, time);
    packDir(out, 4, up);
  }
  void advanceTime(float dt) override { time += dt; }
  std::string glslApplyVelocity() const override {
    return R"(
// 周期境界の curl noise (NN = 32) の三線形補間
vec3 forceNoiseSample(vec3 p) {
    vec3 f = fract(p);
    uvec3 a = uvec3(ivec3(floor(p)) & 31), b = (a + 1u) & 31u;
    vec3 c[8];
    for (int k = 0; k < 8; k++) {
        uvec3 q = uvec3((k & 1) != 0 ? b.x : a.x, (k & 2) != 0 ? b.y : a.y, (k & 4) != 0 ? b.z : a.z);
        uint i = (q.x + 32u * (q.y + 32u * q.z)) * 4u;
        c[k] = uintBitsToFloat(uvec3(buffers[forceNoiseBuf].data[i], buffers[forceNoiseBuf].data[i + 1u], buffers[forceNoiseBuf].data[i + 2u]));
    }
    return mix(mix(mix(c[0], c[1], f.x), mix(c[2], c[3], f.x), f.y), mix(mix(c[4], c[5], f.x), mix(c[6], c[7], f.x), f.y), f.z);
}
void forceApplyVelocity_smokeTurbulence(inout vec3 v, vec3 forcePos, uint forceTypeFlag, float dt, float strength, float scale, float evolve, float time, vec3 up) {
    if (forceNoiseBuf == 0u || forceActivity <= 0.01) return;
    vec3 q = forcePos / scale * 4.0 - up * (time * evolve * 3.0);
    v += dt * strength * forceActivity * (forceNoiseSample(q) + 0.5 * forceNoiseSample(q * 2.17 + vec3(13.1, 7.7, time * evolve * 2.0)));
}
)";
  }
};

// 風速への緩和。shearHeight > 0 ならその高さで全風速になる。up 成分は vertical 倍だけ効く
struct WindDragForce final : public Force {
  glm::vec3 velocity{0.0f}; // [m/s]
  float rate        = 0.0f; // [1/s]
  float shearHeight = 0.0f; // [m] (0 で高さ依存なし)
  glm::vec3 up{0.0f, 0.0f, 1.0f};
  float vertical = 0.15f;

  ForceType type() const override { return ForceType::WIND_DRAG; }
  const char* glslFunctionSuffix() const override { return "windDrag"; }
  std::vector<ForceVar> variables() const override { return {{"wind", ForceVar::VEC3, 0}, {"rate", ForceVar::FLOAT, 3}, {"shearHeight", ForceVar::FLOAT, 4}, {"up", ForceVar::DIR, 5}, {"vertical", ForceVar::FLOAT, 6}}; }
  void packData(float* out) const override {
    packVec3(out, 0, velocity);
    packFloat(out, 3, rate);
    packFloat(out, 4, shearHeight);
    packDir(out, 5, up);
    packFloat(out, 6, vertical);
  }
  std::string glslApplyVelocity() const override {
    return R"(
void forceApplyVelocity_windDrag(inout vec3 v, vec3 forcePos, uint forceTypeFlag, float dt, vec3 wind, float rate, float shearHeight, vec3 up, float vertical) {
    float s = shearHeight > 0.0 ? clamp(dot(forcePos, up) / shearHeight, 0.25, 1.0) : 1.0;
    vec3 d = wind * s - v;
    d -= up * (dot(d, up) * (1.0 - vertical));
    v += d * (1.0 - exp(-rate * dt));
}
)";
  }
};

// 旋回 (火災旋風)。center を通る axis まわりの渦、下部の流入、軸上の上昇
struct SwirlForce final : public Force {
  glm::vec3 center{0.0f};
  glm::vec3 axis{0.0f, 0.0f, 1.0f};
  float speed   = 0.0f;  // 接線速度 [m/s]
  float radius  = 1.0f;  // コア半径 [m]
  float height  = 10.0f; // 軸方向の高さ [m]
  float inflow  = 0.0f;  // [m/s]
  float updraft = 0.0f;  // [m/s^2]
  float rate    = 4.0f;  // 緩和 [1/s]

  ForceType type() const override { return ForceType::SWIRL; }
  const char* glslFunctionSuffix() const override { return "swirl"; }
  std::vector<ForceVar> variables() const override { return {{"center", ForceVar::VEC3, 0}, {"axis", ForceVar::DIR, 3}, {"speedRadius", ForceVar::HALF2, 4}, {"heightInflow", ForceVar::HALF2, 5}, {"updraftRate", ForceVar::HALF2, 6}}; }
  void packData(float* out) const override {
    packVec3(out, 0, center);
    packDir(out, 3, axis);
    packHalf2(out, 4, speed, radius);
    packHalf2(out, 5, height, inflow);
    packHalf2(out, 6, updraft, rate);
  }
  std::string glslApplyVelocity() const override {
    return R"(
void forceApplyVelocity_swirl(inout vec3 v, vec3 forcePos, uint forceTypeFlag, float dt, vec3 center, vec3 axis, vec2 speedRadius, vec2 heightInflow, vec2 updraftRate) {
    vec3 rel = forcePos - center;
    float h = dot(rel, axis);
    vec3 d = rel - axis * h;
    float r = length(d), R = max(speedRadius.y, 1e-3);
    float hf = 1.0 - smoothstep(heightInflow.x * 0.7, heightInflow.x * 1.3, h);
    if (r >= R * 5.0 || r <= 1e-4 || hf <= 0.0) return;
    vec3 rad = d / r, tang = cross(rad, axis);
    float prof = r < R ? r / R : R / r;
    float a = (1.0 - exp(-updraftRate.y * dt)) * (1.0 - smoothstep(R * 3.0, R * 5.0, r)) * hf;
    float inflow = heightInflow.y * prof * (1.0 - smoothstep(0.0, heightInflow.x * 0.5, h));
    v += tang * ((speedRadius.x * prof - dot(v, tang)) * a) + rad * ((-inflow - dot(v, rad)) * a * 0.5);
    v += axis * (dt * updraftRate.x * hf * exp(-r * r / (R * R)));
}
)";
  }
};

// 煙のある所を height まで持ち上げる持続揚力 (大規模爆発の傘・粉塵柱の崩落対策)
struct LiftForce final : public Force {
  glm::vec3 up{0.0f, 0.0f, 1.0f};
  float accel  = 0.0f; // [m/s^2]
  float height = 0.0f; // [m]
  float maxVel = 2.0f; // [m/s]

  ForceType type() const override { return ForceType::LIFT; }
  const char* glslFunctionSuffix() const override { return "lift"; }
  std::vector<ForceVar> variables() const override { return {{"up", ForceVar::DIR, 0}, {"accel", ForceVar::FLOAT, 1}, {"height", ForceVar::FLOAT, 2}, {"maxVel", ForceVar::FLOAT, 3}}; }
  void packData(float* out) const override {
    packDir(out, 0, up);
    packFloat(out, 1, accel);
    packFloat(out, 2, height);
    packFloat(out, 3, maxVel);
  }
  std::string glslApplyVelocity() const override {
    return R"(
void forceApplyVelocity_lift(inout vec3 v, vec3 forcePos, uint forceTypeFlag, float dt, vec3 up, float accel, float height, float maxVel) {
    float vUp = dot(v, up);
    if (!forceHasThermal || forceDensity <= 0.01 || vUp >= maxVel) return;
    float u = smoothstep(height * 0.7, height, dot(forcePos, up));
    v += up * (min(vUp + accel * dt * forceDensity / (forceDensity + 0.15) * (1.0 - u), maxVel) - vUp);
}
)";
  }
};

} // namespace nebula
