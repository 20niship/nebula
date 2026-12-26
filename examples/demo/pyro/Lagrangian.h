#pragma once
/**
 * demo_pyro の Lagrange 要素 (shot に該当キーがあるときだけ動く)。
 *   parcels : 液滴・土砂の塊。重力 + 二次抗力 (周囲の気流に対する) + 乱流分散。密度格子にスプラットして書き出す
 *   bodies  : 剛体の破片 (直方体)。爆風の力積 + 気流の抗力 + 地面・固定障害物との衝突 (力積法)
 *   cloth   : XPBD の布。爆圧 + 三角形ごとの空気力 + ひずみによる破断
 * 出力: parcels<i>_%04d.pyv (1 チャンネル), bodies_%04d.bin, cloth_%04d.bin
 */
#include "Json.h"

#include <glm/glm.hpp>
#include <glm/gtc/packing.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace lag {

inline glm::vec3 v3(const Json& j, glm::vec3 def = glm::vec3(0.0f)) {
  if(j.type == Json::Number) return glm::vec3(float(j.num));
  if(j.type != Json::Array || j.arr.size() != 3) return def;
  return {float(j.arr[0].num), float(j.arr[1].num), float(j.arr[2].num)};
}
inline glm::vec2 v2(const Json& j, glm::vec2 def) {
  if(j.type == Json::Number) return glm::vec2(float(j.num));
  if(j.type != Json::Array || j.arr.size() != 2) return def;
  return {float(j.arr[0].num), float(j.arr[1].num)};
}

/// 塊 (grain 個) を空いたスレッドから順に取る。f(begin, end, thread)。小さい仕事は呼び出し元で処理する
inline void parallelFor(uint32_t n, const std::function<void(uint32_t, uint32_t, uint32_t)>& f, uint32_t grain = 4096) {
  const uint32_t nt = std::min(std::max(1u, std::thread::hardware_concurrency()), (n + grain - 1) / grain);
  if(nt <= 1) {
    if(n) f(0, n, 0);
    return;
  }
  std::atomic<uint32_t> next{0};
  std::vector<std::thread> th;
  auto run = [&](uint32_t ti) {
    for(uint32_t a = next.fetch_add(grain); a < n; a = next.fetch_add(grain)) f(a, std::min(n, a + grain), ti);
  };
  for(uint32_t i = 1; i < nt; i++) th.emplace_back(run, i);
  run(0);
  for(auto& t : th) t.join();
}

#if defined(__x86_64__)
__attribute__((target("avx,f16c"))) inline void packHalfF16C(const float* src, uint16_t* dst, size_t n) {
  for(size_t i = 0; i + 8 <= n; i += 8) _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
}
#endif
/// n は 8 の倍数
inline void packHalf(const float* src, uint16_t* dst, size_t n) {
#if defined(__x86_64__)
  static const bool f16c = __builtin_cpu_supports("avx") && __builtin_cpu_supports("f16c");
  if(f16c) return packHalfF16C(src, dst, n);
#endif
  for(size_t i = 0; i < n; i++) dst[i] = glm::packHalf1x16(src[i]);
}

/// 誤差 0.1% の sin (乱流の揺らぎ用。液滴 1 個につき毎ステップ 18 回呼ぶ)
inline float fsin(float x) {
  x -= 6.2831853f * std::floor(x * 0.15915494f + 0.5f);
  const float y = 1.2732395f * x - 0.40528473f * x * std::abs(x);
  return 0.225f * (y * std::abs(y) - y) + y;
}
inline float fcos(float x) { return fsin(x + 1.5707963f); }

using Air = std::function<glm::vec3(const glm::vec3&)>;

struct Rng {
  std::mt19937 g;
  std::uniform_real_distribution<float> U{0.0f, 1.0f};
  std::normal_distribution<float> N{0.0f, 1.0f};
  float u(float a = 0.0f, float b = 1.0f) { return a + (b - a) * U(g); }
  float n() { return N(g); }
  glm::vec3 ball() {
    glm::vec3 d;
    do d = glm::vec3(u(-1, 1), u(-1, 1), u(-1, 1));
    while(glm::dot(d, d) > 1.0f || glm::dot(d, d) < 1e-4f);
    return d;
  }
};

/// 発散ゼロの ABC 流 3 オクターブ。液滴・土砂の塊がまとまって揺らぐ (乱流分散)
inline glm::vec3 abcFlow(glm::vec3 p, float t) {
  glm::vec3 v(0.0f);
  float f = 1.0f, a = 1.0f;
  for(int o = 0; o < 3; o++) {
    const glm::vec3 q = p * f + glm::vec3(1.7f, 9.2f, 4.1f) * float(o) + t * 0.6f * f;
    v += a * glm::vec3(fsin(q.z) + fcos(q.y), fsin(q.x) + fcos(q.z), fsin(q.y) + fcos(q.x));
    f *= 2.13f, a *= 0.6f;
  }
  return v * 0.4f;
}

// ── 液滴・土砂 ─────────────────────────────────────────────
struct Parcel {
  glm::vec3 pos, vel;
  float k;      // 二次抗力係数 [1/m] (終端速度 = sqrt(g/k))
  float weight; // スプラット量
  float born, life;
};

struct ParcelSystem {
  struct Group {
    std::vector<Parcel> p;
    float turb = 0.0f, turbScale = 10.0f, fade = 0.3f, grow = 0.0f;
    glm::vec3 gravity{0.0f, 0.0f, -9.81f}; // 重力加速度 [m/s^2]
    std::vector<Json> emitters;
    std::vector<uint8_t> done;
  };
  std::vector<Group> groups;
  glm::uvec3 n{0};
  float cell = 1.0f;
  Rng rng;

  bool empty() const { return groups.empty(); }

  void init(const Json& shot, glm::vec3 domain) {
    for(const Json& g : shot["parcels"].arr) {
      Group G;
      G.turb      = float(g.number("turbulence", 0));
      G.turbScale = float(g.number("turb_scale", 10));
      // "gravity": 数値なら下向きの大きさ (負なら上昇)、[x,y,z] なら加速度ベクトル
      const Json& grav = g["gravity"];
      if(grav.type == Json::Array && grav.arr.size() == 3)
        G.gravity = {float(grav.arr[0].num), float(grav.arr[1].num), float(grav.arr[2].num)};
      else
        G.gravity = {0.0f, 0.0f, -float(g.number("gravity", 9.81))};
      G.fade      = float(g.number("fade", 0.3));
      G.emitters  = g["emitters"].arr;
      G.done.assign(G.emitters.size(), 0);
      groups.push_back(std::move(G));
    }
    if(groups.empty()) return;
    const float res = float(shot.number("parcel_res", shot.number("res", 160)));
    cell            = std::max({domain.x, domain.y, domain.z}) / res;
    n               = glm::uvec3(glm::ceil(domain / cell / 8.0f - 1e-3f)) * 8u;
    rng.g.seed(uint32_t(shot.number("seed", 7)) + 101u);
  }

  void spawn(Group& G, const Json& e, float t) {
    const uint32_t count = uint32_t(e.number("count", 10000));
    const std::string ty = e.text("type", "jet");
    const glm::vec3 o    = v3(e["origin"]);
    const glm::vec3 os   = v3(e["origin_size"], glm::vec3(1.0f));
    const glm::vec2 sp   = v2(e["speed"], {10, 20});
    const glm::vec2 life = v2(e["life"], {5, 8});
    const float drag     = float(e.number("drag", 0.01));
    const float weight   = float(e.number("weight", 1.0));
    const float duration = float(e.number("duration", 0.0));
    const uint32_t jets  = std::max(1u, uint32_t(e.number("jets", 64)));
    const float jitter   = float(e.number("jitter", 0.15));  // 噴流ごとの速さのばらつき
    const float thick    = float(e.number("thickness", 0.04)); // 噴流の中の向きのばらつき
    const float along    = float(e.number("along", 0.6));    // 噴流内の速度差 (根元まで詰まった柱になる)
    const float alongPow = float(e.number("along_pow", 1.5));
    struct Jet {
      glm::vec3 pos, dir;
      float speed, delay;
    };
    std::vector<Jet> J(jets);
    for(auto& j : J) {
      if(ty == "dome") { // 水面の飛沫ドーム: 打ち上げ速度が爆心からの距離で下がる (スポール速度)
        const float R = os.x, r = R * std::pow(rng.u(), float(e.number("radial_pow", 0.7))), a = rng.u(0, 6.2831853f);
        // profile_pow > 1: 爆心付近の打ち上げ速度の差を小さくして、頂を丸くする
        const float fr = std::pow(std::max(0.0f, 1.0f - std::pow(r / R, float(e.number("profile_pow", 1.0)))), float(e.number("falloff", 1.3)));
        float vz       = (sp.x + (sp.y - sp.x) * fr) * std::exp(jitter * rng.n());
        const float vr = float(e.number("radial_speed", 0)) * (r / R);
        const glm::vec3 radial(std::cos(a), std::sin(a), 0.0f);
        // lump > 0: 爆心まわりの lump_size [m] の塊ごとに打ち上げ速度を揃えてずらし、輪郭に大きな凹凸を作る
        if(const float lump = float(e.number("lump", 0)); lump > 0.0f) {
          const glm::vec3 q = radial * r / float(e.number("lump_size", 50.0));
          vz *= std::max(0.2f, 1.0f + lump * fsin(q.x * 2.3f + 1.7f * fsin(q.y * 1.1f)) * fsin(q.y * 2.9f + 0.8f + 1.3f * fsin(q.x * 0.9f)));
        }
        const glm::vec3 vel = radial * vr + glm::vec3(0.0f, 0.0f, vz);
        j.speed             = glm::length(vel);
        j.dir               = vel / std::max(j.speed, 1e-3f);
        j.pos               = o + radial * r;
      } else if(ty == "ring") { // 地表を放射状に広がるダストサージ
        const float a = rng.u(0, 6.2831853f), up = std::abs(rng.n()) * float(e.number("up", 0.12));
        j.dir   = glm::normalize(glm::vec3(std::cos(a), std::sin(a), up));
        j.pos   = o + glm::vec3(std::cos(a), std::sin(a), 0) * os.x + glm::vec3(0, 0, rng.u(0, os.z));
        j.speed = rng.u(sp.x, sp.y) * std::exp(jitter * rng.n());
      } else {
        const glm::vec3 d = glm::normalize(v3(e["dir"], {0, 0, 1}));
        j.dir             = glm::normalize(d + rng.ball() * float(e.number("spread", 0.3)));
        j.pos             = o + rng.ball() * os;
        j.speed           = rng.u(sp.x, sp.y) * std::exp(jitter * rng.n());
      }
      j.delay = duration * rng.u();
    }
    // 噴流を位置の順に並べる (液滴はこの順に詰めるので、メモリ上で近いものが格子でも近くなりスプラットが速い)
    const float band = std::max(cell * 8.0f, 1.0f);
    std::sort(J.begin(), J.end(), [band](const Jet& a, const Jet& b) {
      const float ca = std::floor(a.pos.x / band), cb = std::floor(b.pos.x / band);
      return ca != cb ? ca < cb : a.pos.y < b.pos.y;
    });
    const size_t first = G.p.size();
    G.p.resize(first + count);
    for(uint32_t i = 0; i < count; i++) {
      const Jet& j    = J[i % jets];
      const float u   = std::pow(rng.u(), alongPow); // 0 = 先端
      const float spd = j.speed * (1.0f - along * u);
      Parcel p;
      p.vel    = glm::normalize(j.dir + rng.ball() * thick) * spd;
      p.pos    = j.pos + rng.ball() * float(e.number("blob", 0.5));
      p.pos.z  = std::max(p.pos.z, 0.0f);
      p.k      = drag * std::exp(0.35f * rng.n());
      p.weight = weight;
      p.born   = t + j.delay;
      p.life   = rng.u(life.x, life.y);
      G.p[first + i / jets + size_t(i % jets) * (count / jets) + std::min(i % jets, count % jets)] = p;
    }
  }

  void step(float t, float h, const Air& air) {
    for(Group& G : groups) {
      for(size_t i = 0; i < G.emitters.size(); i++)
        if(!G.done[i] && t + h > float(G.emitters[i].number("t", 0))) spawn(G, G.emitters[i], float(G.emitters[i].number("t", 0))), G.done[i] = 1;
      parallelFor(uint32_t(G.p.size()), [&](uint32_t a, uint32_t b, uint32_t) {
        for(uint32_t i = a; i < b; i++) {
          Parcel& p       = G.p[i];
          const float age = t - p.born;
          if(age < 0.0f || age > p.life) continue;
          glm::vec3 u = air ? air(p.pos) : glm::vec3(0.0f);
          if(G.turb > 0.0f) u += abcFlow(p.pos / G.turbScale, t * 2.0f / std::max(G.turbScale, 1.0f)) * G.turb * std::min(1.0f, age * 2.0f);
          glm::vec3 rel = p.vel - u;
          rel /= 1.0f + p.k * glm::length(rel) * h; // 二次抗力 (陰的)
          p.vel = u + rel;
          p.vel += G.gravity * h;
          p.pos += p.vel * h;
          if(p.pos.z < 0.0f) p.pos.z = 0.0f, p.vel = glm::vec3(p.vel.x * 0.9f, p.vel.y * 0.9f, 0.0f); // 着水・着地したものは表面を広がる
        }
      });
    }
  }

  /// スレッドごとの疎な 8^3 タイル (毎フレーム使い回す)
  struct Splat {
    std::vector<int32_t> slot; // タイル番号 → vals の位置 (-1 = 未使用)
    std::vector<uint32_t> used;
    std::vector<float> vals;
    float* tile(uint32_t ti) {
      int32_t& s = slot[ti];
      if(s < 0) {
        s = int32_t(used.size());
        used.push_back(ti);
        if(vals.size() < used.size() * 512) vals.resize(used.size() * 512);
        std::fill_n(vals.begin() + size_t(s) * 512, 512, 0.0f);
      }
      return vals.data() + size_t(s) * 512;
    }
  };
  mutable std::vector<Splat> splats;

  /// 密度格子に三重線形でスプラットし、疎な 8^3 タイルで書き出す
  void write(const std::string& out, int frame, float t) const {
    const glm::uvec3 nt  = n / 8u;
    const uint32_t ntile = nt.x * nt.y * nt.z;
    splats.resize(std::max(1u, std::thread::hardware_concurrency()));
    for(size_t gi = 0; gi < groups.size(); gi++) {
      const Group& G = groups[gi];
      for(Splat& S : splats) S.slot.assign(ntile, -1), S.used.clear();
      parallelFor(
        uint32_t(G.p.size()),
        [&](uint32_t a, uint32_t b, uint32_t ti) {
          Splat& S = splats[ti];
          for(uint32_t i = a; i < b; i++) {
            const Parcel& p = G.p[i];
            const float age = t - p.born;
            if(age < 0.0f || age > p.life) continue;
            const float fade   = std::min(1.0f, (p.life - age) / std::max(1e-3f, G.fade * p.life)) * p.weight;
            const glm::vec3 q  = p.pos / cell - 0.5f;
            const glm::ivec3 c = glm::ivec3(glm::floor(q));
            if(c.x < 0 || c.y < 0 || c.x + 1 >= int(n.x) || c.y + 1 >= int(n.y) || c.z + 1 >= int(n.z)) continue;
            const glm::vec3 f = q - glm::vec3(c);
            auto put          = [&](int x, int y, int z, float w) { S.tile(uint32_t(x >> 3) + nt.x * (uint32_t(y >> 3) + nt.y * uint32_t(z >> 3)))[(x & 7) + 8 * ((y & 7) + 8 * (z & 7))] += w * fade; };
            if((c.x & 7) != 7 && (c.y & 7) != 7 && (c.z & 7) != 7 && c.z >= 0) { // 8 近傍が同じタイル
              float* d = S.tile(uint32_t(c.x >> 3) + nt.x * (uint32_t(c.y >> 3) + nt.y * uint32_t(c.z >> 3))) + (c.x & 7) + 8 * ((c.y & 7) + 8 * (c.z & 7));
              const float a0 = (1 - f.y) * (1 - f.z) * fade, a1 = f.y * (1 - f.z) * fade, a2 = (1 - f.y) * f.z * fade, a3 = f.y * f.z * fade, x0 = 1 - f.x;
              d[0] += x0 * a0, d[1] += f.x * a0, d[8] += x0 * a1, d[9] += f.x * a1, d[64] += x0 * a2, d[65] += f.x * a2, d[72] += x0 * a3, d[73] += f.x * a3;
              continue;
            }
            for(int k = 0; k < 8; k++)
              put(c.x + (k & 1), c.y + ((k >> 1) & 1), std::max(0, c.z + (k >> 2)), (k & 1 ? f.x : 1 - f.x) * ((k >> 1) & 1 ? f.y : 1 - f.y) * (k >> 2 ? f.z : 1 - f.z));
          }
        },
        16384);
      std::vector<uint32_t> cand;
      std::vector<uint8_t> seen(ntile, 0);
      for(const Splat& S : splats)
        for(uint32_t ti : S.used) seen[ti] = 1;
      for(uint32_t ti = 0; ti < ntile; ti++)
        if(seen[ti]) cand.push_back(ti);
      std::vector<uint16_t> half(cand.size() * 512);
      std::vector<uint8_t> active(cand.size(), 0);
      parallelFor(
        uint32_t(cand.size()),
        [&](uint32_t a, uint32_t b, uint32_t) {
          for(uint32_t k = a; k < b; k++) {
            float vals[512] = {};
            for(const Splat& S : splats) {
              const int32_t sl = S.slot[cand[k]];
              if(sl < 0) continue;
              const float* src = S.vals.data() + size_t(sl) * 512;
              for(int i = 0; i < 512; i++) vals[i] += src[i];
            }
            float mx = 0.0f;
            for(float& v : vals) mx = std::max(mx, v), v = std::min(v, 6e4f);
            if(mx <= 2e-3f) continue;
            active[k] = 1;
            packHalf(vals, half.data() + size_t(k) * 512, 512);
          }
        },
        64);
      std::vector<uint32_t> tiles;
      for(size_t k = 0; k < cand.size(); k++)
        if(active[k]) {
          if(tiles.size() != k) std::copy_n(half.begin() + k * 512, 512, half.begin() + tiles.size() * 512);
          tiles.push_back(cand[k]);
        }
      char fn[512];
      std::snprintf(fn, sizeof(fn), "%s/parcels%zu_%04d.pyv", out.c_str(), gi, frame);
      std::ofstream os(fn, std::ios::binary);
      const uint32_t nc = 1, cnt = uint32_t(tiles.size());
      os.write("PYV1", 4);
      os.write(reinterpret_cast<const char*>(&n), 12);
      os.write(reinterpret_cast<const char*>(&cell), 4);
      os.write(reinterpret_cast<const char*>(&t), 4);
      os.write(reinterpret_cast<const char*>(&nc), 4);
      os.write(reinterpret_cast<const char*>(&cnt), 4);
      os.write(reinterpret_cast<const char*>(tiles.data()), std::streamsize(tiles.size() * 4));
      os.write(reinterpret_cast<const char*>(half.data()), std::streamsize(tiles.size() * 1024));
    }
  }
};

// ── 剛体の破片 ─────────────────────────────────────────────
struct Box {
  glm::vec3 c, h; // 固定障害物 (AABB)
};

struct Body {
  glm::vec3 pos, vel, omega, half;
  glm::quat q{1, 0, 0, 0};
  float mass, release;
  uint32_t kind;
  bool live = false, asleep = false, hidden = false; // hidden: release まで描かない (内部から飛び出す破片)
  glm::vec3 kickV, kickW; // release の瞬間に与える速度
  float age = 0.0f;
  int generation = 0; // 割れた回数
};

struct BodySystem {
  std::vector<Body> b;
  std::vector<Box> solids;
  Rng rng;
  bool collide     = false; // shot "body_collisions"
  float breakSpeed = 0.0f;  // shot "body_break": 地面・壁にこの速さ [m/s] で当たった細長い部材は折れる (0 = 折れない)

  void add(const Json& j) {
    // region: 箱状の領域にばらまく破片 / それ以外: 1 個の部材 (split で割る)
    const uint32_t count    = uint32_t(j.number("count", 1));
    const glm::vec3 center  = v3(j["center"]);
    const glm::vec3 region  = v3(j["region"]);
    const glm::vec3 size    = v3(j["size"], glm::vec3(0.2f));
    const glm::vec3 sizeMax = v3(j["size_max"], size);
    const float rho         = float(j.number("rho", 600));
    const float release     = float(j.number("release", 0));
    const uint32_t kind     = uint32_t(j.number("kind", 0));
    const glm::vec3 vel     = v3(j["velocity"]);
    const float spread      = float(j.number("spread", 0.25)); // 速度のばらつき (割合)
    const float spin        = float(j.number("spin", 3));
    const glm::vec3 bc      = v3(j["blast_center"], center);
    const float blast       = float(j.number("blast", 0)); // 1 m の距離での反射力積 [Pa s]
    const glm::ivec3 split  = glm::ivec3(v3(j["split"], glm::vec3(1.0f)));
    const bool randomRot    = j.number("random_rotation", 0) != 0;
    const glm::vec3 rot     = glm::radians(v3(j["rotation"])); // roll, pitch, yaw [deg]。glm::quat(rot) = Rz(yaw) Ry(pitch) Rx(roll)
    auto one                = [&](glm::vec3 p, glm::vec3 s) {
      Body o;
      o.pos = p, o.half = s * 0.5f, o.mass = rho * s.x * s.y * s.z, o.release = release + rng.u(0, float(j.number("release_spread", 0))), o.kind = kind;
      o.q    = randomRot ? glm::normalize(glm::quat(rng.n(), rng.n(), rng.n(), rng.n())) : glm::quat(rot);
      o.vel  = glm::vec3(0.0f);
      o.live = false, o.hidden = j.number("hidden", 0) != 0;
      // 爆風の力積: J = I(r) * 受圧面積。薄い部材ほど速く飛ぶ
      glm::vec3 r     = p - bc;
      const float d   = std::max(0.7f, glm::length(r));
      const float a   = std::max({s.x * s.y, s.y * s.z, s.z * s.x}) * 0.7f;
      glm::vec3 kick  = blast > 0.0f ? r / d * (blast / d) * a / o.mass : glm::vec3(0.0f);
      const float sp  = std::exp(spread * rng.n());
      o.kickV         = (kick + vel) * sp + rng.ball() * spread * glm::length(kick + vel) * 0.5f;
      o.kickW         = rng.ball() * spin;
      b.push_back(o);
    };
    for(uint32_t i = 0; i < count; i++) {
      const float u     = std::pow(rng.u(), 2.0f);
      const glm::vec3 s = glm::mix(size, sizeMax, u);
      const glm::vec3 p = center + glm::vec3(rng.u(-0.5f, 0.5f), rng.u(-0.5f, 0.5f), rng.u(-0.5f, 0.5f)) * region;
      if(split == glm::ivec3(1)) one(p, s);
      else {
        const glm::vec3 piece = s / glm::vec3(split);
        for(int z = 0; z < split.z; z++)
          for(int y = 0; y < split.y; y++)
            for(int x = 0; x < split.x; x++) one(p - s * 0.5f + piece * (glm::vec3(x, y, z) + 0.5f), piece * 0.96f);
      }
    }
  }

  void init(const Json& shot) {
    rng.g.seed(uint32_t(shot.number("seed", 7)) + 202u);
    for(const Json& j : shot["bodies"].arr) add(j);
    if(b.empty()) return;
    for(const Json& j : shot["obstacles"].arr)
      if(j.number("solid", 1) != 0 && j.number("body_solid", 1) != 0 && j.text("shape", "box") == "box") solids.push_back({v3(j["center"]), v3(j["size"], glm::vec3(1.0f)) * 0.5f});
  }

  static glm::mat3 invInertia(const Body& o, const glm::mat3& R) {
    const glm::vec3 I = o.mass / 3.0f * glm::vec3(o.half.y * o.half.y + o.half.z * o.half.z, o.half.x * o.half.x + o.half.z * o.half.z, o.half.x * o.half.x + o.half.y * o.half.y);
    return R * glm::mat3(glm::vec3(1 / I.x, 0, 0), glm::vec3(0, 1 / I.y, 0), glm::vec3(0, 0, 1 / I.z)) * glm::transpose(R);
  }

  /// 破片どうしの衝突。A の頂点と長軸上の点が B の箱に入ったら、相対速度に力積を返して押し出す
  void collidePairs() {
    const float cs = 1.5f; // ブロードフェーズの格子 [m]
    std::unordered_map<uint64_t, std::vector<uint32_t>> grid;
    auto key = [](glm::ivec3 c) { return (uint64_t(uint32_t(c.x + 1024)) << 42) | (uint64_t(uint32_t(c.y + 1024)) << 21) | uint64_t(uint32_t(c.z + 1024)); };
    std::vector<glm::mat3> R(b.size());
    std::vector<float> rad(b.size());
    std::vector<uint8_t> on(b.size(), 0);
    for(uint32_t i = 0; i < b.size(); i++) {
      const Body& o = b[i];
      if(!o.live || o.age < 0.12f) continue; // 放出直後は元の位置で重なっているので解かない
      on[i] = 1, R[i] = glm::mat3_cast(o.q), rad[i] = glm::length(o.half);
      const glm::ivec3 lo = glm::ivec3(glm::floor((o.pos - rad[i]) / cs)), hi = glm::ivec3(glm::floor((o.pos + rad[i]) / cs));
      for(int z = lo.z; z <= hi.z; z++)
        for(int y = lo.y; y <= hi.y; y++)
          for(int x = lo.x; x <= hi.x; x++) grid[key({x, y, z})].push_back(i);
    }
    std::vector<uint32_t> seen(b.size(), ~0u);
    for(uint32_t i = 0; i < b.size(); i++) {
      if(!on[i] || b[i].asleep) continue;
      const glm::ivec3 lo = glm::ivec3(glm::floor((b[i].pos - rad[i]) / cs)), hi = glm::ivec3(glm::floor((b[i].pos + rad[i]) / cs));
      for(int z = lo.z; z <= hi.z; z++)
        for(int y = lo.y; y <= hi.y; y++)
          for(int x = lo.x; x <= hi.x; x++) {
            auto it = grid.find(key({x, y, z}));
            if(it == grid.end()) continue;
            for(uint32_t j : it->second) {
              if(j == i || seen[j] == i) continue;
              seen[j] = i;
              const glm::vec3 d = b[i].pos - b[j].pos;
              if(glm::dot(d, d) > (rad[i] + rad[j]) * (rad[i] + rad[j])) continue;
              contact(b[i], R[i], b[j], R[j]);
            }
          }
    }
  }

  void contact(Body& A, const glm::mat3& Ra, Body& B, const glm::mat3& Rb) {
    const int ax       = A.half.x > A.half.y ? (A.half.x > A.half.z ? 0 : 2) : (A.half.y > A.half.z ? 1 : 2);
    const float thin   = std::min({A.half.x, A.half.y, A.half.z});
    float best         = 0.0f;
    glm::vec3 bestP(0.0f), bestN(0.0f);
    auto test = [&](const glm::vec3& local, float r) {
      const glm::vec3 p  = A.pos + Ra * local;
      const glm::vec3 q  = glm::transpose(Rb) * (p - B.pos);
      const glm::vec3 d  = B.half + r - glm::abs(q);
      if(d.x <= 0 || d.y <= 0 || d.z <= 0) return;
      const int m = d.x < d.y ? (d.x < d.z ? 0 : 2) : (d.y < d.z ? 1 : 2);
      if(d[m] > best) best = d[m], bestP = p, bestN = Rb[m] * (q[m] >= 0 ? 1.0f : -1.0f);
    };
    for(int k = 0; k < 8; k++) test(A.half * glm::vec3(k & 1 ? 1 : -1, k & 2 ? 1 : -1, k & 4 ? 1 : -1), 0.0f);
    for(int k = -2; k <= 2; k++) { // 棒どうしの交差は頂点では拾えない
      glm::vec3 l(0.0f);
      l[ax] = A.half[ax] * float(k) * 0.4f;
      test(l, thin);
    }
    if(best <= 0.0f) return;
    const glm::vec3 ra = bestP - A.pos, rb = bestP - B.pos, n = bestN;
    const glm::mat3 Ia = invInertia(A, Ra), Ib = invInertia(B, Rb);
    const glm::vec3 vr = A.vel + glm::cross(A.omega, ra) - B.vel - glm::cross(B.omega, rb);
    const float vn     = glm::dot(vr, n);
    const float ima = 1.0f / A.mass, imb = 1.0f / B.mass;
    const float push = std::min(0.25f * best, 0.02f);
    A.pos += n * (push * ima / (ima + imb));
    B.pos -= n * (push * imb / (ima + imb));
    if(vn >= 0.0f) return;
    const float m = ima + imb + glm::dot(n, glm::cross(Ia * glm::cross(ra, n), ra) + glm::cross(Ib * glm::cross(rb, n), rb));
    const float jn = -1.15f * vn / m;
    glm::vec3 J    = n * jn;
    const glm::vec3 vt = vr - n * vn;
    const float st     = glm::length(vt);
    if(st > 1e-4f) J -= vt / st * std::min(st / (ima + imb), 0.4f * jn);
    A.vel += J * ima, A.omega += Ia * glm::cross(ra, J);
    B.vel -= J * imb, B.omega -= Ib * glm::cross(rb, J);
    if(B.asleep && jn * imb > 0.3f) B.asleep = false;
  }

  /// 強くぶつかった細長い部材を長軸の途中で 2 つに折る
  void fracture(const std::vector<uint32_t>& hit) {
    for(uint32_t i : hit) {
      Body o         = b[i];
      const int ax   = o.half.x > o.half.y ? (o.half.x > o.half.z ? 0 : 2) : (o.half.y > o.half.z ? 1 : 2);
      const float f  = rng.u(0.32f, 0.68f), len = o.half[ax] * 2.0f;
      const glm::mat3 R = glm::mat3_cast(o.q);
      Body c[2]      = {o, o};
      for(int k = 0; k < 2; k++) {
        const float part = k == 0 ? f : 1.0f - f;
        const float off  = k == 0 ? -0.5f * len + 0.5f * len * f : 0.5f * len - 0.5f * len * (1.0f - f);
        const glm::vec3 r = R[ax] * off;
        c[k].half[ax]     = 0.5f * len * part * 0.97f;
        c[k].mass         = o.mass * part;
        c[k].pos          = o.pos + r;
        c[k].vel          = o.vel + glm::cross(o.omega, r) + rng.ball() * 0.8f;
        c[k].omega        = o.omega + rng.ball() * 4.0f;
        c[k].generation   = o.generation + 1;
        c[k].age          = 0.0f; // 折れた直後の片割れどうしは解かない
        c[k].asleep       = false;
      }
      b[i] = c[0];
      b.push_back(c[1]);
    }
  }

  void step(float t, float h, const Air& air) {
    std::vector<uint8_t> broke(b.size(), 0);
    parallelFor(uint32_t(b.size()), [&](uint32_t a0, uint32_t a1, uint32_t) {
      for(uint32_t i = a0; i < a1; i++) {
        Body& o = b[i];
        if(!o.live) {
          if(t + h <= o.release) continue;
          o.live = true, o.vel = o.kickV, o.omega = o.kickW;
        }
        o.age += h;
        if(o.asleep) continue;
        const glm::mat3 R = glm::mat3_cast(o.q);
        // 気流の抗力 F = 1/2 ρ Cd A |u-v| (u-v)
        if(air) {
          const glm::vec3 rel = air(o.pos) - o.vel;
          const float sp      = glm::length(rel);
          if(sp > 1e-3f) {
            const glm::vec3 d = rel / sp, dl = glm::abs(glm::transpose(R) * d);
            const float A  = 4.0f * (dl.x * o.half.y * o.half.z + dl.y * o.half.x * o.half.z + dl.z * o.half.x * o.half.y);
            const float kk = 0.5f * 1.2f * 1.1f * A / o.mass;
            o.vel += rel * (kk * sp * h / (1.0f + kk * sp * h));
          }
        }
        o.vel.z -= 9.81f * h;
        o.pos += o.vel * h;
        const glm::quat w(0.0f, o.omega.x, o.omega.y, o.omega.z);
        o.q = glm::normalize(o.q + (w * o.q) * (0.5f * h));
        // 頂点と地面・固定箱の衝突 (逐次力積。反発 0.2, 摩擦 0.6)
        const glm::mat3 Rn     = glm::mat3_cast(o.q);
        const glm::vec3 I      = o.mass / 3.0f * glm::vec3(o.half.y * o.half.y + o.half.z * o.half.z, o.half.x * o.half.x + o.half.z * o.half.z, o.half.x * o.half.x + o.half.y * o.half.y);
        const glm::mat3 invI   = Rn * glm::mat3(glm::vec3(1 / I.x, 0, 0), glm::vec3(0, 1 / I.y, 0), glm::vec3(0, 0, 1 / I.z)) * glm::transpose(Rn);
        float push             = 0.0f;
        glm::vec3 pushN(0.0f);
        int contacts = 0;
        for(int k = 0; k < 8; k++) {
          const glm::vec3 r = Rn * (o.half * glm::vec3(k & 1 ? 1 : -1, k & 2 ? 1 : -1, k & 4 ? 1 : -1));
          const glm::vec3 p = o.pos + r;
          glm::vec3 nn(0, 0, 1);
          float depth = -p.z;
          for(const Box& s : solids) {
            const glm::vec3 d = glm::abs(p - s.c) - s.h;
            if(d.x >= 0 || d.y >= 0 || d.z >= 0) continue;
            const int ax = d.x > d.y ? (d.x > d.z ? 0 : 2) : (d.y > d.z ? 1 : 2);
            if(-d[ax] > depth) depth = -d[ax], nn = glm::vec3(0.0f), nn[ax] = p[ax] > s.c[ax] ? 1.0f : -1.0f;
          }
          if(depth <= 0.0f) continue;
          contacts++;
          if(depth > push) push = depth, pushN = nn;
          const glm::vec3 vp = o.vel + glm::cross(o.omega, r);
          const float vn     = glm::dot(vp, nn);
          if(vn >= 0.0f) continue;
          if(breakSpeed > 0.0f && -vn > breakSpeed && o.generation < 2) {
            const float longest = std::max({o.half.x, o.half.y, o.half.z});
            if(longest > 0.3f && longest > 2.5f * (o.half.x + o.half.y + o.half.z - longest) * 0.5f) broke[i] = 1;
          }
          const float m = 1.0f / o.mass + glm::dot(nn, glm::cross(invI * glm::cross(r, nn), r));
          const float jn = -(1.2f) * vn / m;
          glm::vec3 J = nn * jn;
          glm::vec3 vt = vp - nn * vn;
          const float st = glm::length(vt);
          if(st > 1e-4f) {
            const glm::vec3 tn = vt / st;
            const float mt     = 1.0f / o.mass + glm::dot(tn, glm::cross(invI * glm::cross(r, tn), r));
            J -= tn * std::min(st / mt, 0.6f * jn);
          }
          o.vel += J / o.mass;
          o.omega += invI * glm::cross(r, J);
        }
        o.pos += pushN * push;
        if(contacts >= 3 && glm::length(o.vel) < 0.25f && glm::length(o.omega) < 0.8f) o.asleep = true, o.vel = o.omega = glm::vec3(0.0f);
        const float wl = glm::length(o.omega);
        if(wl > 40.0f) o.omega *= 40.0f / wl;
      }
    });
    if(collide) collidePairs();
    if(breakSpeed > 0.0f) {
      std::vector<uint32_t> hit;
      for(uint32_t i = 0; i < broke.size(); i++)
        if(broke[i]) hit.push_back(i);
      fracture(hit);
    }
  }

  void write(const std::string& out, int frame) const {
    std::vector<float> rec;
    for(const Body& o : b) {
      const glm::vec3 h = o.hidden && !o.live ? glm::vec3(0.0f) : o.half;
      rec.insert(rec.end(), {o.pos.x, o.pos.y, o.pos.z, o.q.w, o.q.x, o.q.y, o.q.z, h.x * 2, h.y * 2, h.z * 2, float(o.kind)});
    }
    char fn[512];
    std::snprintf(fn, sizeof(fn), "%s/bodies_%04d.bin", out.c_str(), frame);
    std::ofstream os(fn, std::ios::binary);
    const uint32_t cnt = uint32_t(b.size());
    os.write(reinterpret_cast<const char*>(&cnt), 4);
    os.write(reinterpret_cast<const char*>(rec.data()), std::streamsize(rec.size() * 4));
  }
};

// ── XPBD の布 ──────────────────────────────────────────────
struct ClothSystem {
  struct Con {
    uint32_t a, b;
    float rest, compliance, limit;
    bool broken = false;
  };
  struct Tri {
    uint32_t a, b, c;
    uint32_t con[3];
  };
  std::vector<glm::vec3> x, v, prev, kickV;
  bool kicked = false;
  std::vector<float> w, release, areaMass;
  std::vector<Con> cons;
  std::vector<Tri> tris;
  struct Sheet {
    uint32_t v0, v1, t0, t1, c0, c1;
  };
  std::vector<Sheet> sheets; // 布どうしは拘束を共有しないので、枚ごとに並列に解く
  glm::vec3 blast{0.0f};
  float pressure = 0.0f, tau = 0.1f, t0 = 0.0f;
  Rng rng;

  void init(const Json& shot) {
    if(shot["cloth"].arr.empty()) return;
    rng.g.seed(uint32_t(shot.number("seed", 7)) + 303u);
    const Json& bl = shot["cloth_blast"];
    blast          = v3(bl["center"]);
    pressure       = float(bl.number("pressure", 0));
    tau            = float(bl.number("tau", 0.1));
    t0             = float(bl.number("t", 0));
    for(const Json& c : shot["cloth"].arr) {
      Sheet sh{uint32_t(x.size()), 0, uint32_t(tris.size()), 0, uint32_t(cons.size()), 0};
      add(c);
      sh.v1 = uint32_t(x.size()), sh.t1 = uint32_t(tris.size()), sh.c1 = uint32_t(cons.size());
      sheets.push_back(sh);
    }
  }

  void add(const Json& c) {
    const glm::vec3 o = v3(c["origin"]), U = v3(c["u"]), V = v3(c["v"]);
    const int nu = int(c.number("nu", 20)), nv = int(c.number("nv", 10));
    const float density = float(c.number("mass", 0.15)); // [kg/m^2]
    const float tear    = float(c.number("tear", 1.12));
    const float rel     = float(c.number("release", 0));
    const float cuts    = float(c.number("cuts", 0.02)); // 弱い継ぎ目の割合
    const glm::vec3 kick = v3(c["kick"]);                 // 爆圧の力積が与える初速 [m/s]
    const float kickSpin = float(c.number("kick_spin", 0));
    const glm::vec3 axis = glm::normalize(rng.ball() + glm::vec3(1e-3f));
    const glm::vec3 mid  = o + (U + V) * 0.5f;
    // bulge: 中央を膨らませた初期形状 (ガス圧で張った覆い)、wrinkle: 細かい皺
    const glm::vec3 bulge = v3(c["bulge"]);
    const float wrinkle   = float(c.number("wrinkle", 0));
    const glm::vec2 span  = v2(c["bulge_span"], {0, 0}); // x の範囲。指定すると隣の布と 1 つの覆いになるように膨らむ
    const float bpow      = float(c.number("bulge_pow", 1.0)); // < 1 で天面が平らで縁が丸い形
    const uint32_t base   = uint32_t(x.size());
    const float area    = glm::length(glm::cross(U, V)) / float((nu - 1) * (nv - 1));
    for(int j = 0; j < nv; j++)
      for(int i = 0; i < nu; i++) {
        const float su = float(i) / (nu - 1), sv = float(j) / (nv - 1);
        const glm::vec3 flat = o + U * su + V * sv;
        const float gu       = span.y > span.x ? glm::clamp((flat.x - span.x) / (span.y - span.x), 0.0f, 1.0f) : su;
        // 天面 (v が水平) は手前の縁で膨らみ 0、正面の上端は天面の縁とつながる
        const float gv = span.y > span.x && std::abs(V.z) > std::abs(V.y) ? sv * 0.5f : sv;
        glm::vec3 p          = flat + bulge * std::pow(std::max(0.0f, std::sin(3.14159265f * gu) * std::sin(3.14159265f * gv)), bpow);
        if(wrinkle > 0.0f) p += abcFlow(p * 4.0f, 0.0f) * wrinkle;
        x.push_back(p);
        v.push_back(glm::vec3(0.0f));
        kickV.push_back(kick + glm::cross(axis, x.back() - mid) * kickSpin + abcFlow(x.back() * 2.2f + axis * 7.0f, 0.0f) * float(c.number("kick_noise", 0)));
        w.push_back(1.0f / (density * area));
        // 枠への固定 (下辺・上辺・等間隔の支柱)。固定点は動かず、周りがひずみで破断する
        const int every   = int(c.number("pin_every", 0));
        const bool pinned = (j == 0 && c.number("pin_bottom", 0) != 0) || (j == nv - 1 && c.number("pin_top", 0) != 0) || (every > 0 && i % every == 0 && rng.u() < float(c.number("pin_prob", 0.3)));
        release.push_back(pinned ? 1e9f : rel);
        areaMass.push_back(density);
      }
    auto id = [&](int i, int j) { return base + uint32_t(j * nu + i); };
    std::unordered_map<uint64_t, uint32_t> map;
    auto link = [&](uint32_t a, uint32_t b, float compliance, float lim) {
      const uint64_t key = (uint64_t(std::min(a, b)) << 32) | std::max(a, b);
      auto it            = map.find(key);
      if(it != map.end()) return it->second;
      cons.push_back({a, b, glm::length(x[a] - x[b]), compliance, lim});
      return map[key] = uint32_t(cons.size() - 1);
    };
    // 継ぎ目: ランダムな折れ線に沿って強度を下げ、大きな切れ端に裂けるようにする
    std::vector<float> weak(size_t(nu) * nv, 1.0f);
    const int lines = int(c.number("seams", 6));
    for(int l = 0; l < lines; l++) {
      float px = rng.u(0, float(nu)), py = rng.u(0, float(nv)), ang = rng.u(0, 6.28f);
      for(int s = 0; s < nu; s++) {
        const int i = int(px), j = int(py);
        if(i < 0 || j < 0 || i >= nu || j >= nv) break;
        weak[size_t(j) * nu + i] = 0.25f;
        ang += rng.n() * 0.4f;
        px += std::cos(ang), py += std::sin(ang);
      }
    }
    auto limit = [&](uint32_t a, uint32_t b) {
      const float s = std::min(weak[a - base], weak[b - base]) * (rng.u() < cuts ? 0.2f : 1.0f);
      return 1.0f + (tear - 1.0f) * s * rng.u(0.8f, 1.2f);
    };
    for(int j = 0; j + 1 < nv; j++)
      for(int i = 0; i + 1 < nu; i++) {
        const uint32_t p00 = id(i, j), p10 = id(i + 1, j), p01 = id(i, j + 1), p11 = id(i + 1, j + 1);
        const uint32_t d = link(p00, p11, 1e-7f, limit(p00, p11));
        tris.push_back({p00, p10, p11, {link(p00, p10, 1e-8f, limit(p00, p10)), link(p10, p11, 1e-8f, limit(p10, p11)), d}});
        tris.push_back({p00, p11, p01, {d, link(p11, p01, 1e-8f, limit(p11, p01)), link(p01, p00, 1e-8f, limit(p01, p00))}});
        link(p10, p01, 1e-7f, 1e9f);
      }
    const float bend = float(c.number("bend", 2e-3)); // 曲げのコンプライアンス (大きいほど皺が寄る)
    for(int j = 0; j < nv; j++)
      for(int i = 0; i < nu; i++) {
        if(i + 2 < nu) link(id(i, j), id(i + 2, j), bend, 1e9f);
        if(j + 2 < nv) link(id(i, j), id(i, j + 2), bend, 1e9f);
      }
  }

  void step(float t, float dt, const Air& air) {
    if(x.empty()) return;
    const int sub = std::max(1, int(std::ceil(dt / 0.0012f)));
    const float h = dt / float(sub);
    std::vector<glm::vec3> wind(tris.size(), glm::vec3(0.0f));
    if(air)
      for(size_t i = 0; i < tris.size(); i++) wind[i] = air((x[tris[i].a] + x[tris[i].b] + x[tris[i].c]) / 3.0f);
    if(!kicked && t + dt > t0) {
      for(size_t i = 0; i < x.size(); i++)
        if(release[i] < 1e8f) v[i] += kickV[i];
      kicked = true;
    }
    prev.resize(x.size());
    parallelFor(
      uint32_t(sheets.size()),
      [&](uint32_t a, uint32_t b, uint32_t) {
        for(uint32_t k = a; k < b; k++) solve(sheets[k], t, h, sub, wind);
      },
      1);
  }

  void solve(const Sheet& sh, float t, float h, int sub, const std::vector<glm::vec3>& wind) {
    for(int s = 0; s < sub; s++) {
      const float tt = t + h * float(s);
      // 爆圧 (指数減衰) + 三角形ごとの法線方向の空気力と粘性抵抗
      const float dp = tt >= t0 ? pressure * std::exp(-(tt - t0) / tau) : 0.0f;
      for(size_t i = sh.t0; i < sh.t1; i++) {
        const Tri& tr = tris[i];
        if(cons[tr.con[0]].broken || cons[tr.con[1]].broken || cons[tr.con[2]].broken) continue;
        glm::vec3 nn   = glm::cross(x[tr.b] - x[tr.a], x[tr.c] - x[tr.a]);
        const float a2 = glm::length(nn);
        if(a2 < 1e-9f) continue;
        nn /= a2;
        const float area      = 0.5f * a2;
        const glm::vec3 mid   = (x[tr.a] + x[tr.b] + x[tr.c]) / 3.0f;
        const glm::vec3 rel   = wind[i] - (v[tr.a] + v[tr.b] + v[tr.c]) / 3.0f;
        const float vn        = glm::dot(rel, nn);
        const glm::vec3 F     = nn * (0.6f * 1.2f * vn * std::abs(vn) * area) + rel * (0.02f * area * glm::length(rel));
        const glm::vec3 out   = glm::dot(nn, mid - blast) >= 0.0f ? nn : -nn;
        // 乱流火炎の圧力むら (布が一様に動くと裂けないので)
        const float uneven = 1.0f + 0.8f * std::sin(mid.x * 2.3f + mid.z * 1.1f) * std::sin(mid.y * 1.9f + mid.x * 0.7f);
        const glm::vec3 Fp = out * (dp * uneven * area);
        for(uint32_t k : {tr.a, tr.b, tr.c}) {
          glm::vec3 dv = (F + Fp) * (w[k] * h / 3.0f);
          const float l = glm::length(dv);
          if(l > 2.0f) dv *= 2.0f / l;
          v[k] += dv;
        }
      }
      std::copy(x.begin() + sh.v0, x.begin() + sh.v1, prev.begin() + sh.v0);
      for(size_t i = sh.v0; i < sh.v1; i++) {
        if(tt < release[i]) continue;
        v[i].z -= 9.81f * h;
        x[i] += v[i] * h;
      }
      for(size_t ci = sh.c0; ci < sh.c1; ci++) {
        Con& c = cons[ci];
        if(c.broken) continue;
        const float wa = tt < release[c.a] ? 0.0f : w[c.a], wb = tt < release[c.b] ? 0.0f : w[c.b];
        if(wa + wb <= 0.0f) continue;
        const glm::vec3 d = x[c.a] - x[c.b];
        const float len   = glm::length(d);
        if(len < 1e-7f) continue;
        if(len > c.rest * c.limit) {
          c.broken = true;
          continue;
        }
        const float dl    = -(len - c.rest) / (wa + wb + c.compliance / (h * h));
        const glm::vec3 g = d / len * dl;
        x[c.a] += g * wa;
        x[c.b] -= g * wb;
      }
      for(size_t i = sh.v0; i < sh.v1; i++) {
        if(tt < release[i]) continue;
        v[i] = (x[i] - prev[i]) / h;
        if(x[i].z < 0.02f) x[i].z = 0.02f, v[i] = glm::vec3(v[i].x * 0.9f, v[i].y * 0.9f, 0.0f);
      }
    }
  }

  void write(const std::string& out, int frame) const {
    std::vector<uint32_t> idx;
    for(const Tri& t : tris)
      if(!cons[t.con[0]].broken && !cons[t.con[1]].broken && !cons[t.con[2]].broken) idx.insert(idx.end(), {t.a, t.b, t.c});
    char fn[512];
    std::snprintf(fn, sizeof(fn), "%s/cloth_%04d.bin", out.c_str(), frame);
    std::ofstream os(fn, std::ios::binary);
    const uint32_t nv = uint32_t(x.size()), nt = uint32_t(idx.size() / 3);
    os.write(reinterpret_cast<const char*>(&nv), 4);
    os.write(reinterpret_cast<const char*>(&nt), 4);
    os.write(reinterpret_cast<const char*>(x.data()), std::streamsize(nv * 12));
    os.write(reinterpret_cast<const char*>(idx.data()), std::streamsize(idx.size() * 4));
  }
};

struct System {
  ParcelSystem parcels;
  BodySystem bodies;
  ClothSystem cloth;
  int parcelSubsteps = 0; // shot "parcel_substeps" (0 = 呼び出し側の刻み数)

  /// 重い追加要素は --no-parcels / --no-bodies / --no-cloth か shot "features": {"cloth": 0} で切れる
  void init(const Json& shot, glm::vec3 domain, bool useParcels = true, bool useBodies = true, bool useCloth = true, bool useCollide = true, bool useBreak = true) {
    const Json& f  = shot["features"];
    parcelSubsteps = int(shot.number("parcel_substeps", 0));
    if(useParcels && f.number("parcels", 1) != 0) parcels.init(shot, domain);
    if(useBodies && f.number("bodies", 1) != 0) bodies.init(shot);
    bodies.collide    = useCollide && f.number("collisions", 1) != 0 && shot.number("body_collisions", 0) != 0;
    bodies.breakSpeed = useBreak && f.number("break", 1) != 0 ? float(shot.number("body_break", 0)) : 0.0f;
    if(useCloth && f.number("cloth", 1) != 0) cloth.init(shot);
  }
  bool empty() const { return parcels.empty() && bodies.b.empty() && cloth.x.empty(); }
  void step(float t, float dt, int sub, const Air& air) {
    const int ps   = parcelSubsteps > 0 ? parcelSubsteps : sub;
    const float hp = dt / float(ps), h = dt / float(sub);
    for(int s = 0; s < ps; s++) parcels.step(t + hp * s, hp, air);
    for(int s = 0; s < sub; s++) {
      bodies.step(t + h * s, h, air);
      cloth.step(t + h * s, h, air);
    }
  }
  void write(const std::string& out, int frame, float t) const {
    if(!parcels.empty()) parcels.write(out, frame, t);
    if(!bodies.b.empty()) bodies.write(out, frame);
    if(!cloth.x.empty()) cloth.write(out, frame);
  }
};

} // namespace lag
