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
#include <cstdio>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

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

inline void parallelFor(uint32_t n, const std::function<void(uint32_t, uint32_t, uint32_t)>& f, uint32_t nt = 8) {
  nt = std::max(1u, std::min(nt, std::thread::hardware_concurrency()));
  std::vector<std::thread> th;
  for(uint32_t i = 0; i < nt; i++) th.emplace_back([&, i] { f(uint32_t(uint64_t(n) * i / nt), uint32_t(uint64_t(n) * (i + 1) / nt), i); });
  for(auto& t : th) t.join();
}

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
    v += a * glm::vec3(std::sin(q.z) + std::cos(q.y), std::sin(q.x) + std::cos(q.z), std::sin(q.y) + std::cos(q.x));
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
    float turb = 0.0f, turbScale = 10.0f, gravity = 9.81f, fade = 0.3f, grow = 0.0f;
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
      G.gravity   = float(g.number("gravity", 9.81));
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
        const float f  = std::pow(std::max(0.0f, 1.0f - r / R), float(e.number("falloff", 1.3)));
        const float vy = (sp.x + (sp.y - sp.x) * f) * std::exp(jitter * rng.n());
        const float vr = float(e.number("radial_speed", 0)) * (r / R);
        const glm::vec3 radial(std::cos(a), 0.0f, std::sin(a));
        const glm::vec3 vel = radial * vr + glm::vec3(0.0f, vy, 0.0f);
        j.speed             = glm::length(vel);
        j.dir               = vel / std::max(j.speed, 1e-3f);
        j.pos               = o + radial * r;
      } else if(ty == "ring") { // 地表を放射状に広がるダストサージ
        const float a = rng.u(0, 6.2831853f), up = std::abs(rng.n()) * float(e.number("up", 0.12));
        j.dir   = glm::normalize(glm::vec3(std::cos(a), up, std::sin(a)));
        j.pos   = o + glm::vec3(std::cos(a), 0, std::sin(a)) * os.x + glm::vec3(0, rng.u(0, os.y), 0);
        j.speed = rng.u(sp.x, sp.y) * std::exp(jitter * rng.n());
      } else {
        const glm::vec3 d = glm::normalize(v3(e["dir"], {0, 1, 0}));
        j.dir             = glm::normalize(d + rng.ball() * float(e.number("spread", 0.3)));
        j.pos             = o + rng.ball() * os;
        j.speed           = rng.u(sp.x, sp.y) * std::exp(jitter * rng.n());
      }
      j.delay = duration * rng.u();
    }
    G.p.reserve(G.p.size() + count);
    for(uint32_t i = 0; i < count; i++) {
      const Jet& j    = J[i % jets];
      const float u   = std::pow(rng.u(), alongPow); // 0 = 先端
      const float spd = j.speed * (1.0f - along * u);
      Parcel p;
      p.vel    = glm::normalize(j.dir + rng.ball() * thick) * spd;
      p.pos    = j.pos + rng.ball() * float(e.number("blob", 0.5));
      p.pos.y  = std::max(p.pos.y, 0.0f);
      p.k      = drag * std::exp(0.35f * rng.n());
      p.weight = weight;
      p.born   = t + j.delay;
      p.life   = rng.u(life.x, life.y);
      G.p.push_back(p);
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
          p.vel.y -= G.gravity * h;
          p.pos += p.vel * h;
          if(p.pos.y < 0.0f) p.pos.y = 0.0f, p.vel = glm::vec3(p.vel.x * 0.9f, 0.0f, p.vel.z * 0.9f); // 着水・着地したものは表面を広がる
        }
      });
    }
  }

  /// 3 次元の密度に三重線形でスプラットし、疎な 8^3 タイルで書き出す
  void write(const std::string& out, int frame, float t) const {
    const size_t NC = size_t(n.x) * n.y * n.z;
    for(size_t gi = 0; gi < groups.size(); gi++) {
      const Group& G      = groups[gi];
      const uint32_t NT   = 6;
      std::vector<std::vector<float>> acc(NT);
      parallelFor(
        uint32_t(G.p.size()),
        [&](uint32_t a, uint32_t b, uint32_t ti) {
          acc[ti].assign(NC, 0.0f);
          float* d = acc[ti].data();
          for(uint32_t i = a; i < b; i++) {
            const Parcel& p = G.p[i];
            const float age = t - p.born;
            if(age < 0.0f || age > p.life) continue;
            const float fade = std::min(1.0f, (p.life - age) / std::max(1e-3f, G.fade * p.life));
            const glm::vec3 q = p.pos / cell - 0.5f;
            const glm::ivec3 c = glm::ivec3(glm::floor(q));
            if(c.x < 0 || c.z < 0 || c.x + 1 >= int(n.x) || c.y + 1 >= int(n.y) || c.z + 1 >= int(n.z)) continue;
            const glm::vec3 f = q - glm::vec3(c);
            for(int k = 0; k < 8; k++) {
              const int x = c.x + (k & 1), y = std::max(0, c.y + ((k >> 1) & 1)), z = c.z + (k >> 2);
              const float w = (k & 1 ? f.x : 1 - f.x) * ((k >> 1) & 1 ? f.y : 1 - f.y) * (k >> 2 ? f.z : 1 - f.z);
              d[x + size_t(n.x) * (y + size_t(n.y) * z)] += w * p.weight * fade;
            }
          }
        },
        NT);
      std::vector<float>& d = acc[0];
      if(d.empty()) d.assign(NC, 0.0f);
      for(uint32_t k = 1; k < NT; k++)
        if(!acc[k].empty())
          for(size_t i = 0; i < NC; i++) d[i] += acc[k][i];
      const glm::uvec3 nt = n / 8u;
      std::vector<uint32_t> tiles;
      std::vector<uint16_t> data;
      for(uint32_t ti = 0; ti < nt.x * nt.y * nt.z; ti++) {
        const glm::uvec3 o = glm::uvec3(ti % nt.x, (ti / nt.x) % nt.y, ti / (nt.x * nt.y)) * 8u;
        float vals[512];
        bool active = false;
        for(uint32_t z = 0; z < 8; z++)
          for(uint32_t y = 0; y < 8; y++)
            for(uint32_t x = 0; x < 8; x++) {
              const float v              = d[o.x + x + size_t(n.x) * (o.y + y + size_t(n.y) * (o.z + z))];
              vals[x + 8 * (y + 8 * z)] = v;
              active |= v > 2e-3f;
            }
        if(!active) continue;
        tiles.push_back(ti);
        for(float v : vals) data.push_back(glm::packHalf1x16(std::min(v, 6e4f)));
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
      os.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size() * 2));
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
};

struct BodySystem {
  std::vector<Body> b;
  std::vector<Box> solids;
  Rng rng;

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
    const glm::vec3 rot     = glm::radians(v3(j["rotation"]));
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

  void step(float t, float h, const Air& air) {
    parallelFor(uint32_t(b.size()), [&](uint32_t a0, uint32_t a1, uint32_t) {
      for(uint32_t i = a0; i < a1; i++) {
        Body& o = b[i];
        if(!o.live) {
          if(t + h <= o.release) continue;
          o.live = true, o.vel = o.kickV, o.omega = o.kickW;
        }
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
        o.vel.y -= 9.81f * h;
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
          glm::vec3 nn(0, 1, 0);
          float depth = -p.y;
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
    for(const Json& c : shot["cloth"].arr) add(c);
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
    const uint32_t base = uint32_t(x.size());
    const float area    = glm::length(glm::cross(U, V)) / float((nu - 1) * (nv - 1));
    for(int j = 0; j < nv; j++)
      for(int i = 0; i < nu; i++) {
        x.push_back(o + U * (float(i) / (nu - 1)) + V * (float(j) / (nv - 1)));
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
    for(int s = 0; s < sub; s++) {
      const float tt = t + h * float(s);
      // 爆圧 (指数減衰) + 三角形ごとの法線方向の空気力と粘性抵抗
      const float dp = tt >= t0 ? pressure * std::exp(-(tt - t0) / tau) : 0.0f;
      for(size_t i = 0; i < tris.size(); i++) {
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
        const float uneven = 1.0f + 0.8f * std::sin(mid.x * 2.3f + mid.y * 1.1f) * std::sin(mid.z * 1.9f + mid.x * 0.7f);
        const glm::vec3 Fp = out * (dp * uneven * area);
        for(uint32_t k : {tr.a, tr.b, tr.c}) {
          glm::vec3 dv = (F + Fp) * (w[k] * h / 3.0f);
          const float l = glm::length(dv);
          if(l > 2.0f) dv *= 2.0f / l;
          v[k] += dv;
        }
      }
      prev = x;
      for(size_t i = 0; i < x.size(); i++) {
        if(tt < release[i]) continue;
        v[i].y -= 9.81f * h;
        x[i] += v[i] * h;
      }
      for(Con& c : cons) {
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
      for(size_t i = 0; i < x.size(); i++) {
        if(tt < release[i]) continue;
        v[i] = (x[i] - prev[i]) / h;
        if(x[i].y < 0.02f) x[i].y = 0.02f, v[i] = glm::vec3(v[i].x * 0.9f, 0.0f, v[i].z * 0.9f);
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

  void init(const Json& shot, glm::vec3 domain) {
    parcels.init(shot, domain);
    bodies.init(shot);
    cloth.init(shot);
  }
  bool empty() const { return parcels.empty() && bodies.b.empty() && cloth.x.empty(); }
  void step(float t, float dt, int sub, const Air& air) {
    const float h = dt / float(sub);
    for(int s = 0; s < sub; s++) {
      parcels.step(t + h * s, h, air);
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
