#include "engine/fragment/FragmentSolver.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <unordered_map>

namespace nebula {

uint32_t FragmentSolver::addFragment(const std::vector<glm::vec3>& points, float radius, float pointMass) {
  Fragment f;
  f.first     = uint32_t(rest_.size());
  f.count     = uint32_t(points.size());
  f.radius    = radius;
  f.pointMass = pointMass;
  const uint32_t id = uint32_t(frags_.size());
  for(const auto& p : points) {
    rest_.push_back(p);
    owner_.push_back(id);
  }
  x_.insert(x_.end(), points.begin(), points.end());
  v_.resize(rest_.size(), glm::vec3(0.0f));
  maxRadius_ = std::max(maxRadius_, radius);
  skin_      = 1.0f * maxRadius_;
  frags_.push_back(std::move(f));
  dirty_ = true;
  return id;
}

void FragmentSolver::addBond(uint32_t a, uint32_t b, float strength) {
  const uint32_t i = uint32_t(bonds_.size());
  bonds_.push_back({a, b, strength, true});
  frags_[a].bonds.push_back(i);
  frags_[b].bonds.push_back(i);
  dirty_ = true;
}

void FragmentSolver::pose(uint32_t f, glm::quat& q, glm::vec3& t) const {
  const Fragment& fr = frags_[f];
  if(bodies_.empty()) {
    q = fr.q, t = fr.t;
    return;
  }
  const Body& b = bodies_[fr.body];
  q = b.q * fr.q;
  t = b.x + b.q * fr.t;
}

glm::vec3 FragmentSolver::velocityAt(uint32_t f, const glm::vec3& rest) const {
  if(bodies_.empty()) return glm::vec3(0.0f);
  const Body& b = bodies_[frags_[f].body];
  glm::quat q;
  glm::vec3 t;
  pose(f, q, t);
  return b.v + glm::cross(b.w, q * rest + t - b.x);
}

bool FragmentSolver::isDetached(uint32_t f) const {
  for(uint32_t i : frags_[f].bonds)
    if(bonds_[i].intact) return false;
  return true;
}

bool FragmentSolver::isCracked(uint32_t f) const {
  for(uint32_t i : frags_[f].bonds)
    if(!bonds_[i].intact) return true;
  return false;
}

void FragmentSolver::refreshBody(Body& b) {
  // 剛体の座標系は作り直した時点でワールド座標と平行 (q = 単位、原点 = 重心)
  glm::dvec3 com(0.0);
  double mass = 0.0;
  for(uint32_t fi : b.frags) {
    const Fragment& f = frags_[fi];
    for(uint32_t i = f.first; i < f.first + f.count; i++) com += double(f.pointMass) * glm::dvec3(x_[i]);
    mass += double(f.pointMass) * f.count;
  }
  b.x    = glm::vec3(com / mass);
  b.mass = float(mass);
  glm::mat3 I(0.0f);
  for(uint32_t fi : b.frags) {
    const Fragment& f = frags_[fi];
    for(uint32_t i = f.first; i < f.first + f.count; i++) {
      const glm::vec3 r = x_[i] - b.x;
      I += f.pointMass * ((glm::dot(r, r) + 0.4f * f.radius * f.radius) * glm::mat3(1.0f) - glm::outerProduct(r, r));
    }
  }
  b.invI  = glm::inverse(I);
  b.reach = 0.0f;
  for(uint32_t fi : b.frags) {
    const Fragment& f = frags_[fi];
    for(uint32_t i = f.first; i < f.first + f.count; i++) b.reach = std::max(b.reach, glm::length(x_[i] - b.x) + f.radius);
  }
}

void FragmentSolver::rebuild() {
  // いまの各欠片の姿勢と速度を保存してから、連結成分に分ける
  const uint32_t n = uint32_t(frags_.size());
  std::vector<glm::quat> q(n);
  std::vector<glm::vec3> t(n);
  for(uint32_t i = 0; i < n; i++) pose(i, q[i], t[i]);
  std::vector<uint32_t> parent(n);
  std::iota(parent.begin(), parent.end(), 0u);
  auto find = [&](uint32_t i) {
    while(parent[i] != i) i = parent[i] = parent[parent[i]];
    return i;
  };
  for(const auto& b : bonds_)
    if(b.intact) parent[find(b.a)] = find(b.b);

  const std::vector<Body> old = std::move(bodies_);
  std::vector<uint32_t> oldBody(n);
  for(uint32_t i = 0; i < n; i++) oldBody[i] = frags_[i].body;
  bodies_.clear();
  std::unordered_map<uint32_t, uint32_t> index;
  for(uint32_t i = 0; i < n; i++) {
    const auto [it, added] = index.try_emplace(find(i), uint32_t(bodies_.size()));
    if(added) bodies_.emplace_back();
    bodies_[it->second].frags.push_back(i);
    frags_[i].body = it->second;
  }
  for(auto& b : bodies_) {
    refreshBody(b);
    // 速度: 分かれる前の剛体の運動をそのまま引き継ぐ (欠片の重心の速度を質量で平均し、角速度も平均する)
    glm::vec3 v(0.0f), w(0.0f);
    float m = 0.0f;
    for(uint32_t fi : b.frags) {
      const Fragment& f = frags_[fi];
      const float fm    = f.pointMass * f.count;
      if(!old.empty() && oldBody[fi] < old.size()) {
        const Body& o = old[oldBody[fi]];
        v += fm * (o.v + glm::cross(o.w, b.x - o.x));
        w += fm * o.w;
      }
      m += fm;
    }
    b.v = v / m;
    b.w = w / m;
    b.L = glm::inverse(b.invI) * b.w;
    for(uint32_t fi : b.frags) frags_[fi].q = q[fi], frags_[fi].t = t[fi] - b.x;
  }
  dirty_ = false;
}

void FragmentSolver::updateSpheres() {
  for(const auto& f : frags_) {
    const Body& b     = bodies_[f.body];
    const glm::mat3 R = glm::mat3_cast(b.q * f.q);
    const glm::vec3 o = b.x + b.q * f.t;
    for(uint32_t i = f.first; i < f.first + f.count; i++) {
      x_[i] = R * rest_[i] + o;
      v_[i] = b.v + glm::cross(b.w, x_[i] - b.x);
    }
  }
}

void FragmentSolver::findPairs() {
  // 詰め込み格子 (セルごとに球の番号を並べる)。同じ剛体の球どうしは接触しないので組にしない
  const float h = 2.0f * maxRadius_ + skin_;
  glm::vec3 lo(1e30f), hi(-1e30f);
  for(const auto& p : x_) lo = glm::min(lo, p), hi = glm::max(hi, p);
  const glm::ivec3 res = glm::min(glm::ivec3((hi - lo) / h) + 1, glm::ivec3(256)); // 遠くへ飛んだ球があっても格子は大きくしない
  const uint32_t n     = uint32_t(x_.size());
  std::vector<uint32_t> cell(n), start(size_t(res.x) * res.y * res.z + 1, 0), order(n);
  auto coord = [&](const glm::vec3& p) { return glm::clamp(glm::ivec3((p - lo) / h), glm::ivec3(0), res - 1); };
  for(uint32_t i = 0; i < n; i++) {
    const glm::ivec3 c = coord(x_[i]);
    cell[i]            = uint32_t((c.z * res.y + c.y) * res.x + c.x);
    start[cell[i] + 1]++;
  }
  for(size_t c = 1; c < start.size(); c++) start[c] += start[c - 1];
  std::vector<uint32_t> fill(start.begin(), start.end() - 1);
  for(uint32_t i = 0; i < n; i++) order[fill[cell[i]]++] = i;
  // 一定の塊ごとに並列で探して順につなぐ (組の順番はスレッド数に依存しない)
  constexpr uint32_t kChunk = 512;
  std::vector<std::vector<std::pair<uint32_t, uint32_t>>> found((n + kChunk - 1) / kChunk);
#pragma omp parallel for schedule(dynamic, 512)
  for(int64_t ii = 0; ii < int64_t(n); ii++) {
    const uint32_t i = uint32_t(ii);
    auto& out        = found[i / kChunk]; // schedule の塊と一致させる
    const glm::ivec3 c = coord(x_[i]), a = glm::max(c - 1, glm::ivec3(0)), b = glm::min(c + 1, res - 1);
    const Fragment& fi = frags_[owner_[i]];
    for(int z = a.z; z <= b.z; z++)
      for(int y = a.y; y <= b.y; y++)
        for(uint32_t k = start[(z * res.y + y) * res.x + a.x]; k < start[(z * res.y + y) * res.x + b.x + 1]; k++) {
          const uint32_t j = order[k];
          if(j >= i) continue;
          const Fragment& fj = frags_[owner_[j]];
          if(fi.body == fj.body) continue;
          const float reach = fi.radius + fj.radius + skin_;
          const glm::vec3 d = x_[i] - x_[j];
          if(glm::dot(d, d) < reach * reach) out.emplace_back(i, j);
        }
  }
  pairs_.clear();
  for(const auto& f : found) pairs_.insert(pairs_.end(), f.begin(), f.end());
  lastBuild_ = x_;
}

void FragmentSolver::step(float dt, const std::vector<Capsule>& tools) {
  if(frags_.empty()) return;
  const bool rebuilt = dirty_;
  if(dirty_) rebuild();
  updateSpheres();
  bool stale = rebuilt || lastBuild_.size() != x_.size();
  for(uint32_t i = 0; !stale && i < x_.size(); i++) {
    const glm::vec3 d = x_[i] - lastBuild_[i];
    stale             = glm::dot(d, d) > 0.25f * skin_ * skin_;
  }
  if(stale) findPairs();

  for(auto& b : bodies_) b.F = b.mass * (gravity - airDrag * b.v), b.T = glm::vec3(0.0f);
  for(auto& f : frags_) f.load = 0.0f;

  // 接触力 (i が j 側から n 方向に受ける)。質量に対して硬すぎると発散するので、ばねと減衰は m_eff から上限を決める
  const float kCap = 0.09f / (dt * dt), cCap = 0.15f / dt;
  auto contact = [&](float overlap, const glm::vec3& n, const glm::vec3& vrel, float mEff) {
    const float k   = std::min(stiffness, kCap * mEff);
    const float c   = std::min(2.0f * damping * std::sqrt(k * mEff), cCap * mEff);
    const float vn  = glm::dot(vrel, n);
    const float fn  = std::max(0.0f, k * overlap - c * vn);
    const glm::vec3 vt = vrel - vn * n;
    const float s   = glm::length(vt);
    glm::vec3 force = fn * n;
    if(s > 1e-6f) force -= std::min(friction * fn, cCap * mEff * s) * (vt / s);
    return force;
  };
  // 1 つの剛体は同時に多くの球で接触するので、有効質量は質量を接触数で割る (剛体全体の硬さと減衰が安定な範囲に収まる)
  auto effMass = [](const Body& b) { return b.mass / float(std::max(b.contacts, 4u)); };

  // 組ごとの力を並列に求めてから、順に足し込む (結果がスレッド数に依存しないようにする)
  pairForce_.resize(pairs_.size());
#pragma omp parallel for schedule(static)
  for(int64_t k = 0; k < int64_t(pairs_.size()); k++) {
    const auto [i, j] = pairs_[size_t(k)];
    const Fragment &fi = frags_[owner_[i]], &fj = frags_[owner_[j]];
    pairForce_[size_t(k)] = glm::vec3(0.0f);
    const glm::vec3 d = x_[i] - x_[j];
    const float d2 = glm::dot(d, d), rr = fi.radius + fj.radius;
    if(d2 >= rr * rr || d2 < 1e-14f) continue;
    const float dist = std::sqrt(d2);
    const float ma = effMass(bodies_[fi.body]), mb = effMass(bodies_[fj.body]);
    pairForce_[size_t(k)] = contact(rr - dist, d / dist, v_[i] - v_[j], ma * mb / (ma + mb));
  }
  for(size_t k = 0; k < pairs_.size(); k++) {
    const glm::vec3 force = pairForce_[k];
    if(force == glm::vec3(0.0f)) continue;
    const auto [i, j] = pairs_[k];
    Body &a = bodies_[frags_[owner_[i]].body], &b = bodies_[frags_[owner_[j]].body];
    const glm::vec3 p = x_[j] + glm::normalize(x_[i] - x_[j]) * frags_[owner_[j]].radius;
    a.counting++, b.counting++;
    a.F += force, a.T += glm::cross(p - a.x, force);
    b.F -= force, b.T -= glm::cross(p - b.x, force);
  }

  for(uint32_t i = 0; i < x_.size(); i++) {
    Fragment& f = frags_[owner_[i]];
    Body& b     = bodies_[f.body];
    const float r = f.radius;
    if(boundary) {
      const float d = boundary(x_[i]);
      if(d < r) {
        const float e = 1e-4f;
        glm::vec3 n(boundary(x_[i] + glm::vec3(e, 0, 0)) - boundary(x_[i] - glm::vec3(e, 0, 0)), boundary(x_[i] + glm::vec3(0, e, 0)) - boundary(x_[i] - glm::vec3(0, e, 0)),
                    boundary(x_[i] + glm::vec3(0, 0, e)) - boundary(x_[i] - glm::vec3(0, 0, e)));
        const float l = glm::length(n);
        if(l > 0.0f) {
          n /= l;
          const glm::vec3 force = contact(std::min(r - d, 2.0f * r), n, v_[i], effMass(b));
          b.counting++;
          b.F += force, b.T += glm::cross(x_[i] - n * r - b.x, force);
        }
      }
    }
    for(const auto& t : tools) {
      const glm::vec3 ab = t.b - t.a;
      const float len2   = glm::dot(ab, ab);
      const float s      = len2 > 0.0f ? glm::clamp(glm::dot(x_[i] - t.a, ab) / len2, 0.0f, 1.0f) : 0.0f;
      const glm::vec3 d  = x_[i] - (t.a + s * ab);
      const float d2 = glm::dot(d, d), rr = r + t.radius;
      if(d2 >= rr * rr || d2 < 1e-14f) continue;
      const float dist      = std::sqrt(d2);
      const glm::vec3 n     = d / dist;
      const glm::vec3 force = contact(std::min(rr - dist, 2.0f * r), n, v_[i] - t.velocity, effMass(b));
      b.counting++;
      b.F += force, b.T += glm::cross(x_[i] - n * r - b.x, force);
      f.load += glm::length(force);
    }
  }

  for(auto& b : bodies_) {
    b.contacts = b.counting, b.counting = 0;
    b.v += dt * b.F / b.mass;
    const float s = glm::length(b.v);
    if(s > maxSpeed) b.v *= maxSpeed / s;
    b.x += dt * b.v;
    b.L = (b.L + dt * b.T) * std::max(0.0f, 1.0f - airDrag * dt);
    const glm::mat3 R = glm::mat3_cast(b.q);
    b.w               = R * b.invI * glm::transpose(R) * b.L;
    const float ws    = glm::length(b.w), wmax = maxSpeed / b.reach; // 小さな欠片が高速に回らないように
    if(ws > wmax) b.w *= wmax / ws, b.L *= wmax / ws;
    const float a     = std::min(ws, wmax) * dt;
    if(a > 1e-9f) b.q = glm::normalize(glm::angleAxis(a, glm::normalize(b.w)) * b.q);
  }

  // 結合の破断
  for(auto& bd : bonds_) {
    if(!bd.intact) continue;
    if(std::max(frags_[bd.a].load, frags_[bd.b].load) > bd.strength) {
      bd.intact = false;
      broken_++;
      dirty_ = true;
    }
  }
}

} // namespace nebula
