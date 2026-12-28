#pragma once

#include <cstdint>
#include <functional>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <vector>

namespace nebula {

// 事前分割した欠片を結合 (bond) でつないだ剛体の計算 (CPU, SI 単位)。脆い固体の破壊用。
// MPM の格子は 1 つの速度場なので、触れ合う欠片がくっつき、割れた面が開かない。ここでは欠片を球の集まりの剛体として扱い、
// 接触はばね・ダッシュポット + クーロン摩擦 (DEM)。結合が無事な欠片どうしは 1 つの剛体で、道具から受ける力が結合の強さを超えると切れて分かれる。
// 使わなければ他の計算には影響しない。
class FragmentSolver {
public:
  struct Capsule { // 動きを指定する道具。a == b なら球
    glm::vec3 a, b;
    float radius;
    glm::vec3 velocity{0.0f};
  };

  glm::vec3 gravity{0.0f, 0.0f, -9.8f};
  float stiffness   = 1500.0f; // 接触のばね定数 [N/m]。軽い欠片では安定な範囲に自動で下げる
  float damping     = 0.5f;    // 接触の減衰比
  float friction    = 0.7f;    // クーロン摩擦係数
  float airDrag     = 1.0f;    // 速度の減衰 [1/s]
  float maxSpeed    = 1.5f;    // 速さの上限 [m/s] (道具に挟まれた欠片が飛び出すのを抑える)
  // 静止した境界の符号付き距離 (正 = 自由空間)。空なら境界なし
  std::function<float(const glm::vec3&)> boundary;

  // 欠片は最初の step の前にすべて追加する。points は初期のワールド座標、各点は半径 radius・質量 pointMass の球。戻り値は欠片の番号
  uint32_t addFragment(const std::vector<glm::vec3>& points, float radius, float pointMass);
  // 2 つの欠片を結合する。どちらかが道具から受ける力が strength [N] を超えると切れる
  void addBond(uint32_t a, uint32_t b, float strength);

  void step(float dt, const std::vector<Capsule>& tools);

  uint32_t fragmentCount() const { return uint32_t(frags_.size()); }
  uint32_t sphereCount() const { return uint32_t(rest_.size()); }
  // 欠片の剛体変換: 現在の位置 = q * 初期のワールド座標 + t
  void pose(uint32_t f, glm::quat& q, glm::vec3& t) const;
  glm::vec3 velocityAt(uint32_t f, const glm::vec3& rest) const;
  uint32_t bodyOf(uint32_t f) const { return frags_[f].body; }
  uint32_t brokenBonds() const { return broken_; }
  bool isDetached(uint32_t f) const; // 結合がすべて切れた (または持たない) か
  bool isCracked(uint32_t f) const;  // 切れた結合が 1 つでもあるか

private:
  struct Fragment {
    uint32_t first, count; // 球の範囲
    float radius, pointMass;
    uint32_t body = 0;
    glm::quat q{1, 0, 0, 0}; // 剛体の座標系への変換: q * rest + t
    glm::vec3 t{0.0f};
    float load = 0.0f; // この step で道具から受けた力 [N]
    std::vector<uint32_t> bonds;
  };
  struct Body {
    glm::vec3 x{0.0f}, v{0.0f}, L{0.0f}, w{0.0f}, F{0.0f}, T{0.0f};
    glm::quat q{1, 0, 0, 0};
    glm::mat3 invI{0.0f}; // 剛体の座標系
    float mass = 0.0f, reach = 0.0f; // 質量、重心からいちばん遠い球までの距離
    uint32_t contacts = 0, counting = 0; // 同時に接触している球の数 (前の step / 集計中)
    std::vector<uint32_t> frags;
  };
  struct Bond {
    uint32_t a, b;
    float strength;
    bool intact;
  };

  void rebuild();                     // 結合の連結成分ごとに剛体を作り直す
  void updateSpheres();               // 球のワールド座標と速度
  void findPairs();                   // 近接する球の組
  void refreshBody(Body& b);          // 質量・重心・慣性

  std::vector<Fragment> frags_;
  std::vector<Body> bodies_;
  std::vector<Bond> bonds_;
  std::vector<glm::vec3> rest_, x_, v_, lastBuild_;
  std::vector<uint32_t> owner_;       // 球 → 欠片
  std::vector<std::pair<uint32_t, uint32_t>> pairs_;
  std::vector<glm::vec3> pairForce_;
  float maxRadius_ = 0.0f, skin_ = 0.0f;
  uint32_t broken_ = 0;
  bool dirty_      = true;
};

} // namespace nebula
