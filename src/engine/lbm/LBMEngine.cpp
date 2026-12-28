#include "engine/lbm/LBMEngine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

#include "engine/lbm/LBMOutput.h"

namespace nebula {

namespace {

bool isFiniteVal(double v) { return std::isfinite(v); }
bool isFiniteVal3(const std::array<double, 3>& v) { return isFiniteVal(v[0]) && isFiniteVal(v[1]) && isFiniteVal(v[2]); }

void normalizeConfig(LBMConfig& cfg) {
  const LBMLatticeInfo& info = lbmLatticeInfo(cfg.lattice);
  if(info.dim == 2) {
    cfg.nz          = 1;
    cfg.tiles[2]    = 1;
    cfg.periodic[2] = true;
  }
}

std::array<int, 3> haloVec(const LBMLatticeInfo& info) {
  return {info.maxSpeed, info.maxSpeed, info.dim == 3 ? info.maxSpeed : 0};
}

// 軸方向のタイル分割 (原点, サイズ) を返す
std::vector<std::pair<int, int>> splitAxis(int n, int tiles) {
  std::vector<std::pair<int, int>> out;
  const int base = n / tiles, rem = n % tiles;
  int pos = 0;
  for(int t = 0; t < tiles; ++t) {
    const int size = base + (t < rem ? 1 : 0);
    out.push_back({pos, size});
    pos += size;
  }
  return out;
}

float decodeHalf(uint16_t h) {
  const uint32_t sign = (h >> 15) & 1u;
  const uint32_t exp  = (h >> 10) & 0x1fu;
  const uint32_t frac = h & 0x3ffu;
  float v;
  if(exp == 0) {
    v = std::ldexp(static_cast<float>(frac) / 1024.0f, -14);
  } else if(exp == 31) {
    v = frac ? std::numeric_limits<float>::quiet_NaN()
             : std::numeric_limits<float>::infinity();
  } else {
    v = std::ldexp(1.0f + static_cast<float>(frac) / 1024.0f, static_cast<int>(exp) - 15);
  }
  return sign ? -v : v;
}

// Collider バッファのレイアウト: ColliderPrimitive 64 個分の後ろに
// プリミティブごとの世界座標 AABB (mn, mx の 6 float) を置く。
// lbm_collider.comp の primSdf が棄却に使う (平面・メッシュ SDF は
// +-inf)。ワード添字はプリミティブが ci*24、AABB が 1536 + ci*6。
constexpr size_t kColliderBufferBytes =
    64 * sizeof(ColliderPrimitive) + 64 * 6 * sizeof(float);

// Collider プリミティブの世界座標 AABB [m]。平面 (無限) とメッシュ SDF
// (ローカル範囲がここでは分からない) は false (全領域 dispatch に戻す)。
bool colliderWorldAABB(const ColliderPrimitive& c, glm::vec3& mn, glm::vec3& mx) {
  const glm::vec3 pos(c.px, c.py, c.pz);
  switch(static_cast<ColliderType>(c.type)) {
    case ColliderType::SPHERE:
      mn = pos - glm::vec3(c.radius);
      mx = pos + glm::vec3(c.radius);
      return true;
    case ColliderType::CAPSULE: {
      const glm::vec3 end = pos + glm::vec3(c.nx, c.ny, c.nz);
      mn = glm::min(pos, end) - glm::vec3(c.radius);
      mx = glm::max(pos, end) + glm::vec3(c.radius);
      return true;
    }
    case ColliderType::BOX: {
      const glm::mat3 r = glm::mat3_cast(glm::quat(c.qw, c.qx, c.qy, c.qz));
      const glm::vec3 half(c.nx, c.ny, c.nz);
      glm::vec3 ext(0.0f);
      for(int row = 0; row < 3; ++row)
        for(int col = 0; col < 3; ++col) ext[row] += std::abs(r[col][row]) * half[col];
      mn = pos - ext;
      mx = pos + ext;
      return true;
    }
    case ColliderType::CYLINDER: {
      const glm::vec3 axis =
          glm::quat(c.qw, c.qx, c.qy, c.qz) * glm::vec3(0.0f, 0.0f, 1.0f);
      glm::vec3 ext(0.0f);
      for(int i = 0; i < 3; ++i)
        ext[i] = c.nz * std::abs(axis[i]) +
                 c.radius * std::sqrt(std::max(0.0f, 1.0f - axis[i] * axis[i]));
      mn = pos - ext;
      mx = pos + ext;
      return true;
    }
    default:
      return false; // PLANE / MESH_SDF
  }
}

// Collider プリミティブ同士が flags 再構築の結果 (固体判定 + 壁速度場)
// を変えない同値かどうか。lbm_collider.comp が読むフィールドだけを
// 比べる (restitution / friction / pad3 は LBM では未使用):
//   - 平面・球・カプセルは姿勢・角速度フィールドを読まない
//   - 箱・メッシュ SDF は姿勢クォータニオンの符号反転が同値
//   - 円柱は軸方向 (符号反転含む) が一致すれば軸まわり回転は形状不変。
//     軸の一致だけ float の再計算誤差を許して 1e-6 許容差で判定する
//     (SDF の変化は半径 x 1e-6 程度で、セル判定が変わるのは中心が
//     表面からその距離内にある場合だけ)
bool colliderEquivalent(const ColliderPrimitive& a, const ColliderPrimitive& b) {
  if(a.type != b.type) return false;
  auto eq3 = [](float x0, float y0, float z0, float x1, float y1, float z1) {
    return x0 == x1 && y0 == y1 && z0 == z1;
  };
  if(!eq3(a.px, a.py, a.pz, b.px, b.py, b.pz)) return false;
  if(!eq3(a.vx, a.vy, a.vz, b.vx, b.vy, b.vz)) return false;
  auto quatEq = [&]() {
    return (a.qx == b.qx && a.qy == b.qy && a.qz == b.qz && a.qw == b.qw) ||
           (a.qx == -b.qx && a.qy == -b.qy && a.qz == -b.qz && a.qw == -b.qw);
  };
  auto omegaEq = [&]() { return eq3(a.wx, a.wy, a.wz, b.wx, b.wy, b.wz); };
  switch(static_cast<ColliderType>(a.type)) {
    case ColliderType::PLANE:
      return eq3(a.nx, a.ny, a.nz, b.nx, b.ny, b.nz);
    case ColliderType::SPHERE:
      return a.radius == b.radius;
    case ColliderType::CAPSULE:
      return a.radius == b.radius && eq3(a.nx, a.ny, a.nz, b.nx, b.ny, b.nz);
    case ColliderType::BOX:
      return eq3(a.nx, a.ny, a.nz, b.nx, b.ny, b.nz) && quatEq() && omegaEq();
    case ColliderType::CYLINDER: {
      if(a.radius != b.radius || a.nz != b.nz || !omegaEq()) return false;
      const glm::vec3 axisA =
          glm::quat(a.qw, a.qx, a.qy, a.qz) * glm::vec3(0.0f, 0.0f, 1.0f);
      glm::vec3 axisB =
          glm::quat(b.qw, b.qx, b.qy, b.qz) * glm::vec3(0.0f, 0.0f, 1.0f);
      if(glm::dot(axisA, axisB) < 0.0f) axisB = -axisB;
      const glm::vec3 diff = glm::abs(axisA - axisB);
      return diff.x <= 1e-6f && diff.y <= 1e-6f && diff.z <= 1e-6f;
    }
    case ColliderType::MESH_SDF:
      return eq3(a.nx, a.ny, a.nz, b.nx, b.ny, b.nz) && a.radius == b.radius &&
             a.pad0 == b.pad0 && a.pad1 == b.pad1 && a.pad2 == b.pad2 &&
             quatEq() && omegaEq();
  }
  return false;
}

const char* latticeDefine(LBMLattice lattice) {
  switch(lattice) {
    case LBMLattice::D2Q5: return "LBM_LATTICE_D2Q5";
    case LBMLattice::D2Q9: return "LBM_LATTICE_D2Q9";
    case LBMLattice::D2Q13: return "LBM_LATTICE_D2Q13";
    case LBMLattice::D2Q17: return "LBM_LATTICE_D2Q17";
    case LBMLattice::D2Q21: return "LBM_LATTICE_D2Q21";
    case LBMLattice::D3Q7: return "LBM_LATTICE_D3Q7";
    case LBMLattice::D3Q13: return "LBM_LATTICE_D3Q13";
    case LBMLattice::D3Q15: return "LBM_LATTICE_D3Q15";
    case LBMLattice::D3Q19: return "LBM_LATTICE_D3Q19";
    case LBMLattice::D3Q27: return "LBM_LATTICE_D3Q27";
    case LBMLattice::D3Q33: return "LBM_LATTICE_D3Q33";
    case LBMLattice::D3Q39: return "LBM_LATTICE_D3Q39";
  }
  return "LBM_LATTICE_D3Q19";
}


// ── 分割バッファ計画 (Phase 2 項目1) ────────────────────────────────────────
// 論理バッファが単一 SSBO 上限 (config.maxBufferBytes、0=自動で約 4 GiB)
// を超える場合だけ分割 variant を使う。チャンクは上限以下の最大の 2 の冪
// (最大 1 GiB)。分布関数は plane ごと、他は線形にチャンク化する
// (シェーダー側は lbm_common.glsl)。既定構成では分割せず従来どおり。
constexpr size_t kAutoSplitThreshold = (size_t(4) << 30) - 1; // 約 4 GiB
constexpr size_t kMaxChunkBytes      = size_t(1) << 30;       // 1 GiB
constexpr size_t kMinMaxBufferBytes  = 64;
// 全体セル数上限: macro / 初期場の vec4 ワード添字 globalIndex*4 が
// uint32 に収まる範囲 (分割時も維持。docs/LBM.md 上限表参照)
constexpr size_t kMaxCells = std::numeric_limits<uint32_t>::max() / 4;
// タイル内部セル数上限 (分割時): 内部添字 uint32 + dispatch gid の
// 65535*256 スレッド分の余裕
constexpr size_t kMaxInternalCells =
    std::numeric_limits<uint32_t>::max() - size_t(65535) * 256;

size_t ceilDivSize(size_t a, size_t b) { return (a + b - 1) / b; }
size_t floorPow2Size(size_t v) {
  size_t p = 1;
  while(p <= v / 2) p <<= 1;
  return p;
}
int log2Pow2Size(size_t v) { // v は 2 の冪、最大 1 GiB
  int k = 0;
  while((size_t(1) << k) < v) ++k;
  return k;
}

struct SplitPlan {
  bool split        = false;
  size_t threshold  = 0; // 単一バッファ上限
  size_t chunkBytes = 0; // 2 の冪、最大 1 GiB
  int chunkLog2     = 0;
};

// 格納形式ごとの plane 数・要素バイト数。native16 は FP16 native 格納か
// (FP32 では false 固定)。補助バッファ要素は native16 で 2、それ以外 4。
struct BufferLayout {
  size_t planes   = 0;
  size_t distElem = 4;
  size_t auxElem  = 4;
};
BufferLayout bufferLayout(const LBMConfig& cfg, const LBMLatticeInfo& info,
                          bool native16) {
  BufferLayout layout;
  const bool native = native16 && cfg.storage == LBMStorage::FP16;
  layout.planes     = (cfg.storage == LBMStorage::FP32 || native)
                          ? static_cast<size_t>(info.q)
                          : static_cast<size_t>((info.q + 1) / 2);
  layout.distElem   = native ? 2 : 4;
  layout.auxElem    = native ? 2 : 4;
  return layout;
}

// sparse blocks 有効時は内部 x 寸法をブロック一辺の倍数へパディングする
// (行テーブル引きを除算なしにするため。lbm_common.glsl 参照)。
// 無効時はそのまま返す。
int sparsePaddedInternalX(const LBMConfig& cfg, int internalX) {
  if(cfg.sparseBlockSize <= 0) return internalX;
  const int bs = cfg.sparseBlockSize;
  return ((internalX + bs - 1) / bs) * bs;
}

std::vector<size_t> tileInternalCells(const LBMConfig& cfg,
                                      const LBMLatticeInfo& info) {
  const auto hv = haloVec(info);
  std::vector<size_t> out;
  for(const auto& sz : splitAxis(cfg.nz, cfg.tiles[2]))
    for(const auto& sy : splitAxis(cfg.ny, cfg.tiles[1]))
      for(const auto& sx : splitAxis(cfg.nx, cfg.tiles[0]))
        out.push_back(static_cast<size_t>(
                          sparsePaddedInternalX(cfg, sx.second + 2 * hv[0])) *
                      static_cast<size_t>(sy.second + 2 * hv[1]) *
                      static_cast<size_t>(sz.second + 2 * hv[2]));
  return out;
}

size_t totalBrickCount(const LBMConfig& cfg) {
  const int bs = cfg.brickSize;
  return static_cast<size_t>((cfg.nx + bs - 1) / bs) *
         static_cast<size_t>((cfg.ny + bs - 1) / bs) *
         static_cast<size_t>((cfg.nz + bs - 1) / bs);
}

// slow_list (slow セルだけ別 dispatch) の既定有効条件。実 GPU 実測
// (RTX 3060、256^3) で cavity AA_FP16 +69% / zouhe AA_FP16 +34% だが
// AB では -7〜8% のため、既定は AA + FP16 のみに限定する。sparse
// (brick リスト dispatch と担当セル集合が二重になる) と domain
// decomposition (タイルごとの slow リスト・halo 担当が未実装) では
// 従来経路にフォールバックする。Collider 併用時は flags が毎ステップ
// 変わるため、リストを毎ステップ GPU 構築する (lbm_slowlist.comp の
// count/prefix/scatter + indirect dispatch)。validateConfig は
// Collider の有無を知らないため、ここでは cfg だけで決まる条件を返す。
// Collider 併用 slow_list の補助バッファ量: indirect 引数 + 総数 +
// workgroup ごとの count/offset (lbm_slowlist.comp 参照)
size_t slowAuxBytesFor(size_t cells) {
  return (4 + ceilDivSize(cells, 256)) * sizeof(uint32_t);
}

bool slowListEligible(const LBMConfig& cfg) {
  // sparse blocks (真の疎確保) では slow リスト容量 4 B/cell の密確保が
  // 省メモリの趣旨に反するため無効化する (dispatch 省略は brickSize との
  // 併用で代替する)
  return cfg.streaming == LBMStreaming::AA &&
         cfg.storage == LBMStorage::FP16 && cfg.brickSize == 0 &&
         cfg.sparseBlockSize == 0 &&
         cfg.tiles[0] == 1 && cfg.tiles[1] == 1 && cfg.tiles[2] == 1;
}

// sparse blocks の行テーブルバイト数 (単一タイル前提。エントリ数は
// (パディング済み内部 x 寸法 / 一辺) x 内部 y 寸法 x 内部 z 寸法で、
// 4/bs B/cell)。無効時は 0。
size_t sparseBlockTableBytes(const LBMConfig& cfg, const LBMLatticeInfo& info) {
  if(cfg.sparseBlockSize <= 0) return 0;
  const auto hv = haloVec(info);
  const size_t bs = static_cast<size_t>(cfg.sparseBlockSize);
  const size_t nbX =
      static_cast<size_t>(sparsePaddedInternalX(cfg, cfg.nx + 2 * hv[0])) / bs;
  const size_t iy = static_cast<size_t>(cfg.ny + 2 * hv[1]);
  const size_t iz = static_cast<size_t>(cfg.nz + 2 * hv[2]);
  return nbX * iy * iz * sizeof(uint32_t);
}

// 分割するか決める。判定対象は init() 時点で分かる論理バッファ
// (分布関数・flags・macro 予約分・brick・固体力) と、引数で渡された
// 初期場 / Collider バッファ。後から追加されるバッファ (Collider を
// init 後に有効化、メッシュ SDF、初期場を init 後に設定) が単一上限を
// 超える場合は、確保時に理由付きエラーにする。
// distCells: タイルごとの分布関数セル数 (sparse blocks 時は圧縮セル数。
// 空なら internals と同じ密確保として扱う)
SplitPlan planSplit(const LBMConfig& cfg, const LBMLatticeInfo& info, size_t cells,
                    const std::vector<size_t>& internals, bool native16,
                    bool includeCollider, bool includeInitField,
                    bool includeSlowList,
                    const std::vector<size_t>& distCells = {}) {
  SplitPlan plan;
  plan.threshold  = cfg.maxBufferBytes != 0 ? cfg.maxBufferBytes : kAutoSplitThreshold;
  plan.chunkBytes = std::min(floorPow2Size(plan.threshold), kMaxChunkBytes);
  plan.chunkLog2  = log2Pow2Size(plan.chunkBytes);
  const BufferLayout layout = bufferLayout(cfg, info, native16);
  auto exceeds = [&](size_t bytes) { return bytes > plan.threshold; };
  for(size_t ti = 0; ti < internals.size(); ++ti) {
    const size_t internal = internals[ti];
    const size_t distCell = distCells.empty() ? internal : distCells[ti];
    if(exceeds(layout.planes * distCell * layout.distElem)) plan.split = true;
    if(exceeds(ceilDivSize(internal, layout.auxElem) * layout.auxElem)) plan.split = true;
    if(includeCollider) {
      if(exceeds(internal * 12)) plan.split = true; // wallVel
      if(exceeds(ceilDivSize(internal, layout.auxElem) * layout.auxElem))
        plan.split = true; // baseFlags
    }
  }
  if(exceeds(sparseBlockTableBytes(cfg, info))) plan.split = true;
  if(exceeds(cells * 16)) plan.split = true; // macro (遅延確保だが予約する)
  if(includeInitField && exceeds(cells * 16)) plan.split = true;
  if(cfg.brickSize > 0 && exceeds(totalBrickCount(cfg) * 12)) plan.split = true;
  if(cfg.computeSolidForce) {
    if(exceeds(cells * 12)) plan.split = true; // force scratch
    if(exceeds(ceilDivSize(cells, 256) * 16)) plan.split = true; // partials
  }
  if(includeCollider && exceeds(kColliderBufferBytes)) plan.split = true;
  // slow リストは担当セル線形添字 uint32 × 全セル分を上限に確保する
  if(includeSlowList && exceeds(cells * 4)) plan.split = true;
  if(includeSlowList && includeCollider && exceeds(slowAuxBytesFor(cells)))
    plan.split = true; // slow 補助 (indirect + group offset)
  return plan;
}

// 線形チャンク化する論理バッファの bindless 本数
size_t linearChunkCount(size_t bytes, size_t elem, const SplitPlan& plan) {
  const size_t actual = ceilDivSize(std::max(bytes, elem), elem) * elem;
  return plan.split ? ceilDivSize(actual, plan.chunkBytes) : 1;
}

// bindless 本数の総数。macro は遅延確保だが予約して数える。初期場は
// 必要なことが分かっている場合だけ数える (init 後に設定されて予算を
// 超える場合はその時点で理由付きエラー)。
size_t countBindless(const LBMConfig& cfg, const LBMLatticeInfo& info, size_t cells,
                     const std::vector<size_t>& internals, bool native16,
                     const SplitPlan& plan, bool colliders, bool includeInitField,
                     size_t extraChunks, bool includeSlowList,
                     const std::vector<size_t>& distCells = {}) {
  const BufferLayout layout = bufferLayout(cfg, info, native16);
  const size_t nDistBuf     = (cfg.streaming == LBMStreaming::AB) ? 2 : 1;
  size_t total              = extraChunks;
  for(size_t ti = 0; ti < internals.size(); ++ti) {
    const size_t internal = internals[ti];
    const size_t distCell = distCells.empty() ? internal : distCells[ti];
    size_t distChunks = 1;
    if(plan.split) {
      const size_t chunkElems = plan.chunkBytes / layout.distElem;
      distChunks              = layout.planes * ceilDivSize(distCell, chunkElems);
    }
    total += nDistBuf * distChunks;
    total += linearChunkCount(internal, layout.auxElem, plan); // flags
    if(colliders) {
      total += linearChunkCount(internal, layout.auxElem, plan);      // baseFlags
      total += linearChunkCount(internal * 12, layout.auxElem, plan); // wallVel
    }
  }
  total += linearChunkCount(cells * 16, layout.auxElem, plan); // macro 予約
  if(includeInitField) total += linearChunkCount(cells * 16, layout.auxElem, plan);
  if(cfg.brickSize > 0)
    total += linearChunkCount(totalBrickCount(cfg) * 12, layout.auxElem, plan);
  if(cfg.sparseBlockSize > 0)
    total += linearChunkCount(sparseBlockTableBytes(cfg, info),
                              layout.auxElem, plan);
  if(cfg.computeSolidForce) {
    total += linearChunkCount(cells * 12, layout.auxElem, plan);
    total += linearChunkCount(ceilDivSize(cells, 256) * 16, layout.auxElem, plan);
  }
  if(colliders)
    total += linearChunkCount(kColliderBufferBytes, layout.auxElem, plan);
  if(cfg.massCorrectionInterval > 0)
    total += linearChunkCount((2 + ceilDivSize(cells, 256)) * sizeof(uint32_t),
                              layout.auxElem, plan); // 質量補正補助
  if(includeSlowList) {
    total += linearChunkCount(cells * 4, layout.auxElem, plan);
    if(colliders)
      total += linearChunkCount(slowAuxBytesFor(cells), layout.auxElem, plan);
  }
  return total;
}

std::string bindlessBudgetMessage(size_t buffers) {
  return "bindless buffer count would be " + std::to_string(buffers) +
         ", exceeding MAX_BINDLESS_BUFFERS (" +
         std::to_string(MAX_BINDLESS_BUFFERS) +
         "); increase config.maxBufferBytes (larger chunks), reduce tiles, "
         "or disable auxiliary features (colliders / solid force / sparse)";
}

} // namespace

void LBMEngine::validateConfig(const LBMConfig& cfgIn) {
  LBMConfig cfg = cfgIn;
  normalizeConfig(cfg);
  const LBMLatticeInfo& info = lbmLatticeInfo(cfg.lattice);
  const std::string name       = info.name;
  auto fail = [](const std::string& msg) { throw std::runtime_error("LBMEngine: " + msg); };

  if(cfg.nx < 1 || cfg.ny < 1 || cfg.nz < 1) fail("grid size must be positive");
  if(!isFiniteVal(cfg.tau) || cfg.tau <= 0.5) fail("tau must be finite and > 0.5");
  if(!isFiniteVal(cfg.lesCs) || cfg.lesCs < 0.0) fail("lesCs must be finite and >= 0");
  if(!isFiniteVal3(cfg.bodyForce)) fail("bodyForce must be finite");
  if(!isFiniteVal3(cfg.solidVelocity)) fail("solidVelocity must be finite");
  for(int f = 0; f < 6; ++f) {
    const auto& face = cfg.faces[f];
    if(!isFiniteVal3(face.velocity)) fail("face velocity must be finite");
    if(face.type == LBMFaceBC::ZouHeDensity && (!isFiniteVal(face.density) || face.density <= 0.0))
      fail("Zou-He density must be finite and > 0");
    if(face.spongeWidth < 0) fail("spongeWidth must be >= 0");
    if(!isFiniteVal(face.spongeStrength) || face.spongeStrength < 0.0 ||
       face.spongeStrength > 1.0)
      fail("spongeStrength must be finite and in [0, 1]");
    if(face.spongeWidth > 0) {
      const int axis = f / 2;
      const int dimsF[3] = {cfg.nx, cfg.ny, cfg.nz};
      if(axis >= info.dim || cfg.periodic[axis])
        fail("sponge layer cannot be set on a periodic face");
      if(face.spongeStrength <= 0.0)
        fail("spongeStrength must be > 0 when spongeWidth > 0");
      if(face.spongeWidth > dimsF[axis])
        fail("spongeWidth exceeds the domain extent on its axis");
      if(!isFiniteVal(face.density) || face.density <= 0.0)
        fail("sponge reference density (face density) must be finite and > 0");
    }
  }
  if(cfg.collision == LBMCollision::Regularized && !info.isotropy4)
    fail(name + " lacks 4th-order isotropy; regularized collision is not valid "
                "(use BGK/TRT, or a lattice with 4th-order isotropy)");
  if(cfg.collision == LBMCollision::RecursiveRegularized && !info.isotropy4)
    fail(name + " lacks 4th-order isotropy; recursive regularized collision is not "
                "valid (the Hermite reconstruction of the non-equilibrium stress "
                "needs 4th-order isotropy; use BGK/TRT, or a lattice with "
                "4th-order isotropy)");
  if(cfg.les && !info.isotropy4)
    fail(name + " lacks 4th-order isotropy; Smagorinsky LES stress estimate is not valid");
  for(int axis = 0; axis < info.dim; ++axis) {
    if(cfg.periodic[axis]) continue;
    for(int side = 0; side < 2; ++side) {
      if(cfg.faces[axis * 2 + side].type == LBMFaceBC::Wall) continue;
      if(!info.zouHeOk)
        fail(name + " does not support Zou-He boundaries (diffusion lattice or "
                    "multi-speed lattice with max speed > 1; unknown populations "
                    "extend beyond one boundary layer). Use wall/periodic faces "
                    "or a max-speed-1 lattice (D2Q9/D3Q13/D3Q15/D3Q19/D3Q27)");
    }
  }
  if(cfg.brickSize < 0 || cfg.brickSize == 1) fail("brickSize must be 0 (disabled) or >= 2");
  if(cfg.massCorrectionInterval < 0)
    fail("massCorrectionInterval must be >= 0 (0 = disabled)");
  if(cfg.massCorrectionInterval > 0 && cfg.sparseBlockSize > 0)
    fail("massCorrectionInterval cannot be combined with sparseBlockSize "
         "(the mass passes are not verified on compact storage)");
  if(cfg.massCorrectionInterval > 0 && cfg.brickSize > 0)
    fail("massCorrectionInterval cannot be combined with sparse brickSize "
         "(the mass reduction walks the owned cell set, which the brick "
         "dispatch does not cover)");
  const bool decomposed = cfg.tiles[0] > 1 || cfg.tiles[1] > 1 || cfg.tiles[2] > 1;
  if(cfg.sparseBlockSize != 0) {
    const int bs = cfg.sparseBlockSize;
    if(bs < 4 || bs > 32 || (bs & (bs - 1)) != 0)
      fail("sparseBlockSize must be 0 (disabled) or a power of two in [4, 32] "
           "(got " + std::to_string(bs) + ")");
    if(bs < info.maxSpeed)
      fail("sparseBlockSize must be >= lattice max speed (" +
           std::to_string(info.maxSpeed) +
           ") so one-block dilation covers every neighbour slot");
    if(decomposed)
      fail("sparse blocks (sparseBlockSize) cannot be combined with domain "
           "decomposition (per-tile block tables and halo exchange between "
           "different compact layouts are not implemented)");
  }
  if(cfg.brickSize > 0 && decomposed)
    fail("sparse brick skipping cannot be combined with domain decomposition "
         "(the brick list is built in global coordinates and a brick may span "
         "tile boundaries, so per-tile dispatch would double-count or miss "
         "cells; per-tile brick lists are not implemented)");
  const int dims[3] = {cfg.nx, cfg.ny, cfg.nz};
  for(int axis = 0; axis < 3; ++axis) {
    if(cfg.tiles[axis] < 1) fail("tiles must be >= 1 on every axis");
    if(cfg.tiles[axis] > dims[axis]) fail("tiles exceed grid size on an axis");
    if(cfg.tiles[axis] > 1 && dims[axis] / cfg.tiles[axis] < info.maxSpeed)
      fail("tile size must be >= lattice max speed on decomposed axes "
           "(halo exchange covers one neighbour tile)");
  }
  if(cfg.maxBufferBytes != 0 && cfg.maxBufferBytes < kMinMaxBufferBytes)
    fail("maxBufferBytes must be 0 (automatic, ~4 GiB threshold) or >= " +
         std::to_string(kMinMaxBufferBytes) + " bytes (got " +
         std::to_string(cfg.maxBufferBytes) + ")");
  // 全体セル数上限 (分割時も維持): macro / 初期場の vec4 ワード添字
  // globalIndex*4 が uint32 に収まる範囲。積の溢れを避けて判定する。
  const size_t unx = static_cast<size_t>(cfg.nx);
  const size_t uny = static_cast<size_t>(cfg.ny);
  const size_t unz = static_cast<size_t>(cfg.nz);
  if(unx > kMaxCells / uny || unx * uny > kMaxCells / unz)
    fail("grid too large: total cells would exceed (2^32-1)/4 = " +
         std::to_string(kMaxCells) +
         " (macro / initial-field vec4 word indexing is uint32; "
         "split buffers do not lift this limit)");
  const size_t cells = unx * uny * unz;
  const auto hv      = haloVec(info);
  std::vector<size_t> internals;
  for(const auto& sx : splitAxis(cfg.nx, cfg.tiles[0]))
    for(const auto& sy : splitAxis(cfg.ny, cfg.tiles[1]))
      for(const auto& sz : splitAxis(cfg.nz, cfg.tiles[2])) {
        const size_t ix = static_cast<size_t>(
            sparsePaddedInternalX(cfg, sx.second + 2 * hv[0]));
        const size_t iy = static_cast<size_t>(sy.second + 2 * hv[1]);
        const size_t iz = static_cast<size_t>(sz.second + 2 * hv[2]);
        // 軸長異常: 座標は int、fast path の strideZ = ix*iy は int32
        if(ix > static_cast<size_t>(std::numeric_limits<int>::max()) ||
           iy > static_cast<size_t>(std::numeric_limits<int>::max()) ||
           iz > static_cast<size_t>(std::numeric_limits<int>::max()))
          fail("tile internal axis length exceeds int32 coordinate range");
        if(ix > static_cast<size_t>(std::numeric_limits<int>::max()) / iy)
          fail("tile internal ix*iy exceeds int32 range (fast-path strideZ); "
               "use domain decomposition along x/y or a less extreme aspect ratio");
        if(iz > kMaxInternalCells / (ix * iy))
          fail("tile internal cell count exceeds uint32 shader indexing "
               "(split-buffer limit is 2^32-1 minus dispatch headroom)");
        internals.push_back(ix * iy * iz);
      }
  // 分割判定は FP16 native / packed の両 variant で行う (validateConfig は
  // デバイスの native 対応を知らない)。両 variant とも分割する場合だけ
  // 内部セル数の旧上限 ((2^32-1)/Q、plane offset の溢れ防止) を外す。
  const bool variants[2] = {false, true};
  const int nVariants    = (cfg.storage == LBMStorage::FP16) ? 2 : 1;
  bool splitCertain      = true;
  size_t minBuffers      = std::numeric_limits<size_t>::max();
  for(int v = 0; v < nVariants; ++v) {
    const SplitPlan plan = planSplit(cfg, info, cells, internals, variants[v],
                                     false, false, slowListEligible(cfg));
    if(!plan.split) splitCertain = false;
    minBuffers = std::min(minBuffers, countBindless(cfg, info, cells, internals,
                                                    variants[v], plan, false,
                                                    false, 0,
                                                    slowListEligible(cfg)));
  }
  // sparse blocks では分布関数の実確保量がマスク依存で validateConfig
  // からは分からないため、plane offset 上限と bindless 予算は init() が
  // 圧縮セル数で再検査する (ここでは密確保前提の保守的判定をしない)
  if(cfg.sparseBlockSize == 0) {
    if(!splitCertain) {
      for(size_t internal : internals)
        if(internal > std::numeric_limits<uint32_t>::max() /
                          static_cast<size_t>(info.q))
          fail("tile internal cell count too large for uint32 plane-offset "
               "indexing without split buffers; set config.maxBufferBytes "
               "small enough to force split buffers (or use domain "
               "domain decomposition)");
    }
    if(minBuffers > MAX_BINDLESS_BUFFERS) fail(bindlessBudgetMessage(minBuffers));
  }
}

ShaderDefines LBMEngine::baseDefines() const {
  ShaderDefines defines;
  defines.push_back({latticeDefine(config.lattice), "1"});
  switch(config.collision) {
    case LBMCollision::BGK: defines.push_back({"LBM_COLLISION_BGK", "1"}); break;
    case LBMCollision::TRT: defines.push_back({"LBM_COLLISION_TRT", "1"}); break;
    case LBMCollision::Regularized:
      defines.push_back({"LBM_COLLISION_REGULARIZED", "1"});
      break;
    case LBMCollision::RecursiveRegularized:
      defines.push_back({"LBM_COLLISION_RECURSIVE_REGULARIZED", "1"});
      break;
  }
  defines.push_back({config.streaming == LBMStreaming::AA ? "LBM_STREAMING_AA"
                                                            : "LBM_STREAMING_AB",
                     "1"});
  if(config.storage == LBMStorage::FP16) {
    defines.push_back({"LBM_STORAGE_FP16", "1"});
    if(fp16Native_) defines.push_back({"LBM_FP16_NATIVE", "1"});
  } else {
    defines.push_back({"LBM_STORAGE_FP32", "1"});
  }
  if(config.les) defines.push_back({"LBM_LES", "1"});
  // sparse blocks (真の疎確保。既定 off。有効時は全 LBM カーネルが
  // lbmDistAddr 経由でブロック表を引くため auxDefines にも残す)
  if(config.sparseBlockSize > 0) defines.push_back({"LBM_SPARSE_BLOCKS", "1"});
  // 出口 sponge 層 (既定 off。有効な面だけ define を付け、step カーネルの
  // 衝突後・streaming 前に人口を参照平衡へ緩和する。設定は init 前に
  // 行うこと。既定構成では define が付かず従来と同一)
  if(hasSponge_) {
    defines.push_back({"LBM_SPONGE", "1"});
    for(int face = 0; face < 6; ++face) {
      const auto& fc = config.faces[face];
      if(fc.spongeWidth <= 0) continue;
      defines.push_back(
          {"LBM_SPONGE_FACE" + std::to_string(face) + "_WIDTH",
           std::to_string(fc.spongeWidth)});
      char buf[32];
      std::snprintf(buf, sizeof(buf), "%.9g", fc.spongeStrength);
      defines.push_back(
          {"LBM_SPONGE_FACE" + std::to_string(face) + "_STRENGTH", buf});
    }
  }
  // 分割バッファ (init() で確定。既定構成では付かず従来と同一 define 集合)
  if(split_) {
    defines.push_back({"LBM_SPLIT_BUFFERS", "1"});
    defines.push_back({"LBM_CHUNK_BYTES_LOG2", std::to_string(chunkLog2_)});
  }
  // 壁・固体 slow path の lean 化は既定 (実 GPU 実測で cavity
  // AA_FP16 +37% / AB_FP16 +45%、channel・sphere はほぼ不変。
  // docs/LBM.md)。極小ドメインでは自動で外れる。
  if(wallLeanEnabled()) defines.push_back({"LBM_WALL_LEAN", "1"});
  // Phase 1 切り分けベンチ専用 define (既定は空)
  for(const std::string& d : benchDefines) {
    const size_t eq = d.find('=');
    const std::string name = d.substr(0, eq);
    const std::string value = (eq == std::string::npos) ? "1" : d.substr(eq + 1);
    if(name.rfind("LBM_BENCH_", 0) != 0 && name != "LBM_WORKGROUP")
      throw std::runtime_error("LBMEngine::benchDefines: only LBM_BENCH_* and "
                               "LBM_WORKGROUP are allowed, got '" + name + "'");
    if(value.empty())
      throw std::runtime_error("LBMEngine::benchDefines: empty value in '" + d + "'");
    // slow_list の on/off はホスト側 dispatch 制御だけであり、シェーダー
    // define には渡さない (従来経路との A/B でシェーダーバイナリを
    // 同一に保つ。slow 側カーネルには LBM_SLOW_LIST_KERNEL を別途付ける)
    if(name == "LBM_BENCH_SLOW_LIST" || name == "LBM_BENCH_NO_SLOW_LIST")
      continue;
    defines.push_back({name, value});
  }
  return defines;
}

ShaderDefines LBMEngine::auxDefines() const {
  // baseDefines から step 専用 define を除く (理由は LBMEngine.h)。
  // bench define は lbm_common.glsl の人口読み書き (NO_FP16_CONVERT 等)
  // や collider (NO_PERIODIC_FAST) に効くものがあるため残す。
  ShaderDefines defines;
  for(const auto& d : baseDefines()) {
    const std::string& name = d.first;
    if(name.rfind("LBM_COLLISION_", 0) == 0) continue;
    if(name == "LBM_LES" || name == "LBM_WALL_LEAN") continue;
    if(name == "LBM_SPONGE" || name.rfind("LBM_SPONGE_FACE", 0) == 0)
      continue;
    defines.push_back(d);
  }
  return defines;
}

bool LBMEngine::hasBenchDefine(const char* name) const {
  for(const std::string& d : benchDefines)
    if(d == name || d.rfind(std::string(name) + "=", 0) == 0) return true;
  return false;
}

bool LBMEngine::implicitWallsEnabled() const {
  return config.preset == LBMPreset::Fast &&
         config.streaming == LBMStreaming::AA && !config.computeSolidForce &&
         config.brickSize == 0 && config.sparseBlockSize == 0 && !decomposed_ &&
         config.solidVelocity == std::array<double, 3>{0.0, 0.0, 0.0};
}

uint32_t LBMEngine::staticFaceMask() const {
  uint32_t mask = 0;
  for(int face = 0; face < 6; ++face)
    if(config.faces[face].type == LBMFaceBC::Wall &&
       config.faces[face].velocity == std::array<double, 3>{0.0, 0.0, 0.0})
      mask |= 1u << face;
  return mask;
}

bool LBMEngine::wallLeanEnabled() const {
  if(hasBenchDefine("LBM_BENCH_NO_WALL_LEAN")) return false;
  // lean slow path の周期巻き戻し補正は 1 回の加減前提。周期軸寸法が
  // 格子最大速度未満の極小ドメインでは従来 slow path に戻す
  // (以前は bench define 時に init で弾いていたが、既定化に伴い
  // 自動フォールバックにした。結果はどちらも同じ)。
  const LBMLatticeInfo& info = lbmLatticeInfo(config.lattice);
  const int dims[3]            = {config.nx, config.ny, config.nz};
  for(int axis = 0; axis < info.dim; ++axis)
    if(config.periodic[axis] && dims[axis] < info.maxSpeed) return false;
  return true;
}

bool LBMEngine::slowListActive() const {
  if(hasBenchDefine("LBM_BENCH_NO_SLOW_LIST")) return false;
  // フォールバック条件 (理由は slowListEligible のコメント参照)。
  // Collider 併用時はリストを毎ステップ GPU 構築するため対象に含む
  // (init 後に有効化した場合も、補助バッファ確保と variant 切替で
  // そのまま slow_list を使う。clearColliders() 後も GPU 構築経路の
  // まま flags に対応するリストを作る)。
  if(config.brickSize > 0) return false; // sparse
  if(config.sparseBlockSize > 0) return false; // 疎確保 (リスト容量が密)
  if(config.tiles[0] > 1 || config.tiles[1] > 1 || config.tiles[2] > 1)
    return false; // domain decomposition
  // 既定は AA + FP16 のみ (AB は実 GPU 実測で -7〜8%)。
  // LBM_BENCH_SLOW_LIST は他構成の再計測用に強制有効化する
  // (上記フォールバック条件との併用は init() で理由付きエラー)。
  if(hasBenchDefine("LBM_BENCH_SLOW_LIST")) return true;
  return slowListEligible(config);
}

LBMEngine::PipelineSet& LBMEngine::pipelines() { return pipelineCache_.at(variantKey_); }

ComputePipeline& LBMEngine::forceTargetPipeline() { return pipelines().step; }

void LBMEngine::createPipelines() {
  const ShaderDefines base = baseDefines();
  const ShaderDefines aux  = auxDefines(); // step 以外 (auxDefines 参照)
  ShaderDefines stepDefines = base;
  if(config.brickSize > 0) stepDefines.push_back({"LBM_SPARSE", "1"});
  if(config.computeSolidForce) stepDefines.push_back({"LBM_SOLID_FORCE", "1"});
  if(collidersEnabled_) stepDefines.push_back({"LBM_COLLIDERS", "1"});

  std::string key;
  for(const auto& d : stepDefines) key += d.first + "=" + d.second + ";";
  // slow_list の有無で stepFast/stepSlow の要否が変わるため key に含める
  // (Collider 有効化で従来経路へ戻る場合も variant が分かれる)
  if(slowListActive()) key += "slowlist=1;";
  if(implicitWallsEnabled()) key += "implicitwalls=1;";
  variantKey_ = key;
  if(pipelineCache_.count(key)) return; // variant キャッシュ命中
  PipelineSet& set = pipelineCache_[key];
  auto load = [&](ComputePipeline& k, const char* file, const ShaderDefines& defines) {
    k.init(device_, attrBuf_.descriptorSetLayout, shaderDir_ + "/" + file + ".spv", defines);
  };
  load(set.step, "lbm/lbm_step.comp", stepDefines);
  if(hasBenchDefine("LBM_BENCH_SPLIT_PIPELINE") || slowListActive()) {
    // fast/slow を別 pipeline・別 dispatch に分ける。slow_list 既定
    // (AA + FP16) では fast は全領域、slow はリスト分だけ dispatch
    // する。split_pipeline ベンチでは両方とも全領域 dispatch する。
    ShaderDefines fastDefines = stepDefines;
    fastDefines.push_back({"LBM_STEP_FAST_ONLY", "1"});
    load(set.stepFast, "lbm/lbm_step.comp", fastDefines);
    ShaderDefines slowDefines = stepDefines;
    slowDefines.push_back({"LBM_STEP_SLOW_ONLY", "1"});
    if(slowListActive()) {
      slowDefines.push_back({"LBM_SLOW_LIST_KERNEL", "1"});
      // Collider 併用時はリスト総数を GPU 補助バッファから読む
      if(collidersEnabled_)
        slowDefines.push_back({"LBM_SLOW_LIST_GPU_COUNT", "1"});
    }
    load(set.stepSlow, "lbm/lbm_step.comp", slowDefines);
  }
  if(hasZouHe_) load(set.zouHe, "lbm/lbm_zouhe.comp", aux);
  ShaderDefines macroDefines = aux;
  if(implicitWallsEnabled()) macroDefines.push_back({"LBM_IMPLICIT_WALLS", "1"});
  load(set.macro, "lbm/lbm_macroscopic.comp", macroDefines);
  load(set.init, "lbm/lbm_init.comp", aux);
  if(decomposed_) {
    load(set.halo, "lbm/lbm_halo.comp", aux);
    if(config.streaming == LBMStreaming::AA) {
      // AA 偶相後の pre-exchange (隣接タイル担当セルの opp スロットを
      // halo へ)。奇相後の post-exchange は通常版 (AB と同型) を使う。
      ShaderDefines preDefines = aux;
      preDefines.push_back({"LBM_HALO_AA_PRE", "1"});
      load(set.haloPre, "lbm/lbm_halo.comp", preDefines);
    }
  }
  if(!decomposed_) {
    ShaderDefines preDefines = aux;
    preDefines.push_back({"LBM_PERIODIC_HALO_PRE", "1"});
    load(set.periodicHaloPre, "lbm/lbm_periodic_halo.comp", preDefines);
    ShaderDefines postDefines = aux;
    postDefines.push_back({"LBM_PERIODIC_HALO_POST", "1"});
    load(set.periodicHaloPost, "lbm/lbm_periodic_halo.comp", postDefines);
  }
  if(config.computeSolidForce) load(set.reduce, "lbm/lbm_reduce.comp", aux);
  if(collidersEnabled_) {
    // 既定は物体 AABB だけ dispatch する版 (Phase 1 実測で速度が戻り、
    // 結果は全領域版と一致)。全領域版はフォールバック用に併せて持つ
    // (AABB 版は箱 dispatch 前提のため、フォールバック時に使えない)。
    load(set.collider, "lbm/lbm_collider.comp", aux);
    ShaderDefines aabbDefines = aux;
    aabbDefines.push_back({"LBM_COLLIDER_AABB", "1"});
    load(set.colliderAABB, "lbm/lbm_collider.comp", aabbDefines);
    // 印確定 pass (種別書き込みの後に近傍 flag で内部セル印 / 壁面のみ
    // 印を確定する。lbm_collider.comp の LBM_COLLIDER_MARKS 参照)
    ShaderDefines marksDefines = aux;
    marksDefines.push_back({"LBM_COLLIDER_MARKS", "1"});
    if(implicitWallsEnabled()) marksDefines.push_back({"LBM_IMPLICIT_WALLS", "1"});
    load(set.colliderMarks, "lbm/lbm_collider.comp", marksDefines);
    ShaderDefines marksAabbDefines = marksDefines;
    marksAabbDefines.push_back({"LBM_COLLIDER_AABB", "1"});
    load(set.colliderMarksAABB, "lbm/lbm_collider.comp", marksAabbDefines);
  }
}

uint32_t LBMEngine::addAuxBuffer(const std::string& name, size_t bytes,
                                 size_t& actualBytes,
                                 std::vector<std::string>& chunkNames) {
  const VkDeviceSize elem = fp16Native_ ? 2 : 4;
  actualBytes = ceilDivSize(std::max(bytes, static_cast<size_t>(elem)),
                            static_cast<size_t>(elem)) *
                static_cast<size_t>(elem);
  chunkNames.clear();
  if(!split_) {
    if(actualBytes / static_cast<size_t>(elem) >
       std::numeric_limits<uint32_t>::max())
      throw std::runtime_error(
          "LBMEngine: buffer '" + name +
          "' element count exceeds uint32 without split buffers; set "
          "config.maxBufferBytes to force split buffers");
    chunkNames.push_back(name);
    return attrBuf_.addAttribute(
        name, elem, static_cast<uint32_t>(actualBytes / static_cast<size_t>(elem)));
  }
  const size_t nChunks = ceilDivSize(actualBytes, chunkBytes_);
  uint32_t base        = 0;
  for(size_t i = 0; i < nChunks; ++i) {
    const size_t chunkActual =
        std::min(chunkBytes_, actualBytes - i * chunkBytes_);
    const std::string chunkName =
        (i == 0) ? name : name + "_c" + std::to_string(i);
    const uint32_t idx = attrBuf_.addAttribute(
        chunkName, elem,
        static_cast<uint32_t>(chunkActual / static_cast<size_t>(elem)));
    if(i == 0) base = idx;
    if(idx != base + i)
      throw std::runtime_error("LBMEngine: split buffer chunks are not "
                               "consecutive bindless slots (internal error)");
    chunkNames.push_back(chunkName);
  }
  return base;
}

void LBMEngine::resizeAuxBuffer(const std::vector<std::string>& chunkNames,
                                size_t bytes, size_t& actualBytes) {
  if(chunkNames.empty()) return;
  const size_t elem = fp16Native_ ? 2 : 4;
  actualBytes = ceilDivSize(std::max(bytes, elem), elem) * elem;
  if(split_ && ceilDivSize(actualBytes, chunkBytes_) > chunkNames.size())
    throw std::runtime_error(
        "LBMEngine: resizeAuxBuffer exceeds allocated chunk count");
  for(size_t i = 0; i < chunkNames.size(); ++i) {
    size_t slice;
    if(chunkNames.size() == 1) {
      slice = actualBytes;
    } else {
      const size_t offset = i * chunkBytes_;
      slice = offset >= actualBytes
                  ? elem
                  : std::min(chunkBytes_, actualBytes - offset);
    }
    attrBuf_.resizeAttribute(chunkNames[i],
                             static_cast<uint32_t>(std::max(slice, elem) / elem),
                             cmdPool_, queue_);
  }
}

namespace {
// チャンク i の担当バイト数 (線形チャンク化。分割なしは全体)
size_t chunkSliceBytes(const std::vector<std::string>& chunkNames, size_t i,
                       size_t totalBytes, size_t chunkBytes) {
  if(chunkNames.size() == 1) return totalBytes;
  const size_t offset = i * chunkBytes;
  if(offset >= totalBytes) return 0;
  return std::min(chunkBytes, totalBytes - offset);
}
} // namespace

// ── 固定 chunk 転送 (Phase 2 項目3) ─────────────────────────────────────────
// staging バッファは最大 1 chunk (hostTransferChunkBytes、既定 16 MiB、
// 上限 64 MiB) だけ確保し、区間 copy を繰り返す。AttributeBuffer::upload
// (全体 staging 確保) は LBM 経路では使わない。他エンジンへ影響しないよう
// LBMEngine 内に閉じる。
size_t LBMEngine::transferChunkBytes() const {
  if(hostTransferChunkBytes < 16)
    throw std::runtime_error(
        "LBMEngine: hostTransferChunkBytes must be >= 16 bytes (got " +
        std::to_string(hostTransferChunkBytes) + ")");
  size_t chunk = std::min(hostTransferChunkBytes, size_t(64) << 20);
  return chunk & ~size_t(15); // copy オフセットの整列のため 16 の倍数へ
}

namespace {
// staging バッファ (固定 chunk) 経由の区間転送。upload=true で
// host -> buffer、false で buffer -> host。
void transferBufferRange(VkDevice device, VmaAllocator allocator,
                         VkCommandPool cmdPool, VkQueue queue, size_t chunkBytes,
                         bool upload, VkBuffer buffer, size_t bufferOffset,
                         void* hostPtr, size_t bytes) {
  if(bytes == 0) return;
  const size_t stagingBytes = std::min(chunkBytes, bytes);
  VkBufferCreateInfo bci{};
  bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bci.size        = stagingBytes;
  bci.usage       = upload ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                           : VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VmaAllocationCreateInfo aci{};
  aci.usage = upload ? VMA_MEMORY_USAGE_CPU_TO_GPU : VMA_MEMORY_USAGE_GPU_TO_CPU;
  aci.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT;
  VkBuffer staging;
  VmaAllocation alloc;
  VmaAllocationInfo allocInfo{};
  if(vmaCreateBuffer(allocator, &bci, &aci, &staging, &alloc, &allocInfo) !=
     VK_SUCCESS)
    throw std::runtime_error("LBMEngine: staging buffer allocation failed");
  struct Guard {
    VmaAllocator allocator;
    VkBuffer buffer;
    VmaAllocation alloc;
    ~Guard() { vmaDestroyBuffer(allocator, buffer, alloc); }
  } guard{allocator, staging, alloc};

  VkCommandBufferAllocateInfo cai{};
  cai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cai.commandPool        = cmdPool;
  cai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cai.commandBufferCount = 1;
  VkCommandBuffer cmd;
  vkAllocateCommandBuffers(device, &cai, &cmd);
  struct CmdGuard {
    VkDevice device;
    VkCommandPool pool;
    VkCommandBuffer cmd;
    ~CmdGuard() { vkFreeCommandBuffers(device, pool, 1, &cmd); }
  } cmdGuard{device, cmdPool, cmd};

  auto* host = static_cast<uint8_t*>(hostPtr);
  for(size_t done = 0; done < bytes;) {
    const size_t n = std::min(stagingBytes, bytes - done);
    if(upload) std::memcpy(allocInfo.pMappedData, host + done, n);
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &begin);
    VkBufferCopy region{};
    if(upload) {
      region.srcOffset = 0;
      region.dstOffset = bufferOffset + done;
      region.size      = n;
      vkCmdCopyBuffer(cmd, staging, buffer, 1, &region);
    } else {
      region.srcOffset = bufferOffset + done;
      region.dstOffset = 0;
      region.size      = n;
      vkCmdCopyBuffer(cmd, buffer, staging, 1, &region);
    }
    vkEndCommandBuffer(cmd);
    VkSubmitInfo submit{};
    submit.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers    = &cmd;
    vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE);
    vkQueueWaitIdle(queue);
    if(!upload) std::memcpy(host + done, allocInfo.pMappedData, n);
    done += n;
  }
}
} // namespace

void LBMEngine::uploadBufferRange(VkBuffer dst, size_t dstOffset, const void* src,
                                  size_t bytes) const {
  transferBufferRange(device_, allocator_, cmdPool_, queue_,
                      transferChunkBytes(), true, dst, dstOffset,
                      const_cast<void*>(src), bytes);
}

void LBMEngine::downloadBufferRange(VkBuffer src, size_t srcOffset, void* dst,
                                    size_t bytes) const {
  transferBufferRange(device_, allocator_, cmdPool_, queue_,
                      transferChunkBytes(), false, src, srcOffset, dst, bytes);
}

void LBMEngine::uploadLogicalRange(const std::vector<std::string>& chunkNames,
                                   size_t logicalOffset, const void* src,
                                   size_t bytes) {
  const auto* in = static_cast<const uint8_t*>(src);
  size_t done    = 0;
  while(done < bytes) {
    const size_t offset = logicalOffset + done;
    size_t chunkIdx     = 0;
    size_t within       = offset;
    size_t n            = bytes - done;
    if(chunkNames.size() > 1) {
      chunkIdx = offset / chunkBytes_;
      within   = offset % chunkBytes_;
      n        = std::min(n, chunkBytes_ - within);
    }
    uploadBufferRange(attrBuf_.getBuffer(chunkNames[chunkIdx]), within,
                      in + done, n);
    done += n;
  }
}

void LBMEngine::downloadLogicalRange(const std::vector<std::string>& chunkNames,
                                     size_t logicalOffset, void* dst,
                                     size_t bytes) const {
  auto* out   = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while(done < bytes) {
    const size_t offset = logicalOffset + done;
    size_t chunkIdx     = 0;
    size_t within       = offset;
    size_t n            = bytes - done;
    if(chunkNames.size() > 1) {
      chunkIdx = offset / chunkBytes_;
      within   = offset % chunkBytes_;
      n        = std::min(n, chunkBytes_ - within);
    }
    downloadBufferRange(attrBuf_.getBuffer(chunkNames[chunkIdx]), within,
                        out + done, n);
    done += n;
  }
}

void LBMEngine::uploadChunked(const std::vector<std::string>& chunkNames,
                              const void* data, size_t bytes) {
  uploadLogicalRange(chunkNames, 0, data, bytes);
}

void LBMEngine::readChunked(const std::vector<std::string>& chunkNames, void* dst,
                            size_t bytes) const {
  downloadLogicalRange(chunkNames, 0, dst, bytes);
}

void LBMEngine::fillChunked(VkCommandBuffer cmd,
                            const std::vector<std::string>& chunkNames) const {
  for(const std::string& name : chunkNames)
    vkCmdFillBuffer(cmd, attrBuf_.getBuffer(name), 0, VK_WHOLE_SIZE, 0);
}

void LBMEngine::copyChunked(VkCommandBuffer cmd,
                            const std::vector<std::string>& srcNames,
                            const std::vector<std::string>& dstNames,
                            size_t bytes) const {
  size_t offset = 0;
  for(size_t i = 0; i < srcNames.size() && offset < bytes; ++i) {
    const size_t n = chunkSliceBytes(srcNames, i, bytes, chunkBytes_);
    VkBufferCopy region{0, 0, n};
    vkCmdCopyBuffer(cmd, attrBuf_.getBuffer(srcNames[i]),
                    attrBuf_.getBuffer(dstNames[i]), 1, &region);
    offset += n;
  }
}

void LBMEngine::recordUploadChunked(VkCommandBuffer cmd,
                                    const std::vector<std::string>& chunkNames,
                                    const void* data, size_t bytes) {
  // recordUpload は vkCmdUpdateBuffer (64 KiB 以下) 前提。Collider
  // プリミティブ配列 (最大 64 個) 専用。
  const auto* src = static_cast<const uint8_t*>(data);
  size_t offset   = 0;
  for(size_t i = 0; i < chunkNames.size() && offset < bytes; ++i) {
    const size_t n = chunkSliceBytes(chunkNames, i, bytes, chunkBytes_);
    if(n > 65536)
      throw std::runtime_error("LBMEngine: recordUploadChunked slice exceeds "
                               "vkCmdUpdateBuffer limit (internal error)");
    recordUpload(cmd, chunkNames[i], src + offset, n);
    offset += n;
  }
}

void LBMEngine::init(VkDevice device, VmaAllocator allocator, VkDescriptorPool descriptorPool,
                     VkCommandPool cmdPool, VkQueue queue, const std::string& shaderDir,
                     bool fp16NativeSupported) {
  normalizeConfig(config);
  validateConfig(config);
  validateUnits();
  if(hasBenchDefine("LBM_BENCH_SLOW_LIST") &&
     hasBenchDefine("LBM_BENCH_NO_SLOW_LIST"))
    throw std::runtime_error(
        "LBMEngine::benchDefines: LBM_BENCH_SLOW_LIST and "
        "LBM_BENCH_NO_SLOW_LIST are contradictory");
  if(hasBenchDefine("LBM_BENCH_SLOW_LIST")) {
    // 明示的に強制有効化した場合は、フォールバック条件 (sparse /
    // decomposition) との併用を黙って従来経路にせず理由付きエラーに
    // する (計測対象を取り違えないため)。既定有効 (AA + FP16) の
    // 場合は同じ条件で従来経路にフォールバックする
    // (slowListActive() 参照)。Collider 併用は GPU リスト構築で対応する。
    if(config.brickSize > 0)
      throw std::runtime_error(
          "LBMEngine::benchDefines: LBM_BENCH_SLOW_LIST does not support "
          "sparse bricks");
    if(config.tiles[0] > 1 || config.tiles[1] > 1 || config.tiles[2] > 1)
      throw std::runtime_error(
          "LBMEngine::benchDefines: LBM_BENCH_SLOW_LIST does not support "
          "domain decomposition");
    if(config.sparseBlockSize > 0)
      throw std::runtime_error(
          "LBMEngine::benchDefines: LBM_BENCH_SLOW_LIST does not support "
          "sparse blocks (the slow list capacity is a dense 4 B/cell)");
  }
  if(config.sparseBlockSize > 0 && collidersEnabled_)
    throw std::runtime_error(
        "LBMEngine: sparse blocks (sparseBlockSize) cannot be combined with "
        "colliders (collider flags change every step, so a static block "
        "table cannot guarantee that newly exposed fluid cells lie in "
        "allocated blocks; use a static solid/inactive mask instead)");
  for(const auto& e : emitters_) validateEmitter(*e);
  const LBMLatticeInfo& info = lbmLatticeInfo(config.lattice);
  shaderDir_  = shaderDir;
  fp16Native_ = fp16NativeSupported && config.storage == LBMStorage::FP16 &&
                !hasBenchDefine("LBM_BENCH_FORCE_PACKED_FP16");
  decomposed_ = config.tiles[0] > 1 || config.tiles[1] > 1 || config.tiles[2] > 1;
  hasZouHe_   = false;
  hasSponge_  = false;
  for(int axis = 0; axis < info.dim; ++axis) {
    if(config.periodic[axis]) continue;
    if(config.faces[axis * 2].type != LBMFaceBC::Wall ||
       config.faces[axis * 2 + 1].type != LBMFaceBC::Wall)
      hasZouHe_ = true;
    if(config.faces[axis * 2].spongeWidth > 0 ||
       config.faces[axis * 2 + 1].spongeWidth > 0)
      hasSponge_ = true;
  }
  if(config.massCorrectionInterval > 0) {
    if(!emitters_.empty())
      throw std::runtime_error(
          "LBMEngine: massCorrectionInterval cannot be used with emitters "
          "(the correction would cancel the injected mass)");
    if(decomposed_)
      throw std::runtime_error(
          "LBMEngine: massCorrectionInterval does not support domain "
          "decomposition (the mass reduction is single-tile)");
    if(hasZouHe_)
      throw std::runtime_error(
          "LBMEngine: massCorrectionInterval cannot be used with Zou-He "
          "boundaries (mass legitimately enters/leaves through them; "
          "the correction is for closed domains)");
    if(hasSponge_)
      throw std::runtime_error(
          "LBMEngine: massCorrectionInterval cannot be used with a sponge "
          "layer (the sponge intentionally changes mass)");
  }
  (void)transferChunkBytes(); // hostTransferChunkBytes の妥当性検査
  ensureMaskBits();

  // sparse blocks: 現在のマスクからブロック表を構築し、分布関数の
  // 確保容量 (圧縮セル数) を確定する。流体が無い場合も 1 ブロック分は
  // 確保する (plane stride 0 を避ける)
  std::vector<size_t> distCells;
  if(config.sparseBlockSize > 0) {
    const size_t bs         = static_cast<size_t>(config.sparseBlockSize);
    const size_t blockCells = (info.dim == 2) ? bs * bs : bs * bs * bs;
    const size_t active     = buildSparseBlockTable();
    sparseCompactCells_     = std::max<size_t>(active, 1) * blockCells;
    if(sparseCompactCells_ > std::numeric_limits<uint32_t>::max())
      throw std::runtime_error(
          "LBMEngine: sparse blocks compact cell count exceeds uint32 "
          "shader indexing; increase sparseBlockSize or shrink the domain");
    distCells = {sparseCompactCells_};
  }

  // 分割バッファ計画を確定し、bindless 予算を実 variant で検査する
  // (validateConfig は native/packed 両 variant の保守的判定のみ)。
  const std::vector<size_t> internals = tileInternalCells(config, info);
  const SplitPlan plan = planSplit(config, info, cells(), internals, fp16Native_,
                                   collidersEnabled_, initialField_ != nullptr,
                                   slowListActive(), distCells);
  split_          = plan.split;
  chunkBytes_     = plan.chunkBytes;
  chunkLog2_      = plan.chunkLog2;
  splitThreshold_ = plan.threshold;
  // validateConfig は Collider / bench define を知らない保守的判定の
  // ため、実 variant で分割しないことが確定した時点でタイル内部
  // セル数の旧上限 ((2^32-1)/Q) を再検査する。sparse blocks では
  // plane offset は圧縮セル数基準になる
  if(!split_) {
    const std::vector<size_t>& planeCells =
        distCells.empty() ? internals : distCells;
    for(size_t internal : planeCells)
      if(internal > std::numeric_limits<uint32_t>::max() /
                        static_cast<size_t>(info.q))
        throw std::runtime_error(
            "LBMEngine: tile internal cell count too large for uint32 "
            "plane-offset indexing without split buffers; set "
            "config.maxBufferBytes small enough to force split buffers "
            "(or use domain decomposition)");
  }
  {
    const size_t buffers = countBindless(config, info, cells(), internals,
                                         fp16Native_, plan, collidersEnabled_,
                                         initialField_ != nullptr, 0,
                                         slowListActive(), distCells);
    if(buffers > MAX_BINDLESS_BUFFERS)
      throw std::runtime_error("LBMEngine: " + bindlessBudgetMessage(buffers));
  }

  initEngineBase(device, allocator, descriptorPool, cmdPool, queue);

  const auto hv     = haloVec(info);
  const auto splitX = splitAxis(config.nx, config.tiles[0]);
  const auto splitY = splitAxis(config.ny, config.tiles[1]);
  const auto splitZ = splitAxis(config.nz, config.tiles[2]);
  const BufferLayout layout = bufferLayout(config, info, fp16Native_);
  tiles_.clear();
  int tileIndex = 0;
  for(const auto& sz : splitZ)
    for(const auto& sy : splitY)
      for(const auto& sx : splitX) {
        Tile tile;
        tile.origin   = {sx.first, sy.first, sz.first};
        tile.size     = {sx.second, sy.second, sz.second};
        tile.internal = {sparsePaddedInternalX(config, sx.second + 2 * hv[0]),
                         sy.second + 2 * hv[1], sz.second + 2 * hv[2]};
        tile.internalCells = static_cast<size_t>(tile.internal[0]) * tile.internal[1] *
                             tile.internal[2];
        const std::string suffix = "_t" + std::to_string(tileIndex++);
        const VkDeviceSize elem  = static_cast<VkDeviceSize>(layout.distElem);
        // sparse blocks では分布関数だけ圧縮セル数分を確保する
        // (flags は密のまま)。単一タイル前提は validateConfig が保証する
        const size_t distCellCount =
            distCells.empty() ? tile.internalCells : distCells[0];
        tile.distBytes = layout.planes * distCellCount * layout.distElem;
        auto allocDist = [&](const std::string& name,
                             std::vector<std::string>& chunkNames) {
          chunkNames.clear();
          if(!split_) {
            chunkNames.push_back(name);
            return attrBuf_.addAttribute(
                name, elem,
                static_cast<uint32_t>(layout.planes * distCellCount));
          }
          // plane ごとにチャンク化 (lbm_common.glsl の lbmDistAddr と対応)
          const size_t chunkElems  = chunkBytes_ / layout.distElem;
          const size_t nChunks     = ceilDivSize(distCellCount, chunkElems);
          uint32_t base            = 0;
          size_t slot              = 0;
          for(size_t plane = 0; plane < layout.planes; ++plane)
            for(size_t c = 0; c < nChunks; ++c, ++slot) {
              const size_t elems =
                  std::min(chunkElems, distCellCount - c * chunkElems);
              const std::string chunkName = name + "_p" + std::to_string(plane) +
                                            "_c" + std::to_string(c);
              const uint32_t idx = attrBuf_.addAttribute(
                  chunkName, elem, static_cast<uint32_t>(elems));
              if(slot == 0) base = idx;
              if(idx != base + slot)
                throw std::runtime_error(
                    "LBMEngine: split buffer chunks are not consecutive "
                    "bindless slots (internal error)");
              chunkNames.push_back(chunkName);
            }
          return base;
        };
        tile.distName[0] = "lbmDistA" + suffix;
        tile.distIdx[0]  = allocDist(tile.distName[0], tile.distChunkNames[0]);
        if(config.streaming == LBMStreaming::AB) {
          tile.distName[1] = "lbmDistB" + suffix;
          tile.distIdx[1]  = allocDist(tile.distName[1], tile.distChunkNames[1]);
        } else {
          tile.distName[1]       = tile.distName[0];
          tile.distIdx[1]        = tile.distIdx[0];
          tile.distChunkNames[1] = tile.distChunkNames[0];
        }
        tile.flagsName = "lbmFlags" + suffix;
        tile.flagsIdx  = addAuxBuffer(tile.flagsName, tile.internalCells,
                                      tile.flagsBytes, tile.flagsChunkNames);
        tiles_.push_back(tile);
      }

  if(config.brickSize > 0) {
    totalBricks_  = static_cast<int>(totalBrickCount(config));
    brickListIdx_ = addAuxBuffer("lbmBrickList",
                                 static_cast<size_t>(totalBricks_) * 12,
                                 brickListBytes_, brickListChunkNames_);
    hasBrickList_ = true;
  }
  if(config.sparseBlockSize > 0) {
    sparseBlockIdx_ = addAuxBuffer(
        "lbmSparseBlockTable", sparseBlockTableBytes(config, info),
        sparseBlockBytes_, sparseBlockChunkNames_);
    hasSparseBlocks_ = true;
    uploadSparseRowTable();
  }
  if(slowListActive()) {
    // slow セルリスト (担当セル線形添字 uint32 × 全セル分を上限に確保。
    // 実使用は slow 比率分だけ。256^3・slow 2.3% で約 1.5 MB 使用、
    // 確保容量は 4 B/cell で memoryReport() の auxiliary に計上する)
    slowListIdx_ = addAuxBuffer("lbmSlowList", cells() * 4, slowListBytes_,
                                slowListChunkNames_);
    hasSlowList_ = true;
  }
  if(config.massCorrectionInterval > 0) {
    const size_t bytes =
        (2 + (cells() + 255) / 256) * sizeof(uint32_t);
    massAuxIdx_ = addAuxBuffer("lbmMassAux", bytes, massAuxBytes_,
                               massAuxChunkNames_);
    hasMassAux_         = true;
    massTargetCaptured_ = false;
  }
  if(config.computeSolidForce) {
    forceScratchIdx_ = addAuxBuffer("lbmForceScratch", cells() * 12,
                                    forceScratchBytes_, forceScratchChunkNames_);
    hasForceScratch_ = true;
    const size_t partials = (cells() + 255) / 256;
    forcePartialsIdx_ =
        addAuxBuffer("lbmForcePartials", partials * 16, forcePartialsBytes_,
                     forcePartialsChunkNames_);
    hasForcePartials_ = true;
  }

  if(collidersEnabled_) ensureColliderBuffers();
  createPipelines();
  descriptorSetLayout = attrBuf_.descriptorSetLayout;
  descriptorSet       = attrBuf_.descriptorSet;
  initialized_        = true;
  uploadFlagsAndInitial();
}

void LBMEngine::cleanup() {
  for(auto& kv : pipelineCache_) {
    kv.second.step.cleanup();
    kv.second.stepFast.cleanup();
    kv.second.stepSlow.cleanup();
    for(auto& k : kv.second.mass) k.cleanup();
    kv.second.colliderAABB.cleanup();
    kv.second.colliderMarks.cleanup();
    kv.second.colliderMarksAABB.cleanup();
    kv.second.zouHe.cleanup();
    kv.second.macro.cleanup();
    kv.second.macroSlab.cleanup();
    kv.second.init.cleanup();
    kv.second.halo.cleanup();
    kv.second.haloPre.cleanup();
    kv.second.periodicHaloPre.cleanup();
    kv.second.periodicHaloPost.cleanup();
    kv.second.reduce.cleanup();
    kv.second.collider.cleanup();
    kv.second.flagStats.cleanup();
    for(auto& k : kv.second.slowList) k.cleanup();
    for(auto& bySolids : kv.second.render)
      for(auto& k : bySolids) k.cleanup();
    kv.second.renderQField.cleanup();
    for(int i = 0; i < 5; ++i) kv.second.emit[i].cleanup();
  }
  pipelineCache_.clear();
  variantKey_.clear();
  if(renderTimestampPool_ != VK_NULL_HANDLE) {
    vkDestroyQueryPool(device_, renderTimestampPool_, nullptr);
    renderTimestampPool_ = VK_NULL_HANDLE;
  }
  if(passTimestampPool_ != VK_NULL_HANDLE) {
    vkDestroyQueryPool(device_, passTimestampPool_, nullptr);
    passTimestampPool_ = VK_NULL_HANDLE;
  }
  passStampCount_      = 0;
  passProfiledSteps_   = 0;
  hasFlagStats_        = false;
  flagStatsIdx_        = 0;
  flagStatsBytes_      = 0;
  flagStatsChunkNames_.clear();
  if(renderStaging_ != VK_NULL_HANDLE) {
    vmaDestroyBuffer(allocator_, renderStaging_, renderStagingAlloc_);
    renderStaging_       = VK_NULL_HANDLE;
    renderStagingAlloc_  = VK_NULL_HANDLE;
    renderStagingMapped_ = nullptr;
    renderStagingBytes_  = 0;
  }
  cleanupEngineBase();
  tiles_.clear();
  initialized_ = false;
  hasMacro_ = hasInitField_ = hasBrickList_ = false;
  hasForceScratch_ = hasForcePartials_ = false;
  hasSlowList_ = false; slowListCount_ = 0; slowListBytes_ = 0;
  hasSlowAux_ = false; slowAuxIdx_ = 0; slowAuxBytes_ = 0;
  slowAuxChunkNames_.clear();
  hasMassAux_ = false; massAuxIdx_ = 0; massAuxBytes_ = 0;
  massAuxChunkNames_.clear();
  massTargetCaptured_ = false;
  hasRenderImage_ = hasRenderQField_ = false;
  renderQFieldBytes_ = 0;
  renderImageBytes_ = renderImageTotalBytes_ = 0;
  renderImageAllocations_ = 0;
  renderImageChunksTotal_ = 0;
  macroBytes_ = initFieldBytes_ = brickListBytes_ = 0;
  forceScratchBytes_ = forcePartialsBytes_ = 0;
  totalBricks_ = 0;
  activeBrickCount_ = 0;
  hasSparseBlocks_ = false;
  sparseBlockIdx_ = 0;
  sparseBlockBytes_ = 0;
  sparseBlockChunkNames_.clear();
  sparseBlockTable_.clear();
  sparseBlockGrid_ = {0, 0, 0};
  sparseTotalBlocks_ = sparseActiveBlocks_ = sparseCompactCells_ = 0;
  prevRecordedColliders_.clear();
  colliderFlagsValid_   = false;
  slowListValid_        = false;
  colliderPassRecorded_ = 0;
  colliderPassSkipped_  = 0;
  hasColliderBuffers_ = false;
  colliderIdx_        = 0;
  colliderBytes_      = 0;
  nextMeshSDFId_      = 0;
  meshSDFBytes_       = 0;
  meshSDFChunks_      = 0;
  split_              = false;
  chunkBytes_         = 0;
  chunkLog2_          = 0;
  splitThreshold_     = 0;
  macroChunkNames_.clear();
  initFieldChunkNames_.clear();
  brickListChunkNames_.clear();
  forceScratchChunkNames_.clear();
  forcePartialsChunkNames_.clear();
  colliderChunkNames_.clear();
  renderImageChunkNames_.clear();
  renderQFieldChunkNames_.clear();
  collidersDirty_     = collidersEnabled_;
  slowListChunkNames_.clear();
  emitterStepsDone_.assign(emitters_.size(), 0);
  descriptorSetLayout = VK_NULL_HANDLE;
  descriptorSet       = VK_NULL_HANDLE;
}

void LBMEngine::ensureMaskBits() {
  if(maskCells_ == cells() && maskBits_.size() == (cells() + 3) / 4) return;
  maskBits_.assign((cells() + 3) / 4, 0);
  maskCells_ = cells();
}

namespace {
// maskBits_ の 1 bit (bit=0: 固体、bit=1: 非活性) を設定する
void setMaskBit(std::vector<uint8_t>& bits, size_t idx, int bit, bool value) {
  const uint8_t m = static_cast<uint8_t>(1u << ((idx & 3) * 2 + bit));
  if(value) bits[idx >> 2] |= m;
  else bits[idx >> 2] &= static_cast<uint8_t>(~m);
}
} // namespace

void LBMEngine::setSolidMask(const std::vector<uint8_t>& mask) {
  normalizeConfig(config);
  if(mask.size() != cells()) throw std::runtime_error("LBMEngine::setSolidMask: size mismatch");
  ensureMaskBits();
  for(size_t i = 0; i < cells(); ++i) setMaskBit(maskBits_, i, 0, mask[i] != 0);
  if(initialized_) uploadFlagsAndInitial();
}

void LBMEngine::setSolidSDF(const std::vector<float>& sdf) {
  normalizeConfig(config);
  if(sdf.size() != cells()) throw std::runtime_error("LBMEngine::setSolidSDF: size mismatch");
  ensureMaskBits();
  for(size_t i = 0; i < cells(); ++i) setMaskBit(maskBits_, i, 0, sdf[i] < 0.0f);
  if(initialized_) uploadFlagsAndInitial();
}

void LBMEngine::setInactiveMask(const std::vector<uint8_t>& mask) {
  normalizeConfig(config);
  if(mask.size() != cells())
    throw std::runtime_error("LBMEngine::setInactiveMask: size mismatch");
  ensureMaskBits();
  for(size_t i = 0; i < cells(); ++i) setMaskBit(maskBits_, i, 1, mask[i] != 0);
  if(initialized_) uploadFlagsAndInitial();
}

void LBMEngine::voxelizeTriangles(
    const std::vector<MeshTriangle>& tris, const std::array<int, 3>& dims,
    glm::vec3 gridOrigin, float gridCellSize,
    const std::function<void(size_t, const float*, size_t)>& fn) {
  if(!initialized_)
    throw std::runtime_error("LBMEngine: voxelizeTriangles requires init() first");
  if(tris.empty())
    throw std::runtime_error("LBMEngine: voxelizeTriangles: no triangles");
  if(tris.size() > std::numeric_limits<uint32_t>::max())
    throw std::runtime_error("LBMEngine: voxelizeTriangles: too many triangles");
  if(dims[0] < 1 || dims[1] < 1 || dims[2] < 1 || !std::isfinite(gridCellSize) ||
     gridCellSize <= 0.0f)
    throw std::runtime_error(
        "LBMEngine: voxelizeTriangles: dims and cellSize must be positive");
  for(const auto& tri : tris) {
    const glm::vec3 vs[4] = {tri.n, tri.v[0], tri.v[1], tri.v[2]};
    for(const auto& v : vs)
      if(!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z))
        throw std::runtime_error(
            "LBMEngine: voxelizeTriangles: triangle values must be finite");
  }
  static_assert(sizeof(MeshTriangle) == 48,
                "MeshTriangle must be 12 packed floats for lbm_voxelize.comp");
  const size_t totalPoints = static_cast<size_t>(dims[0]) * dims[1] * dims[2];

  // 一時バッファ (三角形・出力) と専用 descriptor set / pipeline。
  // bindless スロットは消費しない。
  struct TempBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation alloc = VK_NULL_HANDLE;
  };
  auto makeBuffer = [&](size_t bytes, VkBufferUsageFlags usage) {
    TempBuffer tb;
    VkBufferCreateInfo bci{};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = bytes;
    bci.usage       = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_GPU_ONLY;
    if(vmaCreateBuffer(allocator_, &bci, &aci, &tb.buffer, &tb.alloc, nullptr) !=
       VK_SUCCESS)
      throw std::runtime_error("LBMEngine: voxelize buffer allocation failed");
    return tb;
  };
  TempBuffer triBuf = makeBuffer(
      tris.size() * sizeof(MeshTriangle),
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  TempBuffer outBuf = makeBuffer(
      totalPoints * sizeof(float),
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
  struct Cleanup {
    VkDevice device;
    VmaAllocator allocator;
    TempBuffer* triBuf;
    TempBuffer* outBuf;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkShaderModule module = VK_NULL_HANDLE;
    ~Cleanup() {
      if(pipeline) vkDestroyPipeline(device, pipeline, nullptr);
      if(pipelineLayout) vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
      if(module) vkDestroyShaderModule(device, module, nullptr);
      if(pool) vkDestroyDescriptorPool(device, pool, nullptr);
      if(layout) vkDestroyDescriptorSetLayout(device, layout, nullptr);
      vmaDestroyBuffer(allocator, triBuf->buffer, triBuf->alloc);
      vmaDestroyBuffer(allocator, outBuf->buffer, outBuf->alloc);
    }
  } cleanup{device_, allocator_, &triBuf, &outBuf};

  uploadBufferRange(triBuf.buffer, 0, tris.data(),
                    tris.size() * sizeof(MeshTriangle));

  VkDescriptorSetLayoutBinding bindings[2]{};
  for(int i = 0; i < 2; ++i) {
    bindings[i].binding         = static_cast<uint32_t>(i);
    bindings[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[i].descriptorCount = 1;
    bindings[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo layoutInfo{};
  layoutInfo.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  layoutInfo.bindingCount = 2;
  layoutInfo.pBindings    = bindings;
  if(vkCreateDescriptorSetLayout(device_, &layoutInfo, nullptr,
                                 &cleanup.layout) != VK_SUCCESS)
    throw std::runtime_error("LBMEngine: voxelize descriptor layout failed");
  VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
  VkDescriptorPoolCreateInfo poolInfo{};
  poolInfo.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  poolInfo.maxSets       = 1;
  poolInfo.poolSizeCount = 1;
  poolInfo.pPoolSizes    = &poolSize;
  if(vkCreateDescriptorPool(device_, &poolInfo, nullptr, &cleanup.pool) !=
     VK_SUCCESS)
    throw std::runtime_error("LBMEngine: voxelize descriptor pool failed");
  VkDescriptorSetAllocateInfo allocInfo{};
  allocInfo.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  allocInfo.descriptorPool     = cleanup.pool;
  allocInfo.descriptorSetCount = 1;
  allocInfo.pSetLayouts        = &cleanup.layout;
  VkDescriptorSet descriptorSet;
  if(vkAllocateDescriptorSets(device_, &allocInfo, &descriptorSet) != VK_SUCCESS)
    throw std::runtime_error("LBMEngine: voxelize descriptor set failed");
  VkDescriptorBufferInfo bufferInfos[2] = {
      {triBuf.buffer, 0, VK_WHOLE_SIZE}, {outBuf.buffer, 0, VK_WHOLE_SIZE}};
  VkWriteDescriptorSet writes[2]{};
  for(int i = 0; i < 2; ++i) {
    writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet          = descriptorSet;
    writes[i].dstBinding      = static_cast<uint32_t>(i);
    writes[i].descriptorCount = 1;
    writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo     = &bufferInfos[i];
  }
  vkUpdateDescriptorSets(device_, 2, writes, 0, nullptr);

  struct VoxelizePC {
    uint32_t triCount, resX, resY, resZ;
    float originX, originY, originZ, cellSize;
  };
  VkPushConstantRange pcRange{};
  pcRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  pcRange.size       = sizeof(VoxelizePC);
  VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
  pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pipelineLayoutInfo.setLayoutCount         = 1;
  pipelineLayoutInfo.pSetLayouts            = &cleanup.layout;
  pipelineLayoutInfo.pushConstantRangeCount = 1;
  pipelineLayoutInfo.pPushConstantRanges    = &pcRange;
  if(vkCreatePipelineLayout(device_, &pipelineLayoutInfo, nullptr,
                            &cleanup.pipelineLayout) != VK_SUCCESS)
    throw std::runtime_error("LBMEngine: voxelize pipeline layout failed");
  const std::vector<uint32_t> spirv =
      ComputePipeline::compileShader("lbm/lbm_voxelize.comp", {});
  VkShaderModuleCreateInfo moduleInfo{};
  moduleInfo.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  moduleInfo.codeSize = spirv.size() * sizeof(uint32_t);
  moduleInfo.pCode    = spirv.data();
  if(vkCreateShaderModule(device_, &moduleInfo, nullptr, &cleanup.module) !=
     VK_SUCCESS)
    throw std::runtime_error("LBMEngine: voxelize shader module failed");
  VkComputePipelineCreateInfo pipelineInfo{};
  pipelineInfo.sType        = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipelineInfo.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  pipelineInfo.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
  pipelineInfo.stage.module = cleanup.module;
  pipelineInfo.stage.pName  = "main";
  pipelineInfo.layout       = cleanup.pipelineLayout;
  if(vkCreateComputePipelines(device_, ComputePipeline::pipelineCacheFor(device_), 1, &pipelineInfo, nullptr,
                              &cleanup.pipeline) != VK_SUCCESS)
    throw std::runtime_error("LBMEngine: voxelize pipeline failed");

  const VoxelizePC pc{static_cast<uint32_t>(tris.size()),
                      static_cast<uint32_t>(dims[0]),
                      static_cast<uint32_t>(dims[1]),
                      static_cast<uint32_t>(dims[2]),
                      gridOrigin.x, gridOrigin.y, gridOrigin.z, gridCellSize};
  const uint32_t groups =
      static_cast<uint32_t>((totalPoints + 255) / 256);
  const uint32_t groupsX = std::min(groups, 65535u);
  const uint32_t groupsY = (groups + groupsX - 1) / groupsX;
  runSync([&](VkCommandBuffer cmd) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cleanup.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                            cleanup.pipelineLayout, 0, 1, &descriptorSet, 0,
                            nullptr);
    vkCmdPushConstants(cmd, cleanup.pipelineLayout,
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, groupsX, groupsY, 1);
  });

  const size_t blockPoints =
      std::max<size_t>(1, transferChunkBytes() / sizeof(float));
  std::vector<float> buf(blockPoints);
  for(size_t idx = 0; idx < totalPoints;) {
    const size_t n = std::min(blockPoints, totalPoints - idx);
    downloadBufferRange(outBuf.buffer, idx * sizeof(float), buf.data(),
                        n * sizeof(float));
    fn(idx, buf.data(), n);
    idx += n;
  }
}

LocalMeshSDF LBMEngine::bakeMeshSDFOnGPU(const std::vector<MeshTriangle>& tris,
                                         uint32_t res, float marginCells) {
  if(tris.empty())
    throw std::runtime_error("LBMEngine::bakeMeshSDFOnGPU: no triangles");
  if(res < 4 || !std::isfinite(marginCells) || marginCells < 0.0f ||
     static_cast<float>(res) <= 2.0f * marginCells)
    throw std::runtime_error(
        "LBMEngine::bakeMeshSDFOnGPU: res must be >= 4 and > 2*marginCells");
  glm::vec3 meshMin(1e30f), meshMax(-1e30f);
  for(const auto& tri : tris)
    for(int i = 0; i < 3; ++i) {
      meshMin = glm::min(meshMin, tri.v[i]);
      meshMax = glm::max(meshMax, tri.v[i]);
    }
  const glm::vec3 extent = meshMax - meshMin;
  const float maxExtent = std::max({extent.x, extent.y, extent.z, 1e-6f});
  LocalMeshSDF grid;
  grid.res      = res;
  grid.cellSize = maxExtent / std::max(1.0f, static_cast<float>(res) - 2.0f * marginCells);
  const glm::vec3 center = (meshMin + meshMax) * 0.5f;
  grid.localMin = center - 0.5f * static_cast<float>(res) * grid.cellSize;
  grid.data.assign(static_cast<size_t>(res) * res * res, 0.0f);
  voxelizeTriangles(
      tris, {static_cast<int>(res), static_cast<int>(res), static_cast<int>(res)},
      grid.localMin, grid.cellSize,
      [&](size_t idx, const float* data, size_t n) {
        std::copy(data, data + n, grid.data.begin() + static_cast<ptrdiff_t>(idx));
      });
  // シェーダは data[i] を localMin + i*cellSize の値として読む。値は
  // セル中心で焼いたので半セルずらす (CPU 版 bakeLocalMeshSDF と同一)。
  grid.localMin += 0.5f * grid.cellSize;
  return grid;
}

void LBMEngine::setSolidMaskFromTriangles(const std::vector<MeshTriangle>& tris,
                                          glm::vec3 translation,
                                          glm::quat rotation) {
  validateUnits();
  const std::vector<MeshTriangle> posed =
      transformTriangles(tris, translation, rotation);
  ensureMaskBits();
  voxelizeTriangles(
      posed, {config.nx, config.ny, config.nz}, origin, cellSize,
      [&](size_t idx, const float* data, size_t n) {
        for(size_t k = 0; k < n; ++k)
          setMaskBit(maskBits_, idx + k, 0, data[k] < 0.0f);
      });
  uploadFlagsAndInitial();
}

void LBMEngine::initializeUniform(double rho, std::array<double, 3> u) {
  if(!isFiniteVal(rho) || rho <= 0.0 || !isFiniteVal3(u))
    throw std::runtime_error("LBMEngine::initializeUniform: rho must be > 0 and u finite");
  initialField_ = nullptr;
  uniformRho_   = rho;
  uniformU_     = u;
  if(initialized_) uploadFlagsAndInitial();
}

void LBMEngine::initializeField(
    const std::function<void(int, int, int, double& rho, std::array<double, 3>& u)>& fn) {
  initialField_ = fn;
  if(initialized_) uploadFlagsAndInitial();
}

void LBMEngine::runSync(const std::function<void(VkCommandBuffer)>& record) {
  VkCommandBufferAllocateInfo cai{};
  cai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cai.commandPool        = cmdPool_;
  cai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cai.commandBufferCount = 1;
  VkCommandBuffer cmd;
  vkAllocateCommandBuffers(device_, &cai, &cmd);
  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cmd, &begin);
  record(cmd);
  vkEndCommandBuffer(cmd);
  VkSubmitInfo submit{};
  submit.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit.commandBufferCount = 1;
  submit.pCommandBuffers    = &cmd;
  vkQueueSubmit(queue_, 1, &submit, VK_NULL_HANDLE);
  vkQueueWaitIdle(queue_);
  vkFreeCommandBuffers(device_, cmdPool_, 1, &cmd);
}

size_t LBMEngine::buildSparseBlockTable() {
  const LBMLatticeInfo& info = lbmLatticeInfo(config.lattice);
  const auto hv              = haloVec(info);
  const int bs               = config.sparseBlockSize;
  const int internal[3]      = {
      sparsePaddedInternalX(config, config.nx + 2 * hv[0]),
      config.ny + 2 * hv[1], config.nz + 2 * hv[2]};
  size_t nb[3];
  for(int axis = 0; axis < 3; ++axis)
    nb[axis] = (static_cast<size_t>(internal[axis]) + bs - 1) / bs;
  sparseBlockGrid_   = {nb[0], nb[1], nb[2]};
  sparseTotalBlocks_ = nb[0] * nb[1] * nb[2];
  // 人口スロットが実際に読まれるのは流体セル自身と、その近傍
  // (最大速度以内。AA 奇相の反射スロット・halo スロット・Zou-He ghost
  // を含む) だけなので、流体セルの近傍ボックス (Chebyshev 距離
  // maxSpeed) と交わるブロックだけを活性化する。ブロック単位の膨張
  // (1 層) より活性ブロックが少なくなる。周期軸では巻き戻し先の
  // スロット (反対側の固体セル・halo) も活性化するため、境界近傍の
  // 流体セルはドメイン寸法だけずらした中心でも印付けする。
  std::vector<uint8_t> neededBlock(sparseTotalBlocks_, 0);
  ensureMaskBits();
  const int ms        = info.maxSpeed;
  const int dims[3]   = {config.nx, config.ny, config.nz};
  for(int z = 0; z < config.nz; ++z)
    for(int y = 0; y < config.ny; ++y)
      for(int x = 0; x < config.nx; ++x) {
        const size_t nidx = static_cast<size_t>(x) +
                            static_cast<size_t>(config.nx) *
                                (y + static_cast<size_t>(config.ny) * z);
        if(solidAt(nidx) || inactiveAt(nidx)) continue;
        const int coord[3] = {x, y, z};
        // 軸ごとの中心オフセット候補 (通常は 0 のみ。周期境界の近傍では
        // 巻き戻し先を指す +/- dims も加える)
        int offsets[3][3];
        int nOffsets[3];
        for(int axis = 0; axis < 3; ++axis) {
          offsets[axis][0] = 0;
          nOffsets[axis]   = 1;
          if(axis < info.dim && config.periodic[axis]) {
            if(coord[axis] < ms) offsets[axis][nOffsets[axis]++] = dims[axis];
            if(coord[axis] >= dims[axis] - ms)
              offsets[axis][nOffsets[axis]++] = -dims[axis];
          }
        }
        for(int oz = 0; oz < nOffsets[2]; ++oz)
          for(int oy = 0; oy < nOffsets[1]; ++oy)
            for(int ox = 0; ox < nOffsets[0]; ++ox) {
              const int off[3] = {offsets[0][ox], offsets[1][oy], offsets[2][oz]};
              size_t blo[3], bhi[3];
              bool outside = false;
              for(int axis = 0; axis < 3; ++axis) {
                const int center = coord[axis] + off[axis] + hv[axis];
                const int lo     = std::max(center - ms, 0);
                const int hi     = std::min(center + ms, internal[axis] - 1);
                if(lo > hi) { outside = true; break; }
                blo[axis] = static_cast<size_t>(lo) / bs;
                bhi[axis] = static_cast<size_t>(hi) / bs;
              }
              if(outside) continue;
              for(size_t bz = blo[2]; bz <= bhi[2]; ++bz)
                for(size_t by = blo[1]; by <= bhi[1]; ++by)
                  for(size_t bx = blo[0]; bx <= bhi[0]; ++bx)
                    neededBlock[bx + nb[0] * (by + nb[1] * bz)] = 1;
            }
      }
  sparseBlockTable_.assign(sparseTotalBlocks_, 0xffffffffu);
  const size_t blockCells = (info.dim == 2) ? static_cast<size_t>(bs) * bs
                                             : static_cast<size_t>(bs) * bs * bs;
  size_t active = 0;
  for(size_t b = 0; b < sparseTotalBlocks_; ++b) {
    if(!neededBlock[b]) continue;
    sparseBlockTable_[b] = static_cast<uint32_t>(active * blockCells);
    ++active;
  }
  sparseActiveBlocks_ = active;
  return active;
}

void LBMEngine::uploadSparseRowTable() {
  // 行テーブル: エントリ k = bx + nbX * (y + iy * z) に対して
  // 圧縮添字 - lx を持つ (lbm_common.glsl 参照)。非活性ブロックの
  // エントリは 0xffffffff のままにする。
  const Tile& tile = tiles_[0];
  const int bs     = config.sparseBlockSize;
  const auto& nb   = sparseBlockGrid_;
  const size_t iy  = static_cast<size_t>(tile.internal[1]);
  const size_t iz  = static_cast<size_t>(tile.internal[2]);
  std::vector<uint32_t> table(nb[0] * iy * iz, 0xffffffffu);
  for(size_t bz = 0; bz < nb[2]; ++bz)
    for(size_t by = 0; by < nb[1]; ++by)
      for(size_t bx = 0; bx < nb[0]; ++bx) {
        const uint32_t base = sparseBlockTable_[bx + nb[0] * (by + nb[1] * bz)];
        if(base == 0xffffffffu) continue;
        const size_t yEnd = std::min((by + 1) * static_cast<size_t>(bs), iy);
        const size_t zEnd = std::min((bz + 1) * static_cast<size_t>(bs), iz);
        for(size_t z = bz * bs; z < zEnd; ++z)
          for(size_t y = by * bs; y < yEnd; ++y) {
            const size_t ly = y - by * bs;
            const size_t lz = z - bz * bs;
            table[bx + nb[0] * (y + iy * z)] =
                base + static_cast<uint32_t>(bs * ly + bs * bs * lz);
          }
      }
  uploadChunked(sparseBlockChunkNames_, table.data(),
                table.size() * sizeof(uint32_t));
}

void LBMEngine::uploadFlagsAndInitial() {
  colliderFlagsValid_ = false; // flags は静的分へ戻る
  slowListValid_      = false;
  massTargetCaptured_ = false; // 再初期化後は目標質量を測り直す
  if(hasSparseBlocks_) {
    // マスク変更に追従してブロック表を作り直す。確保容量 (init 時の
    // 活性ブロック数) を超える場合は分布関数バッファを確保し直せない
    // ため理由付きエラーにする (マスクは init() 前に設定すること)
    const LBMLatticeInfo& info0 = lbmLatticeInfo(config.lattice);
    const size_t bs             = static_cast<size_t>(config.sparseBlockSize);
    const size_t blockCells     = (info0.dim == 2) ? bs * bs : bs * bs * bs;
    const size_t active         = buildSparseBlockTable();
    if(active * blockCells > sparseCompactCells_)
      throw std::runtime_error(
          "LBMEngine: sparse blocks active block count grew beyond the "
          "allocated capacity (" +
          std::to_string(active) + " blocks > " +
          std::to_string(sparseCompactCells_ / blockCells) +
          " blocks); set the solid/inactive mask before init() so the "
          "compact distribution buffer is sized for it");
    uploadSparseRowTable();
  }
  const LBMLatticeInfo& info = lbmLatticeInfo(config.lattice);
  const auto hv                = haloVec(info);
  const int dims[3]            = {config.nx, config.ny, config.nz};
  auto nominalIndex = [&](int x, int y, int z) {
    return static_cast<size_t>(x) +
           static_cast<size_t>(config.nx) * (y + static_cast<size_t>(config.ny) * z);
  };

  const size_t chunkBytes = transferChunkBytes();
  ensureMaskBits();

  // 初期場 (rho/u) は固定 chunk ごとにコールバック評価してアップロードし、
  // 平衡分布への変換は lbm_init.comp (GPU) で行う。値の検査もここで済ませる。
  // 検査で例外になった場合、初期場 GPU バッファは途中まで書かれているが
  // 人口・ステップ数は変わらない (次回の初期化で全域を上書きする)。
  if(initialField_) {
    if(!hasInitField_) {
      if(!split_ && cells() * 16 > splitThreshold_)
        throw std::runtime_error(
            "LBMEngine: initial-field buffer (" +
            std::to_string(cells() * 16) +
            " bytes) exceeds the single-buffer limit (" +
            std::to_string(splitThreshold_) +
            " bytes) and split buffers are not active; set the initial "
            "field before init() or set config.maxBufferBytes smaller to "
            "force split buffers");
      checkBufferBudget(0, collidersEnabled_ || hasColliderBuffers_);
      if(initFieldChunkNames_.empty()) {
        initFieldIdx_ = addAuxBuffer("lbmInitField", cells() * 16,
                                     initFieldBytes_, initFieldChunkNames_);
      } else {
        // 前回の初期化後に縮小したバッファを戻す
        resizeAuxBuffer(initFieldChunkNames_, cells() * 16, initFieldBytes_);
      }
      hasInitField_ = true;
    }
    const size_t blockCells = std::max<size_t>(1, chunkBytes / 16);
    std::vector<float> buf(blockCells * 4);
    size_t idx = 0;
    int x = 0, y = 0, z = 0;
    while(idx < cells()) {
      const size_t n = std::min(blockCells, cells() - idx);
      for(size_t k = 0; k < n; ++k) {
        double rho = 1.0;
        std::array<double, 3> u{0.0, 0.0, 0.0};
        initialField_(x, y, z, rho, u);
        if(!isFiniteVal(rho) || rho <= 0.0 || !isFiniteVal3(u))
          throw std::runtime_error(
              "LBMEngine::initializeField: rho must be > 0 and u finite at every cell");
        buf[k * 4 + 0] = static_cast<float>(u[0]);
        buf[k * 4 + 1] = static_cast<float>(u[1]);
        buf[k * 4 + 2] = static_cast<float>(u[2]);
        buf[k * 4 + 3] = static_cast<float>(rho);
        if(++x == config.nx) { x = 0; if(++y == config.ny) { y = 0; ++z; } }
      }
      uploadLogicalRange(initFieldChunkNames_, idx * 16, buf.data(), n * 16);
      idx += n;
    }
  }

  // flags 構築 (境界マスク構築であり物理演算ではない)。セル種別は全体座標
  // から解析的に求め、固定 chunk ごとに構築・アップロードする (タイル全体の
  // flags 配列をホストに持たない)。
  auto typeAt = [&](const int global[3]) -> uint8_t {
    int outsideNonPeriodic = 0;
    int outsideAxis = -1, outsideSide = 0;
    bool inside = true;
    for(int axis = 0; axis < 3; ++axis) {
      if(global[axis] >= 0 && global[axis] < dims[axis]) continue;
      inside = false;
      if(axis < info.dim && !config.periodic[axis]) {
        ++outsideNonPeriodic;
        outsideAxis = axis;
        outsideSide = global[axis] < 0 ? 0 : 1;
      }
    }
    if(inside) {
      const size_t nidx = nominalIndex(global[0], global[1], global[2]);
      return solidAt(nidx) ? static_cast<uint8_t>(LBMCellFlag::Solid)
             : inactiveAt(nidx)
                 ? static_cast<uint8_t>(LBMCellFlag::Inactive)
                 : static_cast<uint8_t>(LBMCellFlag::Fluid);
    }
    if(outsideNonPeriodic == 1) {
      const auto type = config.faces[outsideAxis * 2 + outsideSide].type;
      return type == LBMFaceBC::ZouHeVelocity
                 ? static_cast<uint8_t>(LBMCellFlag::GhostZouHeVelocity)
             : type == LBMFaceBC::ZouHeDensity
                 ? static_cast<uint8_t>(LBMCellFlag::GhostZouHeDensity)
                 : static_cast<uint8_t>(LBMCellFlag::GhostWall);
    }
    if(outsideNonPeriodic > 1)
      return static_cast<uint8_t>(LBMCellFlag::Solid); // 角・辺
    int wrapped[3];
    for(int axis = 0; axis < 3; ++axis)
      wrapped[axis] = ((global[axis] % dims[axis]) + dims[axis]) % dims[axis];
    const size_t nidx = nominalIndex(wrapped[0], wrapped[1], wrapped[2]);
    return solidAt(nidx) ? static_cast<uint8_t>(LBMCellFlag::Solid)
           : inactiveAt(nidx)
               ? static_cast<uint8_t>(LBMCellFlag::Inactive)
               : static_cast<uint8_t>(LBMCellFlag::Fluid);
  };
  const bool wallLean = wallLeanEnabled();
  // Fast プリセット: 動かない固体・壁の近傍は内部セル印を妨げない。周期面を
  // またぐ固体も同じに扱う (端だけ反射の仕方が違うと周期方向の一様性が
  // 崩れる)。lbm_collider.comp の lbmStaticWall と同じ判定。
  const bool implicitWalls = implicitWallsEnabled();
  flagStaticFaces_         = staticFaceMask();
  auto isStaticWall = [&](const int ng[3]) {
    int face = -1;
    for(int axis = 0; axis < info.dim; ++axis) {
      if(ng[axis] >= 0 && ng[axis] < dims[axis]) continue;
      if(config.periodic[axis]) continue;
      if(face < 0) face = axis * 2 + (ng[axis] < 0 ? 0 : 1);
    }
    const uint8_t type = typeAt(ng);
    if(face >= 0)
      return (type == static_cast<uint8_t>(LBMCellFlag::GhostWall) ||
              type == static_cast<uint8_t>(LBMCellFlag::Solid)) &&
             (flagStaticFaces_ & (1u << face)) != 0u;
    return type == static_cast<uint8_t>(LBMCellFlag::Solid);
  };
  // Collider 有効時は slow リストを毎ステップ GPU 構築するので、
  // ホスト構築は Collider 無効時だけ行う
  const bool slowList = slowListActive() && !collidersEnabled_;
  std::vector<uint32_t> slowCells;
  if(slowList) slowCells.reserve(cells() / 16);
  std::vector<uint8_t> flagBuf(chunkBytes);
  for(const Tile& tile : tiles_) {
    size_t idx = 0;
    int ix = 0, iy = 0, iz = 0;
    while(idx < tile.internalCells) {
      const size_t n = std::min(chunkBytes, tile.internalCells - idx);
      for(size_t k = 0; k < n; ++k) {
        const int local[3]  = {ix - hv[0], iy - hv[1], iz - hv[2]};
        const int global[3] = {tile.origin[0] + local[0],
                               tile.origin[1] + local[1],
                               tile.origin[2] + local[2]};
        uint8_t flag = typeAt(global);
        const bool owned = local[0] >= 0 && local[0] < tile.size[0] &&
                           local[1] >= 0 && local[1] < tile.size[1] &&
                           local[2] >= 0 && local[2] < tile.size[2];
        if(owned && flag == static_cast<uint8_t>(LBMCellFlag::Fluid)) {
          // 内部セル印 (0x80): 全近傍が流体セルである担当セルに付け、
          // lbm_step.comp の fast path を有効化する。近傍がタイル外でも
          // ドメイン内なら halo の種別で判定でき、周期境界の外の近傍は
          // 巻き戻し先で判定する (halo 層への読み書きは periodic halo /
          // halo exchange がつなぐ)。非周期面・固体・Zou-He ghost が
          // 近傍にあるセルは従来どおり slow path。
          bool fast = true;
          for(const auto& e : info.e) {
            const int ng[3] = {global[0] + e[0], global[1] + e[1],
                               global[2] + e[2]};
            if(implicitWalls && isStaticWall(ng)) continue;
            for(int axis = 0; axis < 3; ++axis) {
              if(ng[axis] >= 0 && ng[axis] < dims[axis]) continue;
              if(!periodicFastAxis(axis)) fast = false;
            }
            if(!fast) break;
            if(typeAt(ng) != static_cast<uint8_t>(LBMCellFlag::Fluid)) {
              fast = false;
              break;
            }
          }
          if(fast) {
            flag |= 0x80;
          } else if(wallLean) {
            // 「壁面のみ slow」印 (0x40、LBM_BENCH_WALL_LEAN 時のみ):
            // 非流体の近傍が非周期面の外だけであるセルに付ける。既定
            // 構成では付けず flags は従来どおり。Collider pass は印を
            // 付け直さないため再構築範囲内では消えるが、範囲外では
            // 近傍が変わらないので印は有効なまま。
            bool wallOnly = true;
            for(const auto& e : info.e) {
              const int ng[3] = {global[0] + e[0], global[1] + e[1],
                                 global[2] + e[2]};
              bool outsideNonPeriodic = false;
              for(int axis = 0; axis < 3; ++axis)
                if((ng[axis] < 0 || ng[axis] >= dims[axis]) &&
                   !(axis < info.dim && config.periodic[axis]))
                  outsideNonPeriodic = true;
              if(outsideNonPeriodic) continue;
              if(typeAt(ng) != static_cast<uint8_t>(LBMCellFlag::Fluid)) {
                wallOnly = false;
                break;
              }
            }
            if(wallOnly) flag |= 0x40;
          }
        }
        if(slowList && owned &&
           (flag & 0x3f) == static_cast<uint8_t>(LBMCellFlag::Fluid) &&
           (flag & 0x80) == 0)
          slowCells.push_back(static_cast<uint32_t>(
              local[0] + tile.size[0] * (local[1] + tile.size[1] * local[2])));
        flagBuf[k] = flag;
        if(++ix == tile.internal[0]) {
          ix = 0;
          if(++iy == tile.internal[1]) { iy = 0; ++iz; }
        }
      }
      uploadLogicalRange(tile.flagsChunkNames, idx, flagBuf.data(), n);
      if(hasColliderBuffers_)
        uploadLogicalRange(tile.baseFlagsChunkNames, idx, flagBuf.data(), n);
      idx += n;
    }
    // 要素整列の padding は 0 で埋める (従来の全体配列アップロードと同じ)
    if(tile.flagsBytes > tile.internalCells) {
      const std::vector<uint8_t> zeros(tile.flagsBytes - tile.internalCells, 0);
      uploadLogicalRange(tile.flagsChunkNames, tile.internalCells,
                         zeros.data(), zeros.size());
      if(hasColliderBuffers_)
        uploadLogicalRange(tile.baseFlagsChunkNames, tile.internalCells,
                           zeros.data(), zeros.size());
    }
  }
  if(slowList) {
    slowListCount_ = static_cast<uint32_t>(slowCells.size());
    if(slowListBytes_ < slowCells.size() * 4)
      resizeAuxBuffer(slowListChunkNames_, cells() * 4, slowListBytes_);
    if(!slowCells.empty())
      uploadLogicalRange(slowListChunkNames_, 0, slowCells.data(),
                         slowCells.size() * 4);
    // Collider を使わない間はリストが変わらないので、実際の slow セル数まで
    // 縮小する。Collider 用バッファがある場合は GPU 構築の上限容量を保つ。
    if(!collidersEnabled_ && !hasColliderBuffers_)
      resizeAuxBuffer(slowListChunkNames_, slowCells.size() * 4,
                      slowListBytes_);
  }
  emitterStepsDone_.assign(emitters_.size(), 0);

  // sparse brick 活性リスト (リスト自体は常駐させず、chunk ごとに
  // アップロードして個数だけ保持する)
  activeBrickCount_ = 0;
  if(config.brickSize > 0) {
    const int bs = config.brickSize;
    auto brickActive = [&](int bx, int by, int bz) {
      for(int z = bz; z < std::min(bz + bs, config.nz); ++z)
        for(int y = by; y < std::min(by + bs, config.ny); ++y)
          for(int x = bx; x < std::min(bx + bs, config.nx); ++x) {
            const size_t nidx = nominalIndex(x, y, z);
            if(!solidAt(nidx) && !inactiveAt(nidx)) return true;
          }
      return false;
    };
    const size_t blockBricks = std::max<size_t>(1, chunkBytes / 12);
    std::vector<int32_t> origins(blockBricks * 3);
    size_t filled = 0;
    for(int bz = 0; bz < config.nz; bz += bs)
      for(int by = 0; by < config.ny; by += bs)
        for(int bx = 0; bx < config.nx; bx += bs) {
          if(!brickActive(bx, by, bz)) continue;
          origins[filled * 3 + 0] = bx;
          origins[filled * 3 + 1] = by;
          origins[filled * 3 + 2] = bz;
          ++filled;
          ++activeBrickCount_;
          if(filled == blockBricks) {
            uploadLogicalRange(brickListChunkNames_,
                               static_cast<size_t>(activeBrickCount_ - filled) * 12,
                               origins.data(), filled * 12);
            filled = 0;
          }
        }
    if(filled > 0)
      uploadLogicalRange(brickListChunkNames_,
                         static_cast<size_t>(activeBrickCount_ - filled) * 12,
                         origins.data(), filled * 12);
  }

  cur_  = 0;
  step_ = 0;
  runSync([&](VkCommandBuffer cmd) {
    for(const Tile& tile : tiles_) {
      detail::LBMSimPC pc = buildPC(tile, static_cast<uint32_t>(tile.internalCells), 0);
      pc.distIdxA = tile.distIdx[0];
      pc.distIdxB = tile.distIdx[1];
      if(initialField_) {
        pc.macroIdx = initFieldIdx_;
        pc.modeFlags |= (1u << 16);
      } else {
        pc.faceParam[0] = static_cast<float>(uniformU_[0]);
        pc.faceParam[1] = static_cast<float>(uniformU_[1]);
        pc.faceParam[2] = static_cast<float>(uniformU_[2]);
        pc.faceParam[3] = static_cast<float>(uniformRho_);
      }
      dispatch(cmd, pipelines().init, pc, static_cast<uint32_t>(tile.internalCells));
    }
    computeBarrier(cmd);
    // AB push 型ではステップは担当セルだけを読むため、初期 halo exchange は不要
    // (境界を跨いだ人口はステップ後の halo exchange で転送する)。
    if(config.computeSolidForce) {
      fillChunked(cmd, forceScratchChunkNames_);
      fillChunked(cmd, forcePartialsChunkNames_);
    }
    if(hasColliderBuffers_)
      for(const Tile& tile : tiles_)
        fillChunked(cmd, tile.wallVelChunkNames);
  });
  // 初期場 (16 B/cell) は初期化が済めば使わないので縮小する (slot は保持)
  if(hasInitField_) {
    resizeAuxBuffer(initFieldChunkNames_, 0, initFieldBytes_);
    hasInitField_ = false;
  }
}

detail::LBMSimPC LBMEngine::buildPC(const Tile& tile, uint32_t totalCells, uint32_t parity) const {
  const LBMLatticeInfo& info = lbmLatticeInfo(config.lattice);
  detail::LBMSimPC pc{};
  pc.distIdxA   = tile.distIdx[cur_];
  pc.distIdxB   = tile.distIdx[1 - cur_];
  pc.flagsIdx   = tile.flagsIdx;
  pc.macroIdx   = 0;
  pc.nx         = static_cast<uint32_t>(tile.size[0]);
  pc.ny         = static_cast<uint32_t>(tile.size[1]);
  pc.nz         = static_cast<uint32_t>(tile.size[2]);
  pc.totalCells = totalCells;
  pc.ix         = static_cast<uint32_t>(tile.internal[0]);
  pc.iy         = static_cast<uint32_t>(tile.internal[1]);
  pc.iz         = static_cast<uint32_t>(tile.internal[2]);
  pc.parity     = parity;
  pc.originX    = tile.origin[0];
  pc.originY    = tile.origin[1];
  pc.originZ    = tile.origin[2];
  pc.halo       = static_cast<uint32_t>(info.maxSpeed);
  pc.modeFlags  = (config.les ? 1u : 0u) | (decomposed_ ? 2u : 0u);
  if(implicitWallsEnabled()) pc.modeFlags |= flagStaticFaces_ << 20;
  for(int axis = 0; axis < 3; ++axis)
    if(config.periodic[axis]) pc.modeFlags |= (1u << (8 + axis));
  pc.tau   = static_cast<float>(config.tau);
  pc.lesCs = static_cast<float>(config.lesCs);
  pc.faceTypes = 0;
  for(int face = 0; face < 6; ++face) {
    uint32_t type = 0;
    if(config.faces[face].type == LBMFaceBC::ZouHeVelocity) type = 1;
    else if(config.faces[face].type == LBMFaceBC::ZouHeDensity) type = 2;
    pc.faceTypes |= (type << (face * 3));
    pc.faceParam[face * 4 + 0] = static_cast<float>(config.faces[face].velocity[0]);
    pc.faceParam[face * 4 + 1] = static_cast<float>(config.faces[face].velocity[1]);
    pc.faceParam[face * 4 + 2] = static_cast<float>(config.faces[face].velocity[2]);
    pc.faceParam[face * 4 + 3] = static_cast<float>(config.faces[face].density);
  }
  pc.forceX    = static_cast<float>(config.bodyForce[0]);
  pc.forceY    = static_cast<float>(config.bodyForce[1]);
  pc.forceZ    = static_cast<float>(config.bodyForce[2]);
  pc.solidVelX = static_cast<float>(config.solidVelocity[0]);
  pc.solidVelY = static_cast<float>(config.solidVelocity[1]);
  pc.solidVelZ = static_cast<float>(config.solidVelocity[2]);
  pc.auxIdx    = 0;
  pc.brickSize = static_cast<uint32_t>(std::max(config.brickSize, 0));
  if(hasSparseBlocks_) {
    // LBMSimPC.h 参照: halo 専用フィールドを疎確保用に流用する
    pc.srcIy      = sparseBlockIdx_;
    pc.srcIz      = static_cast<uint32_t>(sparseCompactCells_);
    pc.srcOriginX = log2Pow2Size(static_cast<size_t>(config.sparseBlockSize));
  }
  pc.globalNx  = static_cast<uint32_t>(config.nx);
  pc.globalNy  = static_cast<uint32_t>(config.ny);
  pc.globalNz  = static_cast<uint32_t>(config.nz);
  pc.wallVelIdx  = tile.wallVelIdx;
  pc.colliderIdx = colliderIdx_;
  return pc;
}

void LBMEngine::computeBarrier(VkCommandBuffer cmd) {
  VkMemoryBarrier b{};
  b.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
}

void LBMEngine::dispatchGroups(VkCommandBuffer cmd, ComputePipeline& k, const detail::LBMSimPC& pc,
                               uint32_t groups) {
  if(groups == 0) return;
  const uint32_t groupsX = std::min(groups, 65535u); // Vulkan の dispatch 上限回避
  const uint32_t groupsY = (groups + groupsX - 1) / groupsX;
  k.dispatchRaw(cmd, attrBuf_.descriptorSet, &pc, sizeof(detail::LBMSimPC), groupsX, groupsY);
}

uint32_t LBMEngine::workgroupSize() const {
  // 既定は 256。LBM_WORKGROUP (Phase 1 ベンチ) 指定時のみ変わる。
  uint32_t wg = 256u;
  for(const std::string& d : benchDefines)
    if(d.rfind("LBM_WORKGROUP=", 0) == 0) wg = static_cast<uint32_t>(std::stoul(d.substr(14)));
  if(wg == 0) throw std::runtime_error("LBMEngine::benchDefines: LBM_WORKGROUP must be > 0");
  return wg;
}

void LBMEngine::dispatch(VkCommandBuffer cmd, ComputePipeline& k, const detail::LBMSimPC& pc,
                         uint32_t count) {
  const uint32_t wg = workgroupSize();
  dispatchGroups(cmd, k, pc, (count + wg - 1u) / wg);
}

ComputePipeline& LBMEngine::slowListPipeline(int kind) {
  PipelineSet& set = pipelines();
  if(!set.slowListLoaded[kind]) {
    // リスト構築カーネルは workgroup 256 固定 (flagstats と同じ理由で
    // bench の LBM_WORKGROUP は渡さない)
    ShaderDefines defines;
    for(const auto& d : baseDefines())
      if(d.first != "LBM_WORKGROUP") defines.push_back(d);
    const char* names[3] = {"LBM_SLOWLIST_COUNT", "LBM_SLOWLIST_PREFIX",
                            "LBM_SLOWLIST_SCATTER"};
    defines.push_back({names[kind], "1"});
    set.slowList[kind].init(device_, attrBuf_.descriptorSetLayout,
                            shaderDir_ + "/lbm/lbm_slowlist.comp.spv", defines);
    set.slowListLoaded[kind] = true;
  }
  return set.slowList[kind];
}

// Collider 併用 slow_list: flags から slow リストを GPU 構築し、
// indirect dispatch 引数まで作る (count/prefix/scatter)。
// 呼び出し側でこの後に slow カーネルを indirect dispatch する。
void LBMEngine::recordSlowListCompaction(VkCommandBuffer cmd, uint32_t parity) {
  const Tile& tile = tiles_[0]; // slow_list は単一タイルのみ
  const uint32_t owned = static_cast<uint32_t>(cells());
  detail::LBMSimPC pc = buildPC(tile, owned, parity);
  pc.macroIdx = slowAuxIdx_;
  const uint32_t groups = (owned + 255u) / 256u;
  dispatchGroups(cmd, slowListPipeline(0), pc, groups); // count
  computeBarrier(cmd);
  detail::LBMSimPC prefixPc = pc;
  prefixPc.brickSize = workgroupSize(); // slow カーネルの workgroup
  dispatchGroups(cmd, slowListPipeline(1), prefixPc, 1); // prefix
  computeBarrier(cmd);
  detail::LBMSimPC scatterPc = pc;
  scatterPc.auxIdx = slowListIdx_;
  dispatchGroups(cmd, slowListPipeline(2), scatterPc, groups); // scatter
  // indirect 引数とリスト・総数の読みへの可視化
  VkMemoryBarrier b{};
  b.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT |
                    VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       0, 1, &b, 0, nullptr, 0, nullptr);
}

ComputePipeline& LBMEngine::massPipeline(int kind) {
  PipelineSet& set = pipelines();
  if(!set.massLoaded[kind]) {
    ShaderDefines defines;
    for(const auto& d : baseDefines())
      if(d.first != "LBM_WORKGROUP") defines.push_back(d);
    const char* names[3] = {"LBM_MASS_REDUCE", "LBM_MASS_FINALIZE",
                            "LBM_MASS_SCALE"};
    defines.push_back({names[kind], "1"});
    set.mass[kind].init(device_, attrBuf_.descriptorSetLayout,
                        shaderDir_ + "/lbm/lbm_mass.comp.spv", defines);
    set.massLoaded[kind] = true;
  }
  return set.mass[kind];
}

// 全域質量補正: 流体総質量を reduction で測り、初回は目標として保存、
// 以後は alpha = 目標 / 現在 を全人口へ掛ける。呼び出し位置は
// Collider pass の後・Emitter/step の前 (flags と人口の所在が確定した
// 時点)。traffic は間隔 100 ステップで reduction 読み (人口 76 B/cell)
// + scale 読み書き (152 B/cell) を 100 で割った約 2.3 B/cell/step
// (理論、step 本体 76 B/cell の約 3%)。
void LBMEngine::recordMassCorrection(VkCommandBuffer cmd, uint32_t parity,
                                     bool capture) {
  const Tile& tile = tiles_[0]; // 単一タイルのみ (init で検査済み)
  const uint32_t owned = static_cast<uint32_t>(cells());
  const uint32_t groups = (owned + 255u) / 256u;
  detail::LBMSimPC pc = buildPC(tile, owned, parity);
  pc.macroIdx = massAuxIdx_;
  dispatchGroups(cmd, massPipeline(0), pc, groups); // reduce
  computeBarrier(cmd);
  detail::LBMSimPC finPc = pc;
  finPc.totalCells = groups;
  finPc.brickSize  = capture ? 1u : 0u;
  dispatchGroups(cmd, massPipeline(1), finPc, 1); // finalize
  if(capture) return;
  computeBarrier(cmd);
  detail::LBMSimPC scalePc = pc;
  scalePc.totalCells =
      static_cast<uint32_t>(tile.internalCells);
  const uint32_t scaleGroups = (scalePc.totalCells + 255u) / 256u;
  dispatchGroups(cmd, massPipeline(2), scalePc, scaleGroups); // scale
  computeBarrier(cmd);
}

void LBMEngine::recordHaloExchange(VkCommandBuffer cmd, bool aaPre) {
  const LBMLatticeInfo& info = lbmLatticeInfo(config.lattice);
  const int h                  = info.maxSpeed;
  const int tileDims[3]        = {config.tiles[0], config.tiles[1], config.tiles[2]};
  auto tileAt = [&](int tx, int ty, int tz) -> const Tile& {
    return tiles_[static_cast<size_t>(tx) +
                  static_cast<size_t>(tileDims[0]) *
                      (ty + static_cast<size_t>(tileDims[1]) * tz)];
  };
  for(int tz = 0; tz < tileDims[2]; ++tz)
    for(int ty = 0; ty < tileDims[1]; ++ty)
      for(int tx = 0; tx < tileDims[0]; ++tx) {
        const Tile& dest = tileAt(tx, ty, tz);
        const int destCoord[3] = {tx, ty, tz};
        for(int oz = -1; oz <= 1; ++oz)
          for(int oy = -1; oy <= 1; ++oy)
            for(int ox = -1; ox <= 1; ++ox) {
              const int offset[3] = {ox, oy, oz};
              if(ox == 0 && oy == 0 && oz == 0) continue;
              if(info.dim == 2 && oz != 0) continue;
              int srcCoord[3];
              bool skip = false;
              for(int axis = 0; axis < 3; ++axis) {
                srcCoord[axis] = destCoord[axis] + offset[axis];
                if(srcCoord[axis] >= 0 && srcCoord[axis] < tileDims[axis]) continue;
                if(axis < info.dim && config.periodic[axis]) {
                  srcCoord[axis] =
                      ((srcCoord[axis] % tileDims[axis]) + tileDims[axis]) % tileDims[axis];
                } else {
                  skip = true;
                }
              }
              if(skip) continue;
              const Tile& src = tileAt(srcCoord[0], srcCoord[1], srcCoord[2]);
              // 受け側境界担当セルのスラブ (隣接タイルから人口を受け取る層)
              int slabOrigin[3], slabSize[3];
              for(int axis = 0; axis < 3; ++axis) {
                if(axis >= info.dim) {
                  slabOrigin[axis] = 0;
                  slabSize[axis]   = 1;
                } else if(offset[axis] < 0) {
                  slabOrigin[axis] = 0;
                  slabSize[axis]   = h;
                } else if(offset[axis] > 0) {
                  slabOrigin[axis] = dest.size[axis] - h;
                  slabSize[axis]   = h;
                } else {
                  slabOrigin[axis] = 0;
                  slabSize[axis]   = dest.size[axis];
                }
              }
              const uint32_t slabCells = static_cast<uint32_t>(slabSize[0]) *
                                         static_cast<uint32_t>(slabSize[1]) *
                                         static_cast<uint32_t>(slabSize[2]);
              detail::LBMSimPC pc   = buildPC(dest, slabCells, 0);
              pc.distIdxA   = dest.distIdx[cur_];
              pc.distIdxB   = src.distIdx[cur_];
              pc.nx         = static_cast<uint32_t>(slabSize[0]);
              pc.ny         = static_cast<uint32_t>(slabSize[1]);
              pc.nz         = static_cast<uint32_t>(slabSize[2]);
              pc.auxIdx     = src.flagsIdx;
              pc.faceParam[0] = static_cast<float>(slabOrigin[0]);
              pc.faceParam[1] = static_cast<float>(slabOrigin[1]);
              pc.faceParam[2] = static_cast<float>(slabOrigin[2]);
              pc.faceParam[4] = static_cast<float>(dest.size[0]);
              pc.faceParam[5] = static_cast<float>(dest.size[1]);
              pc.faceParam[6] = static_cast<float>(dest.size[2]);
              pc.faceParam[8] = static_cast<float>(offset[0]);
              pc.faceParam[9] = static_cast<float>(offset[1]);
              pc.faceParam[10] = static_cast<float>(offset[2]);
              pc.srcIx      = static_cast<uint32_t>(src.internal[0]);
              pc.srcIy      = static_cast<uint32_t>(src.internal[1]);
              pc.srcIz      = static_cast<uint32_t>(src.internal[2]);
              pc.srcOriginX = src.origin[0];
              pc.srcOriginY = src.origin[1];
              pc.srcOriginZ = src.origin[2];
              dispatch(cmd, aaPre ? pipelines().haloPre : pipelines().halo, pc,
                       slabCells);
            }
      }
}

bool LBMEngine::periodicFastAxis(int axis) const {
  // 周期端セルを fast path に入れてよい軸か。低側・高側の端層が重なる
  // 極小ドメインでは巻き戻しが一意でないため従来動作 (slow path) にする。
  const LBMLatticeInfo& info = lbmLatticeInfo(config.lattice);
  if(axis >= info.dim || !config.periodic[axis]) return false;
  if(hasBenchDefine("LBM_BENCH_NO_PERIODIC_FAST")) return false;
  const int dims[3] = {config.nx, config.ny, config.nz};
  return dims[axis] > 2 * info.maxSpeed;
}

void LBMEngine::recordPeriodicHalo(VkCommandBuffer cmd, uint32_t parity, bool pre) {
  if(decomposed_ || tiles_.size() != 1) return; // decomposition は halo exchange が担う
  if(hasBenchDefine("LBM_BENCH_NO_FASTPATH")) return; // 全セル slow は直接書く
  const LBMLatticeInfo& info = lbmLatticeInfo(config.lattice);
  const int ms = info.maxSpeed;
  const int dims[3] = {config.nx, config.ny, config.nz};
  bool any = false;
  for(int axis = 0; axis < info.dim; ++axis) any = any || periodicFastAxis(axis);
  if(!any) return;
  const Tile& tile = tiles_[0];
  const bool aa = (config.streaming == LBMStreaming::AA);
  for(int axis = 0; axis < info.dim; ++axis) {
    if(!periodicFastAxis(axis)) continue;
    for(int side = 0; side < 2; ++side) {
      int slabOrigin[3] = {0, 0, 0};
      int slabSize[3] = {dims[0], dims[1], dims[2]};
      slabSize[axis] = ms;
      slabOrigin[axis] = (side == 0) ? 0 : dims[axis] - ms;
      const uint32_t count = static_cast<uint32_t>(slabSize[0]) *
                             static_cast<uint32_t>(slabSize[1]) *
                             static_cast<uint32_t>(slabSize[2]);
      detail::LBMSimPC pc = buildPC(tile, count, parity);
      // AB の post コピーは step が書いた側 (swap 前の distIdxB) を読む
      pc.distIdxA = aa ? tile.distIdx[0] : tile.distIdx[1 - cur_];
      pc.nx = static_cast<uint32_t>(slabSize[0]);
      pc.ny = static_cast<uint32_t>(slabSize[1]);
      pc.nz = static_cast<uint32_t>(slabSize[2]);
      pc.faceParam[0] = static_cast<float>(slabOrigin[0]);
      pc.faceParam[1] = static_cast<float>(slabOrigin[1]);
      pc.faceParam[2] = static_cast<float>(slabOrigin[2]);
      pc.faceParam[4] = static_cast<float>(axis);
      pc.faceParam[5] = static_cast<float>(side);
      dispatch(cmd, pre ? pipelines().periodicHaloPre : pipelines().periodicHaloPost,
               pc, count);
    }
  }
  computeBarrier(cmd);
}

// ── 単位 ────────────────────────────────────────────────────────────────────

void LBMEngine::validateUnits() const {
  if(!std::isfinite(cellSize) || cellSize <= 0.0f)
    throw std::runtime_error("LBMEngine: cellSize must be finite and > 0 [m]");
  if(!std::isfinite(dt) || dt <= 0.0f)
    throw std::runtime_error("LBMEngine: dt must be finite and > 0 [s]");
  if(!std::isfinite(origin.x) || !std::isfinite(origin.y) || !std::isfinite(origin.z))
    throw std::runtime_error("LBMEngine: origin must be finite [m]");
}

void LBMEngine::setViscosityPhysical(double nuPhys) {
  validateUnits();
  if(!isFiniteVal(nuPhys) || nuPhys <= 0.0)
    throw std::runtime_error("LBMEngine::setViscosityPhysical: nu must be finite and > 0 [m^2/s]");
  const double nuLattice = nuPhys * dt / (static_cast<double>(cellSize) * cellSize);
  config.tau = 0.5 + nuLattice / lbmLatticeInfo(config.lattice).cs2;
}

double LBMEngine::viscosityPhysical() const {
  validateUnits();
  return viscosity() * static_cast<double>(cellSize) * cellSize / dt;
}

// ── Emitter ─────────────────────────────────────────────────────────────────

void LBMEngine::validateEmitter(const Emitter& e) const {
  auto fail = [](const std::string& msg) {
    throw std::runtime_error("LBMEngine: " + msg);
  };
  if(e.densityRate != 0.0f)
    fail("emitter densityRate is not supported (LBM is isothermal single-phase; "
         "density is solved, not injected). Use inflowVelocity/velRate for velocity inflow");
  if(e.temperature != 0.0f)
    fail("emitter temperature is not supported (LBM has no temperature field)");
  if(e.fuelRate != 0.0f)
    fail("emitter fuelRate is not supported (LBM has no fuel field)");
  if(e.expansion != 0.0f)
    fail("emitter expansion is not supported (LBM has no divergence source; "
         "use inflowVelocity/radialSpeed for outflow)");
  if(e.noise != 0.0f || e.breakup != 0.0f)
    fail("emitter noise/breakup is not supported in LBM (shape is analytic)");
  if(e.setValue)
    fail("emitter setValue is not supported in LBM (velocity is blended by velRate)");
  if(!std::isfinite(e.velRate) || e.velRate < 0.0f)
    fail("emitter velRate must be finite and >= 0 [1/s]");
  if(!std::isfinite(e.radialSpeed))
    fail("emitter radialSpeed must be finite [m/s]");
  const glm::vec3 extent = e.extent();
  if(!std::isfinite(e.center.x) || !std::isfinite(e.center.y) || !std::isfinite(e.center.z) ||
     !std::isfinite(e.center_vel.x) || !std::isfinite(e.center_vel.y) ||
     !std::isfinite(e.center_vel.z) || !std::isfinite(e.inflowVelocity.x) ||
     !std::isfinite(e.inflowVelocity.y) || !std::isfinite(e.inflowVelocity.z) ||
     !std::isfinite(extent.x) || !std::isfinite(extent.y) || !std::isfinite(extent.z))
    fail("emitter center/center_vel/inflowVelocity/extent must be finite");
  if(extent.x < 0.0f || extent.y < 0.0f || extent.z < 0.0f)
    fail("emitter extent must be >= 0 [m]");
}

void LBMEngine::addEmitter(std::shared_ptr<Emitter> emitter) {
  if(!emitter) throw std::runtime_error("LBMEngine::addEmitter: null emitter");
  validateUnits();
  validateEmitter(*emitter);
  if(initialized_ && hasMassAux_)
    throw std::runtime_error(
        "LBMEngine: massCorrectionInterval cannot be used with emitters "
        "(the correction would cancel the injected mass)");
  emitters_.push_back(std::move(emitter));
  emitterStepsDone_.push_back(0);
}

void LBMEngine::clearEmitters() {
  emitters_.clear();
  emitterStepsDone_.clear();
}

ComputePipeline& LBMEngine::emitPipeline(EmitterShape shape) {
  PipelineSet& set = pipelines();
  const int idx    = static_cast<int>(shape);
  if(!set.emitLoaded[idx]) {
    ShaderDefines defines = auxDefines();
    defines.push_back({"LBM_EMIT_SHAPE", std::to_string(idx)});
    set.emit[idx].init(device_, attrBuf_.descriptorSetLayout,
                       shaderDir_ + "/lbm/lbm_emit.comp.spv", defines);
    set.emitLoaded[idx] = true;
  }
  return set.emit[idx];
}

void LBMEngine::recordEmitters(VkCommandBuffer cmd, uint32_t parity) {
  if(emitters_.empty()) return;
  validateUnits();
  const float velScale = dt / cellSize;
  bool dispatched      = false;
  for(size_t si = 0; si < emitters_.size(); ++si) {
    Emitter& e = *emitters_[si];
    int& done  = emitterStepsDone_[si];
    // PyroEngine と同じ step_count の意味 (-1: 最初の1回、0: 無限、>0: 指定回数)
    if(e.step_count == -1 ? done != 0 : e.step_count > 0 && done >= e.step_count) continue;
    validateEmitter(e);
    ++done;
    const glm::vec3 center = e.center;
    e.center += e.center_vel * dt; // Pyro と同じく今ステップは移動前の中心で注入
    if(e.velRate <= 0.0f) continue;

    const glm::vec3 extent = e.extent();
    glm::vec3 half = (e.shape() == EmitterShape::RING)
                         ? glm::vec3(extent.x + extent.y, extent.x + extent.y, extent.z)
                         : extent;
    half *= 1.15f; // フォールオフ (dn <= 1.15) の分
    const int dims[3] = {config.nx, config.ny, config.nz};
    int boxLo[3], boxHi[3]; // 全体セル座標 [lo, hi)
    for(int axis = 0; axis < 3; ++axis) {
      const float lo = (center[axis] - half[axis] - origin[axis]) / cellSize;
      const float hi = (center[axis] + half[axis] - origin[axis]) / cellSize;
      boxLo[axis] = std::max(0, static_cast<int>(std::floor(lo)) - 1);
      boxHi[axis] = std::min(dims[axis], static_cast<int>(std::ceil(hi)) + 1);
    }
    for(const Tile& tile : tiles_) {
      int lo[3], hi[3];
      bool empty = false;
      for(int axis = 0; axis < 3; ++axis) {
        lo[axis] = std::max(boxLo[axis], tile.origin[axis]);
        hi[axis] = std::min(boxHi[axis], tile.origin[axis] + tile.size[axis]);
        if(hi[axis] <= lo[axis]) empty = true;
      }
      if(empty) continue;
      const uint32_t boxCells = static_cast<uint32_t>(hi[0] - lo[0]) *
                                static_cast<uint32_t>(hi[1] - lo[1]) *
                                static_cast<uint32_t>(hi[2] - lo[2]);
      detail::LBMSimPC pc = buildPC(tile, boxCells, parity);
      pc.faceParam[0] = center.x;
      pc.faceParam[1] = center.y;
      pc.faceParam[2] = center.z;
      pc.faceParam[3] = cellSize;
      pc.faceParam[4] = extent.x;
      pc.faceParam[5] = extent.y;
      pc.faceParam[6] = extent.z;
      pc.faceParam[7] = dt;
      const glm::vec3 inflowLat = e.inflowVelocity * velScale;
      pc.faceParam[8]  = inflowLat.x;
      pc.faceParam[9]  = inflowLat.y;
      pc.faceParam[10] = inflowLat.z;
      pc.faceParam[11] = e.radialSpeed * velScale;
      pc.faceParam[12] = origin.x;
      pc.faceParam[13] = origin.y;
      pc.faceParam[14] = origin.z;
      pc.faceParam[15] = e.velRate;
      pc.faceParam[16] = static_cast<float>(lo[0] - tile.origin[0]);
      pc.faceParam[17] = static_cast<float>(lo[1] - tile.origin[1]);
      pc.faceParam[18] = static_cast<float>(lo[2] - tile.origin[2]);
      pc.faceParam[20] = static_cast<float>(hi[0] - lo[0]);
      pc.faceParam[21] = static_cast<float>(hi[1] - lo[1]);
      pc.faceParam[22] = static_cast<float>(hi[2] - lo[2]);
      dispatch(cmd, emitPipeline(e.shape()), pc, boxCells);
      dispatched = true;
    }
  }
  if(dispatched) computeBarrier(cmd);
}

// ── Collider ────────────────────────────────────────────────────────────────

void LBMEngine::checkBufferBudget(size_t extraChunks, bool withColliders) const {
  LBMConfig cfg = config;
  normalizeConfig(cfg);
  // init 前に不正な config で呼ばれた場合は、init() の validateConfig に
  // 理由付きエラーを任せる (ここでは割算の安全だけ確保する)
  if(cfg.nx < 1 || cfg.ny < 1 || cfg.nz < 1 || cfg.tiles[0] < 1 ||
     cfg.tiles[1] < 1 || cfg.tiles[2] < 1)
    return;
  if(cfg.maxBufferBytes != 0 && cfg.maxBufferBytes < kMinMaxBufferBytes)
    throw std::runtime_error(
        "LBMEngine: maxBufferBytes must be 0 (automatic, ~4 GiB threshold) "
        "or >= " +
        std::to_string(kMinMaxBufferBytes) + " bytes");
  const LBMLatticeInfo& info = lbmLatticeInfo(cfg.lattice);
  const size_t cellCount       = static_cast<size_t>(cfg.nx) * cfg.ny * cfg.nz;
  std::vector<size_t> internals;
  if(!tiles_.empty()) {
    for(const Tile& tile : tiles_) internals.push_back(tile.internalCells);
  } else {
    internals = tileInternalCells(cfg, info);
  }
  const bool colliders       = withColliders || hasColliderBuffers_;
  const bool includeInitField = hasInitField_ || initialField_ != nullptr;
  const size_t extra          = extraChunks + meshSDFChunks_;
  size_t buffers;
  if(initialized_) {
    SplitPlan plan;
    plan.split      = split_;
    plan.threshold  = splitThreshold_;
    plan.chunkBytes = chunkBytes_;
    plan.chunkLog2  = chunkLog2_;
    const std::vector<size_t> distCells =
        hasSparseBlocks_ ? std::vector<size_t>{sparseCompactCells_}
                         : std::vector<size_t>{};
    buffers = countBindless(cfg, info, cellCount, internals, fp16Native_, plan,
                            colliders, includeInitField, extra,
                            hasSlowList_ || slowListActive(), distCells);
  } else {
    // init 前は FP16 native 対応が未定のため両 variant の小さい方で判定し、
    // 実 variant の最終判定は init() で行う
    const bool variants[2] = {false, true};
    const int nVariants    = (cfg.storage == LBMStorage::FP16) ? 2 : 1;
    buffers                = std::numeric_limits<size_t>::max();
    for(int v = 0; v < nVariants; ++v) {
      const SplitPlan plan = planSplit(cfg, info, cellCount, internals,
                                       variants[v], colliders, includeInitField,
                                       slowListActive());
      buffers = std::min(buffers,
                         countBindless(cfg, info, cellCount, internals,
                                       variants[v], plan, colliders,
                                       includeInitField, extra,
                                       slowListActive()));
    }
  }
  if(buffers > MAX_BINDLESS_BUFFERS)
    throw std::runtime_error("LBMEngine: " + bindlessBudgetMessage(buffers));
}

void LBMEngine::checkColliderBufferFit() const {
  for(const Tile& tile : tiles_) {
    // wallVel のワード添字 internalIdx*3 が uint32 に収まる範囲
    if(tile.internalCells >
       std::numeric_limits<uint32_t>::max() / 3)
      throw std::runtime_error(
          "LBMEngine: tile internal cell count too large for Collider "
          "wall-velocity indexing (limit (2^32-1)/3); use domain "
          "domain decomposition to shrink tiles");
    if(!split_ && (tile.internalCells * 12 > splitThreshold_ ||
                   tile.flagsBytes > splitThreshold_))
      throw std::runtime_error(
          "LBMEngine: Collider buffers (wallVel " +
          std::to_string(tile.internalCells * 12) + " bytes) exceed the "
          "single-buffer limit (" + std::to_string(splitThreshold_) +
          " bytes) and split buffers are not active; call setColliders() "
          "before init() or set config.maxBufferBytes smaller to force "
          "split buffers");
  }
}

void LBMEngine::ensureColliderBuffers() {
  if(hasColliderBuffers_) return;
  colliderFlagsValid_ = false;
  checkColliderBufferFit();
  checkBufferBudget(0, true);
  const bool copyFromCurrentFlags = initialized_;
  for(size_t ti = 0; ti < tiles_.size(); ++ti) {
    Tile& tile               = tiles_[ti];
    const std::string suffix = "_t" + std::to_string(ti);
    tile.baseFlagsName       = "lbmBaseFlags" + suffix;
    size_t actual            = 0;
    tile.baseFlagsIdx = addAuxBuffer(tile.baseFlagsName, tile.flagsBytes, actual,
                                     tile.baseFlagsChunkNames);
    tile.wallVelName  = "lbmWallVel" + suffix;
    tile.wallVelIdx   = addAuxBuffer(tile.wallVelName, tile.internalCells * 12,
                                     tile.wallVelBytes, tile.wallVelChunkNames);
  }
  colliderIdx_ = addAuxBuffer("lbmColliders", kColliderBufferBytes,
                              colliderBytes_, colliderChunkNames_);
  hasColliderBuffers_ = true;
  // Collider 併用 slow_list の補助バッファ (indirect 引数 + 総数 +
  // workgroup offset)。slow_list 無効構成では確保しない。
  // 静的リスト用に縮小した slow_list を GPU 構築の上限容量へ戻す
  if(slowListActive() && hasSlowList_ && slowListBytes_ < cells() * 4)
    resizeAuxBuffer(slowListChunkNames_, cells() * 4, slowListBytes_);
  if(slowListActive() && !hasSlowAux_) {
    const size_t bytes = (4 + (cells() + 255) / 256) * sizeof(uint32_t);
    slowAuxIdx_ = addAuxBuffer("lbmSlowAux", bytes, slowAuxBytes_,
                               slowAuxChunkNames_);
    hasSlowAux_ = true;
  }
  if(copyFromCurrentFlags) {
    // init 後に初めて有効化された場合: 現在の flags は静的分だけなので、
    // そのまま baseFlags の土台にできる (GPU コピー)。
    runSync([&](VkCommandBuffer cmd) {
      for(const Tile& tile : tiles_) {
        copyChunked(cmd, tile.flagsChunkNames, tile.baseFlagsChunkNames,
                    tile.flagsBytes);
        fillChunked(cmd, tile.wallVelChunkNames);
      }
    });
  }
}

void LBMEngine::setColliders(const ColliderSet& cols) {
  validateUnits();
  if(config.sparseBlockSize > 0 && cols.count() > 0)
    throw std::runtime_error(
        "LBMEngine::setColliders: sparse blocks (sparseBlockSize) cannot be "
        "combined with colliders (collider flags change every step, so a "
        "static block table cannot guarantee that newly exposed fluid cells "
        "lie in allocated blocks; use a static solid/inactive mask instead)");
  if(cols.count() > 64)
    throw std::runtime_error("LBMEngine::setColliders: at most 64 colliders are "
                             "supported (got " +
                             std::to_string(cols.count()) + ")");
  for(const ColliderPrimitive& c : cols.data()) {
    if(c.type > static_cast<uint32_t>(ColliderType::CYLINDER))
      throw std::runtime_error("LBMEngine::setColliders: unknown collider type " +
                               std::to_string(c.type));
    const float fields[] = {c.px, c.py, c.pz, c.nx, c.ny, c.nz, c.radius,
                            c.vx, c.vy, c.vz, c.restitution, c.friction,
                            c.qx, c.qy, c.qz, c.qw, c.wx, c.wy, c.wz};
    for(float v : fields)
      if(!std::isfinite(v))
        throw std::runtime_error("LBMEngine::setColliders: collider fields must be finite");
    const auto type = static_cast<ColliderType>(c.type);
    if((type == ColliderType::SPHERE || type == ColliderType::CAPSULE ||
        type == ColliderType::CYLINDER) &&
       c.radius < 0.0f)
      throw std::runtime_error("LBMEngine::setColliders: collider radius must be >= 0 [m]");
    if(type == ColliderType::BOX && (c.nx <= 0.0f || c.ny <= 0.0f || c.nz <= 0.0f))
      throw std::runtime_error("LBMEngine::setColliders: box half extents must be > 0 [m]");
    if(type == ColliderType::CYLINDER && c.nz < 0.0f)
      throw std::runtime_error("LBMEngine::setColliders: cylinder half height must be >= 0 [m]");
    if(type == ColliderType::PLANE && c.nx * c.nx + c.ny * c.ny + c.nz * c.nz <= 0.0f)
      throw std::runtime_error("LBMEngine::setColliders: plane normal must be nonzero");
    if(type == ColliderType::MESH_SDF && c.pad2 != 0.0f)
      throw std::runtime_error("LBMEngine::setColliders: mesh SDF softBand is not supported "
                               "(bounce-back uses the cell-center inside test only)");
    if(type == ColliderType::MESH_SDF && c.radius <= 0.0f)
      throw std::runtime_error("LBMEngine::setColliders: mesh SDF cellSize must be > 0 [m] "
                               "(upload the SDF with uploadColliderMeshSDF first)");
  }
  if(cols.empty() && !collidersEnabled_) {
    pendingColliders_.clear();
    return;
  }
  const bool firstEnable = !collidersEnabled_;
  // 確保できない場合は状態を変える前に理由付きエラーにする
  if(initialized_ && !hasColliderBuffers_) {
    checkColliderBufferFit();
    checkBufferBudget(0, true);
  }
  collidersEnabled_ = true;
  pendingColliders_ = cols.data();
  collidersDirty_   = true;
  if(initialized_) {
    ensureColliderBuffers();
    if(firstEnable) createPipelines(); // LBM_COLLIDERS variant へ切り替える
  } else {
    checkBufferBudget(0, true);
  }
}

void LBMEngine::clearColliders() { setColliders(ColliderSet{}); }

uint32_t LBMEngine::uploadColliderMeshSDF(const LocalMeshSDF& grid) {
  if(!initialized_)
    throw std::runtime_error("LBMEngine::uploadColliderMeshSDF: call after init()");
  if(grid.res == 0 || grid.data.size() != static_cast<size_t>(grid.res) * grid.res * grid.res)
    throw std::runtime_error("LBMEngine::uploadColliderMeshSDF: data size must equal res^3");
  if(!std::isfinite(grid.cellSize) || grid.cellSize <= 0.0f)
    throw std::runtime_error("LBMEngine::uploadColliderMeshSDF: cellSize must be > 0 [m]");
  const size_t bytes = grid.data.size() * sizeof(float);
  if(grid.data.size() > std::numeric_limits<uint32_t>::max())
    throw std::runtime_error(
        "LBMEngine::uploadColliderMeshSDF: SDF element count exceeds "
        "uint32 shader indexing");
  if(!split_ && bytes > splitThreshold_)
    throw std::runtime_error(
        "LBMEngine::uploadColliderMeshSDF: SDF buffer (" +
        std::to_string(bytes) + " bytes) exceeds the single-buffer limit (" +
        std::to_string(splitThreshold_) +
        " bytes) and split buffers are not active; set "
        "config.maxBufferBytes smaller to force split buffers");
  const size_t auxElem = fp16Native_ ? 2 : 4;
  const size_t chunks =
      split_ ? ceilDivSize(ceilDivSize(bytes, auxElem) * auxElem, chunkBytes_)
             : 1;
  checkBufferBudget(chunks, collidersEnabled_ || hasColliderBuffers_);
  const std::string name = "lbmMeshSDF_" + std::to_string(nextMeshSDFId_++);
  size_t actual          = 0;
  std::vector<std::string> chunkNames;
  const uint32_t idx = addAuxBuffer(name, bytes, actual, chunkNames);
  meshSDFBytes_ += actual;
  meshSDFChunks_ += chunkNames.size();
  uploadChunked(chunkNames, grid.data.data(), bytes);
  return idx;
}

void LBMEngine::recordColliders(VkCommandBuffer cmd, uint32_t parity) {
  validateUnits();
  // 形状・壁速度場が前回記録時と変わらず、flags がその再構築結果の
  // ままなら pass を省略する。固体→流体の埋め直しは集合が変わる
  // ステップでのみ起こるため、省略しても人口は変わらない。
  // prevRecordedColliders_ は省略中も「flags に対応する集合」のまま
  // 保持し、次に変わったステップの AABB 和集合に使う。
  if(colliderFlagsValid_ && !hasBenchDefine("LBM_BENCH_NO_COLLIDER_SKIP") &&
     pendingColliders_.size() == prevRecordedColliders_.size() &&
     cellSize == colliderCellSize_ && dt == colliderDt_ &&
     origin == colliderOrigin_ && config.solidVelocity == colliderSolidVel_) {
    bool equivalent = true;
    for(size_t i = 0; i < pendingColliders_.size(); ++i)
      if(!colliderEquivalent(pendingColliders_[i], prevRecordedColliders_[i]))
        equivalent = false;
    if(equivalent) {
      ++colliderPassSkipped_;
      return;
    }
  }
  const uint32_t cellsPerWord = fp16Native_ ? 2u : 4u;

  // flags 再構築 pass は物体 AABB (今ステップ分と前ステップ分の和集合 +
  // 余白) だけ dispatch するのが既定 (Phase 1 実測で Collider 低下が
  // 解消し、結果は全領域版と一致)。和集合の外では flags・壁速度とも
  // 前ステップの値が全領域再構築の結果と一致する (余白は fast 判定の
  // 近傍距離 + セル中心の離散化分)。平面・メッシュ SDF・周期境界を
  // 跨ぐ物体・domain decomposition 時は全領域 dispatch に戻る
  // (結果はどちらも同じ)。LBM_BENCH_COLLIDER_FULL で全領域に固定できる。
  // 静的固体の壁速度 (solidVelocity) は全領域版だけが範囲外まで書くので、
  // 非 0 のときは全領域 dispatch にする
  const bool movingStaticSolid = config.solidVelocity[0] != 0.0 ||
                                 config.solidVelocity[1] != 0.0 ||
                                 config.solidVelocity[2] != 0.0;
  bool useAABB = !hasBenchDefine("LBM_BENCH_COLLIDER_FULL") && !decomposed_ &&
                 !movingStaticSolid && !pendingColliders_.empty();
  // dispatch 箱の一覧 (全体セル座標 [lo, hi))。既定は「変わった
  // プリミティブごと」の小さい箱で、形状・壁速度場が不変な物体
  // (軸まわり回転の hub 円柱など) の領域は dispatch しない。flags が
  // 変わりうるのは変わった物体の前後 AABB 和集合 + 余白の中だけなので
  // 結果は全領域版と一致する。箱同士が重なるセルは複数回評価されるが
  // 書く値は同じで、固体→流体の埋め直しは最初の dispatch だけが行う
  // (prevFlag が更新されるため)。プリミティブ数が減った場合 (除去) と
  // A/B 用 LBM_BENCH_COLLIDER_UNION_BOX では従来の和集合 1 箱にする。
  struct ColliderBox {
    std::array<int, 3> lo, hi;
  };
  std::vector<ColliderBox> boxes;
  if(useAABB) {
    const LBMLatticeInfo& info = lbmLatticeInfo(config.lattice);
    const int margin = info.maxSpeed + 2;
    const int globalN[3] = {config.nx, config.ny, config.nz};
    auto toBox = [&](const glm::vec3& mn, const glm::vec3& mx, ColliderBox& box) {
      for(int axis = 0; axis < 3; ++axis) {
        box.lo[axis] =
            static_cast<int>(std::floor((mn[axis] - origin[axis]) / cellSize)) - margin;
        box.hi[axis] =
            static_cast<int>(std::ceil((mx[axis] - origin[axis]) / cellSize)) + margin;
        if(axis < info.dim && config.periodic[axis] &&
           (box.lo[axis] < 0 || box.hi[axis] > globalN[axis]))
          useAABB = false; // 周期境界を跨ぐ物体は全領域に戻す
        box.lo[axis] = std::max(box.lo[axis], -info.maxSpeed);
        box.hi[axis] = std::min(box.hi[axis], globalN[axis] + info.maxSpeed);
      }
      if(info.dim == 2) { box.lo[2] = 0; box.hi[2] = 1; }
    };
    const bool unionBox = hasBenchDefine("LBM_BENCH_COLLIDER_UNION_BOX") ||
                          pendingColliders_.size() < prevRecordedColliders_.size();
    const bool unitsChanged = !colliderFlagsValid_ ||
                              cellSize != colliderCellSize_ || dt != colliderDt_ ||
                              origin != colliderOrigin_ ||
                              config.solidVelocity != colliderSolidVel_;
    if(unionBox) {
      glm::vec3 mn(1e30f), mx(-1e30f);
      for(const auto* set : {&pendingColliders_, &prevRecordedColliders_})
        for(const ColliderPrimitive& c : *set) {
          glm::vec3 cmn, cmx;
          if(!colliderWorldAABB(c, cmn, cmx)) useAABB = false;
          mn = glm::min(mn, cmn);
          mx = glm::max(mx, cmx);
        }
      if(useAABB) {
        ColliderBox box;
        toBox(mn, mx, box);
        boxes.push_back(box);
      }
    } else {
      for(size_t i = 0; i < pendingColliders_.size() && useAABB; ++i) {
        const bool changed =
            unitsChanged || i >= prevRecordedColliders_.size() ||
            !colliderEquivalent(pendingColliders_[i], prevRecordedColliders_[i]);
        if(!changed) continue; // 静止分は dispatch しない
        glm::vec3 mn, mx;
        if(!colliderWorldAABB(pendingColliders_[i], mn, mx)) {
          useAABB = false;
          break;
        }
        if(i < prevRecordedColliders_.size()) {
          glm::vec3 pmn, pmx;
          if(!colliderWorldAABB(prevRecordedColliders_[i], pmn, pmx)) {
            useAABB = false;
            break;
          }
          mn = glm::min(mn, pmn);
          mx = glm::max(mx, pmx);
        }
        ColliderBox box;
        toBox(mn, mx, box);
        boxes.push_back(box);
      }
      // 変わった物体が無い場合は上の省略判定で return しているはずだが、
      // 念のため空なら和集合箱に倒す (flags 未構築の初回など)
      if(useAABB && boxes.empty()) useAABB = false;
    }
  }

  // FP16 native の 2 セル詰めワード書きは内部添字の偶奇が x の偶奇と
  // 一致する場合 (ix 偶数) だけ使える
  if(useAABB && fp16Native_)
    for(const Tile& tile : tiles_)
      if(tile.internal[0] % 2 != 0) useAABB = false;

  const auto hv = haloVec(lbmLatticeInfo(config.lattice));
  // 種別書き込み dispatch の一覧 (印確定 pass が同じ箱で追う)
  std::vector<std::pair<detail::LBMSimPC, uint32_t>> colliderDispatches;
  for(const Tile& tile : tiles_)
   for(const ColliderBox& box : (useAABB ? boxes : std::vector<ColliderBox>{{}})) {
    detail::LBMSimPC pc;
    uint32_t count;
    if(useAABB) {
      // タイル内部領域 (halo 込み全体座標) との交差を内部座標へ変換する
      std::array<int, 3> lo, hi;
      bool empty = false;
      for(int axis = 0; axis < 3; ++axis) {
        lo[axis] = std::max(box.lo[axis], tile.origin[axis] - hv[axis]) -
                   tile.origin[axis] + hv[axis];
        hi[axis] = std::min(box.hi[axis], tile.origin[axis] + tile.size[axis] + hv[axis]) -
                   tile.origin[axis] + hv[axis];
        if(hi[axis] <= lo[axis]) empty = true;
      }
      if(empty) continue;
      // FP16 native は 2 セル詰めワードを丸ごと書くため x 開始を偶数へ寄せる
      if(fp16Native_) lo[0] &= ~1;
      const uint32_t unitX = fp16Native_ ? 2u : 1u;
      const uint32_t countX =
          (static_cast<uint32_t>(hi[0] - lo[0]) + unitX - 1u) / unitX;
      count = countX * static_cast<uint32_t>(hi[1] - lo[1]) *
              static_cast<uint32_t>(hi[2] - lo[2]);
      pc = buildPC(tile, count, parity);
      pc.faceParam[5]  = static_cast<float>(lo[0]);
      pc.faceParam[6]  = static_cast<float>(lo[1]);
      pc.faceParam[7]  = static_cast<float>(lo[2]);
      pc.faceParam[8]  = static_cast<float>(countX);
      pc.faceParam[9]  = static_cast<float>(hi[1] - lo[1]);
      pc.faceParam[10] = static_cast<float>(hi[2] - lo[2]);
    }
    if(!useAABB) {
      count = static_cast<uint32_t>((tile.internalCells + cellsPerWord - 1) / cellsPerWord);
      pc    = buildPC(tile, count, parity);
    }
    pc.macroIdx     = tile.baseFlagsIdx;
    pc.brickSize    = static_cast<uint32_t>(pendingColliders_.size()); // コライダー数
    pc.faceParam[0] = origin.x;
    pc.faceParam[1] = origin.y;
    pc.faceParam[2] = origin.z;
    pc.faceParam[3] = cellSize;
    pc.faceParam[4] = dt / cellSize;
    colliderDispatches.push_back({pc, count});
  }
  for(size_t i = 0; i < colliderDispatches.size(); ++i) {
    if(i > 0) computeBarrier(cmd); // 箱の重なりでの書き込み競合回避
    dispatch(cmd, useAABB ? pipelines().colliderAABB : pipelines().collider,
             colliderDispatches[i].first, colliderDispatches[i].second);
  }
  // 印確定 pass: 種別書き込み完了後に近傍 flag で印を確定する。
  // 従来評価 (LEGACY) と 1 パス評価 (SINGLE_PASS) は本 pass 内で印まで
  // 付けているため省略する (A/B 計測用)。
  if(!colliderDispatches.empty() &&
     !hasBenchDefine("LBM_BENCH_COLLIDER_LEGACY") &&
     !hasBenchDefine("LBM_BENCH_COLLIDER_SINGLE_PASS")) {
    computeBarrier(cmd);
    for(size_t i = 0; i < colliderDispatches.size(); ++i) {
      if(i > 0) computeBarrier(cmd);
      dispatch(cmd,
               useAABB ? pipelines().colliderMarksAABB : pipelines().colliderMarks,
               colliderDispatches[i].first, colliderDispatches[i].second);
    }
  }
  computeBarrier(cmd);
  prevRecordedColliders_ = pendingColliders_;
  colliderFlagsValid_    = true;
  slowListValid_         = false; // flags を書き換えた
  colliderCellSize_      = cellSize;
  colliderDt_            = dt;
  colliderOrigin_        = origin;
  colliderSolidVel_      = config.solidVelocity;
  ++colliderPassRecorded_;
}

void LBMEngine::step(VkCommandBuffer cmd, int nSteps) {
  if(!initialized_) throw std::runtime_error("LBMEngine::step: not initialized");
  if(implicitWallsEnabled() && staticFaceMask() != flagStaticFaces_)
    throw std::runtime_error(
        "LBMEngine: a face wall velocity changed between zero and nonzero after "
        "init(); LBMPreset::Fast fixes this at init(), use LBMPreset::Accurate");
  if(collidersEnabled_ && collidersDirty_ && !pendingColliders_.empty()) {
    // プリミティブ配列 + AABB 配列をまとめてアップロードする
    // (レイアウトは kColliderBufferBytes のコメント参照)。AABB は
    // float 丸めで表面を切り取らないよう相対余裕を持たせる。
    std::vector<float> staging(kColliderBufferBytes / sizeof(float), 0.0f);
    std::memcpy(staging.data(), pendingColliders_.data(),
                sizeof(ColliderPrimitive) * pendingColliders_.size());
    for(size_t i = 0; i < pendingColliders_.size(); ++i) {
      float* aabb = &staging[1536 + i * 6];
      glm::vec3 mn, mx;
      if(colliderWorldAABB(pendingColliders_[i], mn, mx)) {
        for(int a = 0; a < 3; ++a) {
          const float eps = 1e-6f + 1e-5f * std::max(std::abs(mn[a]), std::abs(mx[a]));
          aabb[a]     = mn[a] - eps;
          aabb[3 + a] = mx[a] + eps;
        }
      } else {
        for(int a = 0; a < 3; ++a) {
          aabb[a]     = -1e30f;
          aabb[3 + a] = 1e30f;
        }
      }
    }
    recordUploadChunked(cmd, colliderChunkNames_, staging.data(),
                        staging.size() * sizeof(float));
    collidersDirty_ = false;
  }
  const bool aa = (config.streaming == LBMStreaming::AA);
  const LBMLatticeInfo& info = lbmLatticeInfo(config.lattice);
  // pass タイムスタンプ計測 (profilePasses + gpuTimestampPeriodNs 設定時のみ。
  // pool は遅延生成し、生成失敗時は計測なしで続行する。1 ステップ 6 個:
  // 開始 / Collider 後 / Emitter 後 / step 本体後 / halo 後 / 境界後)
  passStampCount_    = 0;
  passProfiledSteps_ = 0;
  if(profilePasses && gpuTimestampPeriodNs > 0.0f) {
    if(passTimestampPool_ == VK_NULL_HANDLE) {
      VkQueryPoolCreateInfo qpci{};
      qpci.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
      qpci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
      qpci.queryCount = 4096;
      if(vkCreateQueryPool(device_, &qpci, nullptr, &passTimestampPool_) !=
         VK_SUCCESS)
        passTimestampPool_ = VK_NULL_HANDLE;
    }
    if(passTimestampPool_ != VK_NULL_HANDLE)
      vkCmdResetQueryPool(cmd, passTimestampPool_, 0, 4096);
  }
  for(int s = 0; s < nSteps; ++s) {
    recordPassStamp(cmd); // 開始
    if(config.computeSolidForce) {
      fillChunked(cmd, forceScratchChunkNames_);
      VkMemoryBarrier b{};
      b.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
      b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, nullptr, 0,
                           nullptr);
    }
    const uint32_t parity = aa ? static_cast<uint32_t>(step_ % 2) : 0u;
    if(collidersEnabled_ && !benchSkipColliderPass) recordColliders(cmd, parity);
    recordPassStamp(cmd); // Collider 後
    if(hasMassAux_) {
      if(!massTargetCaptured_) {
        recordMassCorrection(cmd, parity, true);
        massTargetCaptured_ = true;
      } else if(step_ > 0 &&
                step_ % static_cast<uint64_t>(config.massCorrectionInterval) ==
                    0) {
        recordMassCorrection(cmd, parity, false);
      }
    }
    if(!benchSkipEmitterPass) recordEmitters(cmd, parity);
    recordPassStamp(cmd); // Emitter 後
    // AA 奇相は周期端の fast セルが halo 層の opp スロットを読むため、
    // step 直前に反対側端セルからコピーしておく (AB / AA 偶相は不要)
    if(aa && parity == 1u) recordPeriodicHalo(cmd, parity, true);
    for(const Tile& tile : tiles_) {
      uint32_t count;
      if(config.brickSize > 0) {
        const uint32_t bs = static_cast<uint32_t>(config.brickSize);
        const uint32_t brickCells = (info.dim == 2) ? bs * bs : bs * bs * bs;
        count = static_cast<uint32_t>(activeBrickCount_) * brickCells;
      } else {
        count = static_cast<uint32_t>(tile.size[0]) * static_cast<uint32_t>(tile.size[1]) *
                static_cast<uint32_t>(tile.size[2]);
      }
      detail::LBMSimPC pc = buildPC(tile, count, parity);
      if(config.brickSize > 0) pc.auxIdx = brickListIdx_;
      if(config.computeSolidForce) pc.macroIdx = forceScratchIdx_;
      if(slowListActive()) {
        // fast は全領域、slow はリスト分だけ dispatch (AA + FP16 既定)。
        // 書き込み先スロットは担当セルで一意に決まるため barrier 不要。
        // slow セルが無い場合 (周期空箱等) は fast dispatch のみ。
        dispatch(cmd, pipelines().stepFast, pc, count);
        if(collidersEnabled_) {
          // flags は Collider pass で変わるためリストは GPU で構築し、
          // indirect dispatch する (総数は補助バッファ word 3)。
          // flags が変わらないステップは前回のリストをそのまま使う。
          if(!slowListValid_) {
            recordSlowListCompaction(cmd, parity);
            slowListValid_ = true;
          }
          detail::LBMSimPC slowPc = pc;
          slowPc.totalCells       = count;
          slowPc.auxIdx           = slowListIdx_;
          slowPc.srcIx            = static_cast<int>(slowAuxIdx_);
          ComputePipeline& k      = pipelines().stepSlow;
          vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, k.pipeline);
          vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  k.pipelineLayout, 0, 1,
                                  &attrBuf_.descriptorSet, 0, nullptr);
          vkCmdPushConstants(cmd, k.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                             0, sizeof(detail::LBMSimPC), &slowPc);
          vkCmdDispatchIndirect(
              cmd, attrBuf_.getBuffer(slowAuxChunkNames_[0]), 0);
        } else if(slowListCount_ > 0) {
          detail::LBMSimPC slowPc   = pc;
          slowPc.totalCells = slowListCount_;
          slowPc.auxIdx     = slowListIdx_;
          dispatch(cmd, pipelines().stepSlow, slowPc, slowListCount_);
        }
      } else if(hasBenchDefine("LBM_BENCH_SPLIT_PIPELINE")) {
        // fast/slow 別 dispatch (試作)。書き込み先スロットは担当セルで
        // 一意に決まるため 2 dispatch 間に barrier は要らない。
        dispatch(cmd, pipelines().stepFast, pc, count);
        dispatch(cmd, pipelines().stepSlow, pc, count);
      } else {
        dispatch(cmd, pipelines().step, pc, count);
      }
    }
    computeBarrier(cmd);
    // 周期端の fast セルが halo 層へ書いた人口を受け側端セルへ戻す
    // (AB は毎ステップ、AA は奇相のみ。偶相は自セル書きで完結する)
    if(!aa || parity == 1u) recordPeriodicHalo(cmd, parity, false);
    if(!aa) cur_ = 1 - cur_;
    ++step_;
    recordPassStamp(cmd); // step 本体 (+ 周期 halo コピー) 後
    // halo exchange は Zou-He の前に行う。Zou-He は境界セルの既知人口を
    // 読むため、タイル境界を跨いで halo へ書かれた既知人口 (接線方向の
    // タイル境界を跨ぐ斜め方向など) が担当セルへ戻っている必要がある。
    // 未知人口の送り側はドメイン外 ghost で隣接タイルが無いため、
    // exchange が Zou-He の補正対象スロットを上書きすることはない。
    // AA 偶相後は pre-exchange (次の奇相読みと Zou-He の halo 参照用。
    // 送り側が流体のスロットだけを転送するので、固体・壁・Zou-He ghost
    // への反射スロットは上書きしない)、AB 毎ステップ / AA 奇相後は
    // post-exchange (halo へ書かれた人口を担当セルへ戻す)。
    if(decomposed_) {
      recordHaloExchange(cmd, aa && parity == 0u);
      computeBarrier(cmd);
    }
    recordPassStamp(cmd); // halo exchange 後
    if(hasZouHe_) {
      const uint32_t phase = aa ? static_cast<uint32_t>(step_ % 2) : 0u;
      // Zou-He 補正が要るのは境界層のセルだけなので、面ごとの
      // スラブだけ dispatch する (従来は全領域 dispatch で大半の
      // スレッドが座標判定で return していた)。結果は同一。
      // sparse (brick 座標復元)、sparse blocks (push constant の src* を
      // ブロック表に使う) と LBM_BENCH_ZOUHE_FULL では従来どおり。
      const bool slab = config.brickSize == 0 && config.sparseBlockSize == 0 &&
                        !hasBenchDefine("LBM_BENCH_ZOUHE_FULL");
      for(const Tile& tile : tiles_) {
        if(!slab) {
          const uint32_t count = static_cast<uint32_t>(tile.size[0]) *
                                 static_cast<uint32_t>(tile.size[1]) *
                                 static_cast<uint32_t>(tile.size[2]);
          dispatch(cmd, pipelines().zouHe, buildPC(tile, count, phase), count);
          continue;
        }
        const int globalN[3] = {config.nx, config.ny, config.nz};
        for(int face = 0; face < 6; ++face) {
          const int axis = face / 2;
          if(axis >= info.dim || config.periodic[axis]) continue;
          if(config.faces[face].type == LBMFaceBC::Wall) continue;
          const int layer = (face % 2 == 0) ? 0 : globalN[axis] - 1;
          const int localLayer = layer - tile.origin[axis];
          if(localLayer < 0 || localLayer >= tile.size[axis]) continue;
          int slabSize[3]   = {tile.size[0], tile.size[1], tile.size[2]};
          int slabOrigin[3] = {0, 0, 0};
          slabSize[axis]    = 1;
          slabOrigin[axis]  = localLayer;
          const uint32_t count = static_cast<uint32_t>(slabSize[0]) *
                                 static_cast<uint32_t>(slabSize[1]) *
                                 static_cast<uint32_t>(slabSize[2]);
          detail::LBMSimPC pc = buildPC(tile, count, phase);
          pc.nx         = static_cast<uint32_t>(slabSize[0]);
          pc.ny         = static_cast<uint32_t>(slabSize[1]);
          pc.nz         = static_cast<uint32_t>(slabSize[2]);
          pc.srcIx      = static_cast<uint32_t>(face + 1);
          pc.srcOriginX = slabOrigin[0];
          pc.srcOriginY = slabOrigin[1];
          pc.srcOriginZ = slabOrigin[2];
          dispatch(cmd, pipelines().zouHe, pc, count);
          // 角のセルは複数の面のスラブに入る。全領域版と同じく面の順に
          // 補正するため、面ごとに barrier を挟む。
          computeBarrier(cmd);
        }
      }
      computeBarrier(cmd);
    }
    if(config.computeSolidForce) {
      const uint32_t groups = static_cast<uint32_t>((cells() + 255) / 256);
      detail::LBMSimPC pc = buildPC(tiles_[0], static_cast<uint32_t>(cells()), 0);
      pc.macroIdx = forceScratchIdx_;
      pc.auxIdx   = forcePartialsIdx_;
      dispatchGroups(cmd, pipelines().reduce, pc, groups);
      computeBarrier(cmd);
    }
    recordPassStamp(cmd); // Zou-He / 固体力 reduction 後
    if(passStampCount_ > 0 && passStampCount_ % 6 == 0)
      passProfiledSteps_ = passStampCount_ / 6;
  }
}

void LBMEngine::recordPassStamp(VkCommandBuffer cmd) {
  if(!profilePasses || gpuTimestampPeriodNs <= 0.0f ||
     passTimestampPool_ == VK_NULL_HANDLE)
    return;
  if(passStampCount_ >= 4096) return; // 容量超過分は計測しない
  vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      passTimestampPool_, passStampCount_++);
}

LBMPassTimings LBMEngine::lastPassTimings() {
  LBMPassTimings out;
  if(passTimestampPool_ == VK_NULL_HANDLE || passProfiledSteps_ == 0 ||
     gpuTimestampPeriodNs <= 0.0f)
    return out;
  std::vector<uint64_t> stamps(passProfiledSteps_ * 6);
  const VkResult res = vkGetQueryPoolResults(
      device_, passTimestampPool_, 0, static_cast<uint32_t>(stamps.size()),
      stamps.size() * sizeof(uint64_t), stamps.data(), sizeof(uint64_t),
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
  if(res != VK_SUCCESS) return out;
  const double nsToMs = static_cast<double>(gpuTimestampPeriodNs) * 1e-6;
  double* seg[5] = {&out.colliderMs, &out.emitterMs, &out.stepMs, &out.haloMs,
                    &out.boundaryMs};
  for(uint32_t i = 0; i < passProfiledSteps_; ++i)
    for(int k = 0; k < 5; ++k) {
      const int64_t diff = static_cast<int64_t>(stamps[i * 6 + k + 1]) -
                           static_cast<int64_t>(stamps[i * 6 + k]);
      if(diff > 0) *seg[k] += static_cast<double>(diff) * nsToMs;
    }
  out.steps = passProfiledSteps_;
  return out;
}

size_t LBMEngine::auxChunkCount(size_t bytes) const {
  const size_t elem = fp16Native_ ? 2 : 4;
  const size_t actual =
      ceilDivSize(std::max(bytes, elem), elem) * elem;
  return split_ ? ceilDivSize(actual, chunkBytes_) : 1;
}

ComputePipeline& LBMEngine::flagStatsPipeline() {
  PipelineSet& set = pipelines();
  if(!set.flagStatsLoaded) {
    // 集計カーネルは workgroup 256 固定 (部分和の粒度)。bench の
    // LBM_WORKGROUP は step 系の切り分け用なのでここには渡さない
    ShaderDefines defines;
    for(const auto& d : baseDefines())
      if(d.first != "LBM_WORKGROUP") defines.push_back(d);
    set.flagStats.init(device_, attrBuf_.descriptorSetLayout,
                       shaderDir_ + "/lbm/lbm_flagstats.comp.spv", defines);
    set.flagStatsLoaded = true;
  }
  return set.flagStats;
}

LBMFlagStats LBMEngine::computeFlagStats() {
  if(!initialized_)
    throw std::runtime_error("LBMEngine::computeFlagStats: not initialized");
  // workgroup 部分和の総数 (タイルごとに担当セル数から決まる)
  std::vector<uint32_t> tileGroups;
  size_t totalGroups = 0;
  for(const Tile& tile : tiles_) {
    const size_t owned = static_cast<size_t>(tile.size[0]) * tile.size[1] *
                         tile.size[2];
    const uint32_t groups = static_cast<uint32_t>((owned + 255) / 256);
    tileGroups.push_back(groups);
    totalGroups += groups;
  }
  const size_t bytes = totalGroups * 6 * sizeof(uint32_t);
  if(!hasFlagStats_) {
    checkBufferBudget(auxChunkCount(bytes),
                      collidersEnabled_ || hasColliderBuffers_);
    flagStatsIdx_ = addAuxBuffer("lbmFlagStats", bytes, flagStatsBytes_,
                                 flagStatsChunkNames_);
    hasFlagStats_ = true;
  }
  runSync([&](VkCommandBuffer cmd) {
    uint32_t groupBase = 0;
    for(size_t ti = 0; ti < tiles_.size(); ++ti) {
      const Tile& tile = tiles_[ti];
      const uint32_t owned = static_cast<uint32_t>(tile.size[0]) *
                             static_cast<uint32_t>(tile.size[1]) *
                             static_cast<uint32_t>(tile.size[2]);
      detail::LBMSimPC pc = buildPC(tile, owned, 0);
      pc.macroIdx = flagStatsIdx_;
      pc.srcIx    = groupBase;
      dispatchGroups(cmd, flagStatsPipeline(), pc, tileGroups[ti]);
      groupBase += tileGroups[ti];
    }
    computeBarrier(cmd);
  });
  std::vector<uint32_t> partials(totalGroups * 6);
  readChunked(flagStatsChunkNames_, partials.data(), bytes);
  LBMFlagStats out;
  out.cells = cells();
  uint64_t* fields[6] = {&out.fastFluid, &out.slowFluid, &out.solid,
                         &out.ghost,     &out.inactive,  &out.wallOnlyFluid};
  for(size_t g = 0; g < totalGroups; ++g)
    for(int k = 0; k < 6; ++k) *fields[k] += partials[g * 6 + k];
  return out;
}

void LBMEngine::readBufferToCPU(VkBuffer src, void* dst, size_t bytes) const {
  downloadBufferRange(src, 0, dst, bytes);
}

void LBMEngine::ensureMacroBuffer() {
  if(hasMacro_) return;
  macroIdx_ = addAuxBuffer("lbmMacro", cells() * 16, macroBytes_,
                           macroChunkNames_);
  hasMacro_ = true;
}

void LBMEngine::runMacroKernel() {
  if(!initialized_) throw std::runtime_error("LBMEngine: not initialized");
  ensureMacroBuffer();
  const bool aa        = (config.streaming == LBMStreaming::AA);
  const uint32_t phase = aa ? static_cast<uint32_t>(step_ % 2) : 0u;
  runSync([&](VkCommandBuffer cmd) {
    for(const Tile& tile : tiles_) {
      const uint32_t count = static_cast<uint32_t>(tile.size[0]) *
                             static_cast<uint32_t>(tile.size[1]) *
                             static_cast<uint32_t>(tile.size[2]);
      detail::LBMSimPC pc = buildPC(tile, count, phase);
      pc.macroIdx = macroIdx_;
      dispatch(cmd, pipelines().macro, pc, count);
    }
  });
}

// runMacroKernel() で全セル分を確保した macro バッファを手放す (分割時は
// チャンク列。slot を再利用できるよう後ろから解放する)。
void LBMEngine::releaseMacroBuffer() {
  if(!hasMacro_) return;
  for(auto it = macroChunkNames_.rbegin(); it != macroChunkNames_.rend(); ++it)
    attrBuf_.removeAttribute(*it);
  macroChunkNames_.clear();
  macroBytes_ = 0;
  hasMacro_   = false;
}

// 巨視量 (vec4/cell) をセル順に fn へ渡す。macro バッファが常駐していない
// (描画を使っていない) ときは、全セル分 (16 B/cell) を確保せず固定長の
// 作業バッファで区間ごとに計算する。タイル分割・sparse・分割バッファでは
// 全セル分を確保して、使い終わったら解放する。
void LBMEngine::forEachMacroBlock(
    const std::function<void(size_t, const float*, size_t)>& fn) {
  if(!initialized_) throw std::runtime_error("LBMEngine: not initialized");
  const bool slab =
      !hasMacro_ && tiles_.size() == 1 && config.brickSize == 0 && !split_;
  if(!slab) {
    const bool resident = hasMacro_;
    runMacroKernel();
    streamMacroChunks(fn);
    if(!resident) releaseMacroBuffer();
    return;
  }
  PipelineSet& set = pipelines();
  if(!set.macroSlabLoaded) {
    ShaderDefines defines = auxDefines();
    if(implicitWallsEnabled()) defines.push_back({"LBM_IMPLICIT_WALLS", "1"});
    defines.push_back({"LBM_MACRO_SLAB", "1"});
    set.macroSlab.init(device_, attrBuf_.descriptorSetLayout,
                       shaderDir_ + "/lbm/lbm_macroscopic.comp.spv", defines);
    set.macroSlabLoaded = true;
  }
  const size_t blockCells =
      std::min(cells(), std::max<size_t>(1, transferChunkBytes() / 16));
  size_t actual = 0;
  std::vector<std::string> names;
  const uint32_t idxBuf =
      addAuxBuffer("lbmMacroSlab", blockCells * 16, actual, names);
  const uint32_t phase = (config.streaming == LBMStreaming::AA)
                             ? static_cast<uint32_t>(step_ % 2)
                             : 0u;
  std::vector<float> buf(blockCells * 4);
  for(size_t first = 0; first < cells();) {
    const size_t n = std::min(blockCells, cells() - first);
    runSync([&](VkCommandBuffer cmd) {
      detail::LBMSimPC pc =
          buildPC(tiles_[0], static_cast<uint32_t>(n), phase);
      pc.macroIdx = idxBuf;
      pc.auxIdx   = static_cast<uint32_t>(first);
      dispatch(cmd, set.macroSlab, pc, static_cast<uint32_t>(n));
    });
    downloadLogicalRange(names, 0, buf.data(), n * 16);
    fn(first, buf.data(), n);
    first += n;
  }
  attrBuf_.removeAttribute(names[0]);
}

void LBMEngine::streamMacroChunks(
    const std::function<void(size_t, const float*, size_t)>& fn) {
  // macro バッファ (vec4/cell) を固定 chunk ごとに読み戻して渡す。
  // 全体配列の中間コピーは持たない。
  const size_t blockCells = std::max<size_t>(1, transferChunkBytes() / 16);
  std::vector<float> buf(blockCells * 4);
  for(size_t idx = 0; idx < cells();) {
    const size_t n = std::min(blockCells, cells() - idx);
    downloadLogicalRange(macroChunkNames_, idx * 16, buf.data(), n * 16);
    fn(idx, buf.data(), n);
    idx += n;
  }
}

void LBMEngine::computeMacroscopicAndReadback(std::vector<float>& rho,
                                              std::vector<float>& velocityXYZ) {
  rho.assign(cells(), 0.0f);
  velocityXYZ.assign(cells() * 3, 0.0f);
  forEachMacroBlock([&](size_t idx, const float* macro, size_t n) {
    for(size_t k = 0; k < n; ++k) {
      velocityXYZ[(idx + k) * 3 + 0] = macro[k * 4 + 0];
      velocityXYZ[(idx + k) * 3 + 1] = macro[k * 4 + 1];
      velocityXYZ[(idx + k) * 3 + 2] = macro[k * 4 + 2];
      rho[idx + k]                   = macro[k * 4 + 3];
    }
  });
}

// ── GPU レンダリング (Phase 3、既定 off) ────────────────────────────────────
// macro バッファを lbm_render.comp でレイマーチングし、画像だけ読み戻す。
// pipeline は方式 × drawSolids ごとに遅延生成するため、呼ばない限り
// 既定構成の define 集合・確保量・速度は変わらない。生成は dispatch の
// 記録中ではなく renderImage() の冒頭で済ませ、生成時間 (shaderc
// 実行時コンパイル + vkCreateComputePipelines) を定常の dispatch
// 時間と分けて計測できるようにする。
ComputePipeline& LBMEngine::renderPipeline(LBMRenderMode mode, bool drawSolids,
                                           bool* created) {
  PipelineSet& set   = pipelines();
  const int modeIdx  = (mode == LBMRenderMode::Volume) ? 0 : 1;
  const int solidIdx = drawSolids ? 1 : 0;
  if(created) *created = !set.renderLoaded[modeIdx][solidIdx];
  if(!set.renderLoaded[modeIdx][solidIdx]) {
    ShaderDefines defines = auxDefines();
    defines.push_back(
        {mode == LBMRenderMode::Volume ? "LBM_RENDER_VOLUME" : "LBM_RENDER_QISO",
         "1"});
    if(drawSolids) defines.push_back({"LBM_RENDER_DRAW_SOLIDS", "1"});
    set.render[modeIdx][solidIdx].init(
        device_, attrBuf_.descriptorSetLayout,
        shaderDir_ + "/lbm/lbm_render.comp.spv", defines);
    set.renderLoaded[modeIdx][solidIdx] = true;
  }
  return set.render[modeIdx][solidIdx];
}

ComputePipeline& LBMEngine::renderQFieldPipeline(bool* created) {
  PipelineSet& set = pipelines();
  if(created) *created = !set.renderQFieldLoaded;
  if(!set.renderQFieldLoaded) {
    ShaderDefines defines = auxDefines();
    defines.push_back({"LBM_RENDER_QFIELD", "1"});
    set.renderQField.init(device_, attrBuf_.descriptorSetLayout,
                          shaderDir_ + "/lbm/lbm_render.comp.spv", defines);
    set.renderQFieldLoaded = true;
  }
  return set.renderQField;
}

double LBMEngine::prepareRenderPipelines(LBMRenderMode mode, bool drawSolids) {
  if(!initialized_) throw std::runtime_error("LBMEngine: not initialized");
  const auto t0 = std::chrono::steady_clock::now();
  renderPipeline(mode, drawSolids);
  if(mode == LBMRenderMode::QIso) renderQFieldPipeline();
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void LBMEngine::ensureRenderQFieldBuffer() {
  if(hasRenderQField_) return;
  const size_t bytes  = cells() * 4;
  const size_t chunks = split_ ? ceilDivSize(bytes, chunkBytes_) : 1;
  checkBufferBudget(renderImageChunksTotal_ + chunks,
                    collidersEnabled_ || hasColliderBuffers_);
  renderQFieldIdx_ = addAuxBuffer("lbmRenderQField", bytes,
                                  renderQFieldBytes_,
                                  renderQFieldChunkNames_);
  renderImageChunksTotal_ += renderQFieldChunkNames_.size();
  hasRenderQField_ = true;
}

void LBMEngine::ensureRenderImageBuffer(size_t bytes) {
  if(hasRenderImage_ && renderImageBytes_ >= bytes) return;
  const size_t chunks = split_ ? ceilDivSize(bytes, chunkBytes_) : 1;
  checkBufferBudget(renderImageChunksTotal_ + chunks,
                    collidersEnabled_ || hasColliderBuffers_);
  // 拡大時は新しいバッファを確保する (旧バッファは bindless スロットを
  // 占有したまま残る。頻繁な拡大は避け、最大解像度で最初に呼ぶこと)
  const std::string name = "lbmRenderImage" +
                           (renderImageAllocations_ > 0
                                ? "_" + std::to_string(renderImageAllocations_)
                                : std::string());
  size_t actual = 0;
  renderImageIdx_ =
      addAuxBuffer(name, bytes, actual, renderImageChunkNames_);
  renderImageBytes_ = actual;
  renderImageTotalBytes_ += actual;
  renderImageChunksTotal_ += renderImageChunkNames_.size();
  ++renderImageAllocations_;
  hasRenderImage_ = true;
}

void LBMEngine::ensureRenderStaging(size_t bytes) {
  if(renderStaging_ != VK_NULL_HANDLE && renderStagingBytes_ >= bytes) return;
  // 拡大時は旧 staging を破棄して作り直す (bindless には登録しない
  // のでスロットは消費しない。呼び出しは同期実行の合間だけ)
  if(renderStaging_ != VK_NULL_HANDLE) {
    vmaDestroyBuffer(allocator_, renderStaging_, renderStagingAlloc_);
    renderStaging_       = VK_NULL_HANDLE;
    renderStagingAlloc_  = VK_NULL_HANDLE;
    renderStagingMapped_ = nullptr;
    renderStagingBytes_  = 0;
  }
  VkBufferCreateInfo bci{};
  bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bci.size        = bytes;
  bci.usage       = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VmaAllocationCreateInfo aci{};
  aci.usage = VMA_MEMORY_USAGE_GPU_TO_CPU;
  aci.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT;
  VmaAllocationInfo allocInfo{};
  if(vmaCreateBuffer(allocator_, &bci, &aci, &renderStaging_,
                     &renderStagingAlloc_, &allocInfo) != VK_SUCCESS)
    throw std::runtime_error(
        "LBMEngine::renderImage: staging buffer allocation failed");
  renderStagingMapped_ = allocInfo.pMappedData;
  renderStagingBytes_  = bytes;
}

LBMRenderResult LBMEngine::renderImage(const LBMRenderParams& params) {
  if(!initialized_) throw std::runtime_error("LBMEngine: not initialized");
  auto fail = [](const std::string& msg) {
    throw std::runtime_error("LBMEngine::renderImage: " + msg);
  };
  if(params.width < 1 || params.height < 1 ||
     static_cast<size_t>(params.width) * params.height >
         std::numeric_limits<uint32_t>::max() / 4)
    fail("width/height must be >= 1 and width*height <= 2^30");
  if(!isFiniteVal(params.azimuthDeg) || !isFiniteVal(params.elevationDeg) ||
     std::abs(params.elevationDeg) >= 90.0)
    fail("azimuthDeg must be finite and |elevationDeg| < 90");
  if(!isFiniteVal(params.fovYDeg) || params.fovYDeg <= 0.0 ||
     params.fovYDeg >= 180.0)
    fail("fovYDeg must be in (0, 180)");
  if(params.maxSteps < 1) fail("maxSteps must be >= 1");
  if(!isFiniteVal(params.stepSize) || params.stepSize <= 0.0)
    fail("stepSize must be > 0");
  if(params.mode == LBMRenderMode::QIso &&
     (!isFiniteVal(params.qThreshold) || params.qThreshold <= 0.0))
    fail("qThreshold must be > 0 for QIso mode");
  if(!isFiniteVal(params.speedMin) || !isFiniteVal(params.speedMax) ||
     params.speedMax <= params.speedMin)
    fail("speedMax must be > speedMin");
  if(!isFiniteVal(params.opacity) || params.opacity < 0.0)
    fail("opacity must be >= 0");
  if(!isFiniteVal3(params.referenceVelocity) ||
     !isFiniteVal3(params.solidColor) || !isFiniteVal3(params.background) ||
     (params.targetSet && !isFiniteVal3(params.target)))
    fail("referenceVelocity/solidColor/background/target must be finite");

  // カメラ (右手系 Z-up、格子座標)
  const double dims[3] = {static_cast<double>(config.nx),
                          static_cast<double>(config.ny),
                          static_cast<double>(config.nz)};
  std::array<double, 3> target = params.target;
  if(!params.targetSet)
    target = {dims[0] * 0.5, dims[1] * 0.5, dims[2] * 0.5};
  const double aspect =
      static_cast<double>(params.width) / params.height;
  const double fovY = params.fovYDeg * 3.14159265358979323846 / 180.0;
  const double az = params.azimuthDeg * 3.14159265358979323846 / 180.0;
  const double el = params.elevationDeg * 3.14159265358979323846 / 180.0;
  auto normalize3 = [](std::array<double, 3> v) {
    const double len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    return std::array<double, 3>{v[0] / len, v[1] / len, v[2] / len};
  };
  auto cross3 = [](const std::array<double, 3>& a,
                   const std::array<double, 3>& b) {
    return std::array<double, 3>{a[1] * b[2] - a[2] * b[1],
                                 a[2] * b[0] - a[0] * b[2],
                                 a[0] * b[1] - a[1] * b[0]};
  };
  auto dot3 = [](const std::array<double, 3>& a,
                 const std::array<double, 3>& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  };
  // target からカメラへの単位ベクトルとカメラ基底 (右手系 Z-up)
  const std::array<double, 3> toEye{std::cos(el) * std::cos(az),
                                    std::cos(el) * std::sin(az),
                                    std::sin(el)};
  const std::array<double, 3> forward{-toEye[0], -toEye[1], -toEye[2]};
  const std::array<double, 3> worldUp =
      (std::abs(forward[2]) > 0.99) ? std::array<double, 3>{0, 1, 0}
                                    : std::array<double, 3>{0, 0, 1};
  const std::array<double, 3> right = normalize3(cross3(forward, worldUp));
  const std::array<double, 3> up    = cross3(right, forward);
  double distance                   = params.distance;
  if(distance <= 0.0) {
    // ドメイン箱の 8 頂点が画角にちょうど収まる距離 (bounding sphere
    // より細長いドメインでも無駄な余白が出ない)
    const double tanHalf = std::tan(fovY * 0.5);
    distance             = 0.0;
    for(int corner = 0; corner < 8; ++corner) {
      const std::array<double, 3> rel{
          (corner & 1 ? dims[0] : 0.0) - target[0],
          (corner & 2 ? dims[1] : 0.0) - target[1],
          (corner & 4 ? dims[2] : 0.0) - target[2]};
      const double depth = dot3(rel, toEye);
      distance = std::max(
          distance,
          depth + std::abs(dot3(rel, right)) / (aspect * tanHalf));
      distance = std::max(distance,
                          depth + std::abs(dot3(rel, up)) / tanHalf);
    }
    distance *= 1.03;
  }
  if(!isFiniteVal(distance) || distance <= 0.0)
    fail("distance must be > 0 (or <= 0 for automatic)");
  const std::array<double, 3> eye{target[0] + distance * toEye[0],
                                  target[1] + distance * toEye[1],
                                  target[2] + distance * toEye[2]};

  const size_t pixels =
      static_cast<size_t>(params.width) * params.height;
  const auto totalT0 = std::chrono::steady_clock::now();
  auto elapsedMs = [](std::chrono::steady_clock::time_point from) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - from)
        .count();
  };
  LBMRenderTiming timing;

  // 初回コスト (バッファ確保) を定常コストと分けて計測する
  {
    const bool hadImage   = hasRenderImage_ && renderImageBytes_ >= pixels * 4;
    const bool hadQField  = hasRenderQField_;
    const bool hadMacro   = hasMacro_;
    const bool hadStaging = renderStagingBytes_ >= pixels * 4;
    const auto t0         = std::chrono::steady_clock::now();
    ensureRenderImageBuffer(pixels * 4);
    if(params.mode == LBMRenderMode::QIso) ensureRenderQFieldBuffer();
    ensureMacroBuffer();
    ensureRenderStaging(pixels * 4);
    timing.bufferMs        = elapsedMs(t0);
    timing.bufferAllocated = !hadImage || !hadMacro || !hadStaging ||
                             (params.mode == LBMRenderMode::QIso && !hadQField);
  }
  // pipeline 生成も dispatch 記録の外で済ませて分けて計測する
  // (従来は記録中の遅延生成が初回 renderMs に混入していた)
  ComputePipeline* marchPipeline  = nullptr;
  ComputePipeline* qFieldPipeline = nullptr;
  {
    bool createdMarch = false, createdQField = false;
    const auto t0  = std::chrono::steady_clock::now();
    marchPipeline  = &renderPipeline(params.mode, params.drawSolids,
                                     &createdMarch);
    if(params.mode == LBMRenderMode::QIso)
      qFieldPipeline = &renderQFieldPipeline(&createdQField);
    timing.pipelineMs      = elapsedMs(t0);
    timing.pipelineCreated = createdMarch || createdQField;
  }
  {
    const auto t0  = std::chrono::steady_clock::now();
    runMacroKernel(); // 巨視量を GPU で再計算 (場の readback はしない)
    timing.macroMs = elapsedMs(t0);
  }

  detail::LBMSimPC pc{};
  pc.macroIdx   = macroIdx_;
  pc.distIdxA   = renderQFieldIdx_;
  pc.auxIdx     = renderImageIdx_;
  pc.nx         = static_cast<uint32_t>(params.width);
  pc.ny         = static_cast<uint32_t>(params.height);
  pc.totalCells = static_cast<uint32_t>(pixels);
  pc.globalNx   = static_cast<uint32_t>(config.nx);
  pc.globalNy   = static_cast<uint32_t>(config.ny);
  pc.globalNz   = static_cast<uint32_t>(config.nz);
  pc.modeFlags = 0u; // 固体描画は define variant。ここは周期軸だけ
  for(int axis = 0; axis < 3; ++axis)
    if(config.periodic[axis]) pc.modeFlags |= (1u << (8 + axis));
  pc.forceX    = static_cast<float>(params.background[0]);
  pc.forceY    = static_cast<float>(params.background[1]);
  pc.forceZ    = static_cast<float>(params.background[2]);
  pc.solidVelX = static_cast<float>(params.solidColor[0]);
  pc.solidVelY = static_cast<float>(params.solidColor[1]);
  pc.solidVelZ = static_cast<float>(params.solidColor[2]);
  auto setVec4 = [&](int slot, const std::array<double, 3>& v, double w) {
    pc.faceParam[slot * 4 + 0] = static_cast<float>(v[0]);
    pc.faceParam[slot * 4 + 1] = static_cast<float>(v[1]);
    pc.faceParam[slot * 4 + 2] = static_cast<float>(v[2]);
    pc.faceParam[slot * 4 + 3] = static_cast<float>(w);
  };
  setVec4(0, eye, std::tan(fovY * 0.5));
  setVec4(1, right, aspect);
  setVec4(2, up, params.stepSize);
  setVec4(3, forward, params.maxSteps);
  pc.faceParam[16] = static_cast<float>(params.qThreshold);
  pc.faceParam[17] = static_cast<float>(params.speedMin);
  pc.faceParam[18] = static_cast<float>(params.speedMax);
  pc.faceParam[19] = static_cast<float>(params.opacity);
  setVec4(5, params.referenceVelocity, 0.0);

  LBMRenderResult result;
  result.width       = params.width;
  result.height      = params.height;
  result.rgba.assign(pixels * 4, 0);
  result.imageBytes  = renderImageBytes_;
  result.qFieldBytes = renderQFieldBytes_;

  // GPU タイムスタンプ (任意): [0]=開始, [1]=Q プリパス後, [2]=マーチ後
  const bool useTimestamps = gpuTimestampPeriodNs > 0.0f;
  if(useTimestamps && renderTimestampPool_ == VK_NULL_HANDLE) {
    VkQueryPoolCreateInfo qpci{};
    qpci.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 3;
    if(vkCreateQueryPool(device_, &qpci, nullptr, &renderTimestampPool_) !=
       VK_SUCCESS)
      renderTimestampPool_ = VK_NULL_HANDLE; // 計測なしで続行する
  }
  const bool stamp = useTimestamps && renderTimestampPool_ != VK_NULL_HANDLE;

  // Q プリパス → レイマーチング → 画像を staging へコピー、を
  // 1 submit で実行する (従来は readback が別 submit + staging 毎回
  // 確保だった)。同期は runSync の完了待ち 1 回だけ。
  {
    const auto t0 = std::chrono::steady_clock::now();
    runSync([&](VkCommandBuffer cmd) {
      if(stamp) {
        vkCmdResetQueryPool(cmd, renderTimestampPool_, 0, 3);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            renderTimestampPool_, 0);
      }
      if(params.mode == LBMRenderMode::QIso) {
        // Q 場プリパス: セルごとに Q を計算して Q バッファへ書く
        detail::LBMSimPC qpc = pc;
        qpc.auxIdx           = renderQFieldIdx_;
        qpc.totalCells       = static_cast<uint32_t>(cells());
        dispatch(cmd, *qFieldPipeline, qpc, static_cast<uint32_t>(cells()));
        computeBarrier(cmd);
      }
      if(stamp)
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            renderTimestampPool_, 1);
      dispatch(cmd, *marchPipeline, pc, static_cast<uint32_t>(pixels));
      if(stamp)
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            renderTimestampPool_, 2);
      // 画像バッファ (分割時はチャンク列) → staging
      VkMemoryBarrier barrier{};
      barrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
      barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0,
                           nullptr, 0, nullptr);
      size_t offset = 0;
      for(size_t i = 0; i < renderImageChunkNames_.size() &&
                        offset < pixels * 4;
          ++i) {
        const size_t n =
            chunkSliceBytes(renderImageChunkNames_, i, pixels * 4, chunkBytes_);
        VkBufferCopy region{0, offset, n};
        vkCmdCopyBuffer(cmd, attrBuf_.getBuffer(renderImageChunkNames_[i]),
                        renderStaging_, 1, &region);
        offset += n;
      }
      VkMemoryBarrier hostBarrier{};
      hostBarrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
      hostBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      hostBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hostBarrier, 0,
                           nullptr, 0, nullptr);
    });
    timing.dispatchMs = elapsedMs(t0);
  }
  if(stamp) {
    uint64_t ts[3] = {};
    if(vkGetQueryPoolResults(device_, renderTimestampPool_, 0, 3, sizeof(ts),
                             ts, sizeof(uint64_t),
                             VK_QUERY_RESULT_64_BIT |
                                 VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
      const double nsPerTick = gpuTimestampPeriodNs;
      if(params.mode == LBMRenderMode::QIso)
        timing.gpuQFieldMs = double(ts[1] - ts[0]) * nsPerTick * 1e-6;
      timing.gpuMarchMs = double(ts[2] - ts[1]) * nsPerTick * 1e-6;
    }
  }
  {
    const auto t0 = std::chrono::steady_clock::now();
    vmaInvalidateAllocation(allocator_, renderStagingAlloc_, 0, pixels * 4);
    std::memcpy(result.rgba.data(), renderStagingMapped_, pixels * 4);
    timing.readbackMs = elapsedMs(t0);
  }
  timing.totalMs  = elapsedMs(totalT0);
  result.timing   = timing;
  result.renderMs = timing.dispatchMs + timing.readbackMs;
  return result;
}

LBMRenderResult LBMEngine::writeRenderPNG(const std::string& path,
                                            const LBMRenderParams& params) {
  LBMRenderResult result = renderImage(params);
  writePNG(path, result.width, result.height, result.rgba);
  return result;
}

void LBMEngine::readPopulations(std::vector<float>& out) {
  if(!initialized_) throw std::runtime_error("LBMEngine: not initialized");
  const LBMLatticeInfo& info = lbmLatticeInfo(config.lattice);
  const auto hv                = haloVec(info);
  out.assign(static_cast<size_t>(info.q) * cells(), 0.0f);
  const bool aaOdd = (config.streaming == LBMStreaming::AA) && (step_ % 2 == 1);
  const BufferLayout layout = bufferLayout(config, info, fp16Native_);
  const size_t chunkBytes   = transferChunkBytes();
  std::vector<uint8_t> raw(chunkBytes);

  // 分布関数を plane ごとに固定 chunk で読み戻し、担当セルの人口へ
  // 直接 scatter する (タイル全体の生データ配列を持たない)。
  // AA 奇相ではスロット s @ y が担当セル x = y - e_s の人口
  // g_{opp(s)}(x) に対応する。halo コピー側だけが担当セルへ届くため
  // 二重書きにはならない。ただし周期境界の外にある halo スロットは、
  // 巻き戻し先セルが同じタイルに属する場合は古い値 (単一ドメインでは
  // 周期 halo コピーは奇相ステップ直前まで行われない) なので使わず、
  // 巻き戻し先の担当スロット側を周期 wrap して読む。巻き戻し先が
  // 隣接タイルにある場合は pre-exchange 済みの halo コピーが正。
  const int dims[3] = {config.nx, config.ny, config.nz};
  // sparse blocks: plane は圧縮セル数 stride で、圧縮添字 -> 内部添字の
  // 逆引き表をホストに作る (検証用 API の一時配列。容量分で、
  // 非活性・余剰スロットは 0xffffffff として scatter を省略する。
  // 非活性ブロックのスロットが流体セルの人口に対応することはない:
  // 対応するならそのスロットは流体の近傍にあり活性ブロック内にある)
  std::vector<uint32_t> compactToInternal;
  if(hasSparseBlocks_) {
    compactToInternal.assign(sparseCompactCells_, 0xffffffffu);
    const int bs = config.sparseBlockSize;
    const auto& nb = sparseBlockGrid_;
    for(size_t bz = 0; bz < nb[2]; ++bz)
      for(size_t by = 0; by < nb[1]; ++by)
        for(size_t bx = 0; bx < nb[0]; ++bx) {
          const uint32_t base =
              sparseBlockTable_[bx + nb[0] * (by + nb[1] * bz)];
          if(base == 0xffffffffu) continue;
          for(int lz = 0; lz < bs; ++lz)
            for(int ly = 0; ly < bs; ++ly)
              for(int lx = 0; lx < bs; ++lx) {
                const size_t ix = bx * bs + lx;
                const size_t iy = by * bs + ly;
                const size_t iz = bz * bs + lz;
                const Tile& tile0 = tiles_[0];
                if(ix >= static_cast<size_t>(tile0.internal[0]) ||
                   iy >= static_cast<size_t>(tile0.internal[1]) ||
                   iz >= static_cast<size_t>(tile0.internal[2]))
                  continue; // 内部格子端のはみ出し (スロットは未使用)
                const size_t local =
                    static_cast<size_t>(lx) +
                    static_cast<size_t>(bs) * (ly + static_cast<size_t>(bs) * lz);
                if(base + local >= sparseCompactCells_) continue;
                compactToInternal[base + local] = static_cast<uint32_t>(
                    ix + static_cast<size_t>(tile0.internal[0]) *
                             (iy + static_cast<size_t>(tile0.internal[1]) * iz));
              }
        }
  }
  for(const Tile& tile : tiles_) {
    const size_t planeCells =
        hasSparseBlocks_ ? sparseCompactCells_ : tile.internalCells;
    const size_t chunkElems =
        split_ ? chunkBytes_ / layout.distElem : planeCells;
    const size_t nChunks = ceilDivSize(planeCells, chunkElems);
    auto scatter = [&](int dir, const int local[3], float v) {
      int global[3];
      for(int axis = 0; axis < 3; ++axis) {
        const int srcGlobal = tile.origin[axis] + local[axis];
        if(config.periodic[axis] &&
           (srcGlobal < 0 || srcGlobal >= dims[axis])) {
          const int wrapped =
              ((srcGlobal % dims[axis]) + dims[axis]) % dims[axis];
          if(wrapped >= tile.origin[axis] &&
             wrapped < tile.origin[axis] + tile.size[axis])
            return; // 同タイル担当スロット側が正
        }
        global[axis] = srcGlobal -
                       (aaOdd ? info.e[dir][axis] : 0);
        if(config.periodic[axis])
          global[axis] =
              ((global[axis] % dims[axis]) + dims[axis]) % dims[axis];
        if(global[axis] < tile.origin[axis] ||
           global[axis] >= tile.origin[axis] + tile.size[axis])
          return;
      }
      const size_t nidx =
          static_cast<size_t>(global[0]) +
          static_cast<size_t>(config.nx) *
              (global[1] + static_cast<size_t>(config.ny) * global[2]);
      if(solidAt(nidx) || inactiveAt(nidx)) return;
      const int outDir = aaOdd ? info.opp[dir] : dir;
      out[static_cast<size_t>(outDir) * cells() + nidx] = v;
    };
    for(size_t plane = 0; plane < layout.planes; ++plane) {
      size_t idx = 0;
      while(idx < planeCells) {
        size_t blockEnd = std::min(planeCells,
                                   idx + std::max<size_t>(1, chunkBytes / layout.distElem));
        if(split_)
          blockEnd = std::min(blockEnd, (idx / chunkElems + 1) * chunkElems);
        const size_t n = blockEnd - idx;
        if(split_) {
          const size_t c = idx / chunkElems;
          downloadBufferRange(
              attrBuf_.getBuffer(tile.distChunkNames[cur_][plane * nChunks + c]),
              (idx % chunkElems) * layout.distElem, raw.data(),
              n * layout.distElem);
        } else {
          downloadBufferRange(attrBuf_.getBuffer(tile.distChunkNames[cur_][0]),
                              (plane * planeCells + idx) * layout.distElem,
                              raw.data(), n * layout.distElem);
        }
        for(size_t k = 0; k < n; ++k) {
          size_t internalIdx = idx + k;
          if(hasSparseBlocks_) {
            const uint32_t mapped = compactToInternal[idx + k];
            if(mapped == 0xffffffffu) continue;
            internalIdx = mapped;
          }
          const int ix = static_cast<int>(
              internalIdx % static_cast<size_t>(tile.internal[0]));
          const int iy = static_cast<int>(
              (internalIdx / static_cast<size_t>(tile.internal[0])) %
              static_cast<size_t>(tile.internal[1]));
          const int iz = static_cast<int>(
              internalIdx / (static_cast<size_t>(tile.internal[0]) *
                             static_cast<size_t>(tile.internal[1])));
          const int local[3] = {ix - hv[0], iy - hv[1], iz - hv[2]};
          if(config.storage == LBMStorage::FP32) {
            float v;
            std::memcpy(&v, raw.data() + k * sizeof(float), sizeof(float));
            scatter(static_cast<int>(plane), local, v);
          } else if(fp16Native_) {
            uint16_t h;
            std::memcpy(&h, raw.data() + k * sizeof(uint16_t), sizeof(uint16_t));
            const int dir = static_cast<int>(plane);
            scatter(dir, local,
                    decodeHalf(h) + static_cast<float>(info.w[dir]));
          } else {
            uint32_t word;
            std::memcpy(&word, raw.data() + k * sizeof(uint32_t), sizeof(uint32_t));
            for(int half = 0; half < 2; ++half) {
              const int dir = static_cast<int>(plane) * 2 + half;
              if(dir >= info.q) break;
              const uint16_t h =
                  static_cast<uint16_t>(half ? (word >> 16) : (word & 0xffffu));
              scatter(dir, local,
                      decodeHalf(h) + static_cast<float>(info.w[dir]));
            }
          }
        }
        idx = blockEnd;
      }
    }
  }
}

LBMStats LBMEngine::computeStats() {
  LBMStats s;
  s.step = step_;
  size_t fluidCells = 0;
  forEachMacroBlock([&](size_t idx, const float* macro, size_t n) {
    for(size_t k = 0; k < n; ++k) {
      const size_t i = idx + k;
      if(solidAt(i) || inactiveAt(i)) continue;
      const double r = macro[k * 4 + 3];
      if(collidersEnabled_ && r == 0.0) continue; // Collider 固体セル
      ++fluidCells;
      const double ux = macro[k * 4 + 0], uy = macro[k * 4 + 1],
                   uz = macro[k * 4 + 2];
      if(!isFiniteVal(r) || !isFiniteVal(ux) || !isFiniteVal(uy) ||
         !isFiniteVal(uz))
        s.finite = false;
      s.mass += r;
      s.kineticEnergy += 0.5 * r * (ux * ux + uy * uy + uz * uz);
      s.maxSpeed = std::max(s.maxSpeed, std::sqrt(ux * ux + uy * uy + uz * uz));
      s.momentum[0] += r * ux;
      s.momentum[1] += r * uy;
      s.momentum[2] += r * uz;
    }
  });
  s.meanDensity = fluidCells ? s.mass / static_cast<double>(fluidCells) : 0.0;
  return s;
}

std::array<double, 3> LBMEngine::solidForce() {
  if(!config.computeSolidForce)
    throw std::runtime_error("LBMEngine::solidForce: config.computeSolidForce is false");
  if(!initialized_) throw std::runtime_error("LBMEngine: not initialized");
  const size_t partials     = (cells() + 255) / 256;
  const size_t blockPartials = std::max<size_t>(1, transferChunkBytes() / 16);
  std::vector<float> buf(blockPartials * 4);
  std::array<double, 3> force{0.0, 0.0, 0.0};
  for(size_t idx = 0; idx < partials;) {
    const size_t n = std::min(blockPartials, partials - idx);
    downloadLogicalRange(forcePartialsChunkNames_, idx * 16, buf.data(), n * 16);
    for(size_t k = 0; k < n; ++k) {
      force[0] += buf[k * 4 + 0];
      force[1] += buf[k * 4 + 1];
      force[2] += buf[k * 4 + 2];
    }
    idx += n;
  }
  return force;
}

void LBMEngine::writeVTI(const std::string& path, double spacing) {
  validateUnits();
  if(!initialized_) throw std::runtime_error("LBMEngine: not initialized");
  // .vti を配列ごとに固定 chunk でストリーミング書き出しする。
  // フォーマット・配列順・値は writeVTI (LBMOutput) と同一で、
  // 密度・速度・渦度・speed・mask の全体配列をホストに持たない。
  // spacing <= 0 なら cellSize [m] を使い、速度は物理速度 [m/s] で
  // 書き出す。spacing 明示時は格子間隔だけが変わり、速度は
  // cellSize / dt で換算する。solid_mask には Collider も含む。
  const double fieldSpacing = spacing > 0.0 ? spacing : cellSize;
  const std::array<double, 3> fieldOrigin{
      origin.x + 0.5 * fieldSpacing, origin.y + 0.5 * fieldSpacing,
      origin.z + 0.5 * fieldSpacing};
  const double velScale = static_cast<double>(cellSize) / dt;
  const size_t chunkBytes = transferChunkBytes();
  const bool macroResident = hasMacro_;
  runMacroKernel();

  std::ofstream out(path, std::ios::binary);
  if(!out) throw std::runtime_error("writeVTI: cannot open " + path);
  auto writeRaw = [&](const void* data, size_t bytes) {
    out.write(reinterpret_cast<const char*>(data),
              static_cast<std::streamsize>(bytes));
    if(!out) throw std::runtime_error("writeVTI: write failed for " + path);
  };
  auto writeArrayHeader = [&](size_t bytes) {
    const uint64_t nbytes = bytes;
    writeRaw(&nbytes, sizeof(nbytes));
  };

  const int nx = config.nx, ny = config.ny, nz = config.nz;
  out << "<?xml version=\"1.0\"?>\n";
  out << "<VTKFile type=\"ImageData\" version=\"0.1\" byte_order=\"LittleEndian\" "
         "header_type=\"UInt64\">\n";
  out << "<ImageData WholeExtent=\"0 " << (nx - 1) << " 0 " << (ny - 1) << " 0 "
      << (nz - 1) << "\" Origin=\"" << fieldOrigin[0] << " " << fieldOrigin[1]
      << " " << fieldOrigin[2] << "\" Spacing=\"" << fieldSpacing << " "
      << fieldSpacing << " " << fieldSpacing << "\">\n";
  out << "<Piece Extent=\"0 " << (nx - 1) << " 0 " << (ny - 1) << " 0 "
      << (nz - 1) << "\">\n<PointData Scalars=\"density\" Vectors=\"velocity\">\n";
  struct ArrayDesc { const char* name; const char* type; int components; size_t bytes; };
  const ArrayDesc arrays[] = {
      {"density", "Float32", 1, cells() * sizeof(float)},
      {"velocity", "Float32", 3, cells() * 3 * sizeof(float)},
      {"vorticity", "Float32", 3, cells() * 3 * sizeof(float)},
      {"speed", "Float32", 1, cells() * sizeof(float)},
      {"solid_mask", "UInt8", 1, cells()},
  };
  size_t offset = 0;
  for(const auto& a : arrays) {
    out << "<DataArray type=\"" << a.type << "\" Name=\"" << a.name
        << "\" NumberOfComponents=\"" << a.components
        << "\" format=\"appended\" offset=\"" << offset << "\"/>\n";
    offset += sizeof(uint64_t) + a.bytes;
  }
  out << "</PointData>\n<CellData>\n</CellData>\n</Piece>\n</ImageData>\n";
  out << "<AppendedData encoding=\"raw\">\n_";

  const size_t blockCells = std::max<size_t>(1, chunkBytes / 16);
  auto velPhys = [&](float v) { return static_cast<float>(v * velScale); };
  std::vector<float> fbuf(blockCells * 3);
  // density
  writeArrayHeader(arrays[0].bytes);
  streamMacroChunks([&](size_t, const float* macro, size_t n) {
    for(size_t k = 0; k < n; ++k) fbuf[k] = macro[k * 4 + 3];
    writeRaw(fbuf.data(), n * sizeof(float));
  });
  // velocity [m/s]
  writeArrayHeader(arrays[1].bytes);
  streamMacroChunks([&](size_t, const float* macro, size_t n) {
    for(size_t k = 0; k < n; ++k)
      for(int c = 0; c < 3; ++c)
        fbuf[k * 3 + c] = static_cast<float>(macro[k * 4 + c] * velScale);
    writeRaw(fbuf.data(), n * 3 * sizeof(float));
  });
  // vorticity (中心差分、境界はクランプ。computeVorticity と同一式)
  writeArrayHeader(arrays[2].bytes);
  {
    const double inv = 1.0 / fieldSpacing;
    if(static_cast<size_t>(nx) * 48 <= chunkBytes) {
      // y バンド単位: z-1..z+1 の 3 スラブ分を chunk 内に収める
      const int bandRows = std::max(
          1, static_cast<int>(chunkBytes / (static_cast<size_t>(nx) * 48)));
      std::vector<float> slab[3];
      for(auto& s : slab) s.resize(static_cast<size_t>(bandRows + 2) * nx * 4);
      std::vector<float> vort(static_cast<size_t>(bandRows) * nx * 3);
      for(int z = 0; z < nz; ++z) {
        const int zz[3] = {std::max(z - 1, 0), z, std::min(z + 1, nz - 1)};
        for(int y0 = 0; y0 < ny; y0 += bandRows) {
          const int bandH = std::min(bandRows, ny - y0);
          const int firstRow = std::max(y0 - 1, 0);
          const int lastRow  = std::min(y0 + bandH, ny - 1);
          for(int s = 0; s < 3; ++s) {
            const size_t cell0 =
                (static_cast<size_t>(zz[s]) * ny + firstRow) * nx;
            float* dst = slab[s].data() +
                         static_cast<size_t>(firstRow - (y0 - 1)) * nx * 4;
            downloadLogicalRange(macroChunkNames_, cell0 * 16, dst,
                                 static_cast<size_t>(lastRow - firstRow + 1) *
                                     nx * 16);
            if(y0 == 0) // y=-1 は y=0 のクランプ複製
              std::memcpy(slab[s].data(), slab[s].data() + nx * 4,
                          static_cast<size_t>(nx) * 16);
            if(y0 + bandH == ny) // y=ny は y=ny-1 のクランプ複製
              std::memcpy(slab[s].data() +
                              static_cast<size_t>(bandH + 1) * nx * 4,
                          slab[s].data() + static_cast<size_t>(bandH) * nx * 4,
                          static_cast<size_t>(nx) * 16);
          }
          auto vel = [&](int s, int row, int x, int c) -> float {
            return velPhys(slab[s][(static_cast<size_t>(row) * nx + x) * 4 + c]);
          };
          for(int yy = 0; yy < bandH; ++yy) {
            const int row = yy + 1; // バンド内中心行
            for(int x = 0; x < nx; ++x) {
              const int xm = std::max(x - 1, 0), xp = std::min(x + 1, nx - 1);
              const double dudy = (vel(1, row + 1, x, 0) - vel(1, row - 1, x, 0)) * 0.5 * inv;
              const double dudz = (nz > 1) ? (vel(2, row, x, 0) - vel(0, row, x, 0)) * 0.5 * inv : 0.0;
              const double dvdx = (vel(1, row, xp, 1) - vel(1, row, xm, 1)) * 0.5 * inv;
              const double dvdz = (nz > 1) ? (vel(2, row, x, 1) - vel(0, row, x, 1)) * 0.5 * inv : 0.0;
              const double dwdx = (vel(1, row, xp, 2) - vel(1, row, xm, 2)) * 0.5 * inv;
              const double dwdy = (vel(1, row + 1, x, 2) - vel(1, row - 1, x, 2)) * 0.5 * inv;
              float* v = &vort[(static_cast<size_t>(yy) * nx + x) * 3];
              v[0] = static_cast<float>(dwdy - dvdz);
              v[1] = static_cast<float>(dudz - dwdx);
              v[2] = static_cast<float>(dvdx - dudy);
            }
          }
          writeRaw(vort.data(), static_cast<size_t>(bandH) * nx * 3 * sizeof(float));
        }
      }
    } else {
      // nx が大きい場合: x ブロックごとに近傍 9 セグメントを読む
      const int blockX = std::max(1, static_cast<int>(chunkBytes / (16 * 9)));
      std::vector<float> seg[9];
      for(auto& s : seg) s.resize(static_cast<size_t>(blockX + 2) * 4);
      std::vector<float> vort(static_cast<size_t>(blockX) * 3);
      for(int z = 0; z < nz; ++z)
        for(int y = 0; y < ny; ++y)
          for(int x0 = 0; x0 < nx; x0 += blockX) {
            const int blockW  = std::min(blockX, nx - x0);
            const int segX0   = std::max(x0 - 1, 0);
            const int segEnd  = std::min(x0 + blockX + 1, nx);
            const int segLen  = segEnd - segX0;
            for(int dz = -1; dz <= 1; ++dz) {
              const int zz = std::clamp(z + dz, 0, nz - 1);
              for(int dy = -1; dy <= 1; ++dy) {
                const int yy = std::clamp(y + dy, 0, ny - 1);
                const size_t cell0 =
                    (static_cast<size_t>(zz) * ny + yy) * nx + segX0;
                downloadLogicalRange(macroChunkNames_, cell0 * 16,
                                     seg[(dz + 1) * 3 + (dy + 1)].data(),
                                     static_cast<size_t>(segLen) * 16);
              }
            }
            auto vel = [&](int dz, int dy, int x, int c) -> float {
              const int xx = std::clamp(x, 0, nx - 1) - segX0;
              return velPhys(seg[(dz + 1) * 3 + (dy + 1)][xx * 4 + c]);
            };
            for(int k = 0; k < blockW; ++k) {
              const int x = x0 + k;
              const double dudy = (vel(0, 1, x, 0) - vel(0, -1, x, 0)) * 0.5 * inv;
              const double dudz = (nz > 1) ? (vel(1, 0, x, 0) - vel(-1, 0, x, 0)) * 0.5 * inv : 0.0;
              const double dvdx = (vel(0, 0, x + 1, 1) - vel(0, 0, x - 1, 1)) * 0.5 * inv;
              const double dvdz = (nz > 1) ? (vel(1, 0, x, 1) - vel(-1, 0, x, 1)) * 0.5 * inv : 0.0;
              const double dwdx = (vel(0, 0, x + 1, 2) - vel(0, 0, x - 1, 2)) * 0.5 * inv;
              const double dwdy = (vel(0, 1, x, 2) - vel(0, -1, x, 2)) * 0.5 * inv;
              vort[k * 3 + 0] = static_cast<float>(dwdy - dvdz);
              vort[k * 3 + 1] = static_cast<float>(dudz - dwdx);
              vort[k * 3 + 2] = static_cast<float>(dvdx - dudy);
            }
            writeRaw(vort.data(), static_cast<size_t>(blockW) * 3 * sizeof(float));
          }
    }
  }
  // speed
  writeArrayHeader(arrays[3].bytes);
  streamMacroChunks([&](size_t, const float* macro, size_t n) {
    for(size_t k = 0; k < n; ++k) {
      const float ux = velPhys(macro[k * 4 + 0]);
      const float uy = velPhys(macro[k * 4 + 1]);
      const float uz = velPhys(macro[k * 4 + 2]);
      fbuf[k] = std::sqrt(ux * ux + uy * uy + uz * uz);
    }
    writeRaw(fbuf.data(), n * sizeof(float));
  });
  // solid_mask (Collider の固体セルは巨視量の密度が 0 になる)
  writeArrayHeader(arrays[4].bytes);
  {
    std::vector<uint8_t> mbuf(blockCells);
    if(collidersEnabled_) {
      streamMacroChunks([&](size_t idx, const float* macro, size_t n) {
        for(size_t k = 0; k < n; ++k)
          mbuf[k] = (solidAt(idx + k) ||
                     (macro[k * 4 + 3] == 0.0f && !inactiveAt(idx + k)))
                        ? 1
                        : 0;
        writeRaw(mbuf.data(), n);
      });
    } else {
      for(size_t idx = 0; idx < cells();) {
        const size_t n = std::min(blockCells, cells() - idx);
        for(size_t k = 0; k < n; ++k) mbuf[k] = solidAt(idx + k) ? 1 : 0;
        writeRaw(mbuf.data(), n);
        idx += n;
      }
    }
  }
  out << "\n</AppendedData>\n</VTKFile>\n";
  if(!out) throw std::runtime_error("writeVTI: write failed for " + path);
  if(!macroResident) releaseMacroBuffer();
}

VkBuffer LBMEngine::getDistBuffer() const {
  if(tiles_.empty()) return VK_NULL_HANDLE;
  return attrBuf_.getBuffer(tiles_[0].distChunkNames[cur_][0]);
}

LBMMemoryReport LBMEngine::memoryReport() const {
  LBMMemoryReport r;
  r.cells = cells();
  const int nbuf = (config.streaming == LBMStreaming::AB) ? 2 : 1;
  for(const Tile& tile : tiles_) {
    r.internalCells += tile.internalCells;
    r.distributionBytes += static_cast<size_t>(nbuf) * tile.distBytes;
    r.flagBytes += tile.flagsBytes;
  }
  r.auxiliaryBytes = macroBytes_ + initFieldBytes_ + brickListBytes_ +
                     sparseBlockBytes_ +
                     forceScratchBytes_ + forcePartialsBytes_ + colliderBytes_ +
                     meshSDFBytes_ + renderImageTotalBytes_ + renderQFieldBytes_ +
                     renderStagingBytes_ + slowListBytes_ + slowAuxBytes_ +
                     massAuxBytes_ +
                     flagStatsBytes_;
  r.sparseTotalBlocks  = sparseTotalBlocks_;
  r.sparseActiveBlocks = sparseActiveBlocks_;
  r.sparseCompactCells = sparseCompactCells_;
  if(hasColliderBuffers_)
    for(const Tile& tile : tiles_) r.auxiliaryBytes += tile.flagsBytes + tile.wallVelBytes;
  r.totalBytes   = r.distributionBytes + r.flagBytes + r.auxiliaryBytes;
  r.bytesPerCell = lbmTheoreticalBytesPerCell(config.lattice, config.streaming,
                                                config.storage);
  r.allocatedBytesPerCell =
      r.cells ? static_cast<double>(r.totalBytes) / static_cast<double>(r.cells) : 0.0;
  return r;
}

} // namespace nebula
