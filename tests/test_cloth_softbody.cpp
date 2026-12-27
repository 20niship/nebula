// ClothSceneEngine / SoftBodyEngine のスモークテスト: 同じインスタンスを cleanup() 後に init() し直しても同じ結果になること。
#include "engine/cloth/ClothSceneEngine.h"
#include "engine/softbody/SoftBodyEngine.h"
#include "helpers/HeadlessCtx.h"
#include <cmath>
#include <doctest/doctest.h>
#include <glm/glm.hpp>
#include <vector>
#include "core/AttributeBuffer.h"
#include "core/ComputePipeline.h"
#include "core/Domain.h"
#include "core/SimPC.h"
#include <cstdint>
#include <cstring>
#include <string>

using namespace nebula;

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

// ── 競合監査: 近傍読み in-place 書き競合の決定性テスト ──────────────────────
// solve_density / sb_particle_collision は近傍位置を predPSnap (dispatch 前コピー) から
// 読むため、同じ初期状態からは毎回ビット一致するはず。修正前は predP を直接読んでおり、
// 他スレッド/他ワークグループの in-place 書きと競合して実行ごとに結果が変わった
// (lavapipe 実測: solve_density 30回中30種、sb 30回中6種の checksum)。
// hash 順序由来の非決定性 (hash_sort の atomic 到着順、意図したもの) と切り分けるため、
// solve_density 側は cellCount/cellOffset/sortedIdx を手作りで固定して dispatch する。

namespace {
uint64_t fnv1a(const void* p, size_t n) {
  const uint8_t* b = (const uint8_t*)p;
  uint64_t h       = 1469598103934665603ull;
  for(size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
  return h;
}
float detJitter(uint32_t i, uint32_t s) {
  uint32_t x = i * 2654435761u + s * 40503u;
  x ^= x >> 13; x *= 0x5bd1e995u; x ^= x >> 15;
  return (float(x & 0xffff) / 65535.0f - 0.5f);
}
uint32_t mortonExpandT(uint32_t v) {
  v = (v | (v << 16u)) & 0x030000FFu; v = (v | (v << 8u)) & 0x0300F00Fu;
  v = (v | (v << 4u)) & 0x030C30C3u;  v = (v | (v << 2u)) & 0x09249249u;
  return v;
}
std::vector<std::pair<std::string, std::string>> mortonDefinesT(glm::uvec3 res) {
  auto m = detail::computeAdaptiveMortonParams(res);
  return {{"ADAPTIVE_MASK", std::to_string(m.mask) + "u"}, {"ADAPTIVE_COMMON_BITS", std::to_string(m.commonBits) + "u"},
          {"ADAPTIVE_SHIFT_X", std::to_string(m.shiftX) + "u"}, {"ADAPTIVE_SHIFT_Y", std::to_string(m.shiftY) + "u"},
          {"ADAPTIVE_SHIFT_Z", std::to_string(m.shiftZ) + "u"}};
}
void memBarrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkPipelineStageFlags dst, VkAccessFlags sa, VkAccessFlags da) {
  VkMemoryBarrier b{};
  b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER; b.srcAccessMask = sa; b.dstAccessMask = da;
  vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &b, 0, nullptr, 0, nullptr);
}
void computeBarrierT(VkCommandBuffer cmd) {
  memBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
             VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}
void copyVec4Buf(VkCommandBuffer cmd, AttributeBuffer& ab, const char* src, const char* dst, uint32_t n) {
  VkBufferCopy region{0, 0, VkDeviceSize(n) * sizeof(glm::vec4)};
  vkCmdCopyBuffer(cmd, ab.getBuffer(src), ab.getBuffer(dst), 1, &region);
  memBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
             VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}
std::vector<glm::vec4> denseLattice(int L, float sp, float org, float w) {
  std::vector<glm::vec4> pos(size_t(L) * L * L);
  uint32_t idx = 0;
  for(int z = 0; z < L; z++) for(int y = 0; y < L; y++) for(int x = 0; x < L; x++, idx++)
    pos[idx] = glm::vec4(org + x * sp + detJitter(idx, 1) * 0.02f,
                         org + y * sp + detJitter(idx, 2) * 0.02f,
                         org + z * sp + detJitter(idx, 3) * 0.02f, w);
  return pos;
}
} // namespace

TEST_CASE("solve_density - deterministic with fixed hash (Jacobi snapshot)") {
  HeadlessCtx ctx; ctx.init();
  const uint32_t G = 32; const float WORLD = 10.0f, CELL = WORLD / G;
  const int L = 16; const uint32_t N = L * L * L;
  auto pos = denseLattice(L, 0.08f, 4.3f, 1.0f);
  auto m   = detail::computeAdaptiveMortonParams(glm::uvec3(G));
  const uint32_t cells = m.hashCells;
  std::vector<uint32_t> cnt(cells, 0), cidOf(N);
  for(uint32_t i = 0; i < N; i++) {
    glm::ivec3 g = glm::clamp(glm::ivec3(glm::vec3(pos[i]) / CELL), glm::ivec3(0), glm::ivec3(int(G) - 1));
    uint32_t cid = (mortonExpandT(uint32_t(g.x) & m.mask) | ((uint32_t(g.x) >> m.commonBits) << m.shiftX)) |
                   ((mortonExpandT(uint32_t(g.y) & m.mask) << 1) | ((uint32_t(g.y) >> m.commonBits) << m.shiftY)) |
                   ((mortonExpandT(uint32_t(g.z) & m.mask) << 2) | ((uint32_t(g.z) >> m.commonBits) << m.shiftZ));
    cidOf[i] = cid; cnt[cid]++;
  }
  std::vector<uint32_t> start(cells, 0), cur(cells, 0), sorted(N), offEnd(cells);
  uint32_t acc = 0;
  for(uint32_t c = 0; c < cells; c++) { start[c] = acc; cur[c] = acc; acc += cnt[c]; }
  for(uint32_t i = 0; i < N; i++) sorted[cur[cidOf[i]]++] = i;
  for(uint32_t c = 0; c < cells; c++) offEnd[c] = start[c] + cnt[c]; // hash_sort 後の状態

  AttributeBuffer ab; ab.init(ctx.device, ctx.allocator, ctx.descriptorPool);
  uint32_t predP   = ab.addAttribute("predP", sizeof(glm::vec4), N);
  ab.addAttribute("predP0", sizeof(glm::vec4), N);
  uint32_t snap    = ab.addAttribute("predPSnap", sizeof(glm::vec4), N);
  uint32_t invMi   = ab.addAttribute("invMass", sizeof(glm::vec4), N);
  uint32_t typeF   = ab.addAttribute("typeFlag", sizeof(uint32_t), N);
  uint32_t cellCnt = ab.addAttribute("cellCount", sizeof(uint32_t), cells);
  uint32_t cellOff = ab.addAttribute("cellOffset", sizeof(uint32_t), cells);
  uint32_t sortedI = ab.addAttribute("sortedIdx", sizeof(uint32_t), N);
  std::vector<glm::vec4> invM(N, glm::vec4(1, 0, 0, 0));
  std::vector<uint32_t> flags(N, 0u); // 砂: colDiam = 2r
  ab.upload("predP0", pos.data(), N * sizeof(glm::vec4), ctx.commandPool, ctx.computeQueue);
  ab.upload("invMass", invM.data(), N * sizeof(glm::vec4), ctx.commandPool, ctx.computeQueue);
  ab.upload("typeFlag", flags.data(), N * 4, ctx.commandPool, ctx.computeQueue);
  ab.upload("cellCount", cnt.data(), cells * 4, ctx.commandPool, ctx.computeQueue);
  ab.upload("cellOffset", offEnd.data(), cells * 4, ctx.commandPool, ctx.computeQueue);
  ab.upload("sortedIdx", sorted.data(), N * 4, ctx.commandPool, ctx.computeQueue);

  ComputePipeline k;
  k.init(ctx.device, ab.descriptorSetLayout, std::string(SHADER_DIR) + "/pbd/solve_density.comp.spv", mortonDefinesT(glm::uvec3(G)));
  detail::SimPC pc{};
  pc.predPIdx = predP; pc.predPNeighborIdx = snap; pc.invMassIdx = invMi; pc.typeFlagIdx = typeF;
  pc.cellCountIdx = cellCnt; pc.cellOffsetIdx = cellOff; pc.sortedIdxIdx = sortedI;
  pc.particleCount = N; pc.hashCells = cells; pc.cellSize = CELL; pc.gridRes = glm::uvec3(G);
  pc.worldMin = glm::vec3(0); pc.worldMax = glm::vec3(WORLD); pc.particleRadius = CELL * 0.5f;

  std::vector<glm::vec4> out(N);
  uint64_t first = 0;
  for(int r = 0; r < 8; r++) {
    VkCommandBuffer cmd = ctx.beginCmd();
    copyVec4Buf(cmd, ab, "predP0", "predP", N);
    copyVec4Buf(cmd, ab, "predP", "predPSnap", N);
    k.dispatch(cmd, ab.descriptorSet, pc, N);
    computeBarrierT(cmd);
    ctx.submitCmd(cmd);
    ctx.readBuffer(ab.getBuffer("predP"), 0, out.data(), N * sizeof(glm::vec4));
    uint64_t h = fnv1a(out.data(), N * sizeof(glm::vec4));
    if(r == 0) { first = h; CHECK(h != fnv1a(pos.data(), N * sizeof(glm::vec4))); } // 実際に動いている
    else CHECK(h == first);
  }
  k.cleanup(); ab.cleanup(); ctx.cleanup();
}

TEST_CASE("sb_particle_collision - deterministic (Jacobi snapshot)") {
  HeadlessCtx ctx; ctx.init();
  const int L = 16; const uint32_t N = L * L * L;
  auto pos = denseLattice(L, 0.09f, 4.3f, 0.0f);
  AttributeBuffer ab; ab.init(ctx.device, ctx.allocator, ctx.descriptorPool);
  uint32_t predP   = ab.addAttribute("predP", sizeof(glm::vec4), N);
  ab.addAttribute("predP0", sizeof(glm::vec4), N);
  uint32_t snap    = ab.addAttribute("predPSnap", sizeof(glm::vec4), N);
  uint32_t invMi   = ab.addAttribute("invMass", sizeof(glm::vec4), N);
  uint32_t tileBox = ab.addAttribute("sbTileBox", sizeof(glm::vec4), ((N + 63) / 64) * 2);
  std::vector<glm::vec4> invM(N, glm::vec4(1, 0, 0, 0));
  ab.upload("predP0", pos.data(), N * sizeof(glm::vec4), ctx.commandPool, ctx.computeQueue);
  ab.upload("invMass", invM.data(), N * sizeof(glm::vec4), ctx.commandPool, ctx.computeQueue);
  ComputePipeline kTile, kCol;
  kTile.init(ctx.device, ab.descriptorSetLayout, std::string(SHADER_DIR) + "/softbody/sb_tile_bounds.comp.spv");
  kCol.init(ctx.device, ab.descriptorSetLayout, std::string(SHADER_DIR) + "/softbody/sb_particle_collision.comp.spv");
  detail::SimPC pc{};
  pc.predPIdx = predP; pc.predPNeighborIdx = snap; pc.invMassIdx = invMi; pc.particleCount = N;
  pc.foamPosIdx = tileBox; pc.particleCollisionRadius = 0.25f;

  std::vector<glm::vec4> out(N);
  uint64_t first = 0;
  for(int r = 0; r < 10; r++) {
    VkCommandBuffer cmd = ctx.beginCmd();
    copyVec4Buf(cmd, ab, "predP0", "predP", N);
    copyVec4Buf(cmd, ab, "predP", "predPSnap", N);
    kTile.dispatchRaw(cmd, ab.descriptorSet, &pc, sizeof(detail::SimPC), (N + 63) / 64);
    computeBarrierT(cmd);
    kCol.dispatchRaw(cmd, ab.descriptorSet, &pc, sizeof(detail::SimPC), (N + 63) / 64);
    computeBarrierT(cmd);
    ctx.submitCmd(cmd);
    ctx.readBuffer(ab.getBuffer("predP"), 0, out.data(), N * sizeof(glm::vec4));
    uint64_t h = fnv1a(out.data(), N * sizeof(glm::vec4));
    if(r == 0) { first = h; CHECK(h != fnv1a(pos.data(), N * sizeof(glm::vec4))); }
    else CHECK(h == first);
  }
  kTile.cleanup(); kCol.cleanup(); ab.cleanup(); ctx.cleanup();
}

// string_2d の自己衝突 hash 列 (count -> scan_local -> scan_global -> add_base -> sort) が
// sortedIdx を 0..N-1 の置換にすること。add_base を欠くと cellOffset がグループ内
// オフセットのままとなり、スロットがセルグループ間で衝突して置換にならない
// (lavapipe 実測: string_2d 初期配置で 64 スロット中 51 が未書き込み)。
TEST_CASE("hash pipeline (string_2d sequence) - sortedIdx is a permutation") {
  HeadlessCtx ctx; ctx.init();
  const uint32_t N = 64, G = 64, CELLS = G * G * G, GROUPS = (CELLS + 255) / 256;
  const float CELL = 10.0f / G;
  std::vector<glm::vec4> pos(N);
  const float startX = 5.0f - (N - 1) * 0.1f * 0.5f; // string_2d 初期配置
  for(uint32_t i = 0; i < N; i++) pos[i] = glm::vec4(startX + i * 0.1f, 5.0f, 8.0f, 1.0f);
  AttributeBuffer ab; ab.init(ctx.device, ctx.allocator, ctx.descriptorPool);
  uint32_t predP   = ab.addAttribute("predP", sizeof(glm::vec4), N);
  uint32_t typeF   = ab.addAttribute("typeFlag", sizeof(uint32_t), N);
  uint32_t cellCnt = ab.addAttribute("cellCount", sizeof(uint32_t), CELLS);
  uint32_t cellOff = ab.addAttribute("cellOffset", sizeof(uint32_t), CELLS + GROUPS);
  uint32_t sortedI = ab.addAttribute("sortedIdx", sizeof(uint32_t), N);
  std::vector<uint32_t> flags(N, 2u), sentinel(N, 0xFFFFFFFFu);
  ab.upload("predP", pos.data(), N * sizeof(glm::vec4), ctx.commandPool, ctx.computeQueue);
  ab.upload("typeFlag", flags.data(), N * 4, ctx.commandPool, ctx.computeQueue);
  ab.upload("sortedIdx", sentinel.data(), N * 4, ctx.commandPool, ctx.computeQueue);
  ComputePipeline kCount, kScanL, kScanG, kAdd, kSort;
  auto defs = mortonDefinesT(glm::uvec3(G));
  kCount.init(ctx.device, ab.descriptorSetLayout, std::string(SHADER_DIR) + "/pbd/hash_count.comp.spv", defs);
  kScanL.init(ctx.device, ab.descriptorSetLayout, std::string(SHADER_DIR) + "/pbd/hash_scan_local.comp.spv");
  kScanG.init(ctx.device, ab.descriptorSetLayout, std::string(SHADER_DIR) + "/pbd/hash_scan_global.comp.spv");
  kAdd.init(ctx.device, ab.descriptorSetLayout, std::string(SHADER_DIR) + "/pbd/hash_add_base.comp.spv");
  kSort.init(ctx.device, ab.descriptorSetLayout, std::string(SHADER_DIR) + "/pbd/hash_sort.comp.spv", defs);
  detail::SimPC pc{};
  pc.predPIdx = predP; pc.typeFlagIdx = typeF; pc.cellCountIdx = cellCnt;
  pc.cellOffsetIdx = cellOff; pc.sortedIdxIdx = sortedI; pc.particleCount = N; pc.hashCells = CELLS;
  pc.cellSize = CELL; pc.gridRes = glm::uvec3(G); pc.worldMin = glm::vec3(0); pc.worldMax = glm::vec3(10);

  VkCommandBuffer cmd = ctx.beginCmd();
  vkCmdFillBuffer(cmd, ab.getBuffer("cellCount"), 0, VK_WHOLE_SIZE, 0);
  memBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
             VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  kCount.dispatch(cmd, ab.descriptorSet, pc, N); computeBarrierT(cmd);
  kScanL.dispatch(cmd, ab.descriptorSet, pc, CELLS); computeBarrierT(cmd);
  kScanG.dispatchRaw(cmd, ab.descriptorSet, &pc, sizeof(detail::SimPC), 1); computeBarrierT(cmd);
  kAdd.dispatch(cmd, ab.descriptorSet, pc, CELLS); computeBarrierT(cmd);
  kSort.dispatch(cmd, ab.descriptorSet, pc, N); computeBarrierT(cmd);
  ctx.submitCmd(cmd);

  std::vector<uint32_t> sorted(N);
  ctx.readBuffer(ab.getBuffer("sortedIdx"), 0, sorted.data(), N * 4);
  std::vector<int> seen(N, 0);
  for(uint32_t v : sorted) {
    REQUIRE(v < N);
    seen[v]++;
  }
  for(int s : seen) CHECK(s == 1);
  kCount.cleanup(); kScanL.cleanup(); kScanG.cleanup(); kAdd.cleanup(); kSort.cleanup();
  ab.cleanup(); ctx.cleanup();
}
