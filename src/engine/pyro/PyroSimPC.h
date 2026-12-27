#pragma once
#include <cstddef>
#include <cstdint>
#include <glm/glm.hpp>
#include "core/SimPC.h"

namespace nebula::detail {

// PyroEngine の格子全体を回すパス (curl, forces, divergence, pressure, project, obstacle_bc, rotate_sdf, advect) の push constant。
// shaders/pyro/pyro_common.glsl と同じ並び。glm::vec3/uvec3 は GLSL の vec3 の 16byte アライメントに合わせ、直後にスカラーを置く。
struct PyroSimPC {
  uint32_t velIdxA, velIdxB, densityIdxA, densityIdxB;         // 0
  uint32_t temperatureIdxA, temperatureIdxB, fuelIdxA, fuelIdxB; // 16
  uint32_t flameIdx, pressureIdxA, gsColor, divergenceIdx;       // 32
  uint32_t colliderSDFIdx, expIdx, noiseIdx, cells;              // 48
  glm::uvec3 gridRes;                                            // 64
  float dt;                                                      // 76
  glm::vec3 worldMin;                                            // 80
  float cellSize;                                                // 92
  uint32_t curlIdx, forceBufIdx, forceCount, openBoundaryMask;   // 96
  float vorticityEps, confinementMax, maxSpeed;                  // 112
  float bodyPos[3];                                              // 124 移動コライダー: 剛体原点の世界座標
  float bodyQuat[4];                                             // 136 剛体ローカル -> 世界 (x,y,z,w)
  float bodyLinVel[3];                                           // 152
  float bodyAngVel[3];                                           // 164
  uint32_t rotSdfIdx, rotResPacked;                              // 176 ローカル SDF と節点数 (x | y<<10 | z<<20)
  float rotCell;                                                 // 184
  float rotMin[3];                                               // 188
  uint32_t solidMaskIdx;                                         // 200 圧力 GS 用 solid マスク (uint×NRB, 色優先レイアウト)
};
static_assert(sizeof(PyroSimPC) == 204, "PyroSimPC must be 204 bytes");
static_assert(offsetof(PyroSimPC, gridRes) == 64, "vec3 alignment offset");
static_assert(offsetof(PyroSimPC, worldMin) == 80, "vec3 alignment offset");

// push constant range は全パイプライン共通で sizeof(SimPC) (ComputePipeline::buildPipeline)
static_assert(sizeof(PyroSimPC) <= sizeof(SimPC), "PyroSimPC must fit within the shared push constant range (sizeof(SimPC))");

} // namespace nebula::detail
