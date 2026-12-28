#pragma once
#include <cstdint>
#include "core/SimPC.h"

namespace nebula::detail {

// LBM (格子ボルツマン法) 専用 Push Constants (252 bytes)。
// shaders/lbm/lbm_common.glsl の PC ブロックと手作業で同一レイアウトに保つこと。
// ComputePipeline の push constant range は sizeof(SimPC)=252 bytes 共通
// (src/core/ComputePipeline.h の static_assert 参照)。
//
// 1 回の dispatch は「タイル 1 個の担当セル (nx,ny,nz)」を処理する。
// domain decomposition 無効時はタイル = ドメイン全体。内部バッファは
// 担当セルの全周に halo 層 (厚さ halo = 格子の最大速度成分) を持つ:
//   内部寸法 (ix,iy,iz) = (nx,ny,nz) + 2*halo (2D 格子では iz=1)
//   担当セル (x,y,z) の内部座標 = (x+halo, y+halo, z+halo) (2D は z そのまま)
//   担当セルの全体座標 = (originX+x, originY+y, originZ+z)
struct LBMSimPC {
  uint32_t distIdxA; // 0   分布関数 A (SoA: 方向ごとに連続)
  uint32_t distIdxB; // 4   分布関数 B (AB のみ。AA では A と同じ。
                     //     halo カーネルではコピー元タイルの分布関数)
  uint32_t flagsIdx; // 8   セル種別 1 byte/cell (uint32 に 4 個詰め。
                     //     FP16 native 格納時は uint16 に 2 個詰め)
  uint32_t macroIdx; // 12  巨視量 vec4×全体セル数 (xyz=速度, w=密度)。
                     //     init カーネルでは初期場 vec4 バッファ、
                     //     step カーネルでは固体力スクラッチ vec3×全体セル数

  uint32_t nx;         // 16  担当セル数 (halo カーネルではスラブ寸法)
  uint32_t ny;         // 20
  uint32_t nz;         // 24
  uint32_t totalCells; // 28  dispatch セル数 (sparse 時は brick 総セル数)

  uint32_t ix;     // 32  内部寸法 (halo 込み)
  uint32_t iy;     // 36
  uint32_t iz;     // 40
  uint32_t parity; // 44  AA pattern の相 (step: 実行ステップの偶奇、
                   //     zouhe/macro: ステップ後の相)

  int32_t originX; // 48  担当領域の全体座標原点
  int32_t originY; // 52
  int32_t originZ; // 56
  uint32_t halo;   // 60  halo 厚さ (= 格子の最大速度成分)

  uint32_t modeFlags; // 64  bit0: LES, bit1: domain decomposition 有効,
                      //     bit8..10: 軸ごとの周期境界, bit16: init 場入力あり
  float tau;          // 68  緩和時間
  float lesCs;        // 72  Smagorinsky 定数
  uint32_t faceTypes; // 76  面ごとの境界種別 3bit×6面 (0=壁,1=ZouHe速度,2=ZouHe密度)

  float forceX;    // 80  Guo 体積力密度
  float forceY;    // 84
  float forceZ;    // 88
  float solidVelX; // 92  固体セルの壁速度 (一様)

  float solidVelY;    // 96
  float solidVelZ;    // 100
  uint32_t auxIdx;    // 104 補助バッファ (sparse brick リスト / 力集計 partial)
  uint32_t brickSize; // 108 sparse brick の一辺 (0=無効)

  // 112..207 面パラメータ vec4×6面 (xyz=壁/入口速度, w=出口密度)。
  // 面順 -x,+x,-y,+y,-z,+z。init カーネルでは faceParam[0]=(初期速度, 初期密度)、
  // halo カーネルでは faceParam[0].xyz=スラブの担当領域内オフセット。
  float faceParam[24];

  // 208..243 halo カーネル専用: コピー元タイルの内部寸法と担当原点。
  // sparse blocks (LBM_SPARSE_BLOCKS、decomposition と併用不可) では
  // srcIy = ブロック表バッファ、srcIz = 圧縮セル数 (plane stride)、
  // srcOriginX = ブロック一辺の log2 として流用する (buildPC が設定)。
  // srcIx は slow_list GPU 構築の補助バッファ / flagstats の部分和
  // オフセットにも使われるため、疎確保では使わない。
  uint32_t srcIx;     // 208
  uint32_t srcIy;     // 212
  uint32_t srcIz;     // 216
  int32_t srcOriginX; // 220
  int32_t srcOriginY; // 224
  int32_t srcOriginZ; // 228
  uint32_t globalNx;  // 232 全体ドメイン寸法 (macro/力の全体添字用)
  uint32_t globalNy;  // 236
  uint32_t globalNz;  // 240

  // 244..251 Collider 用 (未使用時は 0)。lbm_collider.comp では
  // macroIdx = 静的 flags (baseFlags) バッファ、brickSize = コライダー数、
  // faceParam[0] = (原点 [m], cellSize [m])、faceParam[1].x = dt/cellSize
  // (物理速度 [m/s] → 格子速度の換算係数) として使う。
  // lbm_step.comp (LBM_COLLIDERS) は wallVelIdx のセルごとの壁速度
  // (格子単位、内部セル数×vec3) を反射補正に使う。
  // lbm_emit.comp では faceParam[0] = (中心 [m], cellSize)、
  // faceParam[1] = (寸法 [m], dt [s])、faceParam[2] = (目標速度 [格子],
  // 放射速度 [格子])、faceParam[3] = (原点 [m], velRate [1/s])、
  // faceParam[4].xyz = dispatch 箱の担当領域内原点、
  // faceParam[5].xyz = 箱の寸法として使う。
  uint32_t wallVelIdx;  // 244 セルごとの壁速度 (格子単位 vec3×内部セル数)
  uint32_t colliderIdx; // 248 ColliderPrimitive 配列 (最大 64 個)
};
static_assert(sizeof(LBMSimPC) == 252, "LBMSimPC layout must match shaders/lbm/lbm_common.glsl");

// push constant range は全パイプライン共通で sizeof(SimPC) (ComputePipeline::buildPipeline)
static_assert(sizeof(LBMSimPC) <= sizeof(SimPC), "LBMSimPC must fit within the shared push constant range (sizeof(SimPC))");

} // namespace nebula::detail
