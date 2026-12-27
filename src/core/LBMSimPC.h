#pragma once
#include <cstdint>

// LBM (格子ボルツマン法) 専用 Push Constants (244 bytes)。
// shaders/lbm_common.glsl の PC ブロックと手作業で同一レイアウトに保つこと。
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

  // 208..243 halo カーネル専用: コピー元タイルの内部寸法と担当原点
  uint32_t srcIx;     // 208
  uint32_t srcIy;     // 212
  uint32_t srcIz;     // 216
  int32_t srcOriginX; // 220
  int32_t srcOriginY; // 224
  int32_t srcOriginZ; // 228
  uint32_t globalNx;  // 232 全体ドメイン寸法 (macro/力の全体添字用)
  uint32_t globalNy;  // 236
  uint32_t globalNz;  // 240
};
static_assert(sizeof(LBMSimPC) == 244, "LBMSimPC layout must match shaders/lbm_common.glsl");
