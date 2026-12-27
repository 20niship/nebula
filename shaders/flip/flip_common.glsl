#ifndef FLIP_COMMON_GLSL
#define FLIP_COMMON_GLSL

// FLIP の圧力投影シェーダー共通: 処理するセルの決め方。
// pc.boxIdx != 0: アクティブ領域 (粒子が触れる節点の AABB + 余白 1。mpm_bounds.comp が箱の語 6 の余白を足す) を
//                 16x4x4 のブロックで覆う 3D dispatch (dispatchIndirect)。領域の外のセルは質量 0 の空気か壁で、
//                 圧力投影の結果に効かない (隣接を読むセルはすべて領域の中にある)。
// 0: 1D dispatch で全セルを処理 (テストのハーネス)
// 戻り値 false なら範囲外 (return する)。gid = セル番号、ijk = 格子座標。
bool flipCell(out uint gid, out ivec3 ijk) {
  if(pc.boxIdx != 0u) {
    uvec3 e = uvec3(readUint(pc.boxIdx, 11u), readUint(pc.boxIdx, 12u), readUint(pc.boxIdx, 13u));
    uvec3 g = gl_GlobalInvocationID;
    if(any(greaterThanEqual(g, e))) return false;
    uvec3 o = uvec3(readUint(pc.boxIdx, 8u), readUint(pc.boxIdx, 9u), readUint(pc.boxIdx, 10u));
    ijk     = ivec3(o + g);
    gid     = mortonEncodeI(ijk);
    return true;
  }
  gid = (gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x) * 256u + gl_LocalInvocationIndex;
  if(gid >= pc.hashCells) return false;
  ijk = mortonDecodeI(gid);
  return true;
}

#endif
