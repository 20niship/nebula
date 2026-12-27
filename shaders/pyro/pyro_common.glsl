#ifndef PYRO_COMMON_GLSL
#define PYRO_COMMON_GLSL

// ── Bindless バッファ配列 ──────────────────────────────────────────────────
layout(set = 0, binding = 0) buffer StorageBuffers { uint data[]; } buffers[];

// ── PyroSimPC Push Constants (src/engine/pyro/PyroSimPC.h と同じ並び) ──
// 機能の有無は #define で決める: SCALARS (密度・温度・燃料・炎), COLLIDER (障害物 SDF), MOVING_COLLIDER (剛体), EXPANSION (発散源)
layout(push_constant) uniform PC {
    uint  velIdxA, velIdxB, densityIdxA, densityIdxB;                 // 0
    uint  temperatureIdxA, temperatureIdxB, fuelIdxA, fuelIdxB;       // 16
    uint  flameIdx;                                                   // 32
    uint  pressureIdxA;    // 36  float×2·ny·nz·ceil(nx/2) (色優先レイアウト pyroRBIndex)
    uint  gsColor;         // 40  Red-Black反復の色 (0=red/1=black)
    uint  divergenceIdx;   // 44  float×2·ny·nz·ceil(nx/2)
    uint  colliderSDFIdx;  // 48  float×CELLS (線形 SDF)
    uint  expIdx;          // 52  float×CELLS 発散源
    uint  noiseIdx;        // 56  curl noise
    uint  cells;           // 60  = nx*ny*nz
    uvec3 gridRes;         // 64  各軸の実セル数 (nx,ny,nz)
    float dt;              // 76
    vec3  worldMin;        // 80  ドメイン下限座標 [m]
    float cellSize;        // 92
    uint  curlIdx;         // 96  vec4×CELLS 渦度
    uint  forceBufIdx;     // 100 ForceGPU の bindless index
    uint  forceCount;      // 104
    uint  openBoundaryMask;// 108 開境界ビット (bit0..5 = -x,+x,-y,+y,-z,+z)。領域外の圧力を 0 とする
    float vorticityEps;    // 112
    float confinementMax;  // 116
    float maxSpeed;        // 120
    float bodyPosX, bodyPosY, bodyPosZ;                               // 124 移動コライダー: 剛体原点
    float bodyQuatX, bodyQuatY, bodyQuatZ, bodyQuatW;                 // 136 剛体ローカル -> 世界
    float bodyLinVelX, bodyLinVelY, bodyLinVelZ;                      // 152
    float bodyAngVelX, bodyAngVelY, bodyAngVelZ;                      // 164
    uint  rotSdfIdx;       // 176 ローカル SDF (線形, x 最速)
    uint  rotResPacked;    // 180 節点数 (x | y<<10 | z<<20)
    float rotCell;         // 184 節点間隔
    float rotMinX, rotMinY, rotMinZ;                                  // 188 ローカル SDF 原点
    uint  solidMaskIdx;                                               // 200 圧力 GS 用 solid マスク (bit0=自セル, bit1..6=+x,-x,+y,-y,+z,-z の固体)
} pc;

// ── Buffer read/write マクロ (MoltenVK: buffers[] は main() でのみ展開) ────
#define readVec4(bufIdx, i) vec4( \
    uintBitsToFloat(buffers[(bufIdx)].data[(i)*4u     ]), \
    uintBitsToFloat(buffers[(bufIdx)].data[(i)*4u + 1u]), \
    uintBitsToFloat(buffers[(bufIdx)].data[(i)*4u + 2u]), \
    uintBitsToFloat(buffers[(bufIdx)].data[(i)*4u + 3u]))

#define writeVec4(bufIdx, i, v) { \
    uint _wb = (i)*4u; \
    buffers[(bufIdx)].data[_wb     ] = floatBitsToUint((v).x); \
    buffers[(bufIdx)].data[_wb + 1u] = floatBitsToUint((v).y); \
    buffers[(bufIdx)].data[_wb + 2u] = floatBitsToUint((v).z); \
    buffers[(bufIdx)].data[_wb + 3u] = floatBitsToUint((v).w); }

#define readUint(bufIdx, i)      buffers[(bufIdx)].data[(i)]
#define writeUint(bufIdx, i, v)  buffers[(bufIdx)].data[(i)] = (v)
#define readFloat(bufIdx, i)     uintBitsToFloat(buffers[(bufIdx)].data[(i)])
#define writeFloat(bufIdx, i, v) buffers[(bufIdx)].data[(i)] = floatBitsToUint(v)

// ── セル添字: 線形 (x 最速) = x + nx*(y + ny*z)。Morton の穴 (確保セル>実セル) を無くすため線形配置 ──
uint pyroCellIndex(ivec3 c) {
    return uint(c.x) + pc.gridRes.x * (uint(c.y) + pc.gridRes.y * uint(c.z));
}
ivec3 pyroCellCoord(uint id) {
    uint x = id % pc.gridRes.x;
    uint t = id / pc.gridRes.x;
    return ivec3(x, t % pc.gridRes.y, t / pc.gridRes.y);
}

// ── 圧力・発散の色優先レイアウト ─────────────────────────────────────────────
// Red-Black GS は 1 色分を更新するとき、自色の圧力・発散と反対色の圧力しか触らない。線形配置では 2 色が 1 セルおきに混在し、
// 1 本おきの読み書きでキャッシュ行/セクタの半分が無駄になっていた。そこで [色 0 の全セル | 色 1 の全セル] に分けて持つ:
//   色 c = (x + y + z) & 1、行 = y + ny * z、行内の位置 = x >> 1 (その色のセルは行内で x が 1 つおき)。
//   添字 = c * (行数 * ((nx+1)/2)) + 行 * ((nx+1)/2) + (x >> 1)
uint pyroRBHalf()   { return (pc.gridRes.x + 1u) >> 1u; }
uint pyroRBStride() { return pyroRBHalf() * pc.gridRes.y * pc.gridRes.z; }
uint pyroRBIndex(ivec3 c) {
    uint color = uint(c.x + c.y + c.z) & 1u;
    uint row   = uint(c.y) + pc.gridRes.y * uint(c.z);
    return color * pyroRBStride() + row * pyroRBHalf() + (uint(c.x) >> 1u);
}

// セル中心グリッド座標 (ix,iy,iz) の境界クランプ付き読み取り
// グリッド外は最近傍セルへクランプ (Neumann/clamp-to-edge 境界)。
// 各軸独立の pc.gridRes(実セル数) でクランプすることで、直方体ドメインの短い軸が
// バッファ外へ漏れ出さないようにする。
#define CLAMP_CELL(ix_, iy_, iz_) ivec3( \
    clamp((ix_), 0, int(pc.gridRes.x) - 1), \
    clamp((iy_), 0, int(pc.gridRes.y) - 1), \
    clamp((iz_), 0, int(pc.gridRes.z) - 1))

#define SAMPLE_FLOAT_CLAMPED(bufIdx, ix_, iy_, iz_) \
    readFloat((bufIdx), pyroCellIndex(CLAMP_CELL((ix_), (iy_), (iz_))))

#define SAMPLE_VEC3_CLAMPED(bufIdx, ix_, iy_, iz_) \
    readVec4((bufIdx), pyroCellIndex(CLAMP_CELL((ix_), (iy_), (iz_)))).xyz

// セル (ix,iy,iz) (クランプ後) が障害物内部 (SDF<0) かどうか
#ifdef COLLIDER
#define CELL_IS_SOLID(ix_, iy_, iz_) ( readFloat(pc.colliderSDFIdx, pyroCellIndex(CLAMP_CELL((ix_), (iy_), (iz_)))) < 0.0 )
#else
#define CELL_IS_SOLID(ix_, iy_, iz_) false
#endif

// 移動コライダー (剛体) の状態
vec3 pyroBodyPos()    { return vec3(pc.bodyPosX, pc.bodyPosY, pc.bodyPosZ); }
vec4 pyroBodyQuat()   { return vec4(pc.bodyQuatX, pc.bodyQuatY, pc.bodyQuatZ, pc.bodyQuatW); }
vec3 pyroBodyLinVel() { return vec3(pc.bodyLinVelX, pc.bodyLinVelY, pc.bodyLinVelZ); }
vec3 pyroBodyAngVel() { return vec3(pc.bodyAngVelX, pc.bodyAngVelY, pc.bodyAngVelZ); }
// クォータニオン q (x,y,z,w, 単位) による v の回転
vec3 pyroQuatRotate(vec4 q, vec3 v) {
    vec3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}
// 移動コライダー表面 (点 p) の速度 v = linVel + angVel x (p - pos)。地面 (最下段の固体行) は静止。移動コライダーが無ければ 0。
// 固体隣接セル (クランプ後) の壁面速度。移動コライダーがなければ自セル速度 (Neumann/ミラー近似)。
#ifdef MOVING_COLLIDER
vec3 pyroSolidVel(vec3 p) {
    if (p.z < 1.5 * pc.cellSize) return vec3(0.0);
    return pyroBodyLinVel() + cross(pyroBodyAngVel(), p - pyroBodyPos());
}
#define SOLID_NBR_VEL(ix_, iy_, iz_, vSelf_) pyroSolidVel((vec3(CLAMP_CELL((ix_), (iy_), (iz_))) + 0.5) * pc.cellSize + pc.worldMin)
#else
vec3 pyroSolidVel(vec3 p) { return vec3(0.0); }
#define SOLID_NBR_VEL(ix_, iy_, iz_, vSelf_) (vSelf_)
#endif

// 圧力ステンシルの隣接セル値。開境界の外側は 0、障害物は自セル圧力 (Neumann)、それ以外はクランプ参照。
#define PRESSURE_OPEN_OUT(ix_, iy_, iz_, m_) ( \
    (((ix_) < 0)                    && ((m_) & 1u)  != 0u) || (((ix_) >= int(pc.gridRes.x)) && ((m_) & 2u)  != 0u) || \
    (((iy_) < 0)                    && ((m_) & 4u)  != 0u) || (((iy_) >= int(pc.gridRes.y)) && ((m_) & 8u)  != 0u) || \
    (((iz_) < 0)                    && ((m_) & 16u) != 0u) || (((iz_) >= int(pc.gridRes.z)) && ((m_) & 32u) != 0u) )
#define PRESSURE_NEIGHBOR(ix_, iy_, iz_, pSelf_) \
    ( PRESSURE_OPEN_OUT((ix_), (iy_), (iz_), pc.openBoundaryMask) ? 0.0 : \
      ( CELL_IS_SOLID((ix_), (iy_), (iz_)) ? (pSelf_) : readFloat(pc.pressureIdxA, pyroRBIndex(CLAMP_CELL((ix_), (iy_), (iz_)))) ) )

// セル中心グリッド座標 (float) へのワールド座標変換
// セル (ix,iy,iz) の中心はワールド座標 worldMin + (ix+0.5, iy+0.5, iz+0.5)*cellSize
#define WORLD_TO_GRID(p) (((p) - pc.worldMin) / pc.cellSize - vec3(0.5))

// 三線形補間 (float フィールド)。gpos はセル格子座標系 (WORLD_TO_GRID 済み)
#define TRILERP_FLOAT(bufIdx, gpos, outVar) { \
    ivec3 _i0 = ivec3(floor(gpos)); \
    vec3  _f  = (gpos) - vec3(_i0); \
    float _c000 = SAMPLE_FLOAT_CLAMPED(bufIdx, _i0.x,   _i0.y,   _i0.z); \
    float _c100 = SAMPLE_FLOAT_CLAMPED(bufIdx, _i0.x+1, _i0.y,   _i0.z); \
    float _c010 = SAMPLE_FLOAT_CLAMPED(bufIdx, _i0.x,   _i0.y+1, _i0.z); \
    float _c110 = SAMPLE_FLOAT_CLAMPED(bufIdx, _i0.x+1, _i0.y+1, _i0.z); \
    float _c001 = SAMPLE_FLOAT_CLAMPED(bufIdx, _i0.x,   _i0.y,   _i0.z+1); \
    float _c101 = SAMPLE_FLOAT_CLAMPED(bufIdx, _i0.x+1, _i0.y,   _i0.z+1); \
    float _c011 = SAMPLE_FLOAT_CLAMPED(bufIdx, _i0.x,   _i0.y+1, _i0.z+1); \
    float _c111 = SAMPLE_FLOAT_CLAMPED(bufIdx, _i0.x+1, _i0.y+1, _i0.z+1); \
    float _x00 = mix(_c000, _c100, _f.x); \
    float _x10 = mix(_c010, _c110, _f.x); \
    float _x01 = mix(_c001, _c101, _f.x); \
    float _x11 = mix(_c011, _c111, _f.x); \
    float _y0  = mix(_x00, _x10, _f.y); \
    float _y1  = mix(_x01, _x11, _f.y); \
    outVar = mix(_y0, _y1, _f.z); }

// 三線形補間 (velocity vec3 フィールド)
#define TRILERP_VEC3(bufIdx, gpos, outVar) { \
    ivec3 _vi0 = ivec3(floor(gpos)); \
    vec3  _vf  = (gpos) - vec3(_vi0); \
    vec3 _vc000 = SAMPLE_VEC3_CLAMPED(bufIdx, _vi0.x,   _vi0.y,   _vi0.z); \
    vec3 _vc100 = SAMPLE_VEC3_CLAMPED(bufIdx, _vi0.x+1, _vi0.y,   _vi0.z); \
    vec3 _vc010 = SAMPLE_VEC3_CLAMPED(bufIdx, _vi0.x,   _vi0.y+1, _vi0.z); \
    vec3 _vc110 = SAMPLE_VEC3_CLAMPED(bufIdx, _vi0.x+1, _vi0.y+1, _vi0.z); \
    vec3 _vc001 = SAMPLE_VEC3_CLAMPED(bufIdx, _vi0.x,   _vi0.y,   _vi0.z+1); \
    vec3 _vc101 = SAMPLE_VEC3_CLAMPED(bufIdx, _vi0.x+1, _vi0.y,   _vi0.z+1); \
    vec3 _vc011 = SAMPLE_VEC3_CLAMPED(bufIdx, _vi0.x,   _vi0.y+1, _vi0.z+1); \
    vec3 _vc111 = SAMPLE_VEC3_CLAMPED(bufIdx, _vi0.x+1, _vi0.y+1, _vi0.z+1); \
    vec3 _vx00 = mix(_vc000, _vc100, _vf.x); \
    vec3 _vx10 = mix(_vc010, _vc110, _vf.x); \
    vec3 _vx01 = mix(_vc001, _vc101, _vf.x); \
    vec3 _vx11 = mix(_vc011, _vc111, _vf.x); \
    vec3 _vy0  = mix(_vx00, _vx10, _vf.y); \
    vec3 _vy1  = mix(_vx01, _vx11, _vf.y); \
    outVar = mix(_vy0, _vy1, _vf.z); }

#endif // PYRO_COMMON_GLSL
