#ifndef LBM_COMMON_GLSL
#define LBM_COMMON_GLSL

// ── LBM (格子ボルツマン法) 共通定義 ────────────────────────────────────────
// バリアントは shader macro (define) で切り替える。ホスト側 Config (enum) →
// define 集合 → ComputePipeline の実行時コンパイル、という既存作法
// (ComputePipeline::init の ShaderDefines) に沿う。
//   格子      : LBM_LATTICE_D2Q5/D2Q9/D2Q13/D2Q17/D2Q21/
//               LBM_LATTICE_D3Q7/D3Q13/D3Q15/D3Q19/D3Q27/D3Q33/D3Q39
//               (lbm_lattice.glsl。既定 D3Q19)
//   衝突      : LBM_COLLISION_BGK (既定) / LBM_COLLISION_TRT /
//               LBM_COLLISION_REGULARIZED /
//               LBM_COLLISION_RECURSIVE_REGULARIZED (高 Re 向け、既定 off)
//   streaming : LBM_STREAMING_AA (既定, in-place) / LBM_STREAMING_AB
//   格納      : LBM_STORAGE_FP32 (既定) / LBM_STORAGE_FP16
//               FP16 は偏差形 f_i - w_i を half で格納し演算は FP32。
//               LBM_FP16_NATIVE 併用時は VK_KHR_16bit_storage の
//               uint16_t 配列、無ければ packHalf2x16 で uint32 に
//               方向ペア詰め + atomic 半ワード更新にフォールバックする。
//   LES       : LBM_LES (Smagorinsky)
//   sparse    : LBM_SPARSE (brick リスト dispatch。確保量は密のまま)
//   疎確保    : LBM_SPARSE_BLOCKS (真の疎ブロック確保。流体+近傍スロットを
//               含むブロックだけに分布関数を確保し、lbmDistAddr が
//               行テーブル (pc.srcIy) を引いて圧縮添字へ変換する。
//               pc.srcIz = 圧縮セル数 (plane stride)、pc.srcOriginX =
//               ブロック一辺の log2。内部 x 寸法はブロック一辺の倍数へ
//               パディングされるため、圧縮添字は
//               table[internalIdx >> log2] + (internalIdx & (bs-1))
//               で求まり除算が要らない (表は 4/bs B/cell)。
//               非活性ブロック (表の値 0xffffffff) の人口は静止平衡
//               w_i を暗黙値とし、読みは w_i、書きは省略する。
//               flags は密のまま。decomposition / Collider とは併用不可
//               (ホストが弾く) ため、pc.src* の halo 用途と競合しない)
//   固体力    : LBM_SOLID_FORCE (運動量交換をセルごとにスクラッチへ書く)
//   Phase 1 ベンチ専用 (既定 off、物理結果は正しくない):
//               LBM_BENCH_NO_FLAGS / NO_FASTPATH / NO_COLLIDE / NO_READ /
//               NO_WRITE / SELF_WRITE / NO_FP16_CONVERT、LBM_WORKGROUP
//               追加切り分け: FLAGS_READ_ALL_FAST (flags は読むが全セル
//               fast) / FLAGS_CONST_SLOW_KEPT (flags 定数だが slow path
//               保持) / SPLIT_PIPELINE (fast/slow を別 dispatch) /
//               COLLIDER_FULL (Collider pass を全領域 dispatch に戻す。
//               既定は物体 AABB だけ dispatch) / NO_PERIODIC_FAST
//               (周期端セルを fast path に入れない従来動作) /
//               NO_WALL_LEAN (既定の lean slow path を止める) /
//               FORCE_PACKED_FP16 (packed FP16 経路を強制)。
//               slow_list の on/off (SLOW_LIST / NO_SLOW_LIST) は
//               ホスト側 dispatch 制御のみでシェーダーには渡らない
//   slow_list : LBM_STEP_FAST_ONLY / LBM_STEP_SLOW_ONLY (fast/slow 別
//               カーネル) + LBM_SLOW_LIST_KERNEL (slow 側が aux の
//               セルリストを引く)。AA + FP16 のみ既定有効で、
//               sparse / decomposition 時はホストが付けず従来の
//               単一 dispatch に戻る (実 GPU 実測で AB は -7〜8% の
//               ため AA + FP16 に限定。docs/LBM.md)。Collider 併用時は
//               リストを毎ステップ GPU 構築し (lbm_slowlist.comp)、
//               LBM_SLOW_LIST_GPU_COUNT で総数を補助バッファから読む
//   壁・固体  : LBM_WALL_LEAN (既定。slow path をオフセット添字化し、
//               「壁面のみ slow」印 0x40 のセルでは近傍 flag 読みを
//               省く。実 GPU 実測で既定化。§10)
//   分割      : LBM_SPLIT_BUFFERS + LBM_CHUNK_BYTES_LOG2 (チャンクバイト数の
//               log2、最大 30 = 1 GiB)。論理バッファが単一 SSBO 上限
//               (config.maxBufferBytes、自動時は約 4 GiB) を超える場合だけ
//               ホストが付ける。分布関数は plane ごとにチャンク化し
//               (buffers[base + plane*nChunks + (idx>>s)]、
//               nChunks = ceil(internalCells / 2^s))、補助バッファ・flags は
//               線形にチャンク化する。pc.*Idx は先頭チャンクの bindless
//               index。未定義時は従来どおり単一バッファで、アクセス式も
//               同一になる。チャンク選択は全てこのファイル内に閉じる
//               (周期 halo コピーの lbmCopyDistRaw もここ)。
//   Collider  : LBM_COLLIDERS (lbm_step.comp がセルごとの壁速度を読む。
//               flags 再構築は lbm_collider.comp、Emitter 注入は
//               lbm_emit.comp + LBM_EMIT_SHAPE。どちらも未使用時は
//               dispatch 自体が無く、step の結果・速度は変わらない)
//
// 分布関数は 1 本の SSBO に SoA 配置 (方向ごとに連続)。巨視量 (rho, u) は
// 常駐させず、出力時に lbm_macroscopic.comp で再計算する。これにより
// D3Q19 + AA + FP16 で 19*2 + 1 (flags) = 39 bytes/cell になる
// (FluidX3D 公称 55 B/cell は rho/u 常駐 16B を含む)。
//
// 内部バッファは担当セル (nx,ny,nz) の全周に halo 層 (厚さ pc.halo =
// 格子の最大速度成分) を持つ。担当セル (x,y,z) の内部座標は
// (x+halo, y+halo, z+halo)、全体座標は (originX+x, ...)。

#include "lbm/lbm_lattice.glsl"

// workgroup サイズ (既定 256。Phase 1 ベンチの LBM_WORKGROUP でのみ変更。
// lbm_reduce.comp は shared 配列の都合で 256 固定のまま)
#ifndef LBM_WORKGROUP
#define LBM_WORKGROUP 256
#endif

#if defined(LBM_STORAGE_FP16) && defined(LBM_FP16_NATIVE)
#extension GL_EXT_shader_16bit_storage : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : enable
layout(set = 0, binding = 0) buffer StorageBuffers { uint16_t data[]; } buffers[];
#else
layout(set = 0, binding = 0) buffer StorageBuffers { uint data[]; } buffers[];
#endif

// LBMSimPC (252 bytes、src/engine/lbm/LBMSimPC.h と同一レイアウト)
layout(push_constant) uniform PC {
    uint distIdxA;    // 0
    uint distIdxB;    // 4
    uint flagsIdx;    // 8
    uint macroIdx;    // 12
    uint nx;          // 16
    uint ny;          // 20
    uint nz;          // 24
    uint totalCells;  // 28
    uint ix;          // 32
    uint iy;          // 36
    uint iz;          // 40
    uint parity;      // 44
    int originX;      // 48
    int originY;      // 52
    int originZ;      // 56
    uint halo;        // 60
    uint modeFlags;   // 64
    float tau;        // 68
    float lesCs;      // 72
    uint faceTypes;   // 76
    float forceX;     // 80
    float forceY;     // 84
    float forceZ;     // 88
    float solidVelX;  // 92
    float solidVelY;  // 96
    float solidVelZ;  // 100
    uint auxIdx;      // 104
    uint brickSize;   // 108
    vec4 faceParam[6]; // 112..207
    uint srcIx;       // 208
    uint srcIy;       // 212
    uint srcIz;       // 216
    int srcOriginX;   // 220
    int srcOriginY;   // 224
    int srcOriginZ;   // 228
    uint globalNx;    // 232
    uint globalNy;    // 236
    uint globalNz;    // 240
    uint wallVelIdx;  // 244 セルごとの壁速度 (Collider 用、格子単位 vec3)
    uint colliderIdx; // 248 ColliderPrimitive 配列 (Collider 用)
} pc;

// セル種別 (LBMCellFlag と一致)
#define LBM_FLUID 0u
#define LBM_SOLID 1u
#define LBM_INACTIVE 2u
#define LBM_GHOST_WALL 3u
#define LBM_GHOST_ZOUHE_VEL 4u
#define LBM_GHOST_ZOUHE_DEN 5u
// flags 上位ビット: 全近傍が流体セルである「内部セル」印 (周期境界の
// 外の近傍は巻き戻し先で判定する)。ホストが flags 構築時に付け、
// Collider 有効時は lbm_collider.comp が付け直す。lbm_step.comp は
// この印があるセルで近傍 flag 読み・周期 wrap・座標変換を省略し、
// 添字オフセットだけで streaming する。周期端セルの halo 層への
// 読み書きは lbm_periodic_halo.comp が反対側端セルとつなぐ。
// セル種別の判定は下位 6bit で行う (lbmFlag がマスクする)。
#define LBM_FLAG_TYPE_MASK 0x3fu
#define LBM_FLAG_FAST 0x80u
// 「壁面のみ slow」印: 流体セルで、全近傍のうち流体でないものが
// 非周期面の外 (壁/Zou-He ghost/角) だけであるセル。固体・非活性・
// 周期巻き戻し先の固体に接するセルには付かない。LBM_BENCH_WALL_LEAN
// 時のみホストが付け、lbm_step.comp が近傍 flag 読みなしで反射方向を
// 位置から決めるために使う。Collider pass は印を付け直さないため、
// 再構築範囲内では印が消えて通常 slow path に戻る (結果は同じ)。
#define LBM_FLAG_WALL_ONLY 0x40u

uint lbmInternalCells() { return pc.ix * pc.iy * pc.iz; }

// 2D 格子では z 方向 halo を持たない (iz=1)。多速度 2D 格子で確保量が
// z 方向にも膨らむのを防ぐ。
ivec3 lbmHaloVec() {
    return ivec3(int(pc.halo), int(pc.halo), (LBM_DIM == 3) ? int(pc.halo) : 0);
}

// 担当セル座標 (halo 位置を含む) から内部添字へ
uint lbmInternalIndex(ivec3 c) {
    ivec3 i = c + lbmHaloVec();
    return uint(i.x) + pc.ix * (uint(i.y) + pc.iy * uint(i.z));
}

// 周期軸の巻き戻し (全体座標)。domain decomposition 時は halo exchange が
// 周期接続を担うため巻き戻さない (halo セルがそのまま接続先になる)。
ivec3 lbmWrapGlobal(ivec3 g) {
    if ((pc.modeFlags & 2u) != 0u) return g; // decomposition 有効
    ivec3 n = ivec3(int(pc.globalNx), int(pc.globalNy), int(pc.globalNz));
    // 対象座標はドメイン外へ最大でも LBM_MAX_SPEED しか出ないため、
    // 剰余演算ではなく条件付き加減算 1 回で巻き戻せる (ドメインが
    // 最大速度以下の極小ケースだけ剰余にフォールバック。剰余の
    // 被除数は g + LBM_MAX_SPEED*n >= 0 で、GLSL で未定義の負の %
    // にはならない。全 LBM シェーダーの % は被除数が非負であること)
    if ((pc.modeFlags & (1u << 8)) != 0u)
        g.x = (n.x > LBM_MAX_SPEED) ? (g.x < 0 ? g.x + n.x : (g.x >= n.x ? g.x - n.x : g.x))
                                    : (g.x + LBM_MAX_SPEED * n.x) % n.x;
    if ((pc.modeFlags & (1u << 9)) != 0u)
        g.y = (n.y > LBM_MAX_SPEED) ? (g.y < 0 ? g.y + n.y : (g.y >= n.y ? g.y - n.y : g.y))
                                    : (g.y + LBM_MAX_SPEED * n.y) % n.y;
    if ((pc.modeFlags & (1u << 10)) != 0u)
        g.z = (n.z > LBM_MAX_SPEED) ? (g.z < 0 ? g.z + n.z : (g.z >= n.z ? g.z - n.z : g.z))
                                    : (g.z + LBM_MAX_SPEED * n.z) % n.z;
    return g;
}

// ── バッファアクセス (格納形式を吸収する) ───────────────────────────────────
// 補助バッファ (macro / brick / 力) は uint32 ワード単位で読み書きする。
// LBM_SPLIT_BUFFERS 時はワード添字の上位ビットでチャンクを選ぶ
// (チャンクあたりワード数 = 2^(LBM_CHUNK_BYTES_LOG2-2))。
uint lbmBufReadU32(uint bufIdx, uint wordIdx) {
#ifdef LBM_SPLIT_BUFFERS
    uint buf = bufIdx + (wordIdx >> (LBM_CHUNK_BYTES_LOG2 - 2));
    uint off = wordIdx & ((1u << (LBM_CHUNK_BYTES_LOG2 - 2)) - 1u);
#else
    uint buf = bufIdx;
    uint off = wordIdx;
#endif
#if defined(LBM_STORAGE_FP16) && defined(LBM_FP16_NATIVE)
    return uint(buffers[buf].data[off * 2u]) |
           (uint(buffers[buf].data[off * 2u + 1u]) << 16u);
#else
    return buffers[buf].data[off];
#endif
}
void lbmBufWriteU32(uint bufIdx, uint wordIdx, uint v) {
#ifdef LBM_SPLIT_BUFFERS
    uint buf = bufIdx + (wordIdx >> (LBM_CHUNK_BYTES_LOG2 - 2));
    uint off = wordIdx & ((1u << (LBM_CHUNK_BYTES_LOG2 - 2)) - 1u);
#else
    uint buf = bufIdx;
    uint off = wordIdx;
#endif
#if defined(LBM_STORAGE_FP16) && defined(LBM_FP16_NATIVE)
    buffers[buf].data[off * 2u]      = uint16_t(v & 0xffffu);
    buffers[buf].data[off * 2u + 1u] = uint16_t(v >> 16u);
#else
    buffers[buf].data[off] = v;
#endif
}
float lbmBufReadF32(uint bufIdx, uint wordIdx) {
    return uintBitsToFloat(lbmBufReadU32(bufIdx, wordIdx));
}
void lbmBufWriteF32(uint bufIdx, uint wordIdx, float v) {
    lbmBufWriteU32(bufIdx, wordIdx, floatBitsToUint(v));
}

uint lbmFlagFrom(uint bufIdx, uint internalIdx) {
#ifdef LBM_SPLIT_BUFFERS
    uint buf = bufIdx + (internalIdx >> LBM_CHUNK_BYTES_LOG2);
    uint within = internalIdx & ((1u << LBM_CHUNK_BYTES_LOG2) - 1u);
#else
    uint buf = bufIdx;
    uint within = internalIdx;
#endif
#if defined(LBM_STORAGE_FP16) && defined(LBM_FP16_NATIVE)
    uint word = uint(buffers[buf].data[within >> 1]);
    return (word >> ((internalIdx & 1u) * 8u)) & 0xffu;
#else
    uint word = buffers[buf].data[within >> 2];
    return (word >> ((internalIdx & 3u) * 8u)) & 0xffu;
#endif
}
// flags の格納ワード単位書き込み (lbm_collider.comp 用)。wordIdx は
// FP16 native で 2 セル、その他で 4 セル単位。packed の下位バイトが
// 先頭セルの flag。
void lbmWriteFlagWord(uint bufIdx, uint wordIdx, uint packed) {
#if defined(LBM_STORAGE_FP16) && defined(LBM_FP16_NATIVE)
    uint byteIdx = wordIdx << 1;
#else
    uint byteIdx = wordIdx << 2;
#endif
#ifdef LBM_SPLIT_BUFFERS
    uint buf = bufIdx + (byteIdx >> LBM_CHUNK_BYTES_LOG2);
    uint within = byteIdx & ((1u << LBM_CHUNK_BYTES_LOG2) - 1u);
#else
    uint buf = bufIdx;
    uint within = byteIdx;
#endif
#if defined(LBM_STORAGE_FP16) && defined(LBM_FP16_NATIVE)
    buffers[buf].data[within >> 1] = uint16_t(packed & 0xffffu);
#else
    buffers[buf].data[within >> 2] = packed;
#endif
}
// flags の 1 バイト atomic 差し替え (lbm_collider.comp の AABB 経路用。
// FP16 native では使われないため、そちらは通常の読み書きで代用する)。
void lbmAtomicWriteFlagByte(uint bufIdx, uint internalIdx, uint byteVal) {
#ifdef LBM_SPLIT_BUFFERS
    uint buf = bufIdx + (internalIdx >> LBM_CHUNK_BYTES_LOG2);
    uint within = internalIdx & ((1u << LBM_CHUNK_BYTES_LOG2) - 1u);
#else
    uint buf = bufIdx;
    uint within = internalIdx;
#endif
#if defined(LBM_STORAGE_FP16) && defined(LBM_FP16_NATIVE)
    uint word = uint(buffers[buf].data[within >> 1]);
    uint shift = (internalIdx & 1u) * 8u;
    word = (word & ~(0xffu << shift)) | ((byteVal & 0xffu) << shift);
    buffers[buf].data[within >> 1] = uint16_t(word & 0xffffu);
#else
    uint shift = (internalIdx & 3u) * 8u;
    atomicAnd(buffers[buf].data[within >> 2], ~(0xffu << shift));
    atomicOr(buffers[buf].data[within >> 2], (byteVal & 0xffu) << shift);
#endif
}
uint lbmFlag(uint internalIdx) { return lbmFlagFrom(pc.flagsIdx, internalIdx) & LBM_FLAG_TYPE_MASK; }
uint lbmFlagRaw(uint internalIdx) { return lbmFlagFrom(pc.flagsIdx, internalIdx); }

// セルごとの壁速度 (格子単位)。lbm_collider.comp が内部セルごとに書く。
vec3 lbmWallVel(uint internalIdx) {
    uint base = internalIdx * 3u;
    return vec3(lbmBufReadF32(pc.wallVelIdx, base + 0u),
                lbmBufReadF32(pc.wallVelIdx, base + 1u),
                lbmBufReadF32(pc.wallVelIdx, base + 2u));
}
void lbmWriteWallVel(uint internalIdx, vec3 v) {
    uint base = internalIdx * 3u;
    lbmBufWriteF32(pc.wallVelIdx, base + 0u, v.x);
    lbmBufWriteF32(pc.wallVelIdx, base + 1u, v.y);
    lbmBufWriteF32(pc.wallVelIdx, base + 2u, v.z);
}

// 分布関数の読み書き。FP16 は偏差形 f_i - w_i で格納する。
// アドレス計算: 非分割時は plane * internalCells + internalIdx。
// LBM_SPLIT_BUFFERS 時は plane ごとにチャンク化し、
// buffers[base + plane * nChunks + (internalIdx >> s)] の
// internalIdx & (2^s - 1) を指す (s = チャンクあたり要素数の log2、
// nChunks = ceil(internalCells / 2^s))。plane offset の uint32 溢れが
// 消えるため、タイル内部セル数の (2^32-1)/Q 上限を外せる。
//
// LBM_SPARSE_BLOCKS 時は internalIdx を行テーブル経由で圧縮添字へ
// 変換し、plane stride は圧縮セル数 pc.srcIz になる (引数
// internalCells は使わない)。戻り値 false は非活性ブロックで、
// 呼び出し側は読みを静止平衡 w_i、書きを省略として扱う。
// 内部 x 寸法 pc.ix はブロック一辺 bs = 2^pc.srcOriginX の倍数へ
// パディングされているため、internalIdx = bs * k + lx (lx < bs) と
// 分解でき、k が (ブロック x 添字, y, z) を一意に決める。行テーブル
// table[k] は圧縮添字から lx を引いた値 (非活性は 0xffffffff) を持ち、
// 圧縮添字 = table[k] + lx で除算なしに求まる。
bool lbmDistAddr(uint bufIdx, int dir, uint internalIdx, uint internalCells,
                 out uint buf, out uint off) {
#if defined(LBM_STORAGE_FP16) && !defined(LBM_FP16_NATIVE)
    uint plane = uint(dir >> 1); // 方向ペア詰め
#else
    uint plane = uint(dir);
#endif
    uint cellIdx = internalIdx;
    uint planeCells = internalCells;
#ifdef LBM_SPARSE_BLOCKS
    {
        const uint bsLog2 = uint(pc.srcOriginX);
        uint entry = lbmBufReadU32(pc.srcIy, internalIdx >> bsLog2);
        if (entry == 0xffffffffu) { buf = bufIdx; off = 0u; return false; }
        cellIdx = entry + (internalIdx & ((1u << bsLog2) - 1u));
        planeCells = pc.srcIz;
    }
#endif
#ifdef LBM_SPLIT_BUFFERS
#if defined(LBM_STORAGE_FP16) && defined(LBM_FP16_NATIVE)
    const uint s = uint(LBM_CHUNK_BYTES_LOG2 - 1); // 要素 2 bytes
#else
    const uint s = uint(LBM_CHUNK_BYTES_LOG2 - 2); // 要素 4 bytes
#endif
    uint mask = (1u << s) - 1u;
    uint nChunks = (planeCells >> s) + ((planeCells & mask) != 0u ? 1u : 0u);
    buf = bufIdx + plane * nChunks + (cellIdx >> s);
    off = cellIdx & mask;
#else
    buf = bufIdx;
    off = plane * planeCells + cellIdx;
#endif
    return true;
}
float lbmReadDistCells(uint bufIdx, int dir, uint internalIdx, uint internalCells) {
    uint buf, off;
    // 非活性ブロック (疎確保) は静止平衡 w_i を暗黙値とする。密格子では
    // init が固体・ghost スロットを w_i で埋め、流体に接しないスロットは
    // その後も読まれないため、結果は密格子と一致する
    if (!lbmDistAddr(bufIdx, dir, internalIdx, internalCells, buf, off))
        return LBM_W[dir];
#if defined(LBM_BENCH_NO_FP16_CONVERT) && defined(LBM_STORAGE_FP16)
    // Phase 1 ベンチ専用: half 変換を省き、格納ビット列をそのまま数値化する。
    // メモリアクセス量・粒度は同じで、変換命令のコストだけを分離する。
    // 物理結果は正しくない。
#if defined(LBM_FP16_NATIVE)
    return float(buffers[buf].data[off]) * 1e-5;
#else
    return float(buffers[buf].data[off] & 0xffffu) * 1e-5;
#endif
#elif defined(LBM_STORAGE_FP16) && defined(LBM_FP16_NATIVE)
    uint h = uint(buffers[buf].data[off]);
    return unpackHalf2x16(h).x + LBM_W[dir];
#elif defined(LBM_STORAGE_FP16)
    // 方向ペア詰め: plane = dir/2、half = dir%2
    uint word = buffers[buf].data[off];
    vec2 halves = unpackHalf2x16(word);
    return ((dir & 1) == 0 ? halves.x : halves.y) + LBM_W[dir];
#else
    return uintBitsToFloat(buffers[buf].data[off]);
#endif
}
void lbmWriteDistCells(uint bufIdx, int dir, uint internalIdx, float v, uint internalCells) {
    uint buf, off;
    if (!lbmDistAddr(bufIdx, dir, internalIdx, internalCells, buf, off))
        return; // 非活性ブロックへの書きは省略 (読み側は w_i を返す)
#if defined(LBM_BENCH_NO_FP16_CONVERT) && defined(LBM_STORAGE_FP16)
    // Phase 1 ベンチ専用 (読み側の注記参照)。atomic 半ワード更新も含めて
    // 変換・競合回避のコストを分離するため、packed 経路でも素の書き込みにする。
#if defined(LBM_FP16_NATIVE)
    buffers[buf].data[off] = uint16_t(v * 1e5);
#else
    buffers[buf].data[off] = uint(v * 1e5);
#endif
#elif defined(LBM_STORAGE_FP16) && defined(LBM_FP16_NATIVE)
    uint h = packHalf2x16(vec2(v - LBM_W[dir], 0.0)) & 0xffffu;
    buffers[buf].data[off] = uint16_t(h);
#elif defined(LBM_STORAGE_FP16)
    // もう一方の half を壊さないよう atomic で半ワードだけ差し替える。
    // AA 奇相では同じワードの 2 half を別スレッドが書くため必須。
    uint h = packHalf2x16(vec2(v - LBM_W[dir], 0.0)) & 0xffffu;
    if ((dir & 1) == 0) {
        atomicAnd(buffers[buf].data[off], 0xffff0000u);
        atomicOr(buffers[buf].data[off], h);
    } else {
        atomicAnd(buffers[buf].data[off], 0x0000ffffu);
        atomicOr(buffers[buf].data[off], h << 16u);
    }
#else
    buffers[buf].data[off] = floatBitsToUint(v);
#endif
}

float lbmReadDist(uint bufIdx, int dir, uint internalIdx) {
    return lbmReadDistCells(bufIdx, dir, internalIdx, lbmInternalCells());
}
void lbmWriteDist(uint bufIdx, int dir, uint internalIdx, float v) {
    lbmWriteDistCells(bufIdx, dir, internalIdx, v, lbmInternalCells());
}
// 分布関数の格納ビット列のままのコピー (lbm_periodic_halo.comp 用)。
// FP16 の偏差形変換を挟まないため結果はビット一致する。アドレス計算は
// lbmDistAddr 経由なので分割バッファ時もチャンク選択が効き、非分割時は
// 従来の plane * internalCells + internalIdx と同一式になる。
void lbmCopyDistRaw(uint bufIdx, int dir, uint srcIdx, uint dstIdx) {
    uint icells = lbmInternalCells();
    uint srcBuf, srcOff, dstBuf, dstOff;
    bool srcActive = lbmDistAddr(bufIdx, dir, srcIdx, icells, srcBuf, srcOff);
    bool dstActive = lbmDistAddr(bufIdx, dir, dstIdx, icells, dstBuf, dstOff);
    if (!dstActive) return; // 非活性ブロックへのコピーは省略
    if (!srcActive) {       // 暗黙値 w_i を書く (通常は到達しない)
        lbmWriteDist(bufIdx, dir, dstIdx, LBM_W[dir]);
        return;
    }
#if defined(LBM_STORAGE_FP16) && !defined(LBM_FP16_NATIVE)
    // 方向ペア詰め: 自分の half だけ atomic で差し替える
    uint srcWord = buffers[srcBuf].data[srcOff];
    uint h = (dir & 1) == 0 ? (srcWord & 0xffffu) : (srcWord >> 16u);
    if ((dir & 1) == 0) {
        atomicAnd(buffers[dstBuf].data[dstOff], 0xffff0000u);
        atomicOr(buffers[dstBuf].data[dstOff], h);
    } else {
        atomicAnd(buffers[dstBuf].data[dstOff], 0x0000ffffu);
        atomicOr(buffers[dstBuf].data[dstOff], h << 16u);
    }
#else
    buffers[dstBuf].data[dstOff] = buffers[srcBuf].data[srcOff];
#endif
}

// dispatch 添字 (2D dispatch で 65535 グループ上限を回避する)
uint lbmGid() {
    return gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * (gl_NumWorkGroups.x * uint(LBM_WORKGROUP));
}
// gid から担当セル座標 (sparse 時は brick リスト経由)
ivec3 lbmCellCoord(uint gid) {
#ifdef LBM_SPARSE
    uint bs = pc.brickSize;
    uint brickCells = (LBM_DIM == 2) ? bs * bs : bs * bs * bs;
    uint brick = gid / brickCells;
    uint local = gid % brickCells;
    ivec3 origin = ivec3(int(lbmBufReadU32(pc.auxIdx, brick * 3u + 0u)),
                         int(lbmBufReadU32(pc.auxIdx, brick * 3u + 1u)),
                         int(lbmBufReadU32(pc.auxIdx, brick * 3u + 2u)));
    uint lx = local % bs;
    uint t = local / bs;
    return origin + ivec3(int(lx), int(t % bs),
                          (LBM_DIM == 2) ? 0 : int(t / bs));
#else
    uint x = gid % pc.nx;
    uint t = gid / pc.nx;
    return ivec3(int(x), int(t % pc.ny), int(t / pc.ny));
#endif
}
bool lbmCellInDomain(ivec3 cell) {
    return cell.x >= 0 && cell.y >= 0 && cell.z >= 0 &&
           cell.x < int(pc.nx) && cell.y < int(pc.ny) && cell.z < int(pc.nz);
}
// 担当セル座標 → 全体座標
ivec3 lbmGlobalCoord(ivec3 cell) {
    return ivec3(pc.originX, pc.originY, pc.originZ) + cell;
}
// 全体座標 → 全体線形添字 (macro / 力スクラッチ用)
uint lbmGlobalIndex(ivec3 g) {
    return uint(g.x) + pc.globalNx * (uint(g.y) + pc.globalNy * uint(g.z));
}

// 現在の相における人口アクセサ (AA 奇相では g_i(x) は近傍 x-e_i の
// opp(i) スロットにある)。cell は担当セル座標。
float lbmGetPop(ivec3 cell, int i) {
#if defined(LBM_STREAMING_AA)
    if (pc.parity == 1u) {
        ivec3 srcGlobal = lbmWrapGlobal(lbmGlobalCoord(cell) - LBM_E[i]);
        ivec3 src = srcGlobal - ivec3(pc.originX, pc.originY, pc.originZ);
        uint srcIdx = lbmInternalIndex(src);
#ifdef LBM_IMPLICIT_WALLS
        // 内部セルが周期面の向こうの固体から反射を受けるときは、fast path
        // が使う halo 側のスロットに値がある (巻き戻し先の固体セルではない)
        ivec3 raw = lbmGlobalCoord(cell) - LBM_E[i];
        if (raw != srcGlobal && lbmFlag(srcIdx) != LBM_FLUID &&
            (lbmFlagRaw(lbmInternalIndex(cell)) & LBM_FLAG_FAST) != 0u)
            srcIdx = lbmInternalIndex(raw - ivec3(pc.originX, pc.originY, pc.originZ));
#endif
        return lbmReadDist(pc.distIdxA, LBM_OPP[i], srcIdx);
    }
#endif
    return lbmReadDist(pc.distIdxA, i, lbmInternalIndex(cell));
}
void lbmSetPop(ivec3 cell, int i, float v) {
#if defined(LBM_STREAMING_AA)
    if (pc.parity == 1u) {
        ivec3 srcGlobal = lbmWrapGlobal(lbmGlobalCoord(cell) - LBM_E[i]);
        ivec3 src = srcGlobal - ivec3(pc.originX, pc.originY, pc.originZ);
        lbmWriteDist(pc.distIdxA, LBM_OPP[i], lbmInternalIndex(src), v);
        return;
    }
#endif
    lbmWriteDist(pc.distIdxA, i, lbmInternalIndex(cell), v);
}

// 平衡分布 (2 次 Hermite 展開。一般の cs^2 に対応)
float lbmEquilibrium(int i, float rho, vec3 u) {
    float eu = dot(vec3(LBM_E[i]), u);
    float u2 = dot(u, u);
    const float invCs2 = 1.0 / LBM_CS2;
    return LBM_W[i] * rho *
           (1.0 - 0.5 * invCs2 * u2 + eu * invCs2 * (1.0 + 0.5 * invCs2 * eu));
}

// ── 出口反射抑制 sponge 層 (Phase 3 項目1、既定 off) ───────────────────────
// LBM_SPONGE 有効時のみ step カーネルが衝突後・streaming 前に呼ぶ。
// 面から width セル以内のセルで衝突後人口を参照平衡分布へ
//   fs_i <- (1 - sigma) fs_i + sigma f_i^eq(rho_ref, u_ref)
// と緩和する。sigma = strength * s^2、s = (width - dist) / width
// (dist = 面からの距離、面セルで 0) の二次プロファイル。
// rho_ref / u_ref は面の density / velocity (pc.faceParam[face])。
// Zou-He 密度出口では法線成分を局所速度のままにして流出運動量を
// 塞がない。別 pass で行うと AA 奇相のスロット所有と競合するため、
// スレッドが所有する衝突後人口に対してここで適用する (AA/AB で同一)。
// 小格子実測 (D2Q9 256x16、右向き音響パルス、反射波の密度変動 RMS):
// 幅 48・強さ 0.05 で RMS が sponge なしの約 1/3、最大偏差は約 1/5。
// 強すぎる緩和 (0.2 以上) は流出を塞いで反射を悪化させる。
#ifdef LBM_SPONGE
#ifndef LBM_SPONGE_FACE0_WIDTH
#define LBM_SPONGE_FACE0_WIDTH 0
#define LBM_SPONGE_FACE0_STRENGTH 0.0
#endif
#ifndef LBM_SPONGE_FACE1_WIDTH
#define LBM_SPONGE_FACE1_WIDTH 0
#define LBM_SPONGE_FACE1_STRENGTH 0.0
#endif
#ifndef LBM_SPONGE_FACE2_WIDTH
#define LBM_SPONGE_FACE2_WIDTH 0
#define LBM_SPONGE_FACE2_STRENGTH 0.0
#endif
#ifndef LBM_SPONGE_FACE3_WIDTH
#define LBM_SPONGE_FACE3_WIDTH 0
#define LBM_SPONGE_FACE3_STRENGTH 0.0
#endif
#ifndef LBM_SPONGE_FACE4_WIDTH
#define LBM_SPONGE_FACE4_WIDTH 0
#define LBM_SPONGE_FACE4_STRENGTH 0.0
#endif
#ifndef LBM_SPONGE_FACE5_WIDTH
#define LBM_SPONGE_FACE5_WIDTH 0
#define LBM_SPONGE_FACE5_STRENGTH 0.0
#endif
void lbmSpongeDamp(ivec3 global, float f[LBM_Q], inout float fs[LBM_Q]) {
    const int widths[6] = int[6](LBM_SPONGE_FACE0_WIDTH, LBM_SPONGE_FACE1_WIDTH,
                                 LBM_SPONGE_FACE2_WIDTH, LBM_SPONGE_FACE3_WIDTH,
                                 LBM_SPONGE_FACE4_WIDTH, LBM_SPONGE_FACE5_WIDTH);
    const float strengths[6] = float[6](
        float(LBM_SPONGE_FACE0_STRENGTH), float(LBM_SPONGE_FACE1_STRENGTH),
        float(LBM_SPONGE_FACE2_STRENGTH), float(LBM_SPONGE_FACE3_STRENGTH),
        float(LBM_SPONGE_FACE4_STRENGTH), float(LBM_SPONGE_FACE5_STRENGTH));
    ivec3 globalN = ivec3(int(pc.globalNx), int(pc.globalNy), int(pc.globalNz));
    float rho = 0.0;
    vec3 m = vec3(0.0);
    for (int i = 0; i < LBM_Q; ++i) {
        rho += f[i];
        m += vec3(LBM_E[i]) * f[i];
    }
    if (rho <= 0.0) return;
    vec3 force = vec3(pc.forceX, pc.forceY, pc.forceZ);
    vec3 u = (m + 0.5 * force) / rho;
    for (int face = 0; face < 6; ++face) {
        int width = widths[face];
        if (width <= 0) continue;
        int axis = face / 2;
        int coord = (axis == 0) ? global.x : (axis == 1) ? global.y : global.z;
        int extent = (axis == 0) ? globalN.x : (axis == 1) ? globalN.y : globalN.z;
        float dist = (face % 2 == 0) ? float(coord) : float(extent - 1 - coord);
        float s = clamp((float(width) - dist) / float(width), 0.0, 1.0);
        float sigma = strengths[face] * s * s;
        if (sigma <= 0.0) continue;
        vec3 uRef = pc.faceParam[face].xyz;
        uint faceType = (pc.faceTypes >> (uint(face) * 3u)) & 7u;
        if (faceType == 2u) { // Zou-He 密度出口: 法線成分は局所速度を保つ
            if (axis == 0) uRef.x = u.x;
            else if (axis == 1) uRef.y = u.y;
            else uRef.z = u.z;
        }
        float rhoRef = pc.faceParam[face].w;
        for (int i = 0; i < LBM_Q; ++i)
            fs[i] = mix(fs[i], lbmEquilibrium(i, rhoRef, uRef), sigma);
    }
}
#endif // LBM_SPONGE

// ── 衝突演算子 ──────────────────────────────────────────────────────────────
// f: 衝突前人口、fs: 衝突後人口。戻り値は密度 rho。
// nu = cs^2 (tau - 1/2)。Guo forcing の速度定義 u = (sum e_i f_i + F/2)/rho。
float lbmCollide(in float f[LBM_Q], out float fs[LBM_Q]) {
#ifdef LBM_BENCH_NO_COLLIDE
    // Phase 1 ベンチ専用: 衝突演算を省き streaming (読み書き) だけにする。
    for (int i = 0; i < LBM_Q; ++i) fs[i] = f[i];
    return 1.0;
#endif
    float rho = 0.0;
    vec3 m = vec3(0.0);
    for (int i = 0; i < LBM_Q; ++i) {
        rho += f[i];
        m += vec3(LBM_E[i]) * f[i];
    }
    vec3 force = vec3(pc.forceX, pc.forceY, pc.forceZ);
    vec3 u = (m + 0.5 * force) / rho;
    float u2 = dot(u, u);

    float feq[LBM_Q];
    {
        const float invCs2 = 1.0 / LBM_CS2;
        const float base = 1.0 - 0.5 * invCs2 * u2;
        for (int i = 0; i < LBM_Q; ++i) {
            float eu = dot(vec3(LBM_E[i]), u);
            feq[i] = LBM_W[i] * rho * (base + eu * invCs2 * (1.0 + 0.5 * invCs2 * eu));
        }
    }

    // 非平衡応力 Pi = sum e_i e_i (f_i - feq_i) (regularized / RR / LES 用)
    float pixx = 0.0, pixy = 0.0, pixz = 0.0, piyy = 0.0, piyz = 0.0, pizz = 0.0;
#if defined(LBM_COLLISION_REGULARIZED) || defined(LBM_COLLISION_RECURSIVE_REGULARIZED) || defined(LBM_LES)
    for (int i = 0; i < LBM_Q; ++i) {
        float d = f[i] - feq[i];
        vec3 e = vec3(LBM_E[i]);
        pixx += e.x * e.x * d; pixy += e.x * e.y * d; pixz += e.x * e.z * d;
        piyy += e.y * e.y * d; piyz += e.y * e.z * d; pizz += e.z * e.z * d;
    }
#endif

    float tauEff = pc.tau;
#ifdef LBM_LES
    {
        // Smagorinsky: nu_t = (Cs*dx)^2 |S|、|S| を Pi から推定する。
        // tau_eff^2 - tau*tau_eff - Cs^2 sqrt(2 Pi:Pi) / (rho cs^4) = 0 の解。
        float q2 = pixx*pixx + piyy*piyy + pizz*pizz +
                   2.0 * (pixy*pixy + pixz*pixz + piyz*piyz);
        float cs4 = LBM_CS2 * LBM_CS2;
        tauEff = 0.5 * (pc.tau + sqrt(pc.tau * pc.tau +
                        2.0 * pc.lesCs * pc.lesCs * sqrt(2.0 * q2) / (rho * cs4)));
    }
#endif
    float omega = 1.0 / tauEff;

    // Guo forcing ソース項
    float src[LBM_Q];
    if (dot(force, force) == 0.0) {
        // 体積力なし (大半のケース) は Guo ソース項の計算自体を省略する。
        // 分岐は全スレッド一様なので GPU でも divergence にならない。
        for (int i = 0; i < LBM_Q; ++i) src[i] = 0.0;
    } else {
        const float invCs2 = 1.0 / LBM_CS2;
        const float uf = dot(u, force);
        for (int i = 0; i < LBM_Q; ++i) {
            vec3 e = vec3(LBM_E[i]);
            float eu = dot(e, u);
            float ef = dot(e, force);
            src[i] = LBM_W[i] * invCs2 * (ef - uf + eu * ef * invCs2);
        }
    }

#if defined(LBM_COLLISION_TRT)
    // TRT: 対向ペアの偶/奇成分に別々の緩和率。Lambda = 3/16。
    float tauMinus = 0.5 + (3.0 / 16.0) / (tauEff - 0.5);
    float omegaMinus = 1.0 / tauMinus;
    float cPlus = 1.0 - 0.5 * omega;
    float cMinus = 1.0 - 0.5 * omegaMinus;
    for (int i = 0; i < LBM_Q; ++i) {
        int o = LBM_OPP[i];
        float fPlus = 0.5 * (f[i] + f[o]);
        float fMinus = 0.5 * (f[i] - f[o]);
        float feqPlus = 0.5 * (feq[i] + feq[o]);
        float feqMinus = 0.5 * (feq[i] - feq[o]);
        float srcPlus = 0.5 * (src[i] + src[o]);
        float srcMinus = 0.5 * (src[i] - src[o]);
        fs[i] = f[i] - omega * (fPlus - feqPlus) - omegaMinus * (fMinus - feqMinus)
                + cPlus * srcPlus + cMinus * srcMinus;
    }
#elif defined(LBM_COLLISION_REGULARIZED) || defined(LBM_COLLISION_RECURSIVE_REGULARIZED)
    // regularized: 非平衡部を 2 次 Hermite 射影で再構成し高次モーメントを消去。
    // 4 次等方性のある格子でのみ正しい (ホスト側で組み合わせを検証する)。
    // recursive regularized (RR, Malaspinas 2015): 3 次 Hermite 係数を
    // 再帰関係 a3_abc = u_a Pi_bc + u_b Pi_ca + u_c Pi_ab で与えて加える。
    // regularized が消す 3 次非平衡モーメントを Chapman-Enskog の形で
    // 復元するため、ガリレイ不変性の誤差と高 Re での不安定化が減る。
    // H3:a3 の縮約は eu = e.u、ePie = e_a e_b Pi_ab、s = Pi.u として
    //   H3:a3 = 3 eu ePie - 3 cs^2 (eu tr(Pi) + 2 e.s)
    // (H3_abc = e_a e_b e_c - cs^2 (e_a d_bc + e_b d_ca + e_c d_ab))。
    // 質量・運動量・応力モーメントは 4 次等方性のもとで regularized と
    // 同じく厳密に保たれる。3 次モーメント自体の厳密再現には 6 次等方性が
    // 要るため、D2Q9/D3Q19 等では aliasing を含む近似である。
    float c = 1.0 - 0.5 * omega;
    float trace = pixx + piyy + pizz;
#ifdef LBM_COLLISION_RECURSIVE_REGULARIZED
    vec3 sVec = vec3(pixx * u.x + pixy * u.y + pixz * u.z,
                     pixy * u.x + piyy * u.y + piyz * u.z,
                     pixz * u.x + piyz * u.y + pizz * u.z);
#endif
    for (int i = 0; i < LBM_Q; ++i) {
        vec3 e = vec3(LBM_E[i]);
        float ePie = e.x*e.x*pixx + e.y*e.y*piyy + e.z*e.z*pizz +
                     2.0 * (e.x*e.y*pixy + e.x*e.z*pixz + e.y*e.z*piyz);
        float contracted = ePie - LBM_CS2 * trace;
        // Guo 半力補正による非平衡部 1 次モーメント -F/2 の Hermite 項
        float fneqReg = LBM_W[i] * (contracted / (2.0 * LBM_CS2 * LBM_CS2) -
                                    dot(e, force) / (2.0 * LBM_CS2));
#ifdef LBM_COLLISION_RECURSIVE_REGULARIZED
        float eu = dot(e, u);
        float h3a3 = 3.0 * eu * ePie -
                     3.0 * LBM_CS2 * (eu * trace + 2.0 * dot(e, sVec));
        fneqReg += LBM_W[i] * h3a3 / (6.0 * LBM_CS2 * LBM_CS2 * LBM_CS2);
#endif
        fs[i] = feq[i] + (1.0 - omega) * fneqReg + c * src[i];
    }
#else // BGK
    float c = 1.0 - 0.5 * omega;
    for (int i = 0; i < LBM_Q; ++i) fs[i] = f[i] - omega * (f[i] - feq[i]) + c * src[i];
#endif
    return rho;
}

#endif // LBM_COMMON_GLSL
