#ifndef FORCE_COMMON_GLSL
#define FORCE_COMMON_GLSL

// Force システム (issue #30) 共通定義。
// buffers[] / readUint / readFloat は common.glsl (または mpm_common.glsl /
// pyro_common.glsl) が既に宣言している前提で、ここでは再宣言しない。
// 各ドメインの predict.comp 等は本ファイルより先に該当の *_common.glsl を
// #include すること。

// 温度・密度場を持つシェーダー (pyro_forces.comp) が main() で設定する。BuoyancyForce が参照する。
bool  forceHasThermal  = false;
float forceTemperature = 0.0;
float forceDensity     = 0.0;
float forceActivity    = 1.0; // 煙・炎のある度合い (SmokeTurbulenceForce が参照)
uint  forceNoiseBuf    = 0u;  // curl noise (NN^3 の vec4) の bindless index。0 なら無し

// ForceGPU (32 bytes = 8 words, src/core/Force.h と同一レイアウト) の読み取り
// マクロ。base = fi * 8u (fi = 配列内インデックス)。
// word0 の下位16bit=type、上位16bit=affectMask (ビット演算で分離)。[1-7]=data[0..6]
// (型番号は C++ 側 Force::type() から ForceShaderCompiler が数値リテラルとして
//  直接コード生成するため、ここに FORCE_TYPE_* のような named 定数は持たない)
#define FORCE_TYPE_AT(bufIdx, base)     (buffers[(bufIdx)].data[(base)] & 0xFFFFu)
#define FORCE_AFFECT_MASK(bufIdx, base) (buffers[(bufIdx)].data[(base)] >> 16u)

// data[] 内オフセット o (float単位) の値を読む汎用アクセサ
#define FORCE_DATA_FLOAT(bufIdx, base, o) uintBitsToFloat(buffers[(bufIdx)].data[(base) + 1u + (o)])
#define FORCE_DATA_UINT(bufIdx, base, o)  buffers[(bufIdx)].data[(base) + 1u + (o)]
#define FORCE_DATA_VEC3(bufIdx, base, o)  vec3(FORCE_DATA_FLOAT(bufIdx, base, o), \
                                                FORCE_DATA_FLOAT(bufIdx, base, (o) + 1u), \
                                                FORCE_DATA_FLOAT(bufIdx, base, (o) + 2u))

// ForceVar::DIR / HALF2 の展開
#define FORCE_DATA_DIR(bufIdx, base, o)   forceOctDecode(unpackSnorm2x16(FORCE_DATA_UINT(bufIdx, base, o)))
#define FORCE_DATA_HALF2(bufIdx, base, o) unpackHalf2x16(FORCE_DATA_UINT(bufIdx, base, o))
vec3 forceOctDecode(vec2 e) {
    vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = max(-n.z, 0.0);
    n.x += n.x >= 0.0 ? -t : t;
    n.y += n.y >= 0.0 ? -t : t;
    return normalize(n);
}

#endif // FORCE_COMMON_GLSL
