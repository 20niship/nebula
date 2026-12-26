#ifndef PYRO_FX_COMMON_GLSL
#define PYRO_FX_COMMON_GLSL

// PyroFx 用の共通定義。push constant は各シェーダが独自に持つ (PyroSimPC とは独立)。
layout(set = 0, binding = 0) buffer StorageBuffers { uint data[]; } buffers[];

#define readFloat(b, i)     uintBitsToFloat(buffers[(b)].data[(i)])
#define writeFloat(b, i, v) buffers[(b)].data[(i)] = floatBitsToUint(v)
#define readVec4(b, i) vec4(readFloat(b, (i)*4u), readFloat(b, (i)*4u+1u), readFloat(b, (i)*4u+2u), readFloat(b, (i)*4u+3u))
#define writeVec4(b, i, v) { uint _w = (i)*4u; writeFloat(b, _w, (v).x); writeFloat(b, _w+1u, (v).y); writeFloat(b, _w+2u, (v).z); writeFloat(b, _w+3u, (v).w); }

#define CELL(c, res) (uint((c).x) + (res).x * (uint((c).y) + (res).y * uint((c).z)))

float fxHash(vec3 p) {
    p = fract(p * 0.3183099 + vec3(0.71, 0.113, 0.419));
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}
float fxNoise(vec3 x) {
    vec3 i = floor(x), f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(fxHash(i), fxHash(i + vec3(1,0,0)), f.x), mix(fxHash(i + vec3(0,1,0)), fxHash(i + vec3(1,1,0)), f.x), f.y),
               mix(mix(fxHash(i + vec3(0,0,1)), fxHash(i + vec3(1,0,1)), f.x), mix(fxHash(i + vec3(0,1,1)), fxHash(i + vec3(1,1,1)), f.x), f.y), f.z);
}
float fxFbm(vec3 p) { return 0.57 * fxNoise(p) + 0.29 * fxNoise(p * 2.03 + 11.5) + 0.14 * fxNoise(p * 4.01 + 3.7); }

#endif
