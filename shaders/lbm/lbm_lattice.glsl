#ifndef LBM_LATTICE_GLSL
#define LBM_LATTICE_GLSL

// ── LBM 格子テーブル (shader macro で切替) ─────────────────────────────────
// ホスト側 src/engine/lbm/LBMLattice.h/.cpp と同一内容。defines:
//   LBM_LATTICE_D2Q5 / D2Q9 / D2Q13 / D2Q17 / D2Q21 /
//   LBM_LATTICE_D3Q7 / D3Q13 / D3Q15 / D3Q19 / D3Q27 / D3Q33 / D3Q39
// のいずれか 1 つを定義する (既定 D3Q19)。Q・方向・重み・対向方向は
// 全てコンパイル時定数で、ループは静的に展開できる。
// 出典は src/engine/lbm/LBMLattice.h のコメント参照。

#if defined(LBM_LATTICE_D2Q5)
#define LBM_Q 5
#define LBM_DIM 2
#define LBM_CS2 0.3333333333
#define LBM_MAX_SPEED 1
const ivec3 LBM_E[LBM_Q] = ivec3[LBM_Q](
    ivec3(0,0,0), ivec3(-1,0,0), ivec3(0,-1,0), ivec3(0,1,0), ivec3(1,0,0));
const int LBM_OPP[LBM_Q] = int[LBM_Q](0, 4, 3, 2, 1);
const float LBM_W[LBM_Q] = float[LBM_Q](
    0.3333333333, 0.1666666667, 0.1666666667, 0.1666666667, 0.1666666667);
#elif defined(LBM_LATTICE_D2Q9)
#define LBM_Q 9
#define LBM_DIM 2
#define LBM_CS2 0.3333333333
#define LBM_MAX_SPEED 1
const ivec3 LBM_E[LBM_Q] = ivec3[LBM_Q](
    ivec3(0,0,0), ivec3(-1,0,0), ivec3(0,-1,0), ivec3(0,1,0), ivec3(1,0,0), ivec3(-1,-1,0), ivec3(-1,1,0), ivec3(1,-1,0), ivec3(1,1,0));
const int LBM_OPP[LBM_Q] = int[LBM_Q](0, 4, 3, 2, 1, 8, 7, 6, 5);
const float LBM_W[LBM_Q] = float[LBM_Q](
    0.4444444444, 0.1111111111, 0.1111111111, 0.1111111111, 0.1111111111, 0.02777777778, 0.02777777778, 0.02777777778, 0.02777777778);
#elif defined(LBM_LATTICE_D2Q13)
#define LBM_Q 13
#define LBM_DIM 2
#define LBM_CS2 0.4000000000
#define LBM_MAX_SPEED 2
const ivec3 LBM_E[LBM_Q] = ivec3[LBM_Q](
    ivec3(0,0,0), ivec3(-1,0,0), ivec3(0,-1,0), ivec3(0,1,0), ivec3(1,0,0), ivec3(-1,-1,0), ivec3(-1,1,0), ivec3(1,-1,0), ivec3(1,1,0), ivec3(-2,0,0), ivec3(0,-2,0), ivec3(0,2,0), ivec3(2,0,0));
const int LBM_OPP[LBM_Q] = int[LBM_Q](0, 4, 3, 2, 1, 8, 7, 6, 5, 12, 11, 10, 9);
const float LBM_W[LBM_Q] = float[LBM_Q](
    0.4, 0.1066666667, 0.1066666667, 0.1066666667, 0.1066666667, 0.04, 0.04, 0.04, 0.04, 0.003333333333, 0.003333333333, 0.003333333333, 0.003333333333);
#elif defined(LBM_LATTICE_D2Q17)
#define LBM_Q 17
#define LBM_DIM 2
#define LBM_CS2 0.3702518670
#define LBM_MAX_SPEED 3
const ivec3 LBM_E[LBM_Q] = ivec3[LBM_Q](
    ivec3(0,0,0), ivec3(-1,0,0), ivec3(0,-1,0), ivec3(0,1,0), ivec3(1,0,0), ivec3(-1,-1,0), ivec3(-1,1,0), ivec3(1,-1,0), ivec3(1,1,0), ivec3(-2,-2,0), ivec3(-2,2,0), ivec3(2,-2,0), ivec3(2,2,0), ivec3(-3,0,0), ivec3(0,-3,0), ivec3(0,3,0), ivec3(3,0,0));
const int LBM_OPP[LBM_Q] = int[LBM_Q](0, 4, 3, 2, 1, 8, 7, 6, 5, 12, 11, 10, 9, 16, 15, 14, 13);
const float LBM_W[LBM_Q] = float[LBM_Q](
    0.4020051469, 0.1161548665, 0.1161548665, 0.1161548665, 0.1161548665, 0.03300635362, 0.03300635362, 0.03300635362, 0.03300635362, 7.907860217e-05, 7.907860217e-05, 7.907860217e-05, 7.907860217e-05, 0.0002584145498, 0.0002584145498, 0.0002584145498, 0.0002584145498);
#elif defined(LBM_LATTICE_D2Q21)
#define LBM_Q 21
#define LBM_DIM 2
#define LBM_CS2 0.6666666667
#define LBM_MAX_SPEED 3
const ivec3 LBM_E[LBM_Q] = ivec3[LBM_Q](
    ivec3(0,0,0), ivec3(-1,0,0), ivec3(0,-1,0), ivec3(0,1,0), ivec3(1,0,0), ivec3(-1,-1,0), ivec3(-1,1,0), ivec3(1,-1,0), ivec3(1,1,0), ivec3(-2,0,0), ivec3(0,-2,0), ivec3(0,2,0), ivec3(2,0,0), ivec3(-2,-2,0), ivec3(-2,2,0), ivec3(2,-2,0), ivec3(2,2,0), ivec3(-3,0,0), ivec3(0,-3,0), ivec3(0,3,0), ivec3(3,0,0));
const int LBM_OPP[LBM_Q] = int[LBM_Q](0, 4, 3, 2, 1, 8, 7, 6, 5, 12, 11, 10, 9, 16, 15, 14, 13, 20, 19, 18, 17);
const float LBM_W[LBM_Q] = float[LBM_Q](
    0.2808641975, 0.08333333333, 0.08333333333, 0.08333333333, 0.08333333333, 0.07407407407, 0.07407407407, 0.07407407407, 0.07407407407, 0.01944444444, 0.01944444444, 0.01944444444, 0.01944444444, 0.002314814815, 0.002314814815, 0.002314814815, 0.002314814815, 0.0006172839506, 0.0006172839506, 0.0006172839506, 0.0006172839506);
#elif defined(LBM_LATTICE_D3Q7)
#define LBM_Q 7
#define LBM_DIM 3
#define LBM_CS2 0.2500000000
#define LBM_MAX_SPEED 1
const ivec3 LBM_E[LBM_Q] = ivec3[LBM_Q](
    ivec3(0,0,0), ivec3(-1,0,0), ivec3(0,-1,0), ivec3(0,0,-1), ivec3(0,0,1), ivec3(0,1,0), ivec3(1,0,0));
const int LBM_OPP[LBM_Q] = int[LBM_Q](0, 6, 5, 4, 3, 2, 1);
const float LBM_W[LBM_Q] = float[LBM_Q](
    0.25, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125);
#elif defined(LBM_LATTICE_D3Q13)
#define LBM_Q 13
#define LBM_DIM 3
#define LBM_CS2 0.3333333333
#define LBM_MAX_SPEED 1
const ivec3 LBM_E[LBM_Q] = ivec3[LBM_Q](
    ivec3(0,0,0), ivec3(-1,-1,0), ivec3(-1,0,-1), ivec3(-1,0,1), ivec3(-1,1,0), ivec3(0,-1,-1), ivec3(0,-1,1), ivec3(0,1,-1), ivec3(0,1,1), ivec3(1,-1,0), ivec3(1,0,-1), ivec3(1,0,1), ivec3(1,1,0));
const int LBM_OPP[LBM_Q] = int[LBM_Q](0, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1);
const float LBM_W[LBM_Q] = float[LBM_Q](
    0.5, 0.04166666667, 0.04166666667, 0.04166666667, 0.04166666667, 0.04166666667, 0.04166666667, 0.04166666667, 0.04166666667, 0.04166666667, 0.04166666667, 0.04166666667, 0.04166666667);
#elif defined(LBM_LATTICE_D3Q15)
#define LBM_Q 15
#define LBM_DIM 3
#define LBM_CS2 0.3333333333
#define LBM_MAX_SPEED 1
const ivec3 LBM_E[LBM_Q] = ivec3[LBM_Q](
    ivec3(0,0,0), ivec3(-1,0,0), ivec3(0,-1,0), ivec3(0,0,-1), ivec3(0,0,1), ivec3(0,1,0), ivec3(1,0,0), ivec3(-1,-1,-1), ivec3(-1,-1,1), ivec3(-1,1,-1), ivec3(-1,1,1), ivec3(1,-1,-1), ivec3(1,-1,1), ivec3(1,1,-1), ivec3(1,1,1));
const int LBM_OPP[LBM_Q] = int[LBM_Q](0, 6, 5, 4, 3, 2, 1, 14, 13, 12, 11, 10, 9, 8, 7);
const float LBM_W[LBM_Q] = float[LBM_Q](
    0.2222222222, 0.1111111111, 0.1111111111, 0.1111111111, 0.1111111111, 0.1111111111, 0.1111111111, 0.01388888889, 0.01388888889, 0.01388888889, 0.01388888889, 0.01388888889, 0.01388888889, 0.01388888889, 0.01388888889);
#elif defined(LBM_LATTICE_D3Q19)
#define LBM_Q 19
#define LBM_DIM 3
#define LBM_CS2 0.3333333333
#define LBM_MAX_SPEED 1
const ivec3 LBM_E[LBM_Q] = ivec3[LBM_Q](
    ivec3(0,0,0), ivec3(-1,0,0), ivec3(0,-1,0), ivec3(0,0,-1), ivec3(0,0,1), ivec3(0,1,0), ivec3(1,0,0), ivec3(-1,-1,0), ivec3(-1,0,-1), ivec3(-1,0,1), ivec3(-1,1,0), ivec3(0,-1,-1), ivec3(0,-1,1), ivec3(0,1,-1), ivec3(0,1,1), ivec3(1,-1,0), ivec3(1,0,-1), ivec3(1,0,1), ivec3(1,1,0));
const int LBM_OPP[LBM_Q] = int[LBM_Q](0, 6, 5, 4, 3, 2, 1, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7);
const float LBM_W[LBM_Q] = float[LBM_Q](
    0.3333333333, 0.05555555556, 0.05555555556, 0.05555555556, 0.05555555556, 0.05555555556, 0.05555555556, 0.02777777778, 0.02777777778, 0.02777777778, 0.02777777778, 0.02777777778, 0.02777777778, 0.02777777778, 0.02777777778, 0.02777777778, 0.02777777778, 0.02777777778, 0.02777777778);
#elif defined(LBM_LATTICE_D3Q27)
#define LBM_Q 27
#define LBM_DIM 3
#define LBM_CS2 0.3333333333
#define LBM_MAX_SPEED 1
const ivec3 LBM_E[LBM_Q] = ivec3[LBM_Q](
    ivec3(0,0,0), ivec3(-1,0,0), ivec3(0,-1,0), ivec3(0,0,-1), ivec3(0,0,1), ivec3(0,1,0), ivec3(1,0,0), ivec3(-1,-1,0), ivec3(-1,0,-1), ivec3(-1,0,1), ivec3(-1,1,0), ivec3(0,-1,-1), ivec3(0,-1,1), ivec3(0,1,-1), ivec3(0,1,1), ivec3(1,-1,0), ivec3(1,0,-1), ivec3(1,0,1), ivec3(1,1,0), ivec3(-1,-1,-1), ivec3(-1,-1,1), ivec3(-1,1,-1), ivec3(-1,1,1), ivec3(1,-1,-1), ivec3(1,-1,1), ivec3(1,1,-1), ivec3(1,1,1));
const int LBM_OPP[LBM_Q] = int[LBM_Q](0, 6, 5, 4, 3, 2, 1, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 26, 25, 24, 23, 22, 21, 20, 19);
const float LBM_W[LBM_Q] = float[LBM_Q](
    0.2962962963, 0.07407407407, 0.07407407407, 0.07407407407, 0.07407407407, 0.07407407407, 0.07407407407, 0.01851851852, 0.01851851852, 0.01851851852, 0.01851851852, 0.01851851852, 0.01851851852, 0.01851851852, 0.01851851852, 0.01851851852, 0.01851851852, 0.01851851852, 0.01851851852, 0.00462962963, 0.00462962963, 0.00462962963, 0.00462962963, 0.00462962963, 0.00462962963, 0.00462962963, 0.00462962963);
#elif defined(LBM_LATTICE_D3Q33)
#define LBM_Q 33
#define LBM_DIM 3
#define LBM_CS2 0.4000000000
#define LBM_MAX_SPEED 2
const ivec3 LBM_E[LBM_Q] = ivec3[LBM_Q](
    ivec3(0,0,0), ivec3(-1,0,0), ivec3(0,-1,0), ivec3(0,0,-1), ivec3(0,0,1), ivec3(0,1,0), ivec3(1,0,0), ivec3(-1,-1,0), ivec3(-1,0,-1), ivec3(-1,0,1), ivec3(-1,1,0), ivec3(0,-1,-1), ivec3(0,-1,1), ivec3(0,1,-1), ivec3(0,1,1), ivec3(1,-1,0), ivec3(1,0,-1), ivec3(1,0,1), ivec3(1,1,0), ivec3(-1,-1,-1), ivec3(-1,-1,1), ivec3(-1,1,-1), ivec3(-1,1,1), ivec3(1,-1,-1), ivec3(1,-1,1), ivec3(1,1,-1), ivec3(1,1,1), ivec3(-2,0,0), ivec3(0,-2,0), ivec3(0,0,-2), ivec3(0,0,2), ivec3(0,2,0), ivec3(2,0,0));
const int LBM_OPP[LBM_Q] = int[LBM_Q](0, 6, 5, 4, 3, 2, 1, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 26, 25, 24, 23, 22, 21, 20, 19, 32, 31, 30, 29, 28, 27);
const float LBM_W[LBM_Q] = float[LBM_Q](
    0.276, 0.05866666667, 0.05866666667, 0.05866666667, 0.05866666667, 0.05866666667, 0.05866666667, 0.024, 0.024, 0.024, 0.024, 0.024, 0.024, 0.024, 0.024, 0.024, 0.024, 0.024, 0.024, 0.008, 0.008, 0.008, 0.008, 0.008, 0.008, 0.008, 0.008, 0.003333333333, 0.003333333333, 0.003333333333, 0.003333333333, 0.003333333333, 0.003333333333);
#elif defined(LBM_LATTICE_D3Q39)
#define LBM_Q 39
#define LBM_DIM 3
#define LBM_CS2 0.6666666667
#define LBM_MAX_SPEED 3
const ivec3 LBM_E[LBM_Q] = ivec3[LBM_Q](
    ivec3(0,0,0), ivec3(-1,0,0), ivec3(0,-1,0), ivec3(0,0,-1), ivec3(0,0,1), ivec3(0,1,0), ivec3(1,0,0), ivec3(-1,-1,-1), ivec3(-1,-1,1), ivec3(-1,1,-1), ivec3(-1,1,1), ivec3(1,-1,-1), ivec3(1,-1,1), ivec3(1,1,-1), ivec3(1,1,1), ivec3(-2,0,0), ivec3(0,-2,0), ivec3(0,0,-2), ivec3(0,0,2), ivec3(0,2,0), ivec3(2,0,0), ivec3(-2,-2,0), ivec3(-2,0,-2), ivec3(-2,0,2), ivec3(-2,2,0), ivec3(0,-2,-2), ivec3(0,-2,2), ivec3(0,2,-2), ivec3(0,2,2), ivec3(2,-2,0), ivec3(2,0,-2), ivec3(2,0,2), ivec3(2,2,0), ivec3(-3,0,0), ivec3(0,-3,0), ivec3(0,0,-3), ivec3(0,0,3), ivec3(0,3,0), ivec3(3,0,0));
const int LBM_OPP[LBM_Q] = int[LBM_Q](0, 6, 5, 4, 3, 2, 1, 14, 13, 12, 11, 10, 9, 8, 7, 20, 19, 18, 17, 16, 15, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 38, 37, 36, 35, 34, 33);
const float LBM_W[LBM_Q] = float[LBM_Q](
    0.08333333333, 0.08333333333, 0.08333333333, 0.08333333333, 0.08333333333, 0.08333333333, 0.08333333333, 0.03703703704, 0.03703703704, 0.03703703704, 0.03703703704, 0.03703703704, 0.03703703704, 0.03703703704, 0.03703703704, 0.01481481481, 0.01481481481, 0.01481481481, 0.01481481481, 0.01481481481, 0.01481481481, 0.002314814815, 0.002314814815, 0.002314814815, 0.002314814815, 0.002314814815, 0.002314814815, 0.002314814815, 0.002314814815, 0.002314814815, 0.002314814815, 0.002314814815, 0.002314814815, 0.0006172839506, 0.0006172839506, 0.0006172839506, 0.0006172839506, 0.0006172839506, 0.0006172839506);
#else
#define LBM_LATTICE_D3Q19
#define LBM_Q 19
#define LBM_DIM 3
#define LBM_CS2 0.3333333333
#define LBM_MAX_SPEED 1
const ivec3 LBM_E[LBM_Q] = ivec3[LBM_Q](
    ivec3(0,0,0), ivec3(-1,0,0), ivec3(0,-1,0), ivec3(0,0,-1), ivec3(0,0,1), ivec3(0,1,0), ivec3(1,0,0), ivec3(-1,-1,0), ivec3(-1,0,-1), ivec3(-1,0,1), ivec3(-1,1,0), ivec3(0,-1,-1), ivec3(0,-1,1), ivec3(0,1,-1), ivec3(0,1,1), ivec3(1,-1,0), ivec3(1,0,-1), ivec3(1,0,1), ivec3(1,1,0));
const int LBM_OPP[LBM_Q] = int[LBM_Q](0, 6, 5, 4, 3, 2, 1, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7);
const float LBM_W[LBM_Q] = float[LBM_Q](
    0.3333333333, 0.05555555556, 0.05555555556, 0.05555555556, 0.05555555556, 0.05555555556, 0.05555555556, 0.02777777778, 0.02777777778, 0.02777777778, 0.02777777778, 0.02777777778, 0.02777777778, 0.02777777778, 0.02777777778, 0.02777777778, 0.02777777778, 0.02777777778, 0.02777777778);
#endif

#endif // LBM_LATTICE_GLSL
