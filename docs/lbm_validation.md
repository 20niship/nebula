# LBM validation (Vulkan compute)

生成: benchmarks/lbm_validate.cpp。物理演算は全て Vulkan compute (lavapipe 実行)。格子単位系 dx=dt=1、nu = cs^2 (tau - 1/2)。

fp16NativeSupported=true

## 格子と bytes/cell 理論値

| lattice | dim | Q | cs^2 | max speed | 4次等方性 | Zou-He | AA FP16 | AA FP32 | AB FP16 | AB FP32 |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|
| D2Q5 | 2 | 5 | 0.333333 | 1 | no | no | 11 | 21 | 21 | 41 |
| D2Q9 | 2 | 9 | 0.333333 | 1 | yes | yes | 19 | 37 | 37 | 73 |
| D2Q13 | 2 | 13 | 0.4 | 2 | yes | no | 27 | 53 | 53 | 105 |
| D2Q17 | 2 | 17 | 0.370252 | 3 | yes | no | 35 | 69 | 69 | 137 |
| D2Q21 | 2 | 21 | 0.666667 | 3 | yes | no | 43 | 85 | 85 | 169 |
| D3Q7 | 3 | 7 | 0.25 | 1 | no | no | 15 | 29 | 29 | 57 |
| D3Q13 | 3 | 13 | 0.333333 | 1 | no | yes | 27 | 53 | 53 | 105 |
| D3Q15 | 3 | 15 | 0.333333 | 1 | yes | yes | 31 | 61 | 61 | 121 |
| D3Q19 | 3 | 19 | 0.333333 | 1 | yes | yes | 39 | 77 | 77 | 153 |
| D3Q27 | 3 | 27 | 0.333333 | 1 | yes | yes | 55 | 109 | 109 | 217 |
| D3Q33 | 3 | 33 | 0.4 | 2 | yes | no | 67 | 133 | 133 | 265 |
| D3Q39 | 3 | 39 | 0.666667 | 3 | yes | no | 79 | 157 | 157 | 313 |

## Poiseuille (D2Q9, ny=32, tau=0.8, u_max=0.05)

| collision | relative L2 error |
|---|---:|
| BGK | 0.000503992 |
| TRT | 6.88128e-05 |
| regularized | 0.000144755 |

## Taylor-Green decay

| case | measured KE decay rate | theory | relative error |
|---|---:|---:|---:|
| D2Q9 N=64 | 0.00193364 | 0.00192766 | 0.00310531 |
| D3Q19 N=32 | 0.00802625 | 0.00771063 | 0.0409339 |

## Lid-driven cavity vs Ghia et al. (1982), Re=100

N=64, steps=12000

| y | u/U (this) | u/U (Ghia) |
|---:|---:|---:|
| 0.9766 | 0.845719 | 0.84123 |
| 0.9531 | 0.648068 | 0.68717 |
| 0.8516 | 0.240936 | 0.23151 |
| 0.7344 | 0.0160507 | 0.00332 |
| 0.6172 | -0.141676 | -0.13641 |
| 0.5 | -0.209986 | -0.20581 |
| 0.4531 | -0.215679 | -0.2109 |
| 0.2813 | -0.161411 | -0.15662 |
| 0.1719 | -0.105207 | -0.1015 |
| 0.1016 | -0.0639512 | -0.06434 |
| 0.0625 | -0.0462796 | -0.04192 |

max centerline difference = 0.0391017

## 自己一致・メモリ

- D3Q19 AA FP16 (native) 64^3: theoretical 39 B/cell, allocated 42.7717 B/cell (halo込み), total 11212344 bytes
- FluidX3D 公称 D3Q19 FP16 は 55 B/cell (rho/u 常駐 16 B/cell を含む)。
- AA vs AB / sparse vs dense / domain decomposition vs single / FP16 vs FP32 / Zou-He / LES 安定性は tests/test_lbm.cpp で検証する。
