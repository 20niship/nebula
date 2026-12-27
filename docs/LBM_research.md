# LBM 高速化・大規模化 調査と実装対応 (2026年まで)

調査素材は同梱の `research_notes.md` / `fluidx3d_notes.md` /
`oss_benchmark_results.md` (出典 URL 付き)。本ファイルはその結論と
nebula 実装への対応付けをまとめたもの。FluidX3D 等のコードは取り込んでいない。

## 結論

1. LBM はほぼ常にメモリ帯域律速。MLUPS 上限は実効帯域 ÷ 転送 bytes/cell/step
   (roofline) で決まるため、最適化の主戦場は bytes/cell 削減
   (in-place streaming、FP16 格納、sparse、rho/u 非非常駐) と帯域を使い切る
   レイアウト (SoA、fused collide-stream) である。
2. 単一 GPU の基準は FluidX3D (Esoteric-Pull in-place + FP16 格納、
   D3Q19 FP16 公称 55 B/cell)。本実装は rho/u を常駐させないことで
   D3Q19 AA FP16 理論 39 B/cell とし、メモリでは上回る。速度は実 GPU
   未検証のため勝敗を主張しない。
3. 高 Re 安定性は衝突演算子で買う: BGK < TRT ≲ regularized < recursive
   regularized/HRR < cumulant/KBC (概ね)。本実装は BGK/TRT/regularized +
   Smagorinsky LES まで。cumulant/KBC/MRT は未実装。
4. 大規模化の到達点は HPC 系 (OpenLB / waLBerla / XLB の MPI・multi-GPU) が
   桁違い。本実装は単一 GPU 上の domain decomposition + halo exchange と
   sparse brick skip までで、multi-GPU / AMR は未実装。

## 手法と実装対応

| 手法 | 状態 |
|---|---|
| AA (in-place) / AB streaming、SoA、fused collide-stream | 実装済み (define 切替) |
| FP16 格納 (偏差形、FP32 演算、native uint16 / packed fallback) | 実装済み |
| rho/u 非非常駐 (出力時再計算) | 実装済み |
| BGK / TRT / regularized、Smagorinsky LES | 実装済み |
| 多速度・高次格子 (D2Q13/17/21、D3Q33/39 等、全12格子) | 実装済み (define 切替、制約付き) |
| sparse brick skip | 実装済み |
| domain decomposition + halo exchange | 単一 GPU タイル分割として実装済み。multi-GPU 未検証 |
| 固体力 GPU reduction | 実装済み |
| MRT / cumulant / KBC / recursive regularized | 未実装 |
| AMR / grid refinement、octree sparse | 未実装 |
| 熱・多相・自由表面・粒子連成 | 未実装 |
| checkpoint / out-of-core | 未実装 |
| Morton ordering / temporal blocking | 未実装 (効果未確認のため後回し) |

## OSS 比較 (実測の留保付き)

この VM (実 GPU なし、lavapipe のみ、他プロジェクト競合下) で実測できたのは
lbmpy のみ (2D 512^2 で 55.5 MLUPS、3D 128^3 で 8.1 MLUPS、競合下のため
信頼度は低い)。FluidX3D は OpenCL デバイスが無く実行不可、waLBerla/TCLB は
MPI 未導入等でビルド/実行未実施、Lettuce/OpenLB/Palabos も取得・ビルド未完。
詳細と条件は `oss_benchmark_results.md` / `oss_benchmark.csv`。
単純な速度順位は付けない。VRAM 実測は実 GPU が無いため未達。

## FluidX3D との勝敗 (現時点)

- メモリ: 勝ち (39 vs 55 B/cell 理論値。差は rho/u 常駐分)。
- ライセンス: 勝ち (FluidX3D は商用利用禁止等の制限。本実装は nebula の
  ライセンスに従い、FluidX3D コードは含まない)。
- 格子・衝突の選択肢: 勝ち (同一バイナリで12格子、BGK/TRT/regularized。
  FluidX3D はコンパイル時1格子)。
- 速度: 未決着 (実 GPU 計測が必須。帯域 roofline では同等以上が見込めるが未証明)。
- 機能: 負け (自由表面・熱・粒子連成・multi-GPU は本実装に無い)。
