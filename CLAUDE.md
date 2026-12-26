# 開発ルール

- **右手系 Z-up** で統一する。
- オイラー角は **roll・pitch・yaw** (それぞれ X・Y・Z 軸まわり) で、順序は**R = Rz(yaw) · Ry(pitch) · Rx(roll)** 

## 力は Force で加える (up 軸を埋め込まない)

- 粒子や格子に力を加えるときは `src/core/Force.h` の `Force` を使い、`addForce()` で登録する。シェーダーは `ForceShaderCompiler` が自動生成する。シェーダーに `v.z += ...` のような力を直書きしない。
- 重力は `GravityForce::FromAcceleration({0.0f, 0.0f, -9.8f})` (向きは自由な `vec3`)。一部の粒子だけに効かせるときは `affectMask = ForceAffectTypeFlag(n)`。
- 温度と密度による浮力は `BuoyancyForce` (`PyroEngine` が既定で登録。向きは `buoyancyForce()->up`)。
- 新しい力は `Force` の派生クラスとして追加し、向きはパラメータ (`vec3`) で受け取る。

### Force システムを通らない箇所

> [!INFO]
>
> 実装中にこれらのシステムを扱う時があり、修正を事前にした方が今後のメンテナンス性のために良い場合はユーザに提案すること

- `PyroFx` (`fx.enabled`) のシェーダー: 浮力・旋回・揚力・成層などを Z-up 前提で計算し、`addForce()` は効かない。
- `MPMEngine` の二相の沈降 (`settleRate` / `settleFloor`): 格子の +Z 隣接節点を参照する。
- `FLIPEngine` / PBF の泡の重力は各 `FoamParams::gravity` (`vec3`) で指定する。
- `FragmentSolver::gravity` (CPU, `vec3`)。

## ビルドとテスト

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/tests/vulkan_tests
```
