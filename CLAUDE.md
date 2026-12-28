# 開発ルール

- **右手系 Z-up** 
- オイラー角は **roll・pitch・yaw** (それぞれ X・Y・Z 軸まわり) で、順序は**R = Rz(yaw) · Ry(pitch) · Rx(roll)** 
- namespaceはすべて`nebula`または`nebula::detail`(GPUやエンジン内部実装などユーザが触らない部分)のみ使用許可

## 力は Force で加える (up 軸を埋め込まない)

- 粒子や格子に力を加えるときは `src/core/Force.h` の `Force` を使い、`addForce()` で登録する。シェーダーは `ForceShaderCompiler` が自動生成する。シェーダーに `v.z += ...` のような力を直書きしない。
- 重力は `GravityForce::FromAcceleration({0.0f, 0.0f, -9.8f})` (向きは自由な `vec3`)。一部の粒子だけに効かせるときは `affectMask = ForceAffectTypeFlag(n)`。
- 温度と密度による浮力は `BuoyancyForce` (`PyroEngine` が既定で登録。向きは `buoyancyForce()->up`)。煙・炎向けには `SmokeTurbulenceForce` / `WindDragForce` / `SwirlForce` / `LiftForce` がある。
- `PyroEngine` の機能の on/off は `PyroConfig` (`engine.config`) で指定する。シェーダーは定義 (`#ifdef`) で切り替えるので、シェーダー内の実行時の `if` を増やさない。
- 新しい力は `Force` の派生クラスとして追加し、向きはパラメータ (`vec3`) で受け取る。

### Force システムを通らない箇所

> [!INFO]
>
> 実装中にこれらのシステムを扱う時があり、修正を事前にした方が今後のメンテナンス性のために良い場合はユーザに提案すること

- `PyroEngine` の地面ブロック・成層・上面スポンジ (`shaders/pyro/pyro_post.comp`、`PyroConfig` の `groundBlock` / `stratify` / `sponge`): +Z を上として計算する。
- `MPMEngine` の二相の沈降 (`settleRate` / `settleFloor`): 格子の +Z 隣接節点を参照する。
- `FLIPEngine` / PBF の泡の重力は各 `FoamParams::gravity` (`vec3`) で指定する。
- `FragmentSolver::gravity` (CPU, `vec3`)。
- `LBMEngine` の体積力 (`config.bodyForce`): LBM の力は分布関数の衝突項 (Guo forcing) に入るためシェーダー注入方式と合わず、Force システムは使わない。

## ビルドとテスト

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/tests/vulkan_tests
```
