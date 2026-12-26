# 開発ルール

## 座標系は必ず Z-up (最優先)

このリポジトリは **右手系 Z-up** で統一する。ソルバー、シェーダー、テスト、サンプル、デモ、ツール、ベンチマーク、
レンダースクリプト、ドキュメントのすべてに適用する。**Y-up の実装を追加してはいけない。**

- 高さは `z`。地面は `z = 0` の XY 平面。重力は `(0, 0, -g)`。
- 2D の水平面は `(x, y)`。ハイトフィールドは `h[ny][nx]` (行が +y)。
- サイズの並びは常に `(x, y, z)`。格子の線形添字は x が最速: `(z * ny + y) * nx + x`。
- 鉛直軸まわりの回転は +Z まわり。上から見て反時計回りが正。
- 円柱・リングの軸はローカル Z。`PyroSource` の `Cylinder` は `x`=半径, `z`=半高、`Ring` は `x`=大半径, `y`=管の半径, `z`=半高。
- Blender の座標はシミュレーション座標と同じ。読み書きで軸を入れ替えない。
- Y-up の外部アセットは読み込み時に X 軸まわり +90 度の回転 `(x, y, z) -> (x, -z, y)` で変換する。
  `y` と `z` の単純な入れ替えは鏡映になり、面の向きが裏返るので使わない。
  (`BoundaryParticles` / `loadBoundary` の `yup_to_zup` はこの回転。)

## 回転の指定

オイラー角は **roll・pitch・yaw** (それぞれ X・Y・Z 軸まわり) で、順序は
**R = Rz(yaw) · Ry(pitch) · Rx(roll)** (固定軸で X → Y → Z の順に適用)。

- JSON や Python では `rotation: [roll, pitch, yaw]` を **度** で指定する。
- C++ では `glm::quat(glm::radians(glm::vec3(roll, pitch, yaw)))`。Blender の `XYZ` オイラーと同じ。

## 力は Force で加える (up 軸を埋め込まない)

- 粒子や格子に力を加えるときは `src/core/Force.h` の `Force` を使い、`addForce()` で登録する。
  シェーダーは `ForceShaderCompiler` が自動生成する。シェーダーに `v.z += ...` のような力を直書きしない。
- 重力は `GravityForce::FromAcceleration({0.0f, 0.0f, -9.8f})` (向きは自由な `vec3`)。
  一部の粒子だけに効かせるときは `affectMask = ForceAffectTypeFlag(n)`。
- 温度と密度による浮力は `BuoyancyForce` (`PyroEngine` が既定で登録。向きは `buoyancyForce()->up`)。
- 新しい力は `Force` の派生クラスとして追加し、向きはパラメータ (`vec3`) で受け取る。

### Force システムを通らない箇所 (既知)

- `PyroFx` (`fx.enabled`) のシェーダー: 浮力・旋回・揚力・成層などを Z-up 前提で計算し、`addForce()` は効かない。
- `MPMEngine` の二相の沈降 (`settleRate` / `settleFloor`): 格子の +Z 隣接節点を参照する。
- `FLIPEngine` / PBF の泡の重力は各 `FoamParams::gravity` (`vec3`) で指定する。
- `FragmentSolver::gravity` (CPU, `vec3`)。

## ビルドとテスト

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/tests/vulkan_tests
```
