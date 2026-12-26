# nebula 高品質デモ (Blender レンダリング)

nebula で時間をかけてシミュレーションし、結果を Blender (`bpy`) でフォトリアルにレンダリングするデモ集。
シミュレーションは headless 実行 (ウィンドウ不要)、レンダリングは Python から `bpy` を直接呼ぶ。

| デモ | 実行ファイル | ソルバー | 規模 | レンダリング |
|---|---|---|---|---|
| 1. 雪崩 | `demo_avalanche_mesh` | `MPMEngine` (Drucker-Prager) | 約 1070 万粒子 / 国土地理院 DEM 由来の地形 + 樹木 37 本 + 岩 16 個 | 密度場から数百万三角形の雪面メッシュを再構成 + DEM 地形メッシュ + 黒松メッシュ (Cycles) |
| 2. 海岸の波 (issue #137) | `demo_seashore` | `FLIPEngine` (非圧縮 FLIP + 泡) | 既定 約 610 万粒子 (`--spacing 0.055` で約 1000 万) + 泡 最大 400 万 | 水面等値面 + 泡の小球インスタンス + 岩 usdc (Cycles, 横動画) |
| 3. 回転する車の風洞 | `demo_car_wind` | `PyroEngine` (オイラー格子, 回転コライダー) | 既定 1024×512×256 格子 (風下×幅×高さ, セル 1.17 cm, 領域 12×6×3 m) / 全長 4.4 m の手続き生成スポーツカー | Q 基準の渦の等値面を速度で着色 + 車メッシュ (PyVista) |
| 4. ミルクとクッキーの撹拌 | `demo_milk_cookie` | `MPMEngine` (流体 + Von Mises 固体の 2 材料, APIC) | 既定 約 90 万粒子 (`--spacing 0.0018` で約 1000 万) / 円筒ジャー + 回転する十字の刃 | ミルクとクッキーの合成密度の等値面 + クッキー混合率の頂点色 (Cycles) |
| 5. 爆発・火災・粉塵 (19 shot) | `demo_pyro` | `PyroEngine` + `PyroFx` (MacCormack, マルチグリッド圧力, 燃焼・放射冷却) | 既定は最長軸 192 セル (`--res` で変更) | 体積 (密度・黒体発光) + 手続き生成の背景 (Blender Cycles) |

## 使い方

```bash
# 1. nebula 側 (headless)。出力は out/<demo>/ (git 管理外)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DNEBULA_BUILD_DEMOS=ON && cmake --build build -j
# 雪崩は地形 DEM が先に必要 (下記「雪崩の入力アセット」。DEM は git 管理外)
(cd examples/demo && python dem/fetch_dem.py && python dem/make_patch.py 122 88 58 42)
./build/examples/demo/demo_avalanche_mesh --out examples/demo/out/avalanche --scale 1.3 --frames 400 --substeps 48 --ground-friction 0.1 --friction 0.3 --cohesion 100   # 約 45 分

# 2. Blender 側 (uv が bpy を取得する。Python 3.11 固定)
cd examples/demo
uv run python render/render_avalanche.py out/avalanche --frames 0 330 --out out/avalanche_png
```

`--scale` (雪崩) で粒子数を縮小して素早く確認できる。`--frames A B --step N` で一部のフレームだけレンダリングできる。
連番 PNG は `ffmpeg -framerate 24 -i out/avalanche_png/frame_%05d.png -c:v libx264 -pix_fmt yuv420p avalanche.mp4` で動画化する。
長時間のレンダリングは `render/supervise.py` で包むと、異常終了や停止 (出力が増えない) のときに自動で再起動し、出力済みフレームをスキップして続きから再開する (`render_*.py` は出力済みフレームを飛ばす)。

```bash
uv run python render/supervise.py --watch out/avalanche_png -- \
    python render/render_avalanche.py out/avalanche --frames 0 330 --out out/avalanche_png
```

3 つのデモ動画は `python render/combine.py out/seashore.mp4 out/car.mp4 out/avalanche.mp4 -o out/demo_all.mp4` で横に並べた 1 本にできる。

画像・動画は git に含めず、`gh pr comment --attach` で配布する。

### 海岸の波 (岩場に砕ける波と飛沫)

`fluid_wave_foam` (単振動パドル + FLIP + 泡) をベースに、砂浜の斜面と岩 40 個を SDF コライダーにした headless デモ。
岩は virtual-tokyo PR #6 の高ポリ岩 (usdc)。アセット・動画・画像は git に入れない (`assets_local/`, `out/` は ignore 済み)。

```bash
cd examples/demo
# 1. アセット取得 + シーン生成 (gh のログインが必要 / uv が usd-core, scipy を取得する)
uv run seashore/fetch_rocks.py          # assets_local/seashore/rocks/*.usdc, *.npz
uv run seashore/make_scene.py --seed 3  # scene.sdf / scene.json / terrain.npz
# 2. シミュレーション (既定 約 610 万粒子, 600 フレーム (25 秒)。`--spacing 0.1` なら約 130 万粒子で数分)
../../build/examples/demo/demo_seashore --out out/seashore
#    高解像度: --spacing 0.055 (約 1000 万粒子, --max-diffuse 6000000 など)
# 3. まず点群のままプレビューで確認 (Blender 不要)
uv run seashore/preview_points.py out/seashore --frames 0 600 --step 12 --out out/seashore_preview
# 4. 良さそうなら Blender (横動画 1920x1080)
uv run python seashore/render_seashore.py out/seashore --frames 150 150 --out out/seashore_png --samples 64
```

- 座標は Z-up (x: 沖→岸, y: 幅, z: 高さ)。パドルが x≈1..5 で振動し、約 5 秒後に波が岩場 (x 22..38) に届く。泡は `--foam-delay` (2 秒) までは生成しない (初期水面ノイズでの誤生成を避ける)。
- 格子の固定小数点スケール (`--fp-scale`, 既定 65536) は大きすぎると格子で桁あふれして粒子が爆発する (1e6, および 524288 で確認。131072 まで安定)。8 粒子/セルならセル質量は解像度によらず一定なので、粒子数を増やしても上げない (質量が小さい MPM の 1000 万粒子デモとは逆)。
- 泡の生成係数 `--foam-rate` も粒子間隔から自動 (`100*(spacing/0.2)^2`)。固定のままだと 80 万粒子で常に上限に張り付いた。
- 岩の SDF はシミュ格子とは独立に 0.15 m セル (`make_scene.py --sdf-cell`)。レンダでは岩を実メッシュで描く。
- usdc の色テクスチャは取得元に無いため、レンダ側で手続き的な岩マテリアルに差し替えている。
- Blender の泡は `foam_*.nbf` の点を Geometry Nodes で小球インスタンス化している (`--foam-radius`)。

### 回転する車の風洞 (スポーツカー)

一定角速度 (既定 0.5 rad/s) で自転するスポーツカーに、固定向き (+x) の風 (既定 20 m/s) を当てる。車体の流線型に沿った流れと、リアウイング 2 枚の間のスロットを抜ける流れを見る。
車は Python で手続き生成する (全長 4.4 m の車体・キャビン・車輪・フロントスプリッター・2 枚構成のリアウイング + 端板 + 支柱)。メッシュのダウンロードもライセンスも不要で、ウイングの隙間 (`--gap`) を自由に変えられる。
アセットは `assets_local/car/` (git 管理外)。

```bash
cd examples/demo
uv run car/make_car.py                    # car.sdf (シミュレーション用, 2cm) / car.npz (Blender 用メッシュ) / 形状確認の断面 PNG
../../build/examples/demo/demo_car_wind --out out/car      # 1024×256×512 格子, 600 ステップ (dt=1/120), 約 75 分 / GPU メモリ約 10.5GB
uv run car/render_car.py out/car --frames 0 480 --out out/car_png   # --vis q / streamlines / both。PyVista (VTK) で描画。フォトリアルは不要なので Blender は使わない
```

- 車は `PyroEngine::setMovingCollider` の剛体コライダー (位置・姿勢・線速度・角速度を持つ `RigidBodyState`)。車のローカル SDF を毎サブステップ GPU でトリリニア補間して現在の姿勢に焼き直し、固体セルと表面付近に壁面速度 `v = linVel + ω×(p − pos)` を課す。回転軸は任意で、並進も同時に扱える (このデモは鉛直軸まわりの自転のみ)。`autoAdvance=false` にして毎ステップ `setColliderState()` で姿勢を与えれば任意の運動にもなる。静止コライダー (都市風デモなど) の挙動は変えていない。
- 格子は 1024×512×256 (風下×幅×高さ)。車は高さ方向に薄く、自転すると幅方向に約 4.8 m 掃くので、高さに 256・幅に 512 を割り当てる (高さに 512 を割り当てるとセルは 2 cm 止まり)。Pyro のバッファは Morton 符号の最大値 + 1 セル (この格子で約 2.35 億セル) で、軸の長さが 2^n でも x>=y>=z でなければ符号に穴が空く。速度場しか使わないので `PyroEngine::channels = kChVelocityOnly` で密度・温度・燃料・炎・渦度のバッファを持たず、1 セル 88 byte が 44 byte になる (約 10.3GB。全チャンネルだと約 20.7GB で載らない)。
- 可視化は既定で **Q 基準の等値面** (FluidX3D の渦構造と同じ。速度勾配テンソルの Q = ½(|Ω|² − |S|²) > 0 が渦)。`demo_car_wind` が毎ステップ (`--q-every`, 既定 1 = 全フレーム) Q が閾値 (`--q-thresh`, 既定 (風速/車高)² の 2.0 倍) 以上の流体セルだけをスパースに `q_*.qvox` へ書き出す (1 枚約 26 MB、480 フレームで約 12 GB。車の表面 3 セル以内と地面は壁の勾配で荒れるので除く)。Blender 側で等値面メッシュ (marching cubes) を作り、速度で青→緑→赤に着色して発光させる。`--q-boost` で書き出し閾値の何倍以上を面にするか決める (大きいほど細い渦管だけ)。流線 (`--vis streamlines`) は車体に被って見づらいので既定にしていない。
- `--vis streamlines` は毎フレーム引き直した流線ではなく、トレーサ粒子を格子速度に乗せて流した軌跡 (`tracers.bin`) を描く (後流の渦で瞬間流線が毎フレーム別物になりちらつくため)。
- 車の SDF は節点間隔 1 cm (`car/make_car.py --cell`)。ウイングのスロットは既定 8 cm = 約 7 セル。

## データ形式

座標はすべて Z-up。旧 Y-up 版で作ったアセット (`car.sdf`, `terrain.npz`, `scene.sdf`, 岩の `npz`, `dem_patch.f32`) は作り直すこと。

- `.nbp` (`NbpDump.h`): 粒子フレーム。位置は領域 AABB に対する `uint16` 量子化 (1000 万粒子で 1 フレーム約 70MB) + 速さ `uint8`。`render/nbp.py` が読む。
- `.pvox` (`PyroEngine::dumpFrame`): Pyro の格子データ (全チャンネル。大きな格子では 1 枚数百 MB)。
- `tracers.bin` / `q_*.qvox` (`demo_car_wind`): トレーサ粒子の軌跡と、Q 基準が閾値以上のセルのスパース出力 (「回転する車の風洞」の節を参照)。`tracers.bin` は `"TRC1" | u32 steps | u32 M | f32 dt | f32 domain[3] | steps × M × { f32 xyz, u32 gen }` (`gen` は湧き直すと増える)。
- `obstacles.txt` / `terrain.f32`: Blender 側でシーンを再現するための樹木と岩・地形高さ。

## 実装メモ

### Pyro (回転する車の風洞)
- 圧力ソルバ (Gauss-Seidel) は大域的な圧力場の収束が遅い (N² 反復) ため、最初の 45 ステップだけ領域全体を一様流に寄せ、車の周りの局所補正だけ解かせる。以降は上流のファン (エミッタ) が風速を維持する。
- Pyro のバッファは「Morton 符号の最大値 + 1」セル。従来は 2^n の立方体 (`cubeRes^3`) を確保しており、512³ は約 12GB で載らなかった。軸の長さが 2^n で x>=y>=z でも、`1024×256×256` のように x だけ 1 ビット以上長いと符号に穴が空く (この格子で 1.68 億セル)。`PyroEngine::channels` で使わないチャンネルを持たなければ 1 セル 88 byte が 44 byte になる。

### 2. 雪崩
- 雪は Drucker-Prager (摩擦 M=0.3, 凝集 100 Pa) で、斜面 (約 31°) に積もった厚さ 3〜4.5 m の層。地形コライダの摩擦を小さく (0.1) して滑り出させる。
- 地形は国土地理院 DEM (白馬周辺, z14 の `dem_png`) の一部を縦横同率で縮小した模型スケール (59×43 m)。勾配は実地形のまま。
- 樹木 (幹の円柱, 半径は樹高の約 3%)・岩 (球) は地形 SDF に焼き込む。`MPMEngine` の解析コライダは最大 64 個で、それを超える障害物を置くため。
- 樹木は雪崩の通り道の下部に間隔を空けて、岩は斜面中腹に置く。雪が幹や岩にぶつかって割れて流れる様子が見える。

#### 雪崩の入力アセット (git 管理外)
- DEM: `dem/fetch_dem.py` が国土地理院タイルを取得して `assets_local/dem.npy` に保存し、`dem/make_patch.py` が `assets_local/dem_patch.f32` を作る。
- 樹木メッシュ: virtual-tokyo リポジトリの黒松 USD (`veg_kuromatsu_*`) を Blender の `wm.usd_import` で読む。場所は環境変数 `VT_ASSETS` (既定 `~/Desktop/programs/virtual-tokyo/assets/modules`)。
- どちらもリポジトリには置かない (`assets_local/` は `.gitignore`)。

### ミルクとクッキーの撹拌 (Houdini 21 の MPM Cookies を参考)

円筒ジャーのミルク (弱圧縮流体) にクッキー (Von Mises 脆性固体) を投入し、底の十字の刃で撹拌する。クッキーは降伏して崩れ、渦に巻き込まれて混ざる。

```bash
cd examples/demo
../../build/examples/demo/demo_milk_cookie --out out/milk_cookie                       # 既定 (約 90 万粒子, 12 秒)
../../build/examples/demo/demo_milk_cookie --out out/milk_cookie --spacing 0.0018     # 約 1000 万粒子 (サブステップは CFL から自動)
uv run python render/render_milk_cookie.py out/milk_cookie --frames 0 288 --out out/milk_cookie_png
```

- `.nbp` は材料 id を持たないので、フレームごとに `milk_*.nbp` と `cookie_*.nbp` に分けて書く。`blade.txt` は刃の回転角 (レンダリング用)。
- 粒子が軽いと P2G の固定小数点で運動量が丸められ、PIC/APIC では重力が積算されない。固定小数点スケールは粒子質量から自動で決める (`--fp-scale` で上書き)。
- FLIP は弱圧縮流体の体積が潰れるので使わず APIC にしている。
- 刃は 1 ブロック 0.1 rad 以下になるようフレームを分けて姿勢を更新する。サブステップ数は音速と刃の速度から CFL で決まる (`--cfl`)。
- ガラスのジャーは `--jar` を付けたときだけ描く (既定は液体と刃のみ)。

### 爆発・火災・粉塵 (demo_pyro)

火球・キノコ雲、燃料火災・火災旋風、解体の粉塵・砂塵嵐、爆発試験の 19 shot。1 shot = `pyro/shots/<name>.json` (計算条件・ソース・障害物・粒子・カメラ) と
`render/pyro/cat_<a|b|c|d>.py` (背景と見た目) の組で、カテゴリ (A: 火球 / B: 火災 / C: 粉塵 / D: 爆発試験) ごとにファイルが分かれている。

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DNEBULA_BUILD_DEMOS=ON && cmake --build build -j --target demo_pyro
./build/examples/demo/demo_pyro --list                                   # shot の一覧
./build/examples/demo/demo_pyro --shot embergen-gasoline-explosion --out out/pyro/embergen
./build/examples/demo/demo_pyro --shot moab-ground-fireball --res 256 --frames 60   # 解像度・フレーム数の上書き
./build/examples/demo/demo_pyro --shot bam-castor-bleve --set turbulence=18,cooling=0.3   # physics の値の上書き

# 描画 (Blender 4.5 の Cycles。OptiX があれば GPU)
blender -b -P examples/demo/render/render_pyro.py -- out/pyro/embergen --quality preview   # 全フレーム
blender -b -P examples/demo/render/render_pyro.py -- out/pyro/embergen --quality final --times 0.3,0.9,1.5
ffmpeg -framerate 30 -i out/pyro/embergen/png_preview/frame_%04d.png -c:v libx264 -pix_fmt yuv420p embergen.mp4
```

描画の速さと見た目は `render_pyro.py --look '{"キー": 値}'` で切り替えられる。粉塵の 3 shot (カテゴリ C) が使うもの:

| キー (既定) | 効果 |
|---|---|
| `merge_static` (1) | 静止した背景の部品をマテリアルごとに結合する。見た目は同じで描画が速い (0 で無効化) |
| `haze` (1) | 遠景の大気の霞 (一様な体積)。0 で省く |
| `prefront_haze` (1) | phoenix のみ。砂塵の前線より先に漂う塵が濃くなる描画上の演出 (シミュレーション外)。0 で省く |
| `droplets` (1) | rugeley のみ。レンズに付いた雨滴 (描画上の演出)。0 で省く |
| `albedo_ramps` (なし) | 場所で体積の散乱色を変える `[(軸, 色を使い切る座標, 使わない座標, 色)]`。軸は Blender 座標 (2 が高さ)。指定した shot だけノードが増える |
| `dense_albedo` (なし) | `(色, 下限, 上限)`。密度が下限から上限へ上がるほど散乱色をこの色にする (濃い煤の塊を黒くする)。指定した shot だけノードが増える |
| `bounces` / `step_scale` (1.0) | 体積の多重散乱回数 / レイマーチの刻み幅の倍率 (大きいほど速く粗い。全カテゴリ共通) |

主なオプション (`demo_pyro --help` に全て):

| オプション | 効果 |
|---|---|
| `--res N` / `--res-scale S` / `--substeps N` | 解像度と時間刻み |
| `--no-maccormack` | 移流をセミラグランジュにする (速いが細部がなまる) |
| `--no-multigrid` (`--pressure-iters N`) | 圧力を Red-Black GS にする |
| `--no-turbulence` / `--no-vorticity` / `--no-particles` | 乱流・渦度閉じ込め・粒子を切る |
| `--velocity` + `render_pyro.py --motion-blur` | 速度場も書き出してモーションブラーをかける |
| `--no-output` / `--report-residual` | 体積を書き出さない (速度計測) / 圧力残差と最大速度を表示 |
| `--no-parcels` / `--no-bodies` / `--no-cloth` | 爆発試験 (カテゴリ D) の追加要素を切る。既定はすべて有効 (shot に指定があるときだけ動く) |
| `--no-body-collisions` / `--no-body-break` | 破片どうしの衝突 (shot の `body_collisions`) と、強くぶつかった部材が折れる処理 (`body_break` [m/s]) を切る |
| `--no-upres` | 2 倍解像度のスカラー (下記) を切る。shot の `"features": {"upres": 0}` でも切れる |

追加要素 (`pyro/Lagrangian.h`) は流体と一方向に結合した CPU の計算で、液滴・土砂の塊 (`parcels`)、剛体の破片 (`bodies`)、XPBD の布 (`cloth`) を
shot の JSON に書くと有効になる。コマンドラインのほかに shot の `"features": {"parcels": 0, "bodies": 0, "cloth": 0, "collisions": 0, "break": 0}` でも切れる。
液滴は計算と描画の両方が重いので、`"parcel_res"` (密度格子の解像度) と `"parcel_substeps"` (1 フレームの刻み数) で調整する。

physics に `"upres": 2` がある shot は、密度・温度・炎を 2 倍解像度で移流して出力する (渦度に比例する格子以下の乱流を足し、大きな構造は元の計算に合わせる)。
計算は元の解像度のままで、GPU メモリ (約 1 GB)・計算時間・出力サイズが増える。`upres_turb` (細かい渦の強さ)、`upres_every` (何サブステップごとに進めるか。既定は 1 出力フレームに 1 回)、
`upres_shell` (表面の放射冷却) で調整する。`--velocity` と併用すると無効になる。描画の刻み幅はボクセルの大きさに合わせて自動で広げる。

出力は shot ごとに `frame_%04d.pyv` (空でない 8^3 タイルだけを half float で保存)、`particles_%04d.bin`、`shot.json`、`stats.json` (ms/step・GPU バッファ・RAM・出力サイズ)。
描画時間は `render_stats_<quality>.json` に残る。1 shot の出力は解像度とフレーム数により数百 MB から数 GB になる。

物理は `PyroEngine` の拡張経路 (`fx.enabled=true`, `src/core/PyroFx.h`) で、既存の `pyro_basic` などが使う既定の経路は変更していない。

- 温度は環境温度からの超過 [K]。燃料の一次反応から発熱・煤・体積膨張 (圧力投影の発散源)・炎を同時に作り、T^4 則の放射冷却をかける。
- 爆風は速度の直接指定に加えて、ソースの `expansion` (発散源 [1/s]) で膨張させる。
- 非圧縮ソルバなので衝撃波・爆轟は解けない (ダストリングはリング状のソースで表現)。建物の崩落は障害物 SDF を縮め、粉塵はソースで与える (部材の割れ方は解かない。飛ぶ破片は `bodies`)。
- 参照した映像の時間軸に合わせるため、shot によって `time_scale` (出力 1 秒あたりのシミュレーション秒) を変えている。
