#pragma once
#include <glm/glm.hpp>

// 座標系は Z-up (z が高さ、z=0 が地面)。
// PyroEngine の拡張機能 (爆発・火災・粉塵向け)。enabled=false (既定) なら PyroEngine の挙動・速度は一切変わらない。
// 温度は「環境温度からの超過分 [K]」、密度は煤/粉塵の濃度、燃料は化学量論比 1 を基準にした質量分率。

struct PyroFx {
  bool enabled = false; // init() の前に設定する (追加バッファの確保に必要)

  // ── 移流 ──
  bool macCormack = true; // MacCormack (速度・密度・温度・燃料)。false ならセミラグランジュ

  // ── 圧力投影 ──
  bool multigrid = true; // false なら従来の Red-Black GS (numPressureIters 回)
  int mgCycles   = 2;    // V サイクル回数
  int mgSmooth   = 2;    // 各レベルの前後スムージング回数
  int mgCoarse   = 24;   // 最粗レベルの反復回数

  // ── 燃焼 (burnRate>0 で有効) ──
  float burnRate   = 0.0f;    // 燃料の一次反応速度 [1/s]
  float ignitionK  = 200.0f;  // 発火温度 (超過 K)
  float heatK      = 1800.0f; // 燃料 1 の燃焼による温度上昇 [K]
  float maxTempK   = 2200.0f; // 断熱火炎温度の上限 (超過 K)
  float sootYield  = 0.6f;    // 燃料 1 あたりの煤
  float expansion  = 0.5f;    // 燃焼の体積膨張: 発散源 = expansion * 燃焼速度 [1/s]
  float flameGain  = 3.0f;    // 炎 (発光) の生成量
  float flameDecay = 10.0f;   // 炎の減衰 [1/s]
  float mixing     = 0.0f;    // 0..1: 燃焼を燃料と空気の混合で律速する割合 (0 なら一次反応のみ)

  // ── 熱・浮力・減衰 ──
  float buoyancy     = 0.0335f; // g/T_ambient [m/s^2/K]
  float buoyancySatK = 1200.0f; // 浮力の飽和温度 [K]
  float sootWeight   = 0.3f;    // 密度 1 あたりの下向き加速度 [m/s^2]
  float ambientK     = 293.0f;
  float cooling      = 0.6f;    // 放射冷却の速さ (絶対温度 1500K での [1/s], T^4 則)
  float coolingSoot  = 0.5f;    // 煤による放射の増加
  float tempDiss     = 0.1f;    // 混合冷却 [1/s]
  float densDiss     = 0.02f;
  float densDissCore = 2.0f;    // 濃い芯ほど減衰が遅い: diss/(1+core*dens)
  float fuelDiss     = 0.0f;

  // ── 乱流 (事前計算した curl noise。煙・炎のある所にのみ作用) ──
  float turbulence = 0.0f; // 加速度 [m/s^2]
  float turbScale  = 1.0f; // 渦の大きさ [m]
  float turbEvolve = 1.0f; // 時間変化の速さ

  // ── 安定化 (渦度閉じ込めは pc_.vorticityEps。煙・炎のある所にだけ作用する) ──
  float confinementMax = 25.0f;  // 渦度閉じ込めの加速度の上限 [m/s^2]
  float maxSpeed       = 120.0f; // 速度の上限 [m/s]

  // ── 風 ──
  glm::vec3 wind{0.0f}; // [m/s]
  float windRate = 0.0f; // 風速への緩和 [1/s] (0 で無効)
  float windShear = 0.0f; // この高さで全風速になる (0 で高さ依存なし)

  // ── 旋回 (火災旋風) ──
  glm::vec3 swirlCenter{0.0f}; // 鉛直軸 (+Z) の位置 (z は未使用)
  float swirl       = 0.0f; // 接線速度 [m/s] (0 で無効)。正 = +Z まわりの右ねじ (上から見て反時計回り)
  float swirlRadius = 1.0f; // コア半径 [m]
  float swirlHeight = 10.0f;
  float swirlInflow = 0.0f; // 流入速度 [m/s]
  float swirlUpdraft = 0.0f; // 軸上の上昇加速度 [m/s^2]
  float swirlRate   = 4.0f; // 緩和 [1/s]

  // ── 持続揚力 (大規模爆発の傘・粉塵柱の崩落対策) ──
  float lift = 0.0f, liftHeight = 0.0f, liftMaxVel = 2.0f;

  // ── 開境界スポンジ (側面と上面) ──
  int spongeCells  = 6;
  float spongeRate = 3.0f; // [1/s]

  // ── 安定成層 (キノコ雲の傘が圏界面で水平に広がる)。stratLapse=0 (既定) で無効 ──
  // 温度は環境の温位からの偏差とみなし、stratHeight より上では上昇 1m あたり stratLapse [K] だけ冷たくなる (dT'/dt = -w dθ/dz)。
  // ── 細部の強化 (どれも既定は無効) ──
  int upres        = 1;    // 2: 密度・温度・炎を 2 倍解像度で移流する (描画・出力用。init() の前に設定する)
  int upresEvery   = 1;    // step() 何回 (サブステップ込み) ごとに高解像度場を進めるか。出力の間隔に合わせると速い
  float upresTurb  = 1.0f; // 格子より細かい渦の強さ (渦度 × セル幅に対する倍率)
  float upresRate  = 4.0f; // 高解像度場の低周波成分を粗い計算へ寄せる速さ [1/s]
  float upresShell = 0.0f; // 高解像度場の表面の放射冷却 [1/s]
  float radOpacity = 0.0f; // >0: 放射冷却を放射が逃げる度合いで重み付けする (煤の消散係数 [1/m/密度])
  float radLength  = 0.6f; // 逃げる度合いを調べる距離 [m]
  float stratLapse  = 0.0f; // [K/m]
  float stratHeight = 0.0f; // [m]

  float time = 0.0f; // シミュレーション時刻 (乱流の時間変化用。step() が進める)
};

// 体積ソース (バースト・エミッタ・ダストリング・破片の煙跡などを統一して扱う)。step() ごとに PyroEngine::fxSources に入っているものを適用する。
struct PyroSource {
  enum Shape { Sphere = 0, Box = 1, Cylinder = 2, Ring = 3, Ellipsoid = 4 };
  int shape    = Sphere;
  bool set     = false; // true: 値を max で上書き (瞬間バースト)。false: 毎秒の供給量
  glm::vec3 center{0.0f};
  glm::vec3 size{1.0f}; // Sphere: x=半径 / Box: 半寸法 / Cylinder: x=半径,z=半高 (y は未使用) / Ring: x=大半径,y=管の半径,z=半高 / Ellipsoid: 各半径
  float density = 0.0f, temperature = 0.0f, fuel = 0.0f;
  float expansion = 0.0f; // 発散源 [1/s] (爆風の膨張。set でも供給でも毎ステップそのまま加算)
  glm::vec3 velocity{0.0f};
  float radial   = 0.0f; // 中心から外向きの速度 [m/s] (Ring は水平外向き)
  float velRate  = 0.0f; // 速度を目標へ寄せる速さ [1/s] (set のときは 0 より大きければ上書き)
  float noise    = 0.0f; // 形状の凹凸 (0..1)
  float breakup  = 0.0f; // 濃度の斑 (0..1)
  float noiseScale = 1.0f; // [m]
  float seed       = 0.0f;
};
