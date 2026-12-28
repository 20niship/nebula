#pragma once
#include <cstdint>

namespace nebula {

// PyroEngine の設定。温度は「環境温度からの超過分 [K]」、密度は煤/粉塵の濃度、燃料は化学量論比 1 を基準にした質量分率。
// 機能の flag はシェーダーの #define になる (off の機能はコードに含まれない)。
// 「init() 前」と書いた項目はバッファの確保に使うので、init() 後に変えると step() が例外を投げる。
// 浮力・風・乱流・旋回などの力は Force (core/Force.h) で加える。
struct PyroConfig {
  // ── 場 ──
  bool scalars    = true; // init() 前。false なら速度場だけ (密度・温度・燃料・炎を持たない)
  bool vorticity  = true; // init() 前。渦度閉じ込め (curl のバッファ)
  bool combustion = true; // 燃料の燃焼 (scalars が必要)
  bool expansion  = true; // init() 前。Emitter と燃焼の体積膨張を圧力投影の発散源にする
  bool macCormack = true; // init() 前。false ならセミラグランジュ
  bool multigrid  = true; // init() 前。false なら Red-Black GS を pressureIters 回
  int upres       = 1;    // init() 前。2: 密度・温度・炎を 2 倍解像度で移流する (描画・出力用)

  // ── 後処理 ──
  bool dissipation = true;  // 密度・燃料の減衰と混合冷却
  bool cooling     = true;  // 放射冷却 (T^4 則)
  bool radEscape   = false; // 放射冷却を放射の逃げやすさで重み付け
  bool stratify    = false; // 安定成層
  bool sponge      = true;  // 開境界の吸収層 (側面と上面)
  bool groundBlock = true;  // 最下段で下向きの速度を止める

  // ── ステップ ──
  int substeps             = 1;
  int pressureIters        = 40;                     // multigrid=false のときの Red-Black GS の回数
  int mgCycles             = 2;                      // V サイクル回数
  int mgSmooth             = 2;                      // 各レベルの前後の反復回数
  int mgCoarse             = 24;                     // 最粗レベルの反復回数
  uint32_t openBoundaryMask = 1 | 2 | 4 | 8 | 32;    // bit0..5 = -x,+x,-y,+y,-z,+z。領域外の圧力を 0 とする

  // ── 燃焼 ──
  float burnRate   = 3.0f;    // 燃料の一次反応速度 [1/s]
  float ignitionK  = 200.0f;  // 発火温度
  float heatK      = 1800.0f; // 燃料 1 の燃焼による温度上昇
  float maxTempK   = 2200.0f; // 火炎温度の上限
  float sootYield  = 0.6f;    // 燃料 1 あたりの煤
  float expansionRate = 0.5f; // 燃焼の体積膨張: 発散源 = expansionRate * 燃焼速度
  float flameGain  = 3.0f;    // 炎 (発光) の生成量
  float flameDecay = 10.0f;   // 炎の減衰 [1/s]
  float mixing     = 0.0f;    // 0..1: 燃焼を燃料と空気の混合で律速する割合 (0 なら一次反応のみ)

  // ── 安定化 ──
  float vorticityEps   = 4.0f;   // 渦度閉じ込めの強さ (煙・炎のある所にだけ作用)
  float confinementMax = 25.0f;  // その加速度の上限 [m/s^2]
  float maxSpeed       = 120.0f; // 速度の上限 [m/s] (0 で無効)

  // ── 熱・減衰 ──
  float ambientK     = 293.0f;
  float coolingRate  = 0.6f; // 放射冷却の速さ (絶対温度 1500K での [1/s])
  float coolingSoot  = 0.5f; // 煤による放射の増加
  float tempDiss     = 0.1f; // 混合冷却 [1/s]
  float densDiss     = 0.02f;
  float densDissCore = 2.0f; // 濃い芯ほど減衰が遅い: diss/(1+core*dens)
  float fuelDiss     = 0.0f;
  int spongeCells    = 6;
  float spongeRate   = 3.0f; // [1/s]
  float stratLapse   = 0.0f; // [K/m]: stratHeight より上では上昇 1m あたりこれだけ冷える (キノコ雲の傘)
  float stratHeight  = 0.0f; // [m]
  float radOpacity   = 0.0f; // 煤の消散係数 [1/m/密度] (radEscape)
  float radLength    = 0.6f; // 逃げる度合いを調べる距離 [m]

  // ── 高解像度場 (upres=2) ──
  // sparseUpres: 高解像度場 6 本 (密度・温度・炎 × A/B、密では 192 B/cell) を
  // active-brick 8^3 (粗格子 4^3) + dense brick-map の疎表現で確保する。
  // 確保 brick は既存 hiMask のある粗セルを含む brick のみで、欠落 brick の読みは
  // 正確に 0。容量が足りれば密 upres とビット一致する。容量超過時は既存 brick を
  // 優先して保持し、新規 brick のうち brick 添字の大きい側から落とす
  // (落とした数は sparseUpresStats().overflowBricks で検出できる)。
  // sparse on では getOutput*Buffer() は例外を投げる。密場が要る場合は
  // materializeOutput() か sparseUpresInfo() の疎表現を直接使うこと。
  // upresExact: upres の移流・補正で融合積和を禁止し、密と疎がビット一致する丸めにする。
  // sparseUpres on では常に有効。密で true にすると既定 (false) と最下位ビット程度の差が出る。
  bool upresExact            = false;
  bool sparseUpres           = false; // init() 前。upres=2 が必要
  float sparseUpresCapacity  = 0.35f; // init() 前。全 brick 数に対する確保割合 (0,1]。1.0 で全 brick 確保
  int upresEvery   = 1;    // step() 何回 (サブステップ込み) ごとに進めるか
  float upresTurb  = 1.0f; // 格子より細かい渦の強さ
  float upresRate  = 4.0f; // 低周波成分を粗い計算へ寄せる速さ [1/s]
  float upresShell = 0.0f; // 表面の放射冷却 [1/s]
};

} // namespace nebula
