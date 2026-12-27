// lbm_phase1_bench: Phase 1 (性能) 原因切り分けベンチ + 壁・固体ケース。
//
// D3Q19 BGK・周期境界の空箱 (periodic_box) を基準に、AA/AB × FP32/FP16 へ
// 要因を 1 つずつ無効化した variant を define (LBMEngine::benchDefines) で
// 切り替えて計測する。無効化 variant は物理結果が正しくなくてよい
// (メモリアクセス/演算の切り分け専用)。既定構成 (base) は従来どおりの
// 結果・速度になる。
//
// 壁・固体ケース (--cases wall): cavity_still / cavity_lid (全壁)、
// channel (周期 1 軸 + 壁 2 軸)、cylinder_periodic (固体円柱 + 周期)、
// cylinder_zouhe (固体円柱 + Zou-He 入口出口 + 壁)、sphere_periodic
// (球固体 + 周期)。壁・固体に接する流体セルは slow path を通るため、
// ケースごとに slow セル比率 (ホスト幾何カウント【理論】、fast 印なし
// 流体セル / 全流体セル) と混合 subgroup 比率 (32 lane 連続 dispatch
// 前提【理論】) を CSV へ出す。対策 variant wall_lean
// (LBM_BENCH_WALL_LEAN、結果は base と一致する想定) も測れる。
// 解釈方法は docs/LBM_phase1_bench_ja.md §9 を参照。
//
// 使い方: scripts/lbm_phase1_bench.py がビルドから集計まで 1 コマンドで行う
// (--wall で壁・固体プリセット)。直接実行も可:
//   ./build/lbm_phase1_bench --n 256 --steps 30 --reps 5
//   ./build/lbm_phase1_bench --cases wall --variants base,wall_lean
#include "core/Collider.h"
#include "core/Emitter.h"
#include "engine/lbm/LBMEngine.h"
#include "helpers/HeadlessCtx.h"
#include <argparse/argparse.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

static const std::string SHADER_DIR_STR = SHADER_DIR;

struct Args : public argparse::Args {
  int& n = kwarg("n", "cubic grid size (256 = Phase 1 baseline)").set_default(256);
  int& steps = kwarg("steps", "steps per rep").set_default(30);
  int& reps = kwarg("reps", "repetitions (median)").set_default(5);
  int& warmup = kwarg("warmup", "warmup steps before timing").set_default(10);
  bool& quick = flag("quick", "smoke run: n=64, steps=5, reps=2 (lavapipe 等)");
  std::string& out = kwarg("out", "CSV output path").set_default(std::string("lbm_phase1_bench.csv"));
  std::string& only = kwarg("only", "run only configs whose name contains this substring")
                          .set_default(std::string(""));
  std::string& cases = kwarg("cases", "comma list: periodic_box,cavity_still,cavity_lid,"
                                       "channel,cylinder_periodic,cylinder_zouhe,"
                                       "sphere_periodic | wall | all")
                           .set_default(std::string("periodic_box"));
  std::string& variants_arg = kwarg("variants", "comma list of exact variant names "
                                                "(overrides per-case applicability)")
                                  .set_default(std::string(""));
  double& peak_gbs = kwarg("peak-gbs", "GPU peak bandwidth [GB/s] for efficiency column")
                         .set_default(360.0); // RTX 3060
  double& ref_fp32 = kwarg("ref-fp32-mlups", "reference MLUPS for FP32 ratio (FluidX3D peak, user-measured)")
                         .set_default(1984.0);
  double& ref_fp16 = kwarg("ref-fp16-mlups", "reference MLUPS for FP16 ratio (FluidX3D peak, user-measured)")
                         .set_default(3557.0);
};

struct Variant {
  const char* name;
  std::vector<std::string> defines; // benchDefines
  bool collider = false;            // 球 Collider を有効化
  bool skipColliderPass = false;
  bool emitter = false; // 球 Emitter を有効化
  bool skipEmitterPass = false;
  bool fp16Only = false;
  const char* note;
};

static std::vector<Variant> variants() {
  return {
      {"base", {}, false, false, false, false, false, "既定構成 (切り分けの基準)"},
      {"no_flags", {"LBM_BENCH_NO_FLAGS"}, false, false, false, false, false,
       "flags 読み省略 (全セル内部セル扱い)"},
      {"flags_read_all_fast", {"LBM_BENCH_FLAGS_READ_ALL_FAST"}, false, false, false, false,
       false, "flags は読むが全セル fast 扱い (slow path は消える)"},
      {"flags_const_slow_kept", {"LBM_BENCH_FLAGS_CONST_SLOW_KEPT"}, false, false, false,
       false, false, "flags は定数だが slow path を保持 (到達しない分岐)"},
      {"split_slow_pipeline", {"LBM_BENCH_SPLIT_PIPELINE"}, false, false, false, false,
       false, "fast/slow を別 pipeline・別 dispatch (結果は base と一致)"},
      {"no_fastpath", {"LBM_BENCH_NO_FASTPATH"}, false, false, false, false, false,
       "内部セル fast path 無効 (全セル境界処理経路)"},
      {"no_periodic_fast", {"LBM_BENCH_NO_PERIODIC_FAST"}, false, false, false, false, false,
       "周期端セルを fast path に入れない従来動作 (Phase 1 修正の効果切り分け)"},
      {"no_collide", {"LBM_BENCH_NO_COLLIDE"}, false, false, false, false, false,
       "衝突演算省略 (streaming の読み書きのみ)"},
      {"no_read", {"LBM_BENCH_NO_READ"}, false, false, false, false, false,
       "人口読み省略 (衝突+書きのみ)"},
      {"no_write", {"LBM_BENCH_NO_WRITE"}, false, false, false, false, false,
       "人口書き省略 (読み+衝突のみ)"},
      {"self_write", {"LBM_BENCH_SELF_WRITE"}, false, false, false, false, false,
       "近傍でなく自セルへ書く (書き込み散らばりの影響)"},
      {"no_fp16_convert", {"LBM_BENCH_NO_FP16_CONVERT"}, false, false, false, false, true,
       "half 変換 (packed は atomic 含む) 省略"},
      {"wg32", {"LBM_WORKGROUP=32"}, false, false, false, false, false, "workgroup 32"},
      {"wg64", {"LBM_WORKGROUP=64"}, false, false, false, false, false, "workgroup 64"},
      {"wg128", {"LBM_WORKGROUP=128"}, false, false, false, false, false, "workgroup 128"},
      {"wg512", {"LBM_WORKGROUP=512"}, false, false, false, false, false, "workgroup 512"},
      {"collider_on", {}, true, false, false, false, false,
       "球 Collider 有効 (flags 再構築は物体 AABB dispatch が既定)"},
      {"collider_full", {"LBM_BENCH_COLLIDER_FULL"}, true, false, false, false, false,
       "球 Collider 有効、flags 再構築を全領域 dispatch に戻す (結果は collider_on と一致)"},
      {"collider_pass_skip", {}, true, true, false, false, false,
       "Collider 有効だが flags 再構築 pass を止める (pass コスト分離)"},
      {"collider_no_wallvel", {"LBM_BENCH_NO_WALLVEL"}, true, false, false, false, false,
       "Collider 有効だが step の壁速度読みを止める"},
      {"emitter_on", {}, false, false, true, false, false, "球 Emitter 有効 (emit pass)"},
      {"emitter_pass_skip", {}, false, false, true, true, false,
       "Emitter 有効だが emit pass を止める (pass コスト分離)"},
      {"wall_lean", {"LBM_BENCH_WALL_LEAN"}, false, false, false, false, false,
       "壁・固体対策試作: slow path オフセット添字化 + 壁面のみ印で近傍 flag 読み省略 "
       "(結果は base と一致する想定)"},
      {"wall_lean_wg64", {"LBM_BENCH_WALL_LEAN", "LBM_WORKGROUP=64"}, false, false, false,
       false, false, "wall_lean + workgroup 64"},
      {"wg256", {"LBM_WORKGROUP=256"}, false, false, false, false, false,
       "workgroup 256 明示 (base と同一構成、再現性確認用)"},
  };
}

// ── 壁・固体ケース ──────────────────────────────────────────────────────────
struct CaseDef {
  const char* name;
  bool wallMain; // true: 壁 variant 一式、false: 代表 variant のみ (periodic_box 除く)
};

static std::vector<CaseDef> allCases() {
  return {
      {"periodic_box", false},     {"cavity_still", false}, {"cavity_lid", true},
      {"channel", true},           {"cylinder_periodic", true},
      {"cylinder_zouhe", true},    {"sphere_periodic", false},
  };
}

static std::vector<std::string> splitComma(const std::string& s) {
  std::vector<std::string> out;
  size_t pos = 0;
  while(pos <= s.size()) {
    const size_t comma = s.find(',', pos);
    const std::string tok =
        s.substr(pos, comma == std::string::npos ? comma : comma - pos);
    if(!tok.empty()) out.push_back(tok);
    if(comma == std::string::npos) break;
    pos = comma + 1;
  }
  return out;
}

static std::vector<CaseDef> selectCases(const std::string& arg) {
  std::vector<CaseDef> out;
  for(const std::string& tok : splitComma(arg)) {
    if(tok == "wall" || tok == "all") {
      for(const CaseDef& c : allCases())
        if(tok == "all" || std::string(c.name) != "periodic_box") out.push_back(c);
      continue;
    }
    bool found = false;
    for(const CaseDef& c : allCases())
      if(tok == c.name) { out.push_back(c); found = true; }
    if(!found) throw std::runtime_error("unknown case: " + tok);
  }
  if(out.empty()) throw std::runtime_error("no cases selected");
  return out;
}

// ケース適用 variant (variants 引数で明示指定した場合はこの制限を外す)。
// periodic_box は従来 variant 一式 (wall_lean 系は slow セルが無く無意味)。
// 壁・固体主ケースは base / 対策 / 上限 (flags_read_all_fast) / wg / split、
// 副ケース (cavity_still: cavity_lid と slow 比率同一、sphere_periodic:
// 固体のみ) は代表 variant に絞る。
static bool variantApplies(const std::string& caseName, bool wallMain,
                           const std::string& variant) {
  const bool wallVariant = variant == "wall_lean" || variant == "wall_lean_wg64" ||
                           variant == "wg256";
  if(caseName == "periodic_box") return !wallVariant;
  if(wallMain)
    return variant == "base" || variant == "wall_lean" ||
           variant == "wall_lean_wg64" || variant == "flags_read_all_fast" ||
           variant == "wg32" || variant == "wg64" || variant == "wg256" ||
           variant == "split_slow_pipeline";
  return variant == "base" || variant == "wall_lean" ||
         variant == "flags_read_all_fast" || variant == "wg64";
}

struct CaseSetup {
  lbm::Config cfg; // streaming/storage は呼び出し側で上書き
  std::vector<uint8_t> mask;
  std::array<double, 3> initU{0.01, 0.0, 0.0};
  // 幾何カウント【理論】(base 構成の fast 印判定をホストで再現)
  size_t fluidCells = 0, slowCells = 0, wallOnlySlowCells = 0;
  double slowRatio = 0.0, slowRatioTheoretical = 0.0;
  double mixedSubgroup32Ratio = 0.0; // 32 lane 連続 dispatch 前提
};

static CaseSetup makeCase(const std::string& name, int n) {
  CaseSetup cs;
  lbm::Config& cfg = cs.cfg;
  cfg.lattice = lbm::Lattice::D3Q19;
  cfg.nx = cfg.ny = cfg.nz = n;
  cfg.collision = lbm::Collision::BGK;
  cfg.tau = 0.8;
  cs.mask.assign(static_cast<size_t>(n) * n * n, 0);
  const double r = n / 8.0; // 円柱・球半径 (256^3 で 32)
  auto solidCylinder = [&] {
    for(int z = 0; z < n; ++z)
      for(int y = 0; y < n; ++y)
        for(int x = 0; x < n; ++x) {
          const double dx = x + 0.5 - n / 2.0, dy = y + 0.5 - n / 2.0;
          if(dx * dx + dy * dy < r * r)
            cs.mask[static_cast<size_t>(x) + n * (y + static_cast<size_t>(n) * z)] = 1;
        }
  };
  if(name == "periodic_box") {
    cfg.periodic = {true, true, true};
    cs.slowRatioTheoretical = 0.0;
  } else if(name == "cavity_still" || name == "cavity_lid") {
    cfg.periodic = {false, false, false};
    if(name == "cavity_lid") {
      cfg.faces[5].velocity = {0.05, 0.0, 0.0}; // +z 面 (蓋) 移動壁
      cs.initU = {0.0, 0.0, 0.0};
    }
    const double inner = (n - 2.0) / n;
    cs.slowRatioTheoretical = 1.0 - inner * inner * inner;
  } else if(name == "channel") {
    cfg.periodic = {true, false, false};
    cfg.bodyForce = {1e-5, 0.0, 0.0};
    const double inner = (n - 2.0) / n;
    cs.slowRatioTheoretical = 1.0 - inner * inner;
  } else if(name == "cylinder_periodic") {
    cfg.periodic = {true, true, true};
    cfg.bodyForce = {1e-5, 0.0, 0.0};
    solidCylinder();
    // 近似【理論】: 固体隣接帯を半径 r..r+1.2 の円環とみなす
    const double band = 3.141592653589793 * ((r + 1.2) * (r + 1.2) - r * r);
    const double fluidPerLayer = static_cast<double>(n) * n - 3.141592653589793 * r * r;
    cs.slowRatioTheoretical = band / fluidPerLayer;
  } else if(name == "cylinder_zouhe") {
    cfg.periodic = {false, false, true};
    cfg.faces[0].type = lbm::FaceBC::ZouHeVelocity;
    cfg.faces[0].velocity = {0.05, 0.0, 0.0};
    cfg.faces[1].type = lbm::FaceBC::ZouHeDensity;
    cfg.faces[1].density = 1.0;
    cs.initU = {0.05, 0.0, 0.0};
    solidCylinder();
    // 近似【理論】: x/y 面層 (和集合) + 円柱隣接帯 (重なり無視)
    const double inner = (n - 2.0) / n;
    const double band = 3.141592653589793 * ((r + 1.2) * (r + 1.2) - r * r);
    const double fluidPerLayer = static_cast<double>(n) * n - 3.141592653589793 * r * r;
    cs.slowRatioTheoretical = (1.0 - inner * inner) + band / fluidPerLayer;
  } else if(name == "sphere_periodic") {
    cfg.periodic = {true, true, true};
    cfg.bodyForce = {1e-5, 0.0, 0.0};
    for(int z = 0; z < n; ++z)
      for(int y = 0; y < n; ++y)
        for(int x = 0; x < n; ++x) {
          const double dx = x + 0.5 - n / 2.0, dy = y + 0.5 - n / 2.0,
                       dz = z + 0.5 - n / 2.0;
          if(dx * dx + dy * dy + dz * dz < r * r)
            cs.mask[static_cast<size_t>(x) + n * (y + static_cast<size_t>(n) * z)] = 1;
        }
    // 近似【理論】: 固体隣接殻を半径 r..r+1.2 の球殻とみなす
    const double pi = 3.141592653589793;
    const double shell = 4.0 / 3.0 * pi * (std::pow(r + 1.2, 3) - r * r * r);
    const double fluid = std::pow(static_cast<double>(n), 3) - 4.0 / 3.0 * pi * r * r * r;
    cs.slowRatioTheoretical = shell / fluid;
  } else {
    throw std::runtime_error("unknown case: " + name);
  }

  // slow / 壁面のみ slow / 混合 subgroup の幾何カウント【理論】。
  // fast 判定はホスト flags 構築 (全近傍流体、周期端は巻き戻し先で判定、
  // 周期軸寸法 <= 2*最大速度では fast に入れない) の再現。
  const lbm::LatticeInfo& info = lbm::latticeInfo(lbm::Lattice::D3Q19);
  std::vector<uint8_t> cellKind(cs.mask.size(), 0); // 0=固体 1=fast流体 2=slow流体
  for(int z = 0; z < n; ++z)
    for(int y = 0; y < n; ++y)
      for(int x = 0; x < n; ++x) {
        const size_t idx = static_cast<size_t>(x) + n * (y + static_cast<size_t>(n) * z);
        if(cs.mask[idx]) continue;
        ++cs.fluidCells;
        bool fast = true, wallOnly = true;
        const int g[3] = {x, y, z};
        for(const auto& e : info.e) {
          bool outsideNonPeriodic = false, crossesPeriodic = false;
          int w[3];
          for(int axis = 0; axis < 3; ++axis) {
            const int ng = g[axis] + e[axis];
            w[axis] = ((ng % n) + n) % n;
            if(ng >= 0 && ng < n) continue;
            if(cfg.periodic[axis]) crossesPeriodic = true;
            else outsideNonPeriodic = true;
          }
          if(outsideNonPeriodic) { fast = false; continue; }
          if(crossesPeriodic && n <= 2 * info.maxSpeed) fast = false;
          if(cs.mask[static_cast<size_t>(w[0]) +
                     n * (w[1] + static_cast<size_t>(n) * w[2])]) {
            fast = false;
            wallOnly = false;
          }
        }
        cellKind[idx] = fast ? 1 : 2;
        if(!fast) {
          ++cs.slowCells;
          if(wallOnly) ++cs.wallOnlySlowCells;
        }
      }
  cs.slowRatio = cs.fluidCells ? static_cast<double>(cs.slowCells) / cs.fluidCells : 0.0;
  size_t mixed = 0, groups = 0;
  for(size_t base = 0; base < cellKind.size(); base += 32) {
    bool hasFast = false, hasSlow = false;
    for(size_t k = base; k < std::min(base + 32, cellKind.size()); ++k) {
      hasFast = hasFast || cellKind[k] == 1;
      hasSlow = hasSlow || cellKind[k] == 2;
    }
    ++groups;
    if(hasFast && hasSlow) ++mixed;
  }
  cs.mixedSubgroup32Ratio = groups ? static_cast<double>(mixed) / groups : 0.0;
  return cs;
}


int main(int argc, char* argv[]) {
  auto args = argparse::parse<Args>(argc, argv);
  if(args.quick) {
    if(args.n == 256) args.n = 64;
    if(args.steps == 30) args.steps = 5;
    if(args.reps == 5) args.reps = 2;
    if(args.warmup == 10) args.warmup = 3;
  }
  try {
    HeadlessCtx ctx;
    ctx.init();
    std::printf("device fp16NativeSupported=%d n=%d steps=%d reps=%d warmup=%d\n",
                ctx.supportsFp16Native ? 1 : 0, args.n, args.steps, args.reps, args.warmup);
    std::printf("note: lavapipe (CPU software Vulkan) の数値は実 GPU 性能ではない\n");

    std::ofstream csv(args.out);
    // 従来列は順序・意味とも互換。壁・固体ケース列は末尾へ追加する。
    csv << "config,streaming,storage,fp16_native,variant,defines,n,cells,steps,reps,"
           "mlups_median,mlups_min,mlups_max,bytes_per_step_theoretical,"
           "bandwidth_gbs_theoretical,peak_gbs,bandwidth_efficiency_pct,"
           "ref_mlups,ref_ratio_pct,allocated_bytes_per_cell,note,"
           "case,fluid_cells,slow_cells,slow_ratio,slow_ratio_theoretical,"
           "wall_only_slow_cells,wall_only_slow_ratio,"
           "mixed_subgroup32_ratio_theoretical,mlups_fluid_median\n";

    const int n = args.n;
    const std::vector<CaseDef> caseList = selectCases(args.cases);
    const std::vector<std::string> variantFilter = splitComma(args.variants_arg);
    std::map<std::string, CaseSetup> caseCache;
    for(const CaseDef& caseDef : caseList) {
      const CaseSetup& cs = caseCache
                                .emplace(caseDef.name, makeCase(caseDef.name, n))
                                .first->second;
      std::printf("case %-18s fluid=%zu slow=%zu (%.3f%%, 理論 %.3f%%) "
                  "wall_only_slow=%zu mixed32=%.3f%%\n",
                  caseDef.name, cs.fluidCells, cs.slowCells, cs.slowRatio * 100.0,
                  cs.slowRatioTheoretical * 100.0, cs.wallOnlySlowCells,
                  cs.mixedSubgroup32Ratio * 100.0);
      for(lbm::Streaming streaming : {lbm::Streaming::AA, lbm::Streaming::AB}) {
       for(lbm::Storage storage : {lbm::Storage::FP32, lbm::Storage::FP16}) {
        for(const Variant& v : variants()) {
          if(v.fp16Only && storage != lbm::Storage::FP16) continue;
          if(variantFilter.empty()) {
            if(!variantApplies(caseDef.name, caseDef.wallMain, v.name)) continue;
          } else if(std::find(variantFilter.begin(), variantFilter.end(),
                              std::string(v.name)) == variantFilter.end()) {
            continue;
          }
          const char* streamingName = streaming == lbm::Streaming::AA ? "AA" : "AB";
          const char* storageName = storage == lbm::Storage::FP16 ? "FP16" : "FP32";
          // periodic_box は従来の config 名 (AA_FP32_base 等) を維持する
          const std::string config =
              std::string(streamingName) + "_" + storageName + "_" +
              (std::string(caseDef.name) == "periodic_box"
                   ? std::string(v.name)
                   : std::string(caseDef.name) + "_" + v.name);
          if(!args.only.empty() && config.find(args.only) == std::string::npos) continue;

          lbm::Config cfg = cs.cfg;
          cfg.streaming = streaming;
          cfg.storage = storage;

          LBMEngine engine;
          engine.config = cfg;
          engine.benchDefines = v.defines;
          engine.benchSkipColliderPass = v.skipColliderPass;
          engine.benchSkipEmitterPass = v.skipEmitterPass;
          engine.setSolidMask(cs.mask);
          engine.initializeUniform(1.0, cs.initU);
          if(v.emitter) {
            auto emitter = std::make_shared<SphereEmitter>();
            emitter->center = {0.5f * n, 0.5f * n, 0.5f * n}; // cellSize=1 [m]
            emitter->radius = 0.125f * n;
            emitter->inflowVelocity = {0.01f, 0.0f, 0.0f};
            emitter->velRate = 1.0f;
            emitter->step_count = 0; // 無限
            engine.addEmitter(emitter);
          }
          engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool,
                      ctx.computeQueue, SHADER_DIR_STR, ctx.supportsFp16Native);
          if(v.collider) {
            ColliderSet cols;
            cols.addSphere({0.5f * n, 0.5f * n, 0.5f * n}, 0.125f * n, 0.3f, 0.0f,
                           {0.001f, 0.0f, 0.0f});
            engine.setColliders(cols);
          }
          const auto mem = engine.memoryReport();

          // ウォームアップ (パイプライン生成・キャッシュ・クロック安定化)
          {
            VkCommandBuffer cmd = ctx.beginCmd();
            engine.step(cmd, args.warmup);
            ctx.submitCmd(cmd);
          }
          std::vector<double> mlups;
          for(int rep = 0; rep < args.reps; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            VkCommandBuffer cmd = ctx.beginCmd();
            engine.step(cmd, args.steps);
            ctx.submitCmd(cmd); // submit + wait
            const auto t1 = std::chrono::steady_clock::now();
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            mlups.push_back(static_cast<double>(engine.cells()) * args.steps / sec / 1e6);
          }
          std::sort(mlups.begin(), mlups.end());
          const double median = mlups[mlups.size() / 2];
          // 理論帯域: 人口読み書きのみ 2*Q*格納B (D3Q19: FP32 152 / FP16 76)。
          // flags・壁速度・Collider pass の流量は含まない (解釈ガイド参照)。
          const double bytesPerStep = 2.0 * 19 * (storage == lbm::Storage::FP16 ? 2 : 4);
          const double bwGbs = median * bytesPerStep / 1000.0;
          const double effPct = bwGbs / args.peak_gbs * 100.0;
          const double ref = storage == lbm::Storage::FP16 ? args.ref_fp16 : args.ref_fp32;

          std::string defines;
          for(size_t i = 0; i < v.defines.size(); ++i)
            defines += (i ? ";" : "") + v.defines[i];
          if(defines.empty()) defines = "-";

          std::printf("%-40s %9.2f MLUPS  (min %.2f max %.2f)  bw %.1f GB/s eff %.1f%%  "
                      "ref比 %.1f%%  slow %.3f%%\n",
                      config.c_str(), median, mlups.front(), mlups.back(), bwGbs, effPct,
                      median / ref * 100.0, cs.slowRatio * 100.0);
          csv << config << "," << streamingName << "," << storageName << ","
              << (engine.fp16Native() ? 1 : 0) << "," << v.name << "," << defines << "," << n
              << "," << engine.cells() << "," << args.steps << "," << args.reps << "," << median
              << "," << mlups.front() << "," << mlups.back() << "," << bytesPerStep << ","
              << bwGbs << "," << args.peak_gbs << "," << effPct << "," << ref << ","
              << median / ref * 100.0 << "," << mem.allocatedBytesPerCell << "," << v.note
              << "," << caseDef.name << "," << cs.fluidCells << "," << cs.slowCells << ","
              << cs.slowRatio << "," << cs.slowRatioTheoretical << ","
              << cs.wallOnlySlowCells << ","
              << (cs.fluidCells
                      ? static_cast<double>(cs.wallOnlySlowCells) / cs.fluidCells
                      : 0.0)
              << "," << cs.mixedSubgroup32Ratio << ","
              << median * static_cast<double>(cs.fluidCells) / engine.cells() << "\n";
          csv.flush();
          engine.cleanup();
        }
       }
      }
    }
    std::printf("wrote %s\n", args.out.c_str());
    ctx.cleanup();
  } catch(const std::exception& e) {
    std::fprintf(stderr, "Fatal: %s\n", e.what());
    return 1;
  }
  return 0;
}
