// lbm_phase1_bench: Phase 1 (性能) 原因切り分けベンチ。
//
// D3Q19 BGK・周期境界の空箱を基準に、AA/AB × FP32/FP16 へ要因を 1 つずつ
// 無効化した variant を define (LBMEngine::benchDefines) で切り替えて計測する。
// 無効化 variant は物理結果が正しくなくてよい (メモリアクセス/演算の
// 切り分け専用)。既定構成 (base) は従来どおりの結果・速度になる。
// 解釈方法は docs/LBM_phase1_bench_ja.md を参照。
//
// 使い方: scripts/lbm_phase1_bench.py がビルドから集計まで 1 コマンドで行う。
// 直接実行も可: ./build/lbm_phase1_bench --n 256 --steps 30 --reps 5
#include "core/Collider.h"
#include "core/Emitter.h"
#include "engine/LBMEngine.h"
#include "helpers/HeadlessCtx.h"
#include <argparse/argparse.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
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
  };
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
    csv << "config,streaming,storage,fp16_native,variant,defines,n,cells,steps,reps,"
           "mlups_median,mlups_min,mlups_max,bytes_per_step_theoretical,"
           "bandwidth_gbs_theoretical,peak_gbs,bandwidth_efficiency_pct,"
           "ref_mlups,ref_ratio_pct,allocated_bytes_per_cell,note\n";

    const int n = args.n;
    for(lbm::Streaming streaming : {lbm::Streaming::AA, lbm::Streaming::AB}) {
      for(lbm::Storage storage : {lbm::Storage::FP32, lbm::Storage::FP16}) {
        for(const Variant& v : variants()) {
          if(v.fp16Only && storage != lbm::Storage::FP16) continue;
          const char* streamingName = streaming == lbm::Streaming::AA ? "AA" : "AB";
          const char* storageName = storage == lbm::Storage::FP16 ? "FP16" : "FP32";
          const std::string config =
              std::string(streamingName) + "_" + storageName + "_" + v.name;
          if(!args.only.empty() && config.find(args.only) == std::string::npos) continue;

          lbm::Config cfg;
          cfg.lattice = lbm::Lattice::D3Q19;
          cfg.nx = cfg.ny = cfg.nz = n;
          cfg.collision = lbm::Collision::BGK;
          cfg.streaming = streaming;
          cfg.storage = storage;
          cfg.tau = 0.8;
          cfg.periodic = {true, true, true};

          LBMEngine engine;
          engine.config = cfg;
          engine.benchDefines = v.defines;
          engine.benchSkipColliderPass = v.skipColliderPass;
          engine.benchSkipEmitterPass = v.skipEmitterPass;
          engine.initializeUniform(1.0, {0.01, 0.0, 0.0});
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

          std::printf("%-28s %9.2f MLUPS  (min %.2f max %.2f)  bw %.1f GB/s eff %.1f%%  "
                      "ref比 %.1f%%\n",
                      config.c_str(), median, mlups.front(), mlups.back(), bwGbs, effPct,
                      median / ref * 100.0);
          csv << config << "," << streamingName << "," << storageName << ","
              << (engine.fp16Native() ? 1 : 0) << "," << v.name << "," << defines << "," << n
              << "," << engine.cells() << "," << args.steps << "," << args.reps << "," << median
              << "," << mlups.front() << "," << mlups.back() << "," << bytesPerStep << ","
              << bwGbs << "," << args.peak_gbs << "," << effPct << "," << ref << ","
              << median / ref * 100.0 << "," << mem.allocatedBytesPerCell << "," << v.note
              << "\n";
          csv.flush();
          engine.cleanup();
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
