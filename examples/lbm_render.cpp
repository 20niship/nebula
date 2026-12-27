// lbm_render: GPU レンダリング (Phase 3) の headless example。
// チャネル内球まわり流れを回し、場全体を readback せず GPU 上で
// レイマーチングして PNG を出す (速度体積描画 + Q 値等値面)。
// .vti / PyVista 経路 (examples/lbm_view.py) は従来どおり使える。
//
// 各方式を --repeat 回描画し、初回 (pipeline 生成・バッファ確保込み)
// と 2 回目以降 (定常) を分けて内訳を表示する。初回だけ遅い場合は
// pipeline 生成 (shaderc 実行時コンパイル + ドライバ JIT) が支配的で、
// --prepare を付けると生成を描画前に済ませる。GPU タイムスタンプが
// 使えるデバイスでは Q プリパス / レイマーチングの GPU 時間も出す。
#include "LbmExampleCommon.h"
#include <argparse/argparse.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace nebula;

struct Args : public argparse::Args {
  int& nx = kwarg("nx", "grid size x").set_default(96);
  int& ny = kwarg("ny", "grid size y").set_default(48);
  int& nz = kwarg("nz", "grid size z").set_default(48);
  float& diameter = kwarg("diameter", "sphere diameter [cells]").set_default(16.0f);
  float& re = kwarg("re", "Reynolds number (diameter based)").set_default(100.0f);
  float& u_in = kwarg("u-in", "inlet velocity").set_default(0.06f);
  int& steps = kwarg("steps", "time steps").set_default(1200);
  std::string& lattice = kwarg("lattice", "3D lattice").set_default(std::string("d3q19"));
  std::string& collision = kwarg("collision", "bgk/trt/regularized").set_default(std::string("trt"));
  std::string& streaming = kwarg("streaming", "aa/ab").set_default(std::string("aa"));
  std::string& storage = kwarg("storage", "fp32/fp16").set_default(std::string("fp32"));
  std::string& mode = kwarg("mode", "volume/qiso/both").set_default(std::string("both"));
  int& width = kwarg("width", "image width [pixel]").set_default(640);
  int& height = kwarg("height", "image height [pixel]").set_default(400);
  float& azimuth = kwarg("azimuth", "camera azimuth [deg]").set_default(-35.0f);
  float& elevation = kwarg("elevation", "camera elevation [deg]").set_default(22.0f);
  float& q_threshold = kwarg("q-threshold", "Q iso threshold").set_default(8.0e-6f);
  int& repeat = kwarg("repeat", "render calls per mode (1st vs steady timing)").set_default(3);
  bool& prepare = flag("prepare", "create render pipelines before first render");
  bool& no_solids = flag("no-solids", "do not draw solid cells (drawSolids=false)");
  std::string& out = kwarg("out", "output prefix").set_default(std::string("lbm_render"));
};

// 1 方式を repeat 回描画し、初回/定常の内訳を表示する。PNG は初回の
// 画像を書く (場は固定なので毎回同一画像になる)。
static void renderMode(LBMEngine& engine, LBMRenderParams params,
                const std::string& path, int repeat, bool prepare) {
  const char* name = params.mode == LBMRenderMode::Volume ? "volume" : "qiso";
  if(prepare) {
    const double ms = engine.prepareRenderPipelines(params.mode,
                                                    params.drawSolids);
    std::printf("%s prepareRenderPipelines: %.2f ms\n", name, ms);
  }
  std::vector<double> steady;
  for(int i = 0; i < repeat; ++i) {
    const auto result = (i == 0) ? engine.writeRenderPNG(path, params)
                                 : engine.renderImage(params);
    const LBMRenderTiming& t = result.timing;
    std::printf(
        "%s call %d%s: total %.2f ms [pipeline %.2f%s, buffer %.2f%s, "
        "macro %.2f, dispatch %.2f, readback %.2f] renderMs %.2f",
        name, i + 1, i == 0 ? " (first)" : "", t.totalMs, t.pipelineMs,
        t.pipelineCreated ? " created" : "", t.bufferMs,
        t.bufferAllocated ? " alloc" : "", t.macroMs, t.dispatchMs,
        t.readbackMs, result.renderMs);
    if(t.gpuMarchMs >= 0.0) {
      if(t.gpuQFieldMs >= 0.0)
        std::printf(" gpu[qfield %.2f, march %.2f]", t.gpuQFieldMs,
                    t.gpuMarchMs);
      else
        std::printf(" gpu[march %.2f]", t.gpuMarchMs);
    }
    std::printf("\n");
    if(i == 0)
      std::printf("wrote %s (%dx%d, image buffer %zu bytes, qfield %zu "
                  "bytes)\n",
                  path.c_str(), result.width, result.height,
                  result.imageBytes, result.qFieldBytes);
    else
      steady.push_back(result.renderMs);
  }
  if(!steady.empty()) {
    std::sort(steady.begin(), steady.end());
    std::printf("%s steady renderMs (dispatch+readback): min %.2f, "
                "median %.2f ms over %zu calls\n",
                name, steady.front(), steady[steady.size() / 2],
                steady.size());
  }
}
int main(int argc, char* argv[]) {
  auto args = argparse::parse<Args>(argc, argv);
  try {
    if(args.mode != "volume" && args.mode != "qiso" && args.mode != "both")
      throw std::runtime_error("unknown mode: " + args.mode + " (volume/qiso/both)");
    if(args.repeat < 1)
      throw std::runtime_error("repeat must be >= 1");
    LBMConfig cfg;
    cfg.lattice = detail::parseLattice(args.lattice, 3);
    cfg.nx = args.nx;
    cfg.ny = args.ny;
    cfg.nz = args.nz;
    cfg.collision = detail::parseCollision(args.collision);
    cfg.streaming = detail::parseStreaming(args.streaming);
    cfg.storage = detail::parseStorage(args.storage);
    cfg.tau = detail::tauFromRe(cfg.lattice, args.re, args.u_in, args.diameter);
    // y/z 周期にして壁境界層が体積描画を覆わないようにする
    cfg.periodic = {false, true, true};
    cfg.faces[0].type = LBMFaceBC::ZouHeVelocity;
    cfg.faces[0].velocity = {args.u_in, 0.0, 0.0};
    cfg.faces[1].type = LBMFaceBC::ZouHeDensity;
    cfg.faces[1].density = 1.0;

    const double cx = args.nx * 0.25, cy = args.ny * 0.5, cz = args.nz * 0.5;
    const double r = args.diameter * 0.5;
    std::vector<uint8_t> mask(
        static_cast<size_t>(args.nx) * args.ny * args.nz, 0);
    for(int z = 0; z < args.nz; ++z)
      for(int y = 0; y < args.ny; ++y)
        for(int x = 0; x < args.nx; ++x) {
          const double dx = x + 0.5 - cx, dy = y + 0.5 - cy, dz = z + 0.5 - cz;
          if(dx * dx + dy * dy + dz * dz < r * r)
            mask[static_cast<size_t>(x) +
                 args.nx * (static_cast<size_t>(y) + args.ny * z)] = 1;
        }

    HeadlessCtx ctx;
    ctx.init();
    LBMEngine engine;
    engine.config = cfg;
    engine.setSolidMask(mask);
    engine.initializeUniform(1.0, {args.u_in, 0.0, 0.0});
    engine.init(ctx.device, ctx.allocator, ctx.descriptorPool, ctx.commandPool,
                ctx.computeQueue, detail::SHADER_DIR_STR,
                ctx.supportsFp16Native);
    // GPU タイムスタンプ (使えるデバイスだけ): Q プリパスと
    // レイマーチングの GPU 時間を内訳に出す
    {
      VkPhysicalDeviceProperties props{};
      vkGetPhysicalDeviceProperties(ctx.physicalDevice, &props);
      uint32_t familyCount = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(ctx.physicalDevice,
                                               &familyCount, nullptr);
      std::vector<VkQueueFamilyProperties> families(familyCount);
      vkGetPhysicalDeviceQueueFamilyProperties(ctx.physicalDevice,
                                               &familyCount, families.data());
      if(ctx.computeFamily < familyCount &&
         families[ctx.computeFamily].timestampValidBits > 0 &&
         props.limits.timestampPeriod > 0.0f)
        engine.gpuTimestampPeriodNs = props.limits.timestampPeriod;
      std::printf("device: %s (timestampPeriod %.1f ns, gpu timestamps %s)\n",
                  props.deviceName, props.limits.timestampPeriod,
                  engine.gpuTimestampPeriodNs > 0.0f ? "on" : "off");
    }
    std::printf("%s %dx%dx%d (%zu cells) tau=%.4f steps=%d\n",
                lbmLatticeInfo(cfg.lattice).name, cfg.nx, cfg.ny, cfg.nz,
                engine.cells(), cfg.tau, args.steps);
    std::printf("memory(before render): %s\n",
                engine.memoryReport().describe().c_str());
    {
      VkCommandBuffer cmd = ctx.beginCmd();
      engine.step(cmd, args.steps);
      ctx.submitCmd(cmd);
    }
    const LBMStats stats = engine.computeStats();
    std::printf("step %llu mass=%.4f max|u|=%.5f finite=%d\n",
                static_cast<unsigned long long>(engine.stepCount()), stats.mass,
                stats.maxSpeed, stats.finite ? 1 : 0);
    if(!stats.finite) throw std::runtime_error("simulation diverged (non-finite)");

    LBMRenderParams params;
    params.width = args.width;
    params.height = args.height;
    params.azimuthDeg = args.azimuth;
    params.elevationDeg = args.elevation;
    params.qThreshold = args.q_threshold;
    // 体積描画は流入速度からの偏差 |u-uRef| を写像する (後流・加速域が見える)
    params.referenceVelocity = {args.u_in, 0.0, 0.0};
    params.speedMin = 0.0;
    params.speedMax = args.u_in * 1.2;
    params.opacity = 0.12;
    params.stepSize = 0.5;
    params.drawSolids = !args.no_solids;

    if(args.mode == "volume" || args.mode == "both") {
      params.mode = LBMRenderMode::Volume;
      renderMode(engine, params, args.out + "_volume.png", args.repeat,
                 args.prepare);
    }
    if(args.mode == "qiso" || args.mode == "both") {
      params.mode = LBMRenderMode::QIso;
      renderMode(engine, params, args.out + "_qiso.png", args.repeat,
                 args.prepare);
    }
    std::printf("memory(after render): %s\n",
                engine.memoryReport().describe().c_str());
    engine.cleanup();
    ctx.cleanup();
  } catch(const std::exception& e) {
    std::fprintf(stderr, "Fatal: %s\n", e.what());
    return 1;
  }
  return 0;
}
