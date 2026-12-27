// lbm_cylinder2d: チャネル内円柱まわり流れ。Zou-He 速度入口 / 密度出口、
// 上下壁、円柱は SDF マスク、固体力 (drag/lift) を GPU 集計する。
// headless Vulkan 実行で .vti + 統計 .csv を出力する。可視化は PyVista。
#include "LbmExampleCommon.h"
#include <argparse/argparse.hpp>
#include <cmath>

struct Args : public argparse::Args {
  int& nx = kwarg("nx", "grid size x").set_default(320);
  int& ny = kwarg("ny", "grid size y").set_default(128);
  float& diameter = kwarg("diameter", "cylinder diameter [cells]").set_default(32.0f);
  float& re = kwarg("re", "Reynolds number (diameter based)").set_default(100.0f);
  float& u_in = kwarg("u-in", "inlet velocity").set_default(0.05f);
  int& steps = kwarg("steps", "time steps").set_default(20000);
  std::string& lattice = kwarg("lattice", "2D lattice (Zou-He needs max speed 1: d2q9)").set_default(std::string("d2q9"));
  std::string& collision = kwarg("collision", "bgk/trt/regularized").set_default(std::string("trt"));
  std::string& streaming = kwarg("streaming", "aa/ab").set_default(std::string("aa"));
  std::string& storage = kwarg("storage", "fp32/fp16").set_default(std::string("fp32"));
  bool& les = flag("les", "Smagorinsky LES");
  float& les_cs = kwarg("les-cs", "Smagorinsky constant").set_default(0.1f);
  int& brick = kwarg("brick", "sparse brick size (0=off)").set_default(0);
  int& tiles_x = kwarg("tiles-x", "domain decomposition tiles in x").set_default(1);
  int& tiles_y = kwarg("tiles-y", "domain decomposition tiles in y").set_default(1);
  int& stats_every = kwarg("stats-every", "stats interval").set_default(1000);
  int& sponge_width = kwarg("sponge-width", "outlet sponge layer width [cells] (0=off)").set_default(0);
  float& sponge_strength = kwarg("sponge-strength", "outlet sponge max relaxation [0,1]").set_default(0.05f);
  std::string& out = kwarg("out", "output prefix").set_default(std::string("lbm_cylinder2d"));
};

int main(int argc, char* argv[]) {
  auto args = argparse::parse<Args>(argc, argv);
  try {
    lbm::Config cfg;
    cfg.lattice = lbm_example::parseLattice(args.lattice, 2);
    cfg.nx = args.nx;
    cfg.ny = args.ny;
    cfg.nz = 1;
    cfg.collision = lbm_example::parseCollision(args.collision);
    cfg.streaming = lbm_example::parseStreaming(args.streaming);
    cfg.storage = lbm_example::parseStorage(args.storage);
    cfg.les = args.les;
    cfg.lesCs = args.les_cs;
    cfg.brickSize = args.brick;
    cfg.tiles = {args.tiles_x, args.tiles_y, 1};
    cfg.computeSolidForce = true;
    cfg.tau = lbm_example::tauFromRe(cfg.lattice, args.re, args.u_in, args.diameter);
    cfg.periodic = {false, false, true};
    cfg.faces[0].type = lbm::FaceBC::ZouHeVelocity;
    cfg.faces[0].velocity = {args.u_in, 0.0, 0.0};
    cfg.faces[1].type = lbm::FaceBC::ZouHeDensity;
    cfg.faces[1].density = 1.0;
    cfg.faces[1].spongeWidth = args.sponge_width;
    cfg.faces[1].spongeStrength = args.sponge_strength;

    const double cx = args.nx * 0.25, cy = args.ny * 0.5, r = args.diameter * 0.5;
    std::vector<uint8_t> mask(static_cast<size_t>(args.nx) * args.ny, 0);
    for(int y = 0; y < args.ny; ++y)
      for(int x = 0; x < args.nx; ++x) {
        const double dx = x + 0.5 - cx, dy = y + 0.5 - cy;
        if(dx * dx + dy * dy < r * r) mask[static_cast<size_t>(x) + args.nx * y] = 1;
      }
    auto result = lbm_example::run(cfg, mask, {args.u_in, 0.0, 0.0}, args.steps,
                                   args.stats_every, args.out);
    const double denom = 0.5 * args.u_in * args.u_in * args.diameter;
    std::printf("solid force F=(%.6g, %.6g) Cd=%.4f Cl=%.4f (last step)\n",
                result.solidForce[0], result.solidForce[1],
                result.solidForce[0] / denom, result.solidForce[1] / denom);
  } catch(const std::exception& e) {
    std::fprintf(stderr, "Fatal: %s\n", e.what());
    return 1;
  }
  return 0;
}
