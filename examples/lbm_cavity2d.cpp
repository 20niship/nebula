// lbm_cavity2d: 2D lid-driven cavity。上壁 (+y) が +x 方向に移動する。
// headless Vulkan 実行で .vti + 統計 .csv を出力する。可視化は PyVista。
#include "LbmExampleCommon.h"
#include <argparse/argparse.hpp>

struct Args : public argparse::Args {
  int& n = kwarg("n", "grid size NxN").set_default(96);
  float& re = kwarg("re", "Reynolds number").set_default(100.0f);
  int& steps = kwarg("steps", "time steps").set_default(10000);
  std::string& lattice = kwarg("lattice", "D2Q5/D2Q9/D2Q13/D2Q17/D2Q21").set_default(std::string("d2q9"));
  std::string& collision = kwarg("collision", "bgk/trt/regularized").set_default(std::string("trt"));
  std::string& streaming = kwarg("streaming", "aa/ab").set_default(std::string("aa"));
  std::string& storage = kwarg("storage", "fp32/fp16").set_default(std::string("fp32"));
  bool& les = flag("les", "Smagorinsky LES");
  float& les_cs = kwarg("les-cs", "Smagorinsky constant").set_default(0.1f);
  int& brick = kwarg("brick", "sparse brick size (0=off)").set_default(0);
  int& tiles_x = kwarg("tiles-x", "domain decomposition tiles in x").set_default(1);
  int& tiles_y = kwarg("tiles-y", "domain decomposition tiles in y").set_default(1);
  int& stats_every = kwarg("stats-every", "stats interval").set_default(1000);
  std::string& out = kwarg("out", "output prefix").set_default(std::string("lbm_cavity2d"));
};

int main(int argc, char* argv[]) {
  auto args = argparse::parse<Args>(argc, argv);
  try {
    const double uLid = 0.1;
    lbm::Config cfg;
    cfg.lattice = lbm_example::parseLattice(args.lattice, 2);
    cfg.nx = cfg.ny = args.n;
    cfg.nz = 1;
    cfg.collision = lbm_example::parseCollision(args.collision);
    cfg.streaming = lbm_example::parseStreaming(args.streaming);
    cfg.storage = lbm_example::parseStorage(args.storage);
    cfg.les = args.les;
    cfg.lesCs = args.les_cs;
    cfg.brickSize = args.brick;
    cfg.tiles = {args.tiles_x, args.tiles_y, 1};
    cfg.tau = lbm_example::tauFromRe(cfg.lattice, args.re, uLid, args.n);
    cfg.periodic = {false, false, true};
    cfg.faces[3].velocity = {uLid, 0.0, 0.0}; // +y lid
    lbm_example::run(cfg, {}, {0.0, 0.0, 0.0}, args.steps, args.stats_every, args.out);
  } catch(const std::exception& e) {
    std::fprintf(stderr, "Fatal: %s\n", e.what());
    return 1;
  }
  return 0;
}
