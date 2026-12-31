// lbm_cavity3d: 3D lid-driven cavity。上壁 (+z、Z-up) が +x 方向に移動する。
// headless Vulkan 実行で .vti + 統計 .csv を出力する。可視化は PyVista。
#include "LbmExampleCommon.h"
#include <argparse/argparse.hpp>

using namespace nebula;

struct Args : public argparse::Args {
  int& n = kwarg("n", "grid size NxNxN").set_default(48);
  float& re = kwarg("re", "Reynolds number").set_default(100.0f);
  int& steps = kwarg("steps", "time steps").set_default(5000);
  std::string& lattice = kwarg("lattice", "D3Q7/D3Q13/D3Q15/D3Q19/D3Q27/D3Q33/D3Q39").set_default(std::string("d3q19"));
  std::string& collision = kwarg("collision", "bgk/trt/regularized/rr").set_default(std::string("trt"));
  std::string& streaming = kwarg("streaming", "aa/ab").set_default(std::string("aa"));
  std::string& storage = kwarg("storage", "fp32/fp16").set_default(std::string("fp32"));
  bool& les = flag("les", "Smagorinsky LES");
  float& les_cs = kwarg("les-cs", "Smagorinsky constant").set_default(0.1f);
  int& brick = kwarg("brick", "sparse brick size (0=off)").set_default(0);
  int& tiles = kwarg("tiles", "domain decomposition tiles per axis").set_default(1);
  int& stats_every = kwarg("stats-every", "stats interval").set_default(500);
  bool& periodic = flag("periodic", "全面周期・壁なし (FluidX3D の BENCHMARK と同条件の速度計測)");
  std::string& out = kwarg("out", "output prefix").set_default(std::string("lbm_cavity3d"));
};

int main(int argc, char* argv[]) {
  auto args = argparse::parse<Args>(argc, argv);
  try {
    const double uLid = 0.1;
    LBMConfig cfg;
    cfg.lattice = detail::parseLattice(args.lattice, 3);
    cfg.nx = cfg.ny = cfg.nz = args.n;
    cfg.collision = detail::parseCollision(args.collision);
    cfg.streaming = detail::parseStreaming(args.streaming);
    cfg.storage = detail::parseStorage(args.storage);
    cfg.les = args.les;
    cfg.lesCs = args.les_cs;
    cfg.brickSize = args.brick;
    cfg.tiles = {args.tiles, args.tiles, args.tiles};
    cfg.tau = detail::tauFromRe(cfg.lattice, args.re, uLid, args.n);
    cfg.periodic = {args.periodic, args.periodic, args.periodic};
    if(!args.periodic) cfg.faces[5].velocity = {uLid, 0.0, 0.0}; // +z lid
    detail::run(cfg, {}, {0.0, 0.0, 0.0}, args.steps, args.stats_every, args.out);
  } catch(const std::exception& e) {
    std::fprintf(stderr, "Fatal: %s\n", e.what());
    return 1;
  }
  return 0;
}
