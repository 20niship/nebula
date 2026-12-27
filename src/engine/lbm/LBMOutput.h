#pragma once

// ── LBM の VTK (.vti) / CSV 出力 (ホスト側の書き出しのみ。物理演算は Vulkan) ────────────────────────────────────────────────────
// 可視化は自作せず PyVista 等に任せる方針のため、場は VTK XML ImageData
// (.vti、appended binary) で書き出す。examples/lbm_view.py が pv.read() で読む。
// 配列は x 最速 (index = x + nx*(y + ny*z)) で、VTK の並びと一致する。

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "engine/lbm/LBMLattice.h"

namespace nebula {

struct VtiField {
  int nx = 0, ny = 0, nz = 0;
  double spacing = 1.0;                       // 格子間隔 (物理単位換算用)
  std::array<double, 3> origin{0.0, 0.0, 0.0};
  std::vector<float> density;                 // nx*ny*nz
  std::vector<float> velocity;                // nx*ny*nz*3
  std::vector<uint8_t> solidMask;             // nx*ny*nz (空なら出力しない)
  bool writeVorticity = true;                 // 渦度ベクトルを速度から計算して出力
  bool writeSpeed = true;                     // 速度の大きさ
};

// .vti (appended binary, header UInt64, little endian, 無圧縮) を書き出す。
// PointData: density / velocity(3) / vorticity(3) / speed / solid_mask
void writeVTI(const std::string& path, const VtiField& field);

// 速度場から渦度 (中心差分、境界は片側差分) を計算する。spacing は格子間隔
std::vector<float> computeVorticity(int nx, int ny, int nz, const std::vector<float>& velocity,
                                    double spacing = 1.0);

// RGBA8 画像を PNG (8bit RGBA、無圧縮 DEFLATE stored block) で書き出す。
// 外部ライブラリに依存しない最小実装 (GPU レンダリング結果の出力用)。
// rgba は width*height*4 バイト、行優先 (上行が先)。
void writePNG(const std::string& path, int width, int height,
              const std::vector<uint8_t>& rgba);

// 統計 CSV の追記用ロガー (step,time,mass,mean_density,kinetic_energy,max_speed,...)
class LBMStatsCsvWriter {
public:
  explicit LBMStatsCsvWriter(const std::string& path, bool append = false);
  void writeRow(const LBMStats& stats, double time, const std::array<double, 3>* solidForce = nullptr);
  void flush();

private:
  std::string path_;
  std::string buffer_;
  bool headerWritten_ = false;
};

} // namespace nebula
