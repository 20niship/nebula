#include "engine/lbm/LBMLattice.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace nebula {

namespace {

struct ShellSpec { std::array<int, 3> rep; double weight; };
struct LatticeSpec {
  LBMLattice lattice; const char* name; int dim; double cs2;
  bool isotropy4; bool zouHeOk;
  std::vector<ShellSpec> shells;
};

const LatticeSpec kD2Q5 = {LBMLattice::D2Q5, "D2Q5", 2, 0.33333333333333331, false, false, {{{0,0,0}, 0.33333333333333331}, {{1,0,0}, 0.16666666666666666}}};
const LatticeSpec kD2Q9 = {LBMLattice::D2Q9, "D2Q9", 2, 0.33333333333333331, true, true, {{{0,0,0}, 0.44444444444444442}, {{1,0,0}, 0.1111111111111111}, {{1,1,0}, 0.027777777777777776}}};
const LatticeSpec kD2Q13 = {LBMLattice::D2Q13, "D2Q13", 2, 0.40000000000000002, true, false, {{{0,0,0}, 0.40000000000000002}, {{1,0,0}, 0.10666666666666667}, {{1,1,0}, 0.040000000000000001}, {{2,0,0}, 0.0033333333333333335}}};
const LatticeSpec kD2Q17 = {LBMLattice::D2Q17, "D2Q17", 2, 0.370251867018, true, false, {{{0,0,0}, 0.4020051469091126}, {{1,0,0}, 0.11615486649778153}, {{1,1,0}, 0.033006353622986914}, {{2,2,0}, 7.9078602165917868e-05}, {{3,0,0}, 0.00025841454978746788}}};
const LatticeSpec kD2Q21 = {LBMLattice::D2Q21, "D2Q21", 2, 0.66666666666666663, true, false, {{{0,0,0}, 0.28086419753086422}, {{1,0,0}, 0.083333333333333329}, {{1,1,0}, 0.07407407407407407}, {{2,0,0}, 0.019444444444444445}, {{2,2,0}, 0.0023148148148148147}, {{3,0,0}, 0.00061728395061728394}}};
const LatticeSpec kD3Q7 = {LBMLattice::D3Q7, "D3Q7", 3, 0.25, false, false, {{{0,0,0}, 0.25}, {{1,0,0}, 0.125}}};
const LatticeSpec kD3Q13 = {LBMLattice::D3Q13, "D3Q13", 3, 0.33333333333333331, false, true, {{{0,0,0}, 0.5}, {{1,1,0}, 0.041666666666666664}}};
const LatticeSpec kD3Q15 = {LBMLattice::D3Q15, "D3Q15", 3, 0.33333333333333331, true, true, {{{0,0,0}, 0.22222222222222221}, {{1,0,0}, 0.1111111111111111}, {{1,1,1}, 0.013888888888888888}}};
const LatticeSpec kD3Q19 = {LBMLattice::D3Q19, "D3Q19", 3, 0.33333333333333331, true, true, {{{0,0,0}, 0.33333333333333331}, {{1,0,0}, 0.055555555555555552}, {{1,1,0}, 0.027777777777777776}}};
const LatticeSpec kD3Q27 = {LBMLattice::D3Q27, "D3Q27", 3, 0.33333333333333331, true, true, {{{0,0,0}, 0.29629629629629628}, {{1,0,0}, 0.07407407407407407}, {{1,1,0}, 0.018518518518518517}, {{1,1,1}, 0.0046296296296296294}}};
const LatticeSpec kD3Q33 = {LBMLattice::D3Q33, "D3Q33", 3, 0.40000000000000002, true, false, {{{0,0,0}, 0.27600000000000002}, {{1,0,0}, 0.058666666666666666}, {{1,1,0}, 0.024}, {{1,1,1}, 0.0080000000000000002}, {{2,0,0}, 0.0033333333333333335}}};
const LatticeSpec kD3Q39 = {LBMLattice::D3Q39, "D3Q39", 3, 0.66666666666666663, true, false, {{{0,0,0}, 0.083333333333333329}, {{1,0,0}, 0.083333333333333329}, {{1,1,1}, 0.037037037037037035}, {{2,0,0}, 0.014814814814814815}, {{2,2,0}, 0.0023148148148148147}, {{3,0,0}, 0.00061728395061728394}}};

const LatticeSpec& specOf(LBMLattice lattice) {
  switch(lattice) {
    case LBMLattice::D2Q5: return kD2Q5;
    case LBMLattice::D2Q9: return kD2Q9;
    case LBMLattice::D2Q13: return kD2Q13;
    case LBMLattice::D2Q17: return kD2Q17;
    case LBMLattice::D2Q21: return kD2Q21;
    case LBMLattice::D3Q7: return kD3Q7;
    case LBMLattice::D3Q13: return kD3Q13;
    case LBMLattice::D3Q15: return kD3Q15;
    case LBMLattice::D3Q19: return kD3Q19;
    case LBMLattice::D3Q27: return kD3Q27;
    case LBMLattice::D3Q33: return kD3Q33;
    case LBMLattice::D3Q39: return kD3Q39;
  }
  return kD3Q19;
}

// shell 代表ベクトルから置換×符号反転で全方向を生成する (辞書式ソート)。
// GLSL 側テーブル (shaders/lbm/lbm_lattice.glsl) と同じ並びになる。
LBMLatticeInfo buildInfo(const LatticeSpec& spec) {
  LBMLatticeInfo info;
  info.lattice = spec.lattice;
  info.name = spec.name;
  info.dim = spec.dim;
  info.cs2 = spec.cs2;
  info.isotropy4 = spec.isotropy4;
  info.zouHeOk = spec.zouHeOk;
  for(const auto& shell : spec.shells) {
    std::vector<std::array<int, 3>> dirs;
    // 置換は次元内の成分だけに限る (2D で z 成分と入れ替えると軸方向や
    // 静止方向が余分に生成されてしまう)
    std::vector<int> perm(shell.rep.begin(), shell.rep.begin() + spec.dim);
    std::sort(perm.begin(), perm.end());
    do {
      for(int mask = 0; mask < (1 << spec.dim); ++mask) {
        std::array<int, 3> v{0, 0, 0};
        for(int a = 0; a < spec.dim; ++a)
          v[a] = (perm[a] != 0 && (mask & (1 << a))) ? -perm[a] : perm[a];
        if(std::find(dirs.begin(), dirs.end(), v) == dirs.end()) dirs.push_back(v);
      }
    } while(std::next_permutation(perm.begin(), perm.end()));
    std::sort(dirs.begin(), dirs.end());
    for(const auto& v : dirs) {
      info.e.push_back(v);
      info.w.push_back(shell.weight);
    }
  }
  info.q = static_cast<int>(info.e.size());
  info.maxSpeed = 0;
  for(const auto& v : info.e)
    for(int a = 0; a < 3; ++a) info.maxSpeed = std::max(info.maxSpeed, std::abs(v[a]));
  info.opp.assign(info.q, 0);
  for(int i = 0; i < info.q; ++i) {
    const std::array<int, 3> neg{-info.e[i][0], -info.e[i][1], -info.e[i][2]};
    for(int j = 0; j < info.q; ++j)
      if(info.e[j] == neg) info.opp[i] = j;
  }
  return info;
}

} // namespace

const LBMLatticeInfo& lbmLatticeInfo(LBMLattice lattice) {
  // 格子ごとに 1 度だけ構築して保持する
  static const std::array<LBMLatticeInfo, 12> kInfos = [] {
    std::array<LBMLatticeInfo, 12> arr;
    const LBMLattice all[12] = {LBMLattice::D2Q5, LBMLattice::D2Q9, LBMLattice::D2Q13, LBMLattice::D2Q17,
                             LBMLattice::D2Q21, LBMLattice::D3Q7, LBMLattice::D3Q13, LBMLattice::D3Q15,
                             LBMLattice::D3Q19, LBMLattice::D3Q27, LBMLattice::D3Q33, LBMLattice::D3Q39};
    for(int i = 0; i < 12; ++i) arr[i] = buildInfo(specOf(all[i]));
    return arr;
  }();
  return kInfos[static_cast<int>(lattice)];
}

const char* lbmLatticeName(LBMLattice lattice) { return lbmLatticeInfo(lattice).name; }

bool parseLBMLattice(const std::string& s, LBMLattice& out) {
  std::string t;
  for(char c : s) t += static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  const LBMLattice all[12] = {LBMLattice::D2Q5, LBMLattice::D2Q9, LBMLattice::D2Q13, LBMLattice::D2Q17,
                           LBMLattice::D2Q21, LBMLattice::D3Q7, LBMLattice::D3Q13, LBMLattice::D3Q15,
                           LBMLattice::D3Q19, LBMLattice::D3Q27, LBMLattice::D3Q33, LBMLattice::D3Q39};
  for(LBMLattice l : all)
    if(t == lbmLatticeName(l)) { out = l; return true; }
  return false;
}

std::string LBMMemoryReport::describe() const {
  char buf[768];
  std::snprintf(buf, sizeof(buf),
                "cells=%zu internalCells=%zu distribution=%zuB flags=%zuB auxiliary=%zuB "
                "total=%zuB bytes/cell(theoretical)=%.1f allocated/cell=%.2f",
                cells, internalCells, distributionBytes, flagBytes, auxiliaryBytes,
                totalBytes, bytesPerCell, allocatedBytesPerCell);
  std::string out = buf;
  if(sparseTotalBlocks > 0) {
    std::snprintf(buf, sizeof(buf),
                  " sparseBlocks=%zu/%zu compactCells=%zu (%.1f%% of internal)",
                  sparseActiveBlocks, sparseTotalBlocks, sparseCompactCells,
                  internalCells ? 100.0 * static_cast<double>(sparseCompactCells) /
                                      static_cast<double>(internalCells)
                                : 0.0);
    out += buf;
  }
  return out;
}

} // namespace nebula
