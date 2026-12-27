#pragma once
#include <cstdint>
#include <string>

namespace nebula {

// MPM シェーダ (mpm_p2g / mpm_g2p / mpm_grid_update) の機能フラグ。各ビットは同名の GLSL マクロ (MPM_FEAT_* / MPM_FLUID_J_CLAMP) に対応し、
// 立っている機能だけがシェーダへコンパイルされる (使わない機能の分岐とレジスタ消費を除いて速くする)。
// ParticleGridEngine が材料・コライダー・エンジン設定から自動で決める。上書きは featuresForceOn / featuresForceOff。
struct MPMFeature {
enum : uint32_t {
  TWO_PHASE          = 1u << 0, // MPM_FEAT_TWO_PHASE          二相 (MPMEngine::solidMask != 0)
  CONCENTRATION      = 1u << 1, // MPM_FEAT_CONCENTRATION      流体の濃度 (dissolveRate / diffuseRate / settleRate。TWO_PHASE が前提)
  NACC               = 1u << 2, // MPM_FEAT_NACC               Cam-Clay 塑性 (MaterialModel::NACC の材料がある)
  BREAK              = 1u << 3, // MPM_FEAT_BREAK              破砕遷移 (breakMaterial > 0 の材料がある)
  SURFACE_TENSION    = 1u << 4, // MPM_FEAT_SURFACE_TENSION    表面張力 (MPMEngine::surfaceTension > 0)
  SOFTBAND           = 1u << 5, // MPM_FEAT_SOFTBAND           メッシュ SDF コライダーの softBand > 0
  FLUID_DENSITY_ONLY = 1u << 6, // MPM_FEAT_FLUID_DENSITY_ONLY 流体の密度ベース圧力 (hardening > 0 の流体材料がある)
  MAT_FLIP           = 1u << 7, // MPM_FEAT_MAT_FLIP           材料ごとの FLIP 混合率 (flipOverride > 0)
  MAT_SETTLE         = 1u << 8, // MPM_FEAT_MAT_SETTLE         材料ごとの沈降速度 (settleSpeed != 0)
  FLUID_J_CLAMP      = 1u << 9, // MPM_FLUID_J_CLAMP           流体の J を実密度で補正する (既定で有効。外すと補正なし)
  G2P_COLLIDER       = 1u << 10, // MPM_FEAT_G2P_COLLIDER      G2P の粒子レベルのコライダー補正 (球・箱・メッシュ SDF のコライダーがある。平面だけなら不要)
  // 材料モデル (G2P の分岐。使うモデルだけを残す。シェーダの既定は全て有効、エンジンが使わないものを 0 にする)
  MODEL_ELASTIC      = 1u << 11, // MPM_MODEL_ELASTIC   ELASTIC (と未知のモデル)
  MODEL_VON_MISES    = 1u << 12, // MPM_MODEL_VON_MISES VON_MISES
  MODEL_DP           = 1u << 13, // MPM_MODEL_DP        DRUCKER_PRAGER / GRANULAR_POWDER
  MODEL_MUD          = 1u << 14, // MPM_MODEL_MUD       VISCOPLASTIC_MUD
  MODEL_FLUID        = 1u << 15, // MPM_MODEL_FLUID     FLUID
};
static constexpr uint32_t kModels      = 0x1Fu << 11;
static constexpr uint32_t kAll         = (1u << 16) - 1u;
static constexpr uint32_t kDefaultOn   = FLUID_J_CLAMP; // 使っていなくても常に有効な機能 (従来の挙動を保つ)
};

inline std::string mpmFeatureNames(uint32_t f) {
  static const char* names[] = {"TWO_PHASE", "CONCENTRATION", "NACC", "BREAK", "SURFACE_TENSION", "SOFTBAND", "FLUID_DENSITY_ONLY", "MAT_FLIP", "MAT_SETTLE", "FLUID_J_CLAMP", "G2P_COLLIDER", "MODEL_ELASTIC", "MODEL_VON_MISES", "MODEL_DP", "MODEL_MUD", "MODEL_FLUID"};
  std::string s;
  for(int i = 0; i < 16; i++)
    if(f & (1u << i)) s += (s.empty() ? "" : "|") + std::string(names[i]);
  return s.empty() ? "(none)" : s;
}

} // namespace nebula
