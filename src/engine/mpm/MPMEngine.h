#pragma once

#include "engine/mpm/ParticleGridEngine.h"

namespace nebula {

// MLS-MPM: 変形勾配 F + 構成則 (弾性/塑性/弱圧縮流体) による固体・粉体・流体。粒子-格子転写は ParticleGridEngine。
class MPMEngine : public ParticleGridEngine {
public:
  // 初期化時のデフォルトマテリアル(弾性体): Young率 E, ポアソン比 nu (密度は基底の rho0)
  float E  = 1e4f;
  float nu = 0.3f;

  uint32_t plasticModel = 0;      // 0=弾性, 1=VM, 2=DP（Phase 1 まではグローバル）
  float q_max           = 1e5f;   // VM 降伏応力
  float M_friction      = 0.577f; // DP: tan(30°)
  float q_cohesion      = 0.0f;

  // 粒子の離散化 (0=無効)。separationInterval サブステップごとに、separation [m] より近い粒子の組を位置だけ離す。
  // 流体粒子が格子より細かいスケールで筋状に寄り集まるのを防ぐ。init() 前に設定する
  float separation        = 0.0f;
  int separationInterval  = 4;
  uint32_t separationMask = ~0u; // 対象の material id (ビット)

  // 二相 (solidMask=0 で無効)。solidMask の material は別の速度場を持ち、残り (流体) とは抗力と浮力で結合する。
  // 単一の速度場では同じセルの固体と流体が相対運動できず、混ざらない・沈まない・浮かない。init() 前に設定する
  uint32_t solidMask    = 0;
  float dragTime        = 0.05f;   // 相対速度が緩和する時定数 [s] (粒が大きいほど長い)
  float phaseFluidRho   = 1000.0f; // 流体の密度 [kg/m^3]
  float phaseSolidRho   = 1000.0f; // 固体の密度 [kg/m^3]
  float dissolveRate    = 0.0f;    // 固体に触れた流体の濃度が増える速さ [1/s] (dissolveRate か diffuseRate が正なら濃度を持つ)
  float diffuseRate     = 0.0f;    // 濃度が拡散する速さ [1/s]。濃度は NACC の状態 (alpha) と同じ領域を使うので、NACC を流体側の材料にする場合は併用できない
  float settleRate      = 0.0f;    // 流体の濃度 (細かい粉) が 1 セル下へ沈む速さ [1/s] (= 沈降速度 / cellSize)。0=沈まない
  float settleFloor     = 0.0f;    // 沈んだ粉が溜まる床の高さ z [m]
  float surfaceTension  = 0.0f;    // 表面張力係数 σ [N/m] (水 0.072)。0=無効。流体 (密度の基準は流体の密度) の格子質量から曲率を求めて界面に圧力の飛びを与える。注ぎの飛沫や王冠状の盛り上がりが出る
  // 流体の濃度 (0..1) は粒子ごとの float2 の第 1 成分 (NACC の履歴と同じバッファ。流体は NACC を使わない)
  VkBuffer getConcentrationBuffer() const { return attrBuf_.getBuffer("alpha"); }
  // 粒子 [0, conc.size()) の濃度を設定する (前の計算の続きから始めるとき。appendParticles の後に呼ぶ)
  void setConcentration(const std::vector<float>& conc);

  // 粒子の内部状態 (F, 応力, B, alpha) の {バッファ, 1 粒子のバイト数} と、その書き戻し (計算の続きを始めるとき。appendParticles の後に呼ぶ)
  std::vector<std::pair<VkBuffer, VkDeviceSize>> getStateBuffers() const;
  void setState(const std::vector<std::vector<uint8_t>>& state);

protected:
  uint32_t defaultSeedCount(const glm::uvec3& gr) const override { return gr.x * gr.y * gr.z; }
  void allocParticleExtras(uint32_t N, const glm::uvec3& gr) override;
  MaterialParams defaultMaterial() const override;
  void onInitParticles(const std::string& shaderDir) override;
  void initNewParticleExtras(uint32_t first, uint32_t count) override;
  void fillPC(detail::MPMSimPC& pc) const override;
  void afterG2P(VkCommandBuffer cmd, const detail::MPMSimPC& pc) override;
  void cleanupDerived() override;
  // 二相 (init() 時に solidMask != 0)・濃度 (init() 時に dissolve/diffuse/settleRate > 0)・表面張力 (surfaceTension > 0。後から変えても次の step() で反映) を判定する
  uint32_t configFeatures() const override;
  // グリッド速度の w レーンに質量を書き、G2P が 1 回のロードで読む (FLIP は圧力投影が速度を書き換えるので使わない)
  std::vector<std::pair<std::string, std::string>> shaderDefines() const override { return {{"MPM_G2P_MASS_W", "1"}}; }

private:
  bool concAlloc_ = false; // 濃度の格子バッファを確保したか
  ComputePipeline kSeparate_;
  uint32_t separateIdx_     = 0;
  uint32_t separateBuckets_ = 0;
  uint32_t substepCount_    = 0;
  uint32_t phaseIdx_        = 0;
};

} // namespace nebula
