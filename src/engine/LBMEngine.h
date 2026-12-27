#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>
#include <vk_mem_alloc.h>
#include <vulkan/vulkan.h>

#include "../core/LBMLattice.h"
#include "../core/LBMSimPC.h"
#include "ComputePipeline.h"
#include "EngineBase.h"

// ── LBM (格子ボルツマン法) Vulkan compute エンジン ──────────────────────────
// 物理演算 (衝突・streaming・境界補正・初期人口構築・halo exchange・固体力
// reduction・巨視量計算) は全て Vulkan compute (shaders/lbm_*.comp) で行う。
// ホスト側に残るのは初期条件・境界マスクの構築とアップロード、dispatch 制御、
// readback、VTK/CSV 書き出しだけ。CPU solver / OpenMP は持たない。
//
// 格子 (D2Q5..D2Q21 / D3Q7..D3Q39)・衝突演算子 (BGK/TRT/regularized)・
// streaming (AA/AB)・格納 (FP32/FP16)・LES・sparse・固体力は shader macro
// (define) でコンパイル時切替する。ホスト Config (enum) → define 集合 →
// pipeline variant キャッシュ、という既存 nebula の作法 (ComputePipeline の
// ShaderDefines) に沿う。
//
// バッファは AttributeBuffer の bindless descriptor に登録する。分布関数は
// SoA 配置、flags は 1 byte/cell。巨視量 (rho, u) は常駐させず出力時に
// lbm_macroscopic.comp で再計算するため、D3Q19 + AA + FP16 で理論
// 39 bytes/cell (分布関数 38 + flags 1)。FP16 は偏差形 f_i - w_i を half で
// 格納し演算は FP32。VK_KHR_16bit_storage が使えれば uint16_t 配列
// (init の fp16NativeSupported)、無ければ packHalf2x16 方向ペア詰め +
// atomic 半ワード更新にフォールバックする (奇数 Q では確保量が増える)。
//
// domain decomposition は単一 GPU 上のタイル分割 + halo exchange カーネル
// (AB streaming のみ、sparse と併用不可)。multi-GPU 実機は未検証。
//
// Force システムは使わない: LBM の体積力は分布関数の衝突項 (Guo forcing) に
// 入るためシェーダー注入方式と合わない。体積力は config.bodyForce で与える。
class LBMEngine : public EngineBase {
public:
  // 設定は init() 前に直接書き換える (PyroEngine 流)。
  lbm::Config config;

  // fp16NativeSupported: デバイスで storageBuffer16BitAccess を有効化できたか
  // (HeadlessCtx::supportsFp16Native / VulkanContext::supportsFp16Native)。
  // false の場合 FP16 格納は packHalf2x16 フォールバックになる。
  void init(VkDevice device, VmaAllocator allocator, VkDescriptorPool descriptorPool,
            VkCommandPool cmdPool, VkQueue queue, const std::string& shaderDir,
            bool fp16NativeSupported = false);
  void cleanup();

  // 設定の妥当性検査。不正な組み合わせ (4次等方性の無い格子での
  // regularized/LES、多速度格子での Zou-He、AA + domain decomposition 等) は
  // 理由付きで std::runtime_error を投げる。init() が内部で呼ぶ。
  static void validateConfig(const lbm::Config& cfg);

  // 固体マスク (公称セル数、非ゼロ=固体)。init() の前後どちらでも呼べる
  // (init() 後に呼ぶと flags と初期人口を作り直してステップ数を 0 に戻す)
  void setSolidMask(const std::vector<uint8_t>& mask);
  // SDF (負=固体内部) から固体マスクを生成する
  void setSolidSDF(const std::vector<float>& sdf);
  // 非活性マスク (非ゼロ=非活性。近傍からは固体として見え、計算を省略する)
  void setInactiveMask(const std::vector<uint8_t>& mask);

  // 初期化 (平衡分布への変換は GPU の lbm_init.comp で行う)。init() 前に呼ぶと
  // init 時に反映され、init() 後に呼ぶとその場で再初期化してステップ数を戻す。
  void initializeUniform(double rho = 1.0, std::array<double, 3> u = {0.0, 0.0, 0.0});
  void initializeField(
      const std::function<void(int, int, int, double& rho, std::array<double, 3>& u)>& fn);

  // nSteps 分をコマンドバッファに記録する (submit は呼び出し側)
  void step(VkCommandBuffer cmd, int nSteps = 1);
  uint64_t stepCount() const { return step_; }
  size_t cells() const {
    return static_cast<size_t>(config.nx) * static_cast<size_t>(config.ny) *
           static_cast<size_t>(config.nz);
  }
  double viscosity() const {
    return lbm::latticeInfo(config.lattice).cs2 * (config.tau - 0.5);
  }
  bool fp16Native() const { return fp16Native_; }

  // 巨視量を GPU で再計算して読み戻す (同期実行)。macro バッファは初回に確保され、
  // 以後は常駐する (16 bytes/cell 追加。memoryReport() の auxiliary に別掲)。
  // step() を記録したコマンドバッファは先に submit 済みであること。
  void computeMacroscopicAndReadback(std::vector<float>& rho, std::vector<float>& velocityXYZ);
  // 現在の衝突前人口を取り出す (Q×公称セル数、SoA。固体・非活性セルは 0)。検証用
  void readPopulations(std::vector<float>& out);
  // 統計 (macro readback からホストで集計。物理演算ではない)
  lbm::Stats computeStats();
  // 直近ステップの固体力 (config.computeSolidForce 有効時のみ)。
  // step() のコマンドバッファを submit して完了を待った後に呼ぶこと。
  std::array<double, 3> solidForce();
  // .vti 出力 (密度・速度・渦度・固体マスク。可視化は PyVista)
  void writeVTI(const std::string& path, double spacing = 1.0);

  lbm::MemoryReport memoryReport() const;
  // sparse brick の (総数, 活性数)。brickSize=0 のときは (0,0)
  std::pair<int, int> brickStats() const {
    return {totalBricks_, static_cast<int>(activeBricks_.size())};
  }
  VkBuffer getDistBuffer() const;

  VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
  VkDescriptorSet descriptorSet             = VK_NULL_HANDLE;

  // Force システムは LBM では使わない (上記コメント参照)
  void addForce(std::shared_ptr<Force>) = delete;
  void removeForce(const std::shared_ptr<Force>&) = delete;
  void setForces(std::vector<std::shared_ptr<Force>>) = delete;
  void clearForces() = delete;

protected:
  ComputePipeline& forceTargetPipeline() override;
  const char* forceShaderName() const override { return "lbm_step.comp"; }

private:
  struct Tile {
    std::array<int, 3> origin{0, 0, 0};   // 担当領域の全体座標原点
    std::array<int, 3> size{0, 0, 0};     // 担当セル数
    std::array<int, 3> internal{0, 0, 0}; // halo 込み内部寸法
    size_t internalCells = 0;
    uint32_t distIdx[2]  = {0, 0};
    uint32_t flagsIdx    = 0;
    std::string distName[2];
    std::string flagsName;
    size_t distBytes  = 0; // 1 バッファ分
    size_t flagsBytes = 0;
  };
  struct PipelineSet {
    ComputePipeline step;
    ComputePipeline zouHe;
    ComputePipeline macro;
    ComputePipeline init;
    ComputePipeline halo;
    ComputePipeline reduce;
  };

  std::map<std::string, PipelineSet> pipelineCache_; // define 集合 → variant
  std::string variantKey_;
  std::vector<Tile> tiles_;
  int cur_ = 0; // AB: 現在バッファ (0/1)。AA では常に 0
  uint64_t step_       = 0;
  bool initialized_    = false;
  bool hasZouHe_       = false;
  bool decomposed_     = false;
  bool fp16Native_     = false;
  std::string shaderDir_;

  std::vector<uint8_t> solidMask_;
  std::vector<uint8_t> inactiveMask_;
  std::function<void(int, int, int, double&, std::array<double, 3>&)> initialField_;
  double uniformRho_ = 1.0;
  std::array<double, 3> uniformU_{0.0, 0.0, 0.0};

  // 補助バッファ (bindless index 0 は有効値のため has* で確保有無を持つ)
  bool hasMacro_ = false, hasInitField_ = false, hasBrickList_ = false;
  bool hasForceScratch_ = false, hasForcePartials_ = false;
  uint32_t macroIdx_ = 0, initFieldIdx_ = 0, brickListIdx_ = 0;
  uint32_t forceScratchIdx_ = 0, forcePartialsIdx_ = 0;
  size_t macroBytes_ = 0, initFieldBytes_ = 0, brickListBytes_ = 0;
  size_t forceScratchBytes_ = 0, forcePartialsBytes_ = 0;
  int totalBricks_ = 0;
  std::vector<std::array<int, 3>> activeBricks_;

  PipelineSet& pipelines();
  ShaderDefines baseDefines() const;
  void createPipelines();
  LBMSimPC buildPC(const Tile& tile, uint32_t totalCells, uint32_t parity) const;
  void dispatch(VkCommandBuffer cmd, ComputePipeline& k, const LBMSimPC& pc, uint32_t count);
  void dispatchGroups(VkCommandBuffer cmd, ComputePipeline& k, const LBMSimPC& pc,
                      uint32_t groups);
  void computeBarrier(VkCommandBuffer cmd);
  void recordHaloExchange(VkCommandBuffer cmd);
  void uploadFlagsAndInitial();
  uint32_t addAuxBuffer(const std::string& name, size_t bytes, size_t& actualBytes);
  void ensureMacroBuffer();
  void readBufferToCPU(VkBuffer src, void* dst, size_t bytes) const;
  void runSync(const std::function<void(VkCommandBuffer)>& record);
};
