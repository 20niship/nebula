#pragma once

#include <memory>
#include <string>
#include <vector>
#include <vk_mem_alloc.h>
#include <vulkan/vulkan.h>

#include "core/Force.h"
#include "core/AttributeBuffer.h"
#include "core/ComputePipeline.h"

namespace nebula {

// 5つの物理エンジン (ClothSceneEngine/
// FluidEngine/SoftBodyEngine/MPMEngine/PyroEngine) に共通するVulkanリソース
// 保持パターンとForce管理を統合する基底クラス (issue #30 レビュー対応)。
//
// 各派生Engineは forceTargetPipeline()/forceShaderName() の2つの仮想関数のみを
// 実装すればよい。addForce() 系メソッドはここで完結する。
//
// 使い方: 派生Engineの init() 冒頭で initEngineBase() を呼び、粒子/グリッド
// バッファを確保し終えた直後に initForces() を呼ぶ。cleanup() の最後に
// cleanupEngineBase() を呼ぶ。step() の冒頭で uploadForces(dt) を呼ぶ。
class EngineBase {
public:
  virtual ~EngineBase() = default;

  void addForce(std::shared_ptr<Force> f);
  void removeForce(const std::shared_ptr<Force>& f);
  void setForces(std::vector<std::shared_ptr<Force>> forces);
  void clearForces();
  const std::vector<std::shared_ptr<Force>>& forces() const { return forces_; }
  VmaAllocator allocator() const { return allocator_; }

protected:
  static constexpr uint32_t kMaxForces = 32;

  void initEngineBase(VkDevice device, VmaAllocator allocator, VkDescriptorPool descriptorPool, VkCommandPool cmdPool, VkQueue queue);
  // 派生Engineが粒子/グリッドバッファを確保し終えた後に呼ぶこと。
  // rebuildForceShader() が forceTargetPipeline() (純粋仮想) を呼ぶため、
  // 派生オブジェクトが完全に構築された init() 内から呼ぶ必要がある
  // (コンストラクタ内での仮想呼び出しは避けること)。
  void initForces(std::vector<std::shared_ptr<Force>> defaultForces = {});
  void cleanupEngineBase();
  // 作り直す前のパイプラインを退避する。記録中・実行中のコマンドが参照しうるので cleanupEngineBase() まで破棄しない
  // 小さいバッファの更新 (65536 byte 以下) をコマンドに記録する。submit して待たないので速く、
  // 1 本のコマンドに複数ステップ/サブステップを積んでも、それぞれがその時点の値を読む
  void recordUpload(VkCommandBuffer cmd, const std::string& name, const void* data, size_t bytes);
  void retirePipeline(ComputePipeline& k);
  std::vector<ComputePipeline> retired_;
  // forces_ の各要素に advanceTime(dt) を適用してから pack() し SSBO へアップロードする。
  void uploadForces(VkCommandBuffer cmd, float dt);
  // "predP" (vec4 x count) を "predPSnap" へコピーし、後続 compute が読めるようバリアを張る。
  // solve_density / sb_particle_collision が近傍位置をスナップショットから読む (Jacobi) ための前提。
  // 呼び出し側は事前に "predPSnap" 属性を確保し、pc.predPNeighborIdx にその index を設定すること。
  void snapshotPredP(VkCommandBuffer cmd, uint32_t count);

  // Force対象のComputePipelineへの参照 (Engineごとに kPredict_/kPredictSdf_/
  // kGridUpdate_/kForces_ 等、既存メンバをそのまま返す)。
  virtual ComputePipeline& forceTargetPipeline() = 0;
  // ForceShaderCompiler::compile() に渡すシェーダーファイル名 (例: "pbd/predict.comp")。
  virtual const char* forceShaderName() const = 0;

  VkDevice device_        = VK_NULL_HANDLE;
  VmaAllocator allocator_ = VK_NULL_HANDLE;
  VkCommandPool cmdPool_  = VK_NULL_HANDLE;
  VkQueue queue_          = VK_NULL_HANDLE;
  AttributeBuffer attrBuf_;

  std::vector<std::shared_ptr<Force>> forces_;
  uint32_t forcesIdx_ = 0;

  // forceTargetPipeline() 用シェーダーに追加注入する#define (例: FluidEngineの
  // --largeモード用HALF_VEC4)。派生Engineがinit()冒頭、initForces()呼び出し前に
  // 設定すること。既定は空(既存Engineの挙動に影響なし)。
  std::vector<std::pair<std::string, std::string>> extraForceDefines_;

  // 登録済みForce群に応じて対象シェーダーを実行時に再生成・再コンパイルする。
  // キャッシュはせず、addForce/removeForce/setForces/clearForces/initForcesの
  // たびに無条件で行う。extraForceDefines_ を変えたときもこれで反映する。
  void rebuildForceShader();
  // true なら rebuildForceShader() は再コンパイルせず印だけ付ける (実際のコンパイルは compileForceShaderIfDirty())。
  // addForce/setMaterials 等を呼ぶたびに数百 ms のコンパイルが走るのを避け、初回の step() でまとめて 1 回にする派生エンジン用
  bool deferForceRebuild_ = false;
  bool forceShaderDirty_  = false;
  void compileForceShaderIfDirty();
};

} // namespace nebula
