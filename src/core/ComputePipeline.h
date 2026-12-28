#pragma once

#include "core/SimPC.h"
#include <cstdint>
#include <string>
#include <utility>
#include <vector>
#include <vulkan/vulkan.h>

namespace nebula {

using ShaderDefines = std::vector<std::pair<std::string, std::string>>;

class ComputePipeline {
public:
  // defines が空なら shaderPath (.spv) をそのまま読む。非空なら shaderPath のファイル名から
  // ".spv" を除いたソース名 (例: "pbd/hash_count.comp") を SHADER_SRC_DIR から読み、
  // defines を #define 注入して実行時コンパイルする (ドメイン形状依存のMorton定数等の焼き込み用)。
  void init(VkDevice device, VkDescriptorSetLayout bindlessLayout, const std::string& shaderPath, const ShaderDefines& defines = {});
  // SHADER_SRC_DIR からの相対ソース名を defines 付きで SPIR-V にコンパイルする。
  // 失敗時 (ファイルが開けない・コンパイルエラー) は std::runtime_error。
  // isVertexShader: true なら .vert、false なら .comp としてコンパイルする (頂点シェーダーは GraphicsPipeline::initVertFromSpirv 用)。
  static std::vector<uint32_t> compileShader(const std::string& shaderSourceName, const ShaderDefines& defines, bool isVertexShader = false);
  // SPIR-V バイト列(shaderc等でランタイム生成したもの)から直接パイプラインを構築する。
  // issue #30: Force動的シェーダー生成が rebuild のたびに呼ぶ想定。init() と同じレイアウト
  // (push constant size = sizeof(SimPC)) で構築する。
  void initFromSpirv(VkDevice device, VkDescriptorSetLayout bindlessLayout, const std::vector<uint32_t>& spirv);
  void cleanup();

  // デバイスごとに共有する VkPipelineCache (プロセス内のみ、ディスク保存は
  // しない)。同一 SPIR-V の pipeline を作り直すたびにドライバが再コンパイル
  // するのを避ける (lavapipe の JIT や実 GPU のシェーダーコンパイル)。
  // 生成される pipeline の意味・結果はキャッシュ有無で変わらない。
  // デバイス所有者 (VulkanContext / テストの HeadlessCtx) は
  // vkDestroyDevice の前に releasePipelineCache() を呼ぶこと
  // (呼ばないと破棄済みデバイスのハンドルをキーに残る)。
  static VkPipelineCache pipelineCacheFor(VkDevice device);
  static void releasePipelineCache(VkDevice device);

  // フレームごとに dispatch (barrier は呼び出し側で挿入)
  void dispatch(VkCommandBuffer cmd, VkDescriptorSet bindlessSet, const detail::SimPC& pc, uint32_t particleCount);
  // SimPC以外のpush constant構造体(MPMSimPC/PyroSimPC等)を使う場合の汎用dispatch
  void dispatchRaw(VkCommandBuffer cmd, VkDescriptorSet bindlessSet, const void* pcData, uint32_t pcSize, uint32_t groupCountX, uint32_t groupCountY = 1);

  // 計測用フック: 設定すると dispatchRaw() が dispatch の直後に呼ぶ (nullptr なら何もしない)。
  // name は init() に渡した SPIR-V のファイル名 (例: "pbd/hash_count.comp.spv")。
  using DispatchHook = void (*)(VkCommandBuffer cmd, const ComputePipeline& pipeline);
  static inline DispatchHook dispatchHook = nullptr;
  std::string name;

  VkPipeline pipeline             = VK_NULL_HANDLE;
  VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;

private:
  VkDevice device_                          = VK_NULL_HANDLE;
  VkDescriptorSetLayout bindlessSetLayout_   = VK_NULL_HANDLE;
  VkShaderModule loadShader(const std::string& path, const ShaderDefines& defines);
  VkShaderModule createShaderModuleFromSpirv(const uint32_t* code, size_t wordCount);
  void buildPipeline(VkShaderModule shaderModule);
};

} // namespace nebula
