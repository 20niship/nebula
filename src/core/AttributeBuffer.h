#pragma once

#include <glm/glm.hpp>
#include <string>
#include <unordered_map>
#include <vector>
#include <vk_mem_alloc.h>
#include <vulkan/vulkan.h>

namespace nebula {

// MoltenVK上限31に対し、FluidEngineのfoam有効時最大24スロット(issue #87)を確保。
static constexpr uint32_t MAX_BINDLESS_BUFFERS = 48;

// SoAバッファマネージャ
class AttributeBuffer {
public:
  AttributeBuffer() = default;
  ~AttributeBuffer() { cleanup(); }
  AttributeBuffer(const AttributeBuffer&)            = delete;
  AttributeBuffer& operator=(const AttributeBuffer&) = delete;

  void init(VkDevice device, VmaAllocator allocator, VkDescriptorPool descriptorPool);
  void cleanup();

  uint32_t addAttribute(const std::string& name, VkDeviceSize elementSize, uint32_t count);

  // 一時バッファの解放。bindless スロットは末尾のものだけ再利用する。
  // GPU がそのバッファを使い終わってから呼ぶこと。
  void removeAttribute(const std::string& name);

  // データをGPUへ転送（ステージング経由）
  void upload(const std::string& name, const void* data, VkDeviceSize byteSize, VkCommandPool cmdPool, VkQueue queue);

  void beginBatch() { batching_ = true; }
  void endBatch(VkCommandPool cmdPool, VkQueue queue);
  void uploadAt(const std::string& name, const void* data, VkDeviceSize byteSize, VkDeviceSize dstOffset, VkCommandPool cmdPool, VkQueue queue);

  void uploadScattered(const std::string& name, const void* packedData, VkDeviceSize elemSize, const std::vector<uint32_t>& dstIndices, VkCommandPool cmdPool, VkQueue queue);

  void uploadVec4(const std::string& name, const glm::vec4* data, uint32_t n, VkCommandPool cmdPool, VkQueue queue, bool half);
  void uploadVec4At(const std::string& name, const glm::vec4& v, uint32_t slot, VkCommandPool cmdPool, VkQueue queue, bool half);
  void uploadVec4Scattered(const std::string& name, const std::vector<glm::vec4>& data, const std::vector<uint32_t>& dstIndices, VkCommandPool cmdPool, VkQueue queue, bool half);

  void resizeAttribute(const std::string& name, uint32_t newCount, VkCommandPool cmdPool, VkQueue queue);

  [[nodiscard]] VkBuffer getBuffer(const std::string& name) const;
  [[nodiscard]] uint32_t getIndex(const std::string& name) const;
  [[nodiscard]] uint32_t getCount(const std::string& name) const;

  VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
  VkDescriptorSet descriptorSet             = VK_NULL_HANDLE;

private:
  struct Attribute {
    VkBuffer buffer          = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    uint32_t count           = 0;
    uint32_t bindlessIndex   = 0;
    VkDeviceSize elementSize = 0;
  };

  VkDevice device_        = VK_NULL_HANDLE;
  VmaAllocator allocator_ = VK_NULL_HANDLE;
  VkDescriptorPool pool_  = VK_NULL_HANDLE; // descriptorSet の確保元 (cleanup で返す)
  uint32_t nextIndex_     = 0;

  std::unordered_map<std::string, Attribute> attributes_;

  void createDescriptorSetLayout();
  void createDescriptorSet(VkDescriptorPool pool);
  void registerBuffer(uint32_t index, VkBuffer buffer);

private:
  struct BatchItem {
    VkBuffer dst;
    VkDeviceSize dstOffset, srcOffset, size;
  };
  bool batching_ = false;
  std::vector<char> batchData_;
  std::vector<BatchItem> batchItems_;
};

} // namespace nebula
