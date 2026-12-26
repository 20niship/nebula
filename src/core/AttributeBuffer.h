#pragma once

#include <glm/glm.hpp>
#include <string>
#include <unordered_map>
#include <vector>
#include <vk_mem_alloc.h>
#include <vulkan/vulkan.h>

// MoltenVK上限31に対し、FluidEngineのfoam有効時最大24スロット(issue #87)を確保。
static constexpr uint32_t MAX_BINDLESS_BUFFERS = 32;

// SoAバッファマネージャ。addAttribute()でVMAバッファを確保し、
// Bindlessディスクリプタ配列へ自動登録してインデックスを返す。
class AttributeBuffer {
public:
  AttributeBuffer() = default;
  // cleanup() を呼び忘れても (テストの例外など) GPU 資源とディスクリプタセットを返す。cleanup() は二重に呼んでも安全。
  // ただし init() に渡した device / allocator / pool より先に破棄すること。
  ~AttributeBuffer() { cleanup(); }
  // Vulkan のハンドルを直接持つので、コピーすると同じハンドルを二重に破棄する
  AttributeBuffer(const AttributeBuffer&)            = delete;
  AttributeBuffer& operator=(const AttributeBuffer&) = delete;

  void init(VkDevice device, VmaAllocator allocator, VkDescriptorPool descriptorPool);
  void cleanup();

  // 属性バッファを追加。返値がBindlessインデックス
  uint32_t addAttribute(const std::string& name, VkDeviceSize elementSize, uint32_t count);

  // データをGPUへ転送（ステージング経由）
  void upload(const std::string& name, const void* data, VkDeviceSize byteSize, VkCommandPool cmdPool, VkQueue queue);

  // dstOffset バイト目から転送（境界粒子の追記用）
  // beginBatch() から endBatch() までの uploadAt() は、データを溜めて endBatch() で 1 つのステージングバッファ・1 回の submit・1 回の待機にまとめる
  // (粒子の追加で P/v/F/B/alpha を 10 回に分けて submit + QueueWaitIdle していた)
  void beginBatch() { batching_ = true; }
  void endBatch(VkCommandPool cmdPool, VkQueue queue);
  void uploadAt(const std::string& name, const void* data, VkDeviceSize byteSize, VkDeviceSize dstOffset, VkCommandPool cmdPool, VkQueue queue);

  // packed な count 要素を dstIndices[j] の要素位置へ1 submitのmulti-region copyで散布転送する(スロット再利用の穴埋め用; 単位は要素index)。
  void uploadScattered(const std::string& name, const void* packedData, VkDeviceSize elemSize, const std::vector<uint32_t>& dstIndices, VkCommandPool cmdPool, VkQueue queue);

  // vec4配列のupload。half=trueならpackHalf2x16(8B/vec4)、falseならFP32(16B/vec4)で転送する。
  void uploadVec4(const std::string& name, const glm::vec4* data, uint32_t n, VkCommandPool cmdPool, VkQueue queue, bool half);
  void uploadVec4At(const std::string& name, const glm::vec4& v, uint32_t slot, VkCommandPool cmdPool, VkQueue queue, bool half);
  void uploadVec4Scattered(const std::string& name, const std::vector<glm::vec4>& data, const std::vector<uint32_t>& dstIndices, VkCommandPool cmdPool, VkQueue queue, bool half);

  // 既存データ（先頭からのバイト列）を保持したまま容量を newCount 要素に再確保する。
  // Bindless index は維持されるため、他の保持済みインデックスは変更不要。
  void resizeAttribute(const std::string& name, uint32_t newCount, VkCommandPool cmdPool, VkQueue queue);

  VkBuffer getBuffer(const std::string& name) const;
  uint32_t getIndex(const std::string& name) const;
  uint32_t getCount(const std::string& name) const;

  // DescriptorSetLayout / DescriptorSet (Bindless配列)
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
  struct BatchItem { VkBuffer dst; VkDeviceSize dstOffset, srcOffset, size; };
  bool batching_ = false;
  std::vector<char> batchData_;
  std::vector<BatchItem> batchItems_;
};
