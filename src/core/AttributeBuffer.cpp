#include "core/AttributeBuffer.h"
#include "core/Profiling.h"
#include <cstring>
#include <glm/gtc/packing.hpp>
#include <stdexcept>

namespace nebula {

namespace {
std::vector<uint32_t> packVec4Array(const glm::vec4* data, size_t n) {
  std::vector<uint32_t> out(n * 2);
  for(size_t i = 0; i < n; ++i) {
    out[i * 2]     = glm::packHalf2x16(glm::vec2(data[i].x, data[i].y));
    out[i * 2 + 1] = glm::packHalf2x16(glm::vec2(data[i].z, data[i].w));
  }
  return out;
}
} // namespace

// Declared in tests/helpers/VkWrapper.mm (ObjC++ NSException catcher).
// On non-Apple or non-test builds this symbol may not exist; keep it isolated here.
#ifdef __APPLE__
extern "C" VkResult tryVmaCreateBuffer(VmaAllocator, const VkBufferCreateInfo*, const VmaAllocationCreateInfo*, VkBuffer*, VmaAllocation*, VmaAllocationInfo*);
#define SAFE_VMA_CREATE_BUFFER(alloc, bci, aci, buf, mem, info) tryVmaCreateBuffer(alloc, bci, aci, buf, mem, info)
#else
#define SAFE_VMA_CREATE_BUFFER(alloc, bci, aci, buf, mem, info) vmaCreateBuffer(alloc, bci, aci, buf, mem, info)
#endif

void AttributeBuffer::init(VkDevice device, VmaAllocator allocator, VkDescriptorPool descriptorPool) {
  device_    = device;
  allocator_ = allocator;
  pool_      = descriptorPool;
  createDescriptorSetLayout();
  createDescriptorSet(descriptorPool);
}

void AttributeBuffer::cleanup() {
  // 確保した set をプールへ返す。返さないと、同じプールでエンジンを作り直すたびに set が減り、プールの maxSets を使い切って
  // "Failed to allocate bindless descriptor set" になる (プールは VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT 付きで作ること)
  if(descriptorSet != VK_NULL_HANDLE && pool_ != VK_NULL_HANDLE) vkFreeDescriptorSets(device_, pool_, 1, &descriptorSet);
  for(auto& [name, attr] : attributes_) vmaDestroyBuffer(allocator_, attr.buffer, attr.allocation);
  attributes_.clear();
  // nextIndex_ をリセットしないと、cleanup() 後に再度 init()+addAttribute() する
  // (例: NbFluidEngineComponent::rebuild_engine_() の再構築)際、既に破棄済みの
  // バッファ分だけ nextIndex_ が進んだ状態から再度カウントし始めてしまい、
  // MAX_BINDLESS_BUFFERS(16) をすぐに超えて addAttribute() が例外を投げる
  // （FluidEngine::init() だけで12個消費するため、2回目の init() で早々に破綻する）。
  nextIndex_ = 0;
  if(descriptorSetLayout != VK_NULL_HANDLE) {
    vkDestroyDescriptorSetLayout(device_, descriptorSetLayout, nullptr);
    descriptorSetLayout = VK_NULL_HANDLE;
  }
  descriptorSet = VK_NULL_HANDLE;
}

uint32_t AttributeBuffer::addAttribute(const std::string& name, VkDeviceSize elementSize, uint32_t count) {
  if(nextIndex_ >= MAX_BINDLESS_BUFFERS) throw std::runtime_error("Bindless buffer limit exceeded");

  VkBufferCreateInfo bufInfo{};
  bufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufInfo.size  = elementSize * count;
  bufInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;

  VmaAllocationCreateInfo allocInfo{};
  allocInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

  Attribute attr{};
  attr.count         = count;
  attr.bindlessIndex = nextIndex_++;
  attr.elementSize   = elementSize;

  VkResult r = SAFE_VMA_CREATE_BUFFER(allocator_, &bufInfo, &allocInfo, &attr.buffer, &attr.allocation, nullptr);
  if(r != VK_SUCCESS || attr.buffer == VK_NULL_HANDLE) {
    attr.buffer     = VK_NULL_HANDLE;
    attr.allocation = VK_NULL_HANDLE;
    allocInfo.usage = VMA_MEMORY_USAGE_CPU_TO_GPU;
    r               = SAFE_VMA_CREATE_BUFFER(allocator_, &bufInfo, &allocInfo, &attr.buffer, &attr.allocation, nullptr);
    if(r != VK_SUCCESS) throw std::runtime_error("Failed to create attribute buffer (both GPU_ONLY and CPU_TO_GPU): " + name);
  }
  if(attr.buffer == VK_NULL_HANDLE) throw std::runtime_error("vmaCreateBuffer success but null buffer: " + name);

  registerBuffer(attr.bindlessIndex, attr.buffer);
  attributes_[name] = attr;
  return attr.bindlessIndex;
}

void AttributeBuffer::removeAttribute(const std::string& name) {
  auto it = attributes_.find(name);
  if(it == attributes_.end()) return;
  vmaDestroyBuffer(allocator_, it->second.buffer, it->second.allocation);
  if(it->second.bindlessIndex + 1 == nextIndex_) --nextIndex_;
  attributes_.erase(it);
}

void AttributeBuffer::upload(const std::string& name, const void* data, VkDeviceSize byteSize, VkCommandPool cmdPool, VkQueue queue) {
  ZoneScoped;
  auto it = attributes_.find(name);
  if(it == attributes_.end()) throw std::runtime_error("Attribute not found: " + name);

  // Staging buffer
  VkBufferCreateInfo stageBufInfo{};
  stageBufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  stageBufInfo.size  = byteSize;
  stageBufInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

  VmaAllocationCreateInfo stageAllocInfo{};
  stageAllocInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;

  VkBuffer stageBuf;
  VmaAllocation stageAlloc;
  if(vmaCreateBuffer(allocator_, &stageBufInfo, &stageAllocInfo, &stageBuf, &stageAlloc, nullptr) != VK_SUCCESS) throw std::runtime_error("Failed to create staging buffer: " + name);

  void* mapped;
  if(vmaMapMemory(allocator_, stageAlloc, &mapped) != VK_SUCCESS) {
    vmaDestroyBuffer(allocator_, stageBuf, stageAlloc);
    throw std::runtime_error("Failed to map staging buffer: " + name);
  }
  memcpy(mapped, data, byteSize);
  vmaUnmapMemory(allocator_, stageAlloc);

  // Copy via single-time command
  VkCommandBufferAllocateInfo ai{};
  ai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  ai.commandPool        = cmdPool;
  ai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 1;
  VkCommandBuffer cmd;
  vkAllocateCommandBuffers(device_, &ai, &cmd);

  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cmd, &bi);

  VkBufferCopy region{};
  region.size = byteSize;
  vkCmdCopyBuffer(cmd, stageBuf, it->second.buffer, 1, &region);

  vkEndCommandBuffer(cmd);

  VkSubmitInfo si{};
  si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers    = &cmd;
  {
    ZoneScopedN("QueueWaitIdle");
    vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(queue);
  }
  vkFreeCommandBuffers(device_, cmdPool, 1, &cmd);

  vmaDestroyBuffer(allocator_, stageBuf, stageAlloc);
}

void AttributeBuffer::endBatch(VkCommandPool cmdPool, VkQueue queue) {
  batching_ = false;
  // 失敗しても次の beginBatch() に古い内容が残らないように、先に取り出す (抜けるときに容量も解放される)
  std::vector<char> data;
  std::vector<BatchItem> items;
  data.swap(batchData_);
  items.swap(batchItems_);
  if(items.empty()) return;
  VkBufferCreateInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bi.size  = data.size();
  bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  VmaAllocationCreateInfo ai{};
  ai.usage = VMA_MEMORY_USAGE_CPU_ONLY;
  VkBuffer stageBuf;
  VmaAllocation stageAlloc;
  if(vmaCreateBuffer(allocator_, &bi, &ai, &stageBuf, &stageAlloc, nullptr) != VK_SUCCESS) throw std::runtime_error("Failed to create batch staging buffer");
  void* mapped;
  if(vmaMapMemory(allocator_, stageAlloc, &mapped) != VK_SUCCESS) {
    vmaDestroyBuffer(allocator_, stageBuf, stageAlloc);
    throw std::runtime_error("Failed to map batch staging buffer");
  }
  memcpy(mapped, data.data(), data.size());
  vmaUnmapMemory(allocator_, stageAlloc);

  VkCommandBufferAllocateInfo cai{};
  cai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cai.commandPool        = cmdPool;
  cai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cai.commandBufferCount = 1;
  VkCommandBuffer cmd;
  vkAllocateCommandBuffers(device_, &cai, &cmd);
  VkCommandBufferBeginInfo cbi{};
  cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cmd, &cbi);
  for(const BatchItem& it : items) {
    VkBufferCopy r{it.srcOffset, it.dstOffset, it.size};
    vkCmdCopyBuffer(cmd, stageBuf, it.dst, 1, &r);
  }
  vkEndCommandBuffer(cmd);
  VkSubmitInfo si{};
  si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers    = &cmd;
  vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
  vkQueueWaitIdle(queue);
  vkFreeCommandBuffers(device_, cmdPool, 1, &cmd);
  vmaDestroyBuffer(allocator_, stageBuf, stageAlloc);
}

void AttributeBuffer::uploadAt(const std::string& name, const void* data, VkDeviceSize byteSize, VkDeviceSize dstOffset, VkCommandPool cmdPool, VkQueue queue) {
  auto it = attributes_.find(name);
  if(it == attributes_.end()) throw std::runtime_error("Attribute not found: " + name);

  if(batching_) {
    const size_t off = (batchData_.size() + 15) & ~size_t(15);
    batchData_.resize(off + byteSize);
    memcpy(batchData_.data() + off, data, byteSize);
    batchItems_.push_back({it->second.buffer, dstOffset, off, byteSize});
    return;
  }

  VkBufferCreateInfo stageBufInfo{};
  stageBufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  stageBufInfo.size  = byteSize;
  stageBufInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

  VmaAllocationCreateInfo stageAllocInfo{};
  stageAllocInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;

  VkBuffer stageBuf;
  VmaAllocation stageAlloc;
  if(vmaCreateBuffer(allocator_, &stageBufInfo, &stageAllocInfo, &stageBuf, &stageAlloc, nullptr) != VK_SUCCESS) throw std::runtime_error("Failed to create staging buffer: " + name);

  void* mapped;
  if(vmaMapMemory(allocator_, stageAlloc, &mapped) != VK_SUCCESS) {
    vmaDestroyBuffer(allocator_, stageBuf, stageAlloc);
    throw std::runtime_error("Failed to map staging buffer: " + name);
  }
  memcpy(mapped, data, byteSize);
  vmaUnmapMemory(allocator_, stageAlloc);

  VkCommandBufferAllocateInfo ai{};
  ai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  ai.commandPool        = cmdPool;
  ai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 1;
  VkCommandBuffer cmd;
  vkAllocateCommandBuffers(device_, &ai, &cmd);

  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cmd, &bi);

  VkBufferCopy region{};
  region.srcOffset = 0;
  region.dstOffset = dstOffset;
  region.size      = byteSize;
  vkCmdCopyBuffer(cmd, stageBuf, it->second.buffer, 1, &region);

  vkEndCommandBuffer(cmd);

  VkSubmitInfo si{};
  si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers    = &cmd;
  vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
  vkQueueWaitIdle(queue);
  vkFreeCommandBuffers(device_, cmdPool, 1, &cmd);
  vmaDestroyBuffer(allocator_, stageBuf, stageAlloc);
}

void AttributeBuffer::uploadScattered(const std::string& name, const void* packedData, VkDeviceSize elemSize, const std::vector<uint32_t>& dstIndices, VkCommandPool cmdPool, VkQueue queue) {
  auto it = attributes_.find(name);
  if(it == attributes_.end()) throw std::runtime_error("Attribute not found: " + name);
  const uint32_t n = static_cast<uint32_t>(dstIndices.size());
  if(n == 0) return;

  if(batching_) {
    // 連続する宛先をまとめて uploadAt (バッチ) に積む
    const char* src = static_cast<const char*>(packedData);
    for(uint32_t first = 0, j = 1; j <= n; ++j) {
      if(j < n && dstIndices[j] == dstIndices[j - 1] + 1) continue;
      uploadAt(name, src + elemSize * first, elemSize * (j - first), elemSize * dstIndices[first], cmdPool, queue);
      first = j;
    }
    return;
  }

  VkDeviceSize total = elemSize * n;
  VkBufferCreateInfo stageBufInfo{};
  stageBufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  stageBufInfo.size  = total;
  stageBufInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  VmaAllocationCreateInfo stageAllocInfo{};
  stageAllocInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;
  VkBuffer stageBuf;
  VmaAllocation stageAlloc;
  VkResult r = SAFE_VMA_CREATE_BUFFER(allocator_, &stageBufInfo, &stageAllocInfo, &stageBuf, &stageAlloc, nullptr);
  if(r != VK_SUCCESS || stageBuf == VK_NULL_HANDLE) throw std::runtime_error("Failed to create staging buffer for uploadScattered: " + name);

  void* mapped;
  if(vmaMapMemory(allocator_, stageAlloc, &mapped) != VK_SUCCESS) {
    vmaDestroyBuffer(allocator_, stageBuf, stageAlloc);
    throw std::runtime_error("Failed to map staging buffer for uploadScattered: " + name);
  }
  memcpy(mapped, packedData, total);
  vmaUnmapMemory(allocator_, stageAlloc);

  VkCommandBufferAllocateInfo ai{};
  ai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  ai.commandPool        = cmdPool;
  ai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 1;
  VkCommandBuffer cmd;
  vkAllocateCommandBuffers(device_, &ai, &cmd);

  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cmd, &bi);

  // 宛先が連続する範囲はまとめて1リージョンにする(リージョン数削減; srcは密なのでsrcも連続)。
  std::vector<VkBufferCopy> regions;
  regions.reserve(n);
  uint32_t runStart = 0;
  for(uint32_t j = 1; j <= n; ++j) {
    bool contiguous = (j < n) && (dstIndices[j] == dstIndices[j - 1] + 1);
    if(!contiguous) {
      VkBufferCopy r{};
      r.srcOffset = elemSize * runStart;
      r.dstOffset = elemSize * dstIndices[runStart];
      r.size      = elemSize * (j - runStart);
      regions.push_back(r);
      runStart = j;
    }
  }
  vkCmdCopyBuffer(cmd, stageBuf, it->second.buffer, static_cast<uint32_t>(regions.size()), regions.data());
  vkEndCommandBuffer(cmd);

  VkSubmitInfo si{};
  si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers    = &cmd;
  vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
  vkQueueWaitIdle(queue);
  vkFreeCommandBuffers(device_, cmdPool, 1, &cmd);
  vmaDestroyBuffer(allocator_, stageBuf, stageAlloc);
}

void AttributeBuffer::uploadVec4(const std::string& name, const glm::vec4* data, uint32_t n, VkCommandPool cmdPool, VkQueue queue, bool half) {
  if(half) {
    std::vector<uint32_t> packed = packVec4Array(data, n);
    upload(name, packed.data(), sizeof(uint32_t) * packed.size(), cmdPool, queue);
  } else {
    upload(name, data, sizeof(glm::vec4) * n, cmdPool, queue);
  }
}

void AttributeBuffer::uploadVec4At(const std::string& name, const glm::vec4& v, uint32_t slot, VkCommandPool cmdPool, VkQueue queue, bool half) {
  if(half) {
    uint32_t packed[2] = {glm::packHalf2x16(glm::vec2(v.x, v.y)), glm::packHalf2x16(glm::vec2(v.z, v.w))};
    uploadAt(name, packed, sizeof(packed), (VkDeviceSize)slot * sizeof(packed), cmdPool, queue);
  } else {
    uploadAt(name, &v, sizeof(glm::vec4), (VkDeviceSize)slot * sizeof(glm::vec4), cmdPool, queue);
  }
}

void AttributeBuffer::uploadVec4Scattered(const std::string& name, const std::vector<glm::vec4>& data, const std::vector<uint32_t>& dstIndices, VkCommandPool cmdPool, VkQueue queue, bool half) {
  if(half) {
    std::vector<uint32_t> packed = packVec4Array(data.data(), data.size());
    uploadScattered(name, packed.data(), sizeof(uint32_t) * 2, dstIndices, cmdPool, queue);
  } else {
    uploadScattered(name, data.data(), sizeof(glm::vec4), dstIndices, cmdPool, queue);
  }
}

void AttributeBuffer::resizeAttribute(const std::string& name, uint32_t newCount, VkCommandPool cmdPool, VkQueue queue) {
  auto it = attributes_.find(name);
  if(it == attributes_.end()) throw std::runtime_error("Attribute not found: " + name);
  Attribute& attr = it->second;
  if(newCount == attr.count) return;

  VkBufferCreateInfo bufInfo{};
  bufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufInfo.size  = attr.elementSize * newCount;
  bufInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;

  VmaAllocationCreateInfo allocInfo{};
  allocInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

  VkBuffer newBuffer;
  VmaAllocation newAlloc;
  VkResult r = SAFE_VMA_CREATE_BUFFER(allocator_, &bufInfo, &allocInfo, &newBuffer, &newAlloc, nullptr);
  if(r != VK_SUCCESS || newBuffer == VK_NULL_HANDLE) {
    allocInfo.usage = VMA_MEMORY_USAGE_CPU_TO_GPU;
    r               = SAFE_VMA_CREATE_BUFFER(allocator_, &bufInfo, &allocInfo, &newBuffer, &newAlloc, nullptr);
    if(r != VK_SUCCESS) throw std::runtime_error("Failed to resize attribute buffer: " + name);
  }

  VkDeviceSize copyBytes = attr.elementSize * std::min(attr.count, newCount);
  if(copyBytes > 0 && attr.buffer != VK_NULL_HANDLE) {
    VkCommandBufferAllocateInfo ai{};
    ai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool        = cmdPool;
    ai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(device_, &ai, &cmd);

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);

    VkBufferCopy region{};
    region.size = copyBytes;
    vkCmdCopyBuffer(cmd, attr.buffer, newBuffer, 1, &region);

    vkEndCommandBuffer(cmd);

    VkSubmitInfo si{};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers    = &cmd;
    vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(queue);
    vkFreeCommandBuffers(device_, cmdPool, 1, &cmd);
  }

  if(attr.buffer != VK_NULL_HANDLE) vmaDestroyBuffer(allocator_, attr.buffer, attr.allocation);

  attr.buffer     = newBuffer;
  attr.allocation = newAlloc;
  attr.count      = newCount;

  registerBuffer(attr.bindlessIndex, attr.buffer);
}

VkBuffer AttributeBuffer::getBuffer(const std::string& name) const { return attributes_.at(name).buffer; }

uint32_t AttributeBuffer::getIndex(const std::string& name) const { return attributes_.at(name).bindlessIndex; }

uint32_t AttributeBuffer::getCount(const std::string& name) const { return attributes_.at(name).count; }

// ── Bindless Descriptor ────────────────────────────────────────────────────
void AttributeBuffer::createDescriptorSetLayout() {
  VkDescriptorBindingFlags bindingFlags = VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT | VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;

  VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{};
  flagsInfo.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
  flagsInfo.bindingCount  = 1;
  flagsInfo.pBindingFlags = &bindingFlags;

  VkDescriptorSetLayoutBinding binding{};
  binding.binding         = 0;
  binding.descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  binding.descriptorCount = MAX_BINDLESS_BUFFERS;
  binding.stageFlags      = VK_SHADER_STAGE_ALL;

  VkDescriptorSetLayoutCreateInfo info{};
  info.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  info.pNext        = &flagsInfo;
  info.bindingCount = 1;
  info.pBindings    = &binding;
  info.flags        = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;

  if(vkCreateDescriptorSetLayout(device_, &info, nullptr, &descriptorSetLayout) != VK_SUCCESS) throw std::runtime_error("Failed to create bindless descriptor set layout");
}

void AttributeBuffer::createDescriptorSet(VkDescriptorPool pool) {
  uint32_t varCount = MAX_BINDLESS_BUFFERS;

  VkDescriptorSetVariableDescriptorCountAllocateInfo varInfo{};
  varInfo.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO;
  varInfo.descriptorSetCount = 1;
  varInfo.pDescriptorCounts  = &varCount;

  VkDescriptorSetAllocateInfo ai{};
  ai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  ai.pNext              = &varInfo;
  ai.descriptorPool     = pool;
  ai.descriptorSetCount = 1;
  ai.pSetLayouts        = &descriptorSetLayout;

  if(vkAllocateDescriptorSets(device_, &ai, &descriptorSet) != VK_SUCCESS) throw std::runtime_error("Failed to allocate bindless descriptor set");
}

void AttributeBuffer::registerBuffer(uint32_t index, VkBuffer buffer) {
  VkDescriptorBufferInfo bufInfo{};
  bufInfo.buffer = buffer;
  bufInfo.offset = 0;
  bufInfo.range  = VK_WHOLE_SIZE;

  VkWriteDescriptorSet write{};
  write.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  write.dstSet          = descriptorSet;
  write.dstBinding      = 0;
  write.dstArrayElement = index;
  write.descriptorCount = 1;
  write.descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  write.pBufferInfo     = &bufInfo;

  vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
}

} // namespace nebula
