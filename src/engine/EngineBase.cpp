#include "engine/EngineBase.h"

#include "core/ForceShaderCompiler.h"
#include <algorithm>

namespace nebula {

void EngineBase::initEngineBase(VkDevice device, VmaAllocator allocator, VkDescriptorPool descriptorPool, VkCommandPool cmdPool, VkQueue queue) {
  device_    = device;
  allocator_ = allocator;
  cmdPool_   = cmdPool;
  queue_     = queue;
  attrBuf_.init(device, allocator, descriptorPool);
}

void EngineBase::initForces(std::vector<std::shared_ptr<Force>> defaultForces) {
  forcesIdx_ = attrBuf_.addAttribute("forces", sizeof(ForceGPU), kMaxForces);
  forces_    = std::move(defaultForces);
  rebuildForceShader();
}

void EngineBase::cleanupEngineBase() {
  for(auto& k : retired_) k.cleanup();
  retired_.clear();
  attrBuf_.cleanup();
}

void EngineBase::retirePipeline(ComputePipeline& k) {
  if(k.pipeline == VK_NULL_HANDLE) return;
  retired_.push_back(k);
  k.pipeline       = VK_NULL_HANDLE;
  k.pipelineLayout = VK_NULL_HANDLE;
}

void EngineBase::addForce(std::shared_ptr<Force> f) {
  forces_.push_back(std::move(f));
  rebuildForceShader();
}

void EngineBase::removeForce(const std::shared_ptr<Force>& f) {
  forces_.erase(std::remove(forces_.begin(), forces_.end(), f), forces_.end());
  rebuildForceShader();
}

void EngineBase::setForces(std::vector<std::shared_ptr<Force>> forces) {
  forces_ = std::move(forces);
  rebuildForceShader();
}

void EngineBase::clearForces() {
  forces_.clear();
  rebuildForceShader();
}

void EngineBase::compileForceShaderIfDirty() {
  if(!forceShaderDirty_) return;
  forceShaderDirty_ = false;
  std::vector<uint32_t> spirv = ForceShaderCompiler::compile(forces_, forceShaderName(), extraForceDefines_);
  ComputePipeline& k          = forceTargetPipeline();
  retirePipeline(k);
  k.initFromSpirv(device_, attrBuf_.descriptorSetLayout, spirv);
}

void EngineBase::rebuildForceShader() {
  if(deferForceRebuild_) {
    forceShaderDirty_ = true;
    return;
  }
  std::vector<uint32_t> spirv = ForceShaderCompiler::compile(forces_, forceShaderName(), extraForceDefines_);
  ComputePipeline& k          = forceTargetPipeline();
  retirePipeline(k); // 記録済みのコマンドが参照しうるので cleanup() まで残す
  k.initFromSpirv(device_, attrBuf_.descriptorSetLayout, spirv);
}

void EngineBase::recordUpload(VkCommandBuffer cmd, const std::string& name, const void* data, size_t bytes) {
  VkMemoryBarrier b{};
  b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  // 前のステップの読み書きと前の更新が終わってから書く
  b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
  vkCmdUpdateBuffer(cmd, attrBuf_.getBuffer(name), 0, bytes, data);
  b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
}

void EngineBase::snapshotPredP(VkCommandBuffer cmd, uint32_t count) {
  VkMemoryBarrier b{};
  b.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
  VkBufferCopy region{0, 0, VkDeviceSize(count) * sizeof(float) * 4};
  vkCmdCopyBuffer(cmd, attrBuf_.getBuffer("predP"), attrBuf_.getBuffer("predPSnap"), 1, &region);
  b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
}

void EngineBase::uploadForces(VkCommandBuffer cmd, float dt) {
  std::vector<ForceGPU> packed;
  packed.reserve(forces_.size());
  for(const auto& f : forces_) {
    f->advanceTime(dt);
    packed.push_back(f->pack());
  }
  if(!packed.empty()) recordUpload(cmd, "forces", packed.data(), sizeof(ForceGPU) * packed.size());
}

} // namespace nebula
