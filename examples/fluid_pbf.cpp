#include "App.h"
#include "core/Emitter.h"
#include "core/Force.h"
#include "engine/flip/FLIPEngine.h"
#include "engine/fluid/FluidEngine.h"
#include "FluidStats.h"
#include "graphics/GraphicsPipeline.h"

#include <argparse/argparse.hpp>

#include <algorithm>
#include <array>
#include <cstdio>
#include <glm/glm.hpp>
#include <stdexcept>
#include <string>
#include <vk_mem_alloc.h>

using namespace nebula;

static const std::string SHADER_DIR_STR = SHADER_DIR;

// ── CLI ───────────────────────────────────────────────────────────────────────

struct FluidArgs : public argparse::Args {
  bool& flip                  = flag("flip", "FLIPEngine (incompressible FLIP) instead of PBF. PBF専用の引数 (cfm-eps 等) は無視される");
  int& max_n                  = kwarg("max-n", "max fluid particle count (--flip only; PBF grows its buffers automatically)").set_default(1000000);
  float& domain_size_x        = kwarg("domain-size-x", "domain physical size X [m]").set_default(40.0f);
  float& domain_size_y        = kwarg("domain-size-y", "domain physical size Y [m]").set_default(40.0f);
  float& domain_size_z        = kwarg("domain-size-z", "domain physical size Z [m]").set_default(40.0f);
  float& cell_size            = kwarg("cell-size", "hash grid cell size [m]").set_default(40.0f / 128.0f);
  int& max_boundary           = kwarg("max-boundary", "max boundary particle count").set_default(20000);
  float& dt                   = kwarg("dt", "timestep (sec)").set_default(1.0f / 60.0f);
  int& n_shots                = kwarg("n-shots", "screenshot count (0=disabled)").set_default(0);
  std::string& screenshot_dir = kwarg("screenshot-dir", "screenshot output directory").set_default(std::string(""));
  std::string& boundary_obj   = kwarg("boundary-obj", "auto-load boundary OBJ file").set_default(std::string(""));
  float& boundary_spacing     = kwarg("boundary-spacing", "boundary particle spacing").set_default(0.156f);
  float& rho0                 = kwarg("rho0", "rest density (0=auto from h/d ratio)").set_default(0);
  float& viscosity            = kwarg("viscosity", "XSPH viscosity c").set_default(0);
  float& cfm_eps              = kwarg("cfm-eps", "CFM relaxation epsilon").set_default(3000.0f);
  float& scorr_k              = kwarg("scorr-k", "artificial pressure k").set_default(0.0f);
  float& surface_tension      = kwarg("surface-tension", "surface tension cohesion sigma").set_default(0.0f);
  float& damping              = kwarg("damping", "linear velocity damping 1/s").set_default(0.6f);
  int& max_diffuse            = kwarg("max-diffuse", "max spray/foam/bubble diffuse particle count (0=disabled, issue #47)").set_default(0);
};

// ── App ───────────────────────────────────────────────────────────────────────

class FluidApp {
public:
  void run(const FluidArgs& args) {
    dt_                 = args.dt;
    base_.screenshotDir = args.screenshot_dir;
    bSpacing_           = args.boundary_spacing;

    flip_ = args.flip;
    maxN_ = uint32_t(args.max_n);

    FluidConfig cfg;
    cfg.particleRadius      = (args.domain_size_x / 192.0f) / 2.0f; // 旧デフォルト nx=192 相当の粒子解像度
    cfg.domainSize          = glm::vec3(args.domain_size_x, args.domain_size_y, args.domain_size_z);
    cfg.cellSize            = args.cell_size;
    cfg.max_boundary        = (uint32_t)args.max_boundary;
    cfg.maxDiffuseParticles = (uint32_t)args.max_diffuse;

    base_.initWindow(flip_ ? "Vulkan Sim – FLIP Fluid" : "Vulkan Sim – PBF Fluid");
    initVulkan(cfg, args.boundary_obj, args.rho0);
    if(!flip_) {
      engine_.viscosityC         = args.viscosity;
      engine_.pc_.cfmEpsilon     = args.cfm_eps;
      engine_.pc_.scorrK         = args.scorr_k;
      engine_.pc_.surfaceTension = args.surface_tension;
      engine_.pc_.linearDamping  = args.damping;
    }
    setupScenario(cfg);
    mainLoop(args.n_shots);
    cleanup();
  }

private:
  BaseApp base_;
  FluidEngine engine_;
  FLIPEngine flipEngine_;
  FluidStatsLogger stats_;
  bool flip_ = false;
  uint32_t maxN_ = 0;
  GraphicsPipeline graphicsPipe_;
  GraphicsPipeline foamGraphicsPipe_; // 泡 (spray/foam/bubble) 描画用（半透明合成; issue #47）
  std::shared_ptr<GravityForce> gravity_;
  FluidEngine::FoamParams foamParams_;

  float dt_       = 1.0f / 60.0f;
  float simTime_  = 0.0f;
  float bSpacing_ = 0.156f;

  float nextDiagTime_                  = 0.0f;
  static constexpr float DIAG_INTERVAL = 1.0f;

  void addEmitter(std::shared_ptr<Emitter> e) {
    if(flip_) flipEngine_.addEmitter(std::move(e));
    else engine_.addEmitter(std::move(e));
  }

  void setupScenario(const FluidConfig& cfg) {
    const glm::vec3 w = cfg.domainSize;
    const float m     = cfg.cellSize * 0.5f;      // margin
    // FLIP は 8 粒子/セル (d = cell/2)、PBF は cfg の粒子間隔
    const float d     = flip_ ? cfg.cellSize * 0.5f : cfg.particleSpacing();

    // 固定エミッタ: ダムブレイクブロック (左半分上部、1回のみ充填)
    // Y(奥行き)は薄い直方体にしN≈10万に抑える(デフォルトdomain=20mでの実測調整値)
    const float damDepthY = 1.3f;

    auto dam                = std::make_shared<AABBEmitter>();
    dam->center             = glm::vec3(w.x * 0.25f, w.y * 0.5f, w.z * 0.75f);
    dam->size               = glm::vec3(w.x * 0.5f - 2.0f * m, damDepthY, w.z * 0.5f - 2.0f * m);
    dam->vel                = glm::vec3(0.0f);
    dam->particles_per_step = (uint32_t)(dam->size.x * dam->size.y * dam->size.z * 4 / (d * d * d));
    dam->step_count         = -1;               // 1回のみ
    addEmitter(dam);

    // 移動エミッタ: 左端から右方向へ移動するボックスソース (無限放出)
    // X が広いドメイン (domain-size-x=40 を推奨) で左から右へ流体が噴出。
    // ダムと Z 半分ずつ領域を分けているため干渉しない
    auto src                = std::make_shared<AABBEmitter>();
    src->center             = glm::vec3(w.x * 0.05f, w.y * 0.5f, w.z * 0.25f);
    src->size               = glm::vec3(w.x * 0.07f, w.y * 0.35f, w.z * 0.35f);
    src->center_vel         = glm::vec3(w.x * 0.10f, 0.0f, 0.0f); // 10% domain/s で右移動
    src->vel                = glm::vec3(w.x * 0.08f, 0.0f, 0.0f); // 放出粒子に右向き初速
    const uint32_t boxCount = (uint32_t)(src->size.x * src->size.y * src->size.z / (d * d * d));
    src->particles_per_step = std::max(1u, boxCount / 400u);
    src->step_count         = 0;                  // 無限
    addEmitter(src);
  }

  void initVulkan(const FluidConfig& cfg, const std::string& boundaryObj, float rho0Arg) {
    base_.ctx.init(base_.window);
    base_.createDescriptorPool();

    gravity_ = GravityForce::FromDirection({0.0f, 0.0f, -1.0f}, 9.8f); // Z-up
    if(flip_) {
      flipEngine_.maxParticles        = maxN_;
      flipEngine_.maxDiffuseParticles = cfg.maxDiffuseParticles;
      flipEngine_.domainSize          = cfg.domainSize;
      flipEngine_.cellSize            = cfg.cellSize;
      if(rho0Arg > 0.0f) flipEngine_.rho0 = rho0Arg;
      flipEngine_.init(base_.ctx.device, base_.ctx.allocator, base_.descriptorPool, base_.ctx.graphicsCommandPool, base_.ctx.graphicsQueue, SHADER_DIR_STR);
      flipEngine_.addForce(gravity_);
      flipEngine_.foamEnabled = cfg.maxDiffuseParticles > 0;
      if(!boundaryObj.empty()) {
        try {
          LocalMeshSDF grid;
          const uint32_t idx = flipEngine_.loadColliderMesh(boundaryObj, grid, 96);
          ColliderSet cols;
          cols.addMeshSDF(idx, grid, glm::vec3(0.0f), glm::quat(1.0f, 0.0f, 0.0f, 0.0f), {0, 0, 0}, {0, 0, 0}, 0.0f, 0.0f);
          flipEngine_.setColliders(cols);
        } catch(const std::exception& e) {
          std::fprintf(stderr, "Error loading boundary: %s\n", e.what());
        }
      }
    } else {
      engine_.init(base_.ctx.device, base_.ctx.allocator, base_.descriptorPool, base_.ctx.graphicsCommandPool, base_.ctx.graphicsQueue, SHADER_DIR_STR, cfg);
      if(rho0Arg > 0.0f) engine_.rho0 = rho0Arg;
      engine_.addForce(gravity_);
      if(!boundaryObj.empty()) {
        try {
          engine_.loadBoundary(boundaryObj, bSpacing_);
        } catch(const std::exception& e) {
          std::fprintf(stderr, "Error loading boundary: %s\n", e.what());
        }
      }
    }

    // fluid_particle.vert は typeFlagIdx==0 のとき死粒子判定を行わないため FLIP の粒子バッファもそのまま描画できる
    graphicsPipe_.init(base_.ctx.device, base_.ctx.renderPass, descriptorSetLayout(), SHADER_DIR_STR + "/render/fluid_particle.vert.spv", SHADER_DIR_STR + "/render/fluid.frag.spv");

    // 泡 (spray/foam/bubble) 描画パイプライン (issue #47)。maxDiffuseParticles==0 でも
    // パイプライン自体は安価に作れるため無条件で初期化し、draw() 呼び出し側で
    // maxDiffuse>0 のときのみ描画する。
    foamGraphicsPipe_.init(base_.ctx.device, base_.ctx.renderPass, descriptorSetLayout(), SHADER_DIR_STR + "/render/foam_particle.vert.spv", SHADER_DIR_STR + "/render/foam.frag.spv", VK_PRIMITIVE_TOPOLOGY_POINT_LIST, /*enableBlend=*/true);
    if(cfg.maxDiffuseParticles > 0 && !flip_) {
      engine_.foamEnabled = true;
      engine_.setFoamParams(foamParams_);
    }

    base_.createFrameData();
  }

  VkDescriptorSetLayout descriptorSetLayout() const { return flip_ ? flipEngine_.descriptorSetLayout : engine_.descriptorSetLayout; }
  VkDescriptorSet descriptorSet() const { return flip_ ? flipEngine_.descriptorSet : engine_.descriptorSet; }
  uint32_t maxDiffuse() const { return flip_ ? flipEngine_.maxDiffuseParticles : engine_.config().maxDiffuseParticles; }

  void recordComputeCmd(VkCommandBuffer cmd) {
    // 容量拡張によるバッファ再確保はコマンドバッファ記録前に解決しておく (FLIP は step() 内で放出)
    if(!flip_) engine_.emitFromEmitters(dt_);

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);

    if(flip_) flipEngine_.step(cmd, dt_);
    else engine_.step(cmd, dt_);

    VkBufferMemoryBarrier barrier{};
    barrier.sType               = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcAccessMask       = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask       = VK_ACCESS_SHADER_READ_BIT;
    barrier.srcQueueFamilyIndex = base_.ctx.computeFamily;
    barrier.dstQueueFamilyIndex = base_.ctx.graphicsFamily;
    barrier.buffer              = flip_ ? flipEngine_.getPositionBuffer() : engine_.getPositionBuffer();
    barrier.offset              = 0;
    barrier.size                = VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, 0, 0, nullptr, 1, &barrier, 0, nullptr);

    vkEndCommandBuffer(cmd);
  }

  void recordGraphicsCmd(VkCommandBuffer cmd, uint32_t imageIdx) {
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);

    VkClearValue clear{};
    clear.color = {{0.02f, 0.04f, 0.08f, 1.0f}};

    VkRenderPassBeginInfo rp{};
    rp.sType             = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rp.renderPass        = base_.ctx.renderPass;
    rp.framebuffer       = base_.ctx.framebuffers[imageIdx];
    rp.renderArea.extent = base_.ctx.swapchainExtent;
    rp.clearValueCount   = 1;
    rp.pClearValues      = &clear;
    vkCmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);

    VkViewport vp{};
    vp.width    = (float)base_.ctx.swapchainExtent.width;
    vp.height   = (float)base_.ctx.swapchainExtent.height;
    vp.maxDepth = 1.0f;
    vkCmdSetViewport(cmd, 0, 1, &vp);
    VkRect2D sc{};
    sc.extent = base_.ctx.swapchainExtent;
    vkCmdSetScissor(cmd, 0, 1, &sc);

    detail::SimPC pc{};
    pc.worldMin = glm::vec3(0.0f);
    uint32_t nDraw;
    if(flip_) {
      pc.posIdx        = flipEngine_.posIdx;
      pc.velIdx        = flipEngine_.velIdx;
      pc.worldMax      = flipEngine_.domainSize;
      pc.boundaryStart = 0;
      nDraw            = flipEngine_.liveParticleCount();
    } else {
      pc.posIdx        = engine_.posIdx();
      pc.velIdx        = engine_.velIdx();
      pc.worldMax      = engine_.config().domainSize;
      pc.boundaryStart = engine_.config().max_boundary; // 流体パーティクル領域の開始オフセット
      nDraw            = engine_.nFluid();
    }
    pc.particleCount = nDraw;
    graphicsPipe_.draw(cmd, descriptorSet(), pc, nDraw);

    // 泡 (spray/foam/bubble) 描画（issue #47; maxDiffuseParticles==0 のとき完全スキップ）
    if(maxDiffuse() > 0) {
      detail::SimPC foamPc{};
      foamPc.posIdx        = flip_ ? flipEngine_.foamPosIdx() : engine_.foamPosIdx();
      foamPc.velIdx        = flip_ ? flipEngine_.foamVelIdx() : engine_.foamVelIdx();
      foamPc.typeFlagIdx   = flip_ ? flipEngine_.foamKindIdx() : engine_.foamKindIdx(); // foam_particle.vert は kind==0 をクリップする
      foamPc.particleCount = maxDiffuse();
      foamPc.worldMin      = glm::vec3(0.0f);
      foamPc.worldMax      = pc.worldMax;
      foamPc.boundaryStart = 0;
      foamGraphicsPipe_.draw(cmd, descriptorSet(), foamPc, maxDiffuse());
    }

    vkCmdEndRenderPass(cmd);
    vkEndCommandBuffer(cmd);
  }

  void drawFrame(int nShots) {
    auto& f = base_.frames[base_.currentFrame];
    vkWaitForFences(base_.ctx.device, 1, &f.inFlightFence, VK_TRUE, UINT64_MAX);

    uint32_t imageIdx;
    VkResult result = vkAcquireNextImageKHR(base_.ctx.device, base_.ctx.swapchain, UINT64_MAX, f.imageAvailable, VK_NULL_HANDLE, &imageIdx);
    if(result == VK_ERROR_OUT_OF_DATE_KHR) {
      base_.ctx.recreateSwapchain();
      return;
    }

    vkResetFences(base_.ctx.device, 1, &f.inFlightFence);

    simTime_ += dt_;
    stats_.frame(flip_ ? fluidStatsInfo(flipEngine_, dt_) : fluidStatsInfo(engine_, dt_));

    f.timelineValue++;
    vkResetCommandBuffer(f.computeCmd, 0);
    recordComputeCmd(f.computeCmd);

    VkTimelineSemaphoreSubmitInfo tsSig{};
    tsSig.sType                     = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    tsSig.signalSemaphoreValueCount = 1;
    tsSig.pSignalSemaphoreValues    = &f.timelineValue;

    VkSubmitInfo compSub{};
    compSub.sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    compSub.pNext                = &tsSig;
    compSub.commandBufferCount   = 1;
    compSub.pCommandBuffers      = &f.computeCmd;
    compSub.signalSemaphoreCount = 1;
    compSub.pSignalSemaphores    = &f.timelineSemaphore;
    vkQueueSubmit(base_.ctx.computeQueue, 1, &compSub, VK_NULL_HANDLE);

    vkResetCommandBuffer(f.graphicsCmd, 0);
    recordGraphicsCmd(f.graphicsCmd, imageIdx);

    std::array<uint64_t, 2> waitVals = {0, f.timelineValue};
    VkTimelineSemaphoreSubmitInfo tsWait{};
    tsWait.sType                   = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    tsWait.waitSemaphoreValueCount = 2;
    tsWait.pWaitSemaphoreValues    = waitVals.data();

    std::array<VkSemaphore, 2> waitSems            = {f.imageAvailable, f.timelineSemaphore};
    std::array<VkPipelineStageFlags, 2> waitStages = {VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT};

    VkSubmitInfo grSub{};
    grSub.sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    grSub.pNext                = &tsWait;
    grSub.waitSemaphoreCount   = 2;
    grSub.pWaitSemaphores      = waitSems.data();
    grSub.pWaitDstStageMask    = waitStages.data();
    grSub.commandBufferCount   = 1;
    grSub.pCommandBuffers      = &f.graphicsCmd;
    grSub.signalSemaphoreCount = 1;
    grSub.pSignalSemaphores    = &f.renderFinished;
    vkQueueSubmit(base_.ctx.graphicsQueue, 1, &grSub, f.inFlightFence);

    VkPresentInfoKHR present{};
    present.sType              = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores    = &f.renderFinished;
    present.swapchainCount     = 1;
    present.pSwapchains        = &base_.ctx.swapchain;
    present.pImageIndices      = &imageIdx;

    if(nShots > 0) base_.saveScreenshot(imageIdx, nShots);

    result = vkQueuePresentKHR(base_.ctx.graphicsQueue, &present);
    if(result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR || base_.framebufferResized) {
      base_.framebufferResized = false;
      base_.ctx.recreateSwapchain();
    }

    base_.currentFrame = (base_.currentFrame + 1) % BaseApp::MAX_FRAMES;
  }


  void mainLoop(int nShots) {
    while(!glfwWindowShouldClose(base_.window) && !base_.shouldExit) {
      glfwPollEvents();
      drawFrame(nShots);
    }
    vkDeviceWaitIdle(base_.ctx.device);
  }

  void cleanup() {
    graphicsPipe_.cleanup();
    foamGraphicsPipe_.cleanup();
    if(flip_) flipEngine_.cleanup();
    else engine_.cleanup();
    base_.cleanupBase();
  }
};

// ── main ──────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
  auto args = argparse::parse<FluidArgs>(argc, argv);
  FluidApp app;
  try {
    app.run(args);
  } catch(const std::exception& e) {
    std::fprintf(stderr, "Fatal: %s\n", e.what());
    return 1;
  }
  return 0;
}
