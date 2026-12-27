# ── nebula: 共通ライブラリ ───────────────────────────────────────────────────
add_library(nebula STATIC
    core/VulkanContext.cpp
    core/AttributeBuffer.cpp
    core/ComputePipeline.cpp
    core/ForceShaderCompiler.cpp
    core/Collider.cpp
    graphics/GraphicsPipeline.cpp
    graphics/ClothRenderer.cpp
    engine/EngineBase.cpp
    engine/ClothMesh.cpp
    engine/ClothSceneEngine.cpp
    engine/FluidEngine.cpp
    engine/BoundaryParticles.cpp
    engine/SoftBodyEngine.cpp
    engine/ParticleGridEngine.cpp
    engine/MPMEngine.cpp
    engine/FragmentSolver.cpp
    engine/FLIPEngine.cpp
    engine/PyroEngine.cpp
    core/LBMLattice.cpp
    engine/LBMEngine.cpp
    engine/LBMOutput.cpp
    App.cpp
)

if(APPLE)
    target_sources(nebula PRIVATE VkSafeAlloc.mm)
endif()

target_include_directories(nebula PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/core
    ${CMAKE_CURRENT_SOURCE_DIR}/engine
    ${CMAKE_CURRENT_SOURCE_DIR}/graphics
    ${CMAKE_SOURCE_DIR}/third_party/VulkanMemoryAllocator/include
    ${CMAKE_SOURCE_DIR}/third_party/argparse/include
    ${SHADERC_INCLUDE_DIR}  # shaderc: #include <shaderc/shaderc.hpp> (issue #30 Force動的コンパイル用)
)

target_link_libraries(nebula PUBLIC
    Vulkan::Vulkan
    glfw
    glm::glm
    GPUOpen::VulkanMemoryAllocator
    tinyobjloader
    ${SHADERC_LIB}
)

target_compile_definitions(nebula PUBLIC
    SHADER_DIR="${SHADER_OUT_DIR}"
    SHADER_SRC_DIR="${SHADER_SRC_DIR}"
    ASSET_DIR="${CMAKE_BINARY_DIR}/assets"
)

# VULKAN_VALIDATION は VulkanContext.cpp 内でのみ使用
target_compile_definitions(nebula PRIVATE
    $<$<CONFIG:Debug>:VULKAN_VALIDATION>
)

# NEBULA_GPU_PROFILING は PyroEngine.h/.cpp と pyro_*.cpp example から参照するため PUBLIC
if(NEBULA_GPU_PROFILING)
    target_compile_definitions(nebula PUBLIC NEBULA_GPU_PROFILING)
endif()

if(NEBULA_TRACY)
    target_compile_definitions(nebula PUBLIC NEBULA_TRACY)
    target_link_libraries(nebula PUBLIC TracyClient)
endif()

if(APPLE)
    target_compile_definitions(nebula PUBLIC VK_USE_PLATFORM_METAL_EXT)
    target_link_libraries(nebula PUBLIC "-framework Foundation")
endif()

add_dependencies(nebula shaders)

# FragmentSolver の接触計算は OpenMP があれば並列化する (無くても動く)
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    set_source_files_properties(engine/FragmentSolver.cpp PROPERTIES COMPILE_OPTIONS "${OpenMP_CXX_FLAGS}")
    target_link_libraries(nebula PUBLIC OpenMP::OpenMP_CXX)
endif()
