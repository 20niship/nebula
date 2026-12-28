cmake_minimum_required(VERSION 3.22)
project(vulkan_sim CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ── Vulkan SDK (MoltenVK) ──────────────────────────────────────────────────
# Priority: -DVULKAN_SDK=... > $VULKAN_SDK env > local LunarG install
if(NOT DEFINED VULKAN_SDK)
    if(DEFINED ENV{VULKAN_SDK})
        set(VULKAN_SDK "$ENV{VULKAN_SDK}")
    else()
        set(VULKAN_SDK "$ENV{HOME}/VulkanSDK/1.3.280.1/macOS")
    endif()
endif()
set(ENV{VULKAN_SDK} "${VULKAN_SDK}")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
list(APPEND CMAKE_PREFIX_PATH "${VULKAN_SDK}")

find_package(Vulkan REQUIRED)

find_program(GLSLC glslc HINTS "${VULKAN_SDK}/bin" REQUIRED)

option(NEBULA_GPU_PROFILING "Enable Vulkan timestamp-query GPU profiling" OFF)
option(NEBULA_TRACY "Enable Tracy profiler" OFF)
option(NEBULA_BUILD_BENCH_WARP "Build benchmarks/warp (NVIDIA Warp comparison, headless)" OFF)

# ── shaderc (実行時 GLSL→SPIR-V 動的コンパイル ──
find_path(SHADERC_INCLUDE_DIR shaderc/shaderc.hpp
    HINTS "${VULKAN_SDK}/include"
    REQUIRED
)
find_library(SHADERC_LIB
    # 依存を解決済みの共有ライブラリを優先する (Ubuntu の libshaderc_combined.a は
    # 単体でリンクできない)。共有ライブラリが無ければ Vulkan SDK の shaderc_combined。
    # 名前を shaderc にすると静的な libshaderc.a が選ばれてリンクに失敗することがある。
    NAMES libshaderc_shared.so libshaderc.so shaderc_combined
    HINTS "${VULKAN_SDK}/lib"
    REQUIRED
)

# シェーダーキャッシュのキーに shaderc 本体の版を含める (実行時には取れないので、ライブラリ内容のハッシュを使う)
file(SHA1 "${SHADERC_LIB}" SHADERC_LIB_SHA1)
add_compile_definitions(NEBULA_SHADERC_ID="${SHADERC_LIB_SHA1}")

# ── Homebrew packages ──────────────────────────────────────────────────────
list(APPEND CMAKE_PREFIX_PATH "/opt/homebrew")
find_package(glfw3   REQUIRED)
find_package(glm     REQUIRED)

# ── VulkanMemoryAllocator (header-only) ───────────────────────────────────
add_subdirectory(third_party/VulkanMemoryAllocator)

# ── Shaders ───────────────────────────────────────────────────────────────
set(SHADER_SRC_DIR ${CMAKE_SOURCE_DIR}/shaders)
set(SHADER_OUT_DIR ${CMAKE_BINARY_DIR}/shaders)
file(MAKE_DIRECTORY ${SHADER_OUT_DIR})

set(SHADER_SOURCES
    ${SHADER_SRC_DIR}/pbd/sdf_collision.comp
    ${SHADER_SRC_DIR}/pbd/sdf_collision_velocity.comp
    ${SHADER_SRC_DIR}/pbd/hash_scan_local.comp
    ${SHADER_SRC_DIR}/pbd/hash_scan_global.comp
    ${SHADER_SRC_DIR}/pbd/hash_add_base.comp
    ${SHADER_SRC_DIR}/pbd/solve_stretch.comp
    ${SHADER_SRC_DIR}/softbody/sb_solve_fused.comp
    ${SHADER_SRC_DIR}/softbody/sb_tile_bounds.comp
    ${SHADER_SRC_DIR}/render/particle.vert
    ${SHADER_SRC_DIR}/render/particle.frag
    ${SHADER_SRC_DIR}/render/particle_mat.vert
    ${SHADER_SRC_DIR}/render/particle_mat.frag
    ${SHADER_SRC_DIR}/render/cloth.vert
    ${SHADER_SRC_DIR}/render/cloth.frag
    ${SHADER_SRC_DIR}/render/string2d.vert
    ${SHADER_SRC_DIR}/render/string2d.frag
    ${SHADER_SRC_DIR}/render/fluid_particle.vert
    ${SHADER_SRC_DIR}/render/fluid.frag
    ${SHADER_SRC_DIR}/pbd/zero_cells.comp
    ${SHADER_SRC_DIR}/pbd/zero_lambdas.comp
    ${SHADER_SRC_DIR}/pbd/move_pins.comp
    ${SHADER_SRC_DIR}/fluid/fluid_absorb.comp
    ${SHADER_SRC_DIR}/render/foam_particle.vert
    ${SHADER_SRC_DIR}/render/foam.frag
    ${SHADER_SRC_DIR}/render/fluid_particle_wave.vert
    ${SHADER_SRC_DIR}/render/foam_particle_wave.vert
    ${SHADER_SRC_DIR}/fluid/fluid_lifetime.comp
    # ── XPBD Soft Body シェーダー ────────────────────────────────────────
    ${SHADER_SRC_DIR}/softbody/sb_solve_volume.comp
    ${SHADER_SRC_DIR}/softbody/sb_zero_vol_lambdas.comp
    ${SHADER_SRC_DIR}/softbody/sb_particle_collision.comp
    ${SHADER_SRC_DIR}/render/sb_wire.vert
    ${SHADER_SRC_DIR}/render/sb_wire.frag
    # ── MPM シェーダー ────────────────────────────────────────────────────
    ${SHADER_SRC_DIR}/mpm/mpm_zero_grid.comp
    ${SHADER_SRC_DIR}/mpm/mpm_bounds.comp
    ${SHADER_SRC_DIR}/mpm/mpm_bounds_finish.comp
    ${SHADER_SRC_DIR}/mpm/mpm_sort_hist.comp
    ${SHADER_SRC_DIR}/mpm/mpm_sort_scan.comp
    ${SHADER_SRC_DIR}/mpm/mpm_sort_scatter.comp
    ${SHADER_SRC_DIR}/mpm/mpm_reorder_gather.comp
    ${SHADER_SRC_DIR}/mpm/mpm_reorder_apply.comp
    ${SHADER_SRC_DIR}/mpm/mpm_p2g.comp
    ${SHADER_SRC_DIR}/mpm/mpm_grid_update.comp
    ${SHADER_SRC_DIR}/mpm/mpm_g2p.comp
    ${SHADER_SRC_DIR}/mpm/mpm_separate.comp
    # ── FLIP (圧力投影 + 泡) シェーダー ───────────────────────────────────
    ${SHADER_SRC_DIR}/flip/flip_classify.comp
    ${SHADER_SRC_DIR}/flip/flip_divergence.comp
    ${SHADER_SRC_DIR}/flip/flip_pressure_rb.comp
    ${SHADER_SRC_DIR}/flip/flip_project.comp
    ${SHADER_SRC_DIR}/flip/flip_foam_generate.comp
    ${SHADER_SRC_DIR}/flip/flip_foam_advect.comp
    # ── Pyro (グリッドベース煙・火炎) シェーダー ─────────────────────────────
    ${SHADER_SRC_DIR}/pyro/pyro_emit.comp
    ${SHADER_SRC_DIR}/pyro/pyro_combustion.comp
    ${SHADER_SRC_DIR}/pyro/pyro_obstacle_bc.comp
    ${SHADER_SRC_DIR}/pyro/pyro_rotate_sdf.comp
    ${SHADER_SRC_DIR}/pyro/pyro_advect.comp
    ${SHADER_SRC_DIR}/pyro/pyro_curl.comp
    ${SHADER_SRC_DIR}/pyro/pyro_divergence.comp
    ${SHADER_SRC_DIR}/pyro/pyro_pressure_gs.comp
    ${SHADER_SRC_DIR}/pyro/pyro_project.comp
    ${SHADER_SRC_DIR}/pyro/pyro_maccormack.comp
    ${SHADER_SRC_DIR}/pyro/pyro_post.comp
    ${SHADER_SRC_DIR}/pyro/pyro_mg.comp
    ${SHADER_SRC_DIR}/pyro/pyro_mg_fused.comp
    ${SHADER_SRC_DIR}/pyro/pyro_solid_mask.comp
    ${SHADER_SRC_DIR}/pyro/pyro_upres.comp
    # ── LBM (格子ボルツマン法) シェーダー ──────────────────────────────────
    ${SHADER_SRC_DIR}/lbm/lbm_step.comp
    ${SHADER_SRC_DIR}/lbm/lbm_zouhe.comp
    ${SHADER_SRC_DIR}/lbm/lbm_macroscopic.comp
    ${SHADER_SRC_DIR}/lbm/lbm_init.comp
    ${SHADER_SRC_DIR}/lbm/lbm_halo.comp
    ${SHADER_SRC_DIR}/lbm/lbm_periodic_halo.comp
    ${SHADER_SRC_DIR}/lbm/lbm_reduce.comp
    ${SHADER_SRC_DIR}/lbm/lbm_collider.comp
    ${SHADER_SRC_DIR}/lbm/lbm_emit.comp
    ${SHADER_SRC_DIR}/lbm/lbm_voxelize.comp
    ${SHADER_SRC_DIR}/lbm/lbm_render.comp
    ${SHADER_SRC_DIR}/lbm/lbm_flagstats.comp
    ${SHADER_SRC_DIR}/lbm/lbm_slowlist.comp
    ${SHADER_SRC_DIR}/lbm/lbm_mass.comp
)

set(SHADER_SPV)
foreach(SHADER ${SHADER_SOURCES})
    # 出力は shaders/ 以下のフォルダ構成のまま (例: pyro/pyro_post.comp.spv)
    file(RELATIVE_PATH FNAME ${SHADER_SRC_DIR} ${SHADER})
    set(SPV "${SHADER_OUT_DIR}/${FNAME}.spv")
    get_filename_component(SPV_DIR ${SPV} DIRECTORY)
    file(MAKE_DIRECTORY ${SPV_DIR})
    add_custom_command(
        OUTPUT  ${SPV}
        COMMAND ${GLSLC} --target-env=vulkan1.2
                         -I ${SHADER_SRC_DIR}
                         -o ${SPV} ${SHADER}
        DEPENDS ${SHADER} ${SHADER_SRC_DIR}/common/common.glsl
                ${SHADER_SRC_DIR}/mpm/mpm_common.glsl ${SHADER_SRC_DIR}/common/collider_common.glsl
                ${SHADER_SRC_DIR}/pyro/pyro_common.glsl ${SHADER_SRC_DIR}/pyro/pyro_pass_common.glsl ${SHADER_SRC_DIR}/flip/flip_foam_common.glsl
                ${SHADER_SRC_DIR}/lbm/lbm_common.glsl ${SHADER_SRC_DIR}/lbm/lbm_lattice.glsl
        COMMENT "Compiling shader ${FNAME}"
    )
    list(APPEND SHADER_SPV ${SPV})
endforeach()

add_custom_target(shaders ALL DEPENDS ${SHADER_SPV})

# ── Tracy プロファイラ (FetchContent、NEBULA_TRACY=ON のときのみ取得・ビルド) ──
include(FetchContent)
if(NEBULA_TRACY)
    set(TRACY_ENABLE ON CACHE BOOL "" FORCE)
    FetchContent_Declare(
        tracy
        GIT_REPOSITORY https://github.com/wolfpld/tracy.git
        GIT_TAG        v0.13.1
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(tracy)
endif()

# ── doctest (ヘッダオンリー、FetchContent 経由) ───────────────────────────
FetchContent_Declare(
    doctest
    GIT_REPOSITORY https://github.com/doctest/doctest.git
    GIT_TAG        v2.4.11
    GIT_SHALLOW    TRUE
)
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
FetchContent_MakeAvailable(doctest)

# ── tinyobjloader (OBJ 境界粒子ローダー) ─────────────────────────────────
FetchContent_Declare(
    tinyobjloader
    GIT_REPOSITORY https://github.com/tinyobjloader/tinyobjloader.git
    GIT_TAG        v2.0.0rc13
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(tinyobjloader)

# examples 用アセット (球/牛 STL, sphere.obj, cube .sb) はリポジトリに置かず configure 時にビルドディレクトリへ生成する
set(ASSET_DIR ${CMAKE_BINARY_DIR}/assets)
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  execute_process(COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/gen_assets.py ${ASSET_DIR} RESULT_VARIABLE ASSET_RC)
  if(NOT ASSET_RC EQUAL 0)
    message(WARNING "tools/gen_assets.py に失敗 (numpy が必要): 一部 example のアセットが無い")
  endif()
else()
  message(WARNING "Python3 が見つからないためアセットを生成しない")
endif()

add_subdirectory(src)

# ── 共通設定ヘルパー ─────────────────────────────────────────────────────
function(add_sim_example TARGET)
    # ARGN = source files
    add_executable(${TARGET} ${ARGN})
    add_dependencies(${TARGET} shaders)
    target_link_libraries(${TARGET} PRIVATE nebula)
    if(APPLE)
        set_target_properties(${TARGET} PROPERTIES
            BUILD_RPATH   "${VULKAN_SDK}/lib"
            INSTALL_RPATH "${VULKAN_SDK}/lib"
        )
    endif()
endfunction()

enable_testing()
add_subdirectory(tests)

# ── cloth_3d: 3D 布シミュレーション (Phase 3) ─────────────────────────────
add_sim_example(cloth_3d examples/cloth_3d.cpp)

# ── string_2d: 2D 糸シミュレーション (自己衝突検証) ──────────────────────
add_sim_example(string_2d examples/string_2d.cpp)

# ── fluid_pbf: Phase 4 PBF 流体シミュレーション ───────────────────────────
add_sim_example(fluid_pbf examples/fluid_pbf.cpp)

# ── fluid_absorb: 楕円水たまり + 移動円柱吸収ポート ────────────────────────────
add_sim_example(fluid_absorb examples/fluid_absorb.cpp)

# ── fluid_sphere: 球体容器内 PBF 流体 (UI なし自動スポーン) ──────────────────
add_sim_example(fluid_sphere examples/fluid_sphere.cpp)

# ── fluid_milk_crown: 表面張力デモ (水たまり + 落下水滴; issue #75) ──────────
add_sim_example(fluid_milk_crown examples/fluid_milk_crown.cpp)

# ── smoke: 煙パーティクルシミュレーション ─────────────────────────────────────
add_sim_example(smoke examples/smoke.cpp)

# ── screw_fluid: TC8 回転スクリュー in PBF 流体 ──────────────────────────────
add_sim_example(screw_fluid examples/screw_fluid.cpp)

# ── fluid_wave_foam: 波発生パドル + Bunny 障害物 + 泡 (issue #47) ────────────
add_sim_example(fluid_wave_foam examples/fluid_wave_foam.cpp)

# ── cloth_scene: TC5 布2枚 / TC7 4隅ねじれ ──────────────────────────────────
add_sim_example(cloth_scene examples/cloth_scene.cpp)

# ── xpbd_softbody: XPBD 四面体ソフトボディシミュレーション ──────────────────
add_sim_example(xpbd_softbody examples/xpbd_softbody.cpp)

# ── mpm_elastic: GPU MPM 弾性/塑性シミュレーション ─────────────────────────
add_sim_example(mpm_elastic examples/mpm_elastic.cpp)

# ── mpm_multimaterial: 弾性体 + 砂 混在シミュレーション ─────────────────
add_sim_example(mpm_multimaterial examples/mpm_multimaterial.cpp)

# ── mpm_avalanche: 山岳地形 + Drucker-Prager 雪崩 (~80K 粒子) ───────────
add_sim_example(mpm_avalanche examples/mpm_avalanche.cpp)

# ── mpm_geolayer: 地層崩壊 (複数マテリアル) ──────────────────────────────────
add_sim_example(mpm_geolayer examples/mpm_geolayer.cpp)

# ── mpm_snow_impact: 移動箱 SDF による雪衝突 ─────────────────────────────────
add_sim_example(mpm_snow_impact examples/mpm_snow_impact.cpp)

# ── mpm_tire_sand: 転がるタイヤ(円柱MESH_SDF)による砂の巻き上げ ───────────────
add_sim_example(mpm_tire_sand examples/mpm_tire_sand.cpp)

# ── mpm_milk_cookie: ミルク(流体) + クッキー(脆性固体) をブレンダーの刃で撹拌 ──────
add_sim_example(mpm_milk_cookie examples/mpm_milk_cookie.cpp)

# ── fluid_spume: spume README の FLIP 液体シーン集 (geyser/outfall/culvert/slab/dual)。既定 MPM、--flip で FLIPEngine ──
add_sim_example(fluid_spume examples/fluid_spume.cpp)

# ── Pyro (グリッドベース煙・火炎) ヘッドレス実行例 ───────────────────────────
if(APPLE)
    set(PYRO_PLATFORM_WRAPPERS ${CMAKE_CURRENT_SOURCE_DIR}/tests/helpers/VkWrapper.mm)
else()
    set(PYRO_PLATFORM_WRAPPERS "")
endif()

function(add_pyro_example TARGET SOURCE_FILE)
    add_executable(${TARGET}
        ${SOURCE_FILE}
        tests/helpers/HeadlessCtx.cpp
        ${PYRO_PLATFORM_WRAPPERS}
    )
    add_dependencies(${TARGET} shaders)
    target_include_directories(${TARGET} PRIVATE tests)
    target_link_libraries(${TARGET} PRIVATE nebula)
    if(APPLE)
        set_target_properties(${TARGET} PROPERTIES
            BUILD_RPATH   "${VULKAN_SDK}/lib"
            INSTALL_RPATH "${VULKAN_SDK}/lib"
        )
    endif()
endfunction()

add_pyro_example(pyro_basic       examples/pyro_basic.cpp)
# ── LBM headless examples (物理 + VTK/CSV 出力のみ。可視化は PyVista) ────────
add_pyro_example(lbm_cavity2d   examples/lbm_cavity2d.cpp)
add_pyro_example(lbm_cylinder2d examples/lbm_cylinder2d.cpp)
add_pyro_example(lbm_cavity3d   examples/lbm_cavity3d.cpp)
add_pyro_example(lbm_moving_body examples/lbm_moving_body.cpp)
add_pyro_example(lbm_moving_bench examples/lbm_moving_bench.cpp)
add_pyro_example(lbm_tc_verify    examples/lbm_tc_verify.cpp)
add_pyro_example(lbm_render      examples/lbm_render.cpp)
add_pyro_example(lbm_sparse_bench examples/lbm_sparse_bench.cpp)
add_pyro_example(pyro_cow_blast   examples/pyro_cow_blast.cpp)
add_pyro_example(pyro_explosion   examples/pyro_explosion.cpp)

# ── benchmarks/warp: NVIDIA Warp との比較ベンチ (既定 OFF, CI 非対象) ────────
option(NEBULA_BUILD_DEMOS "Build examples/demo (headless high-quality demos for Blender rendering)" OFF)
if(NEBULA_BUILD_DEMOS)
    add_subdirectory(examples/demo)
endif()

if(NEBULA_BUILD_BENCH_WARP)
    add_subdirectory(benchmarks/warp)
endif()

# ── capture_all: capture_sim.py が使う実行ファイルを一括ビルドするための集約ターゲット ──
add_custom_target(capture_all DEPENDS
    fluid_pbf cloth_3d cloth_scene smoke fluid_absorb xpbd_softbody
    screw_fluid fluid_wave_foam mpm_elastic mpm_avalanche mpm_multimaterial
    mpm_snow_impact mpm_geolayer mpm_tire_sand mpm_milk_cookie fluid_spume pyro_cow_blast pyro_explosion
)
