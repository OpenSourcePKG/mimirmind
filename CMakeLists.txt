cmake_minimum_required(VERSION 3.21)
project(mimirmind
    VERSION 0.0.1
    DESCRIPTION "Standalone C++ inference engine for GGUF, multi-backend"
    LANGUAGES CXX
)

# ---- Backend selection ------------------------------------------------------
#
# Each GPU backend is opt-in at configure time. Default is Level Zero ON
# because Meteor Lake iGPU is today's production target; HIP defaults OFF
# because the implementation lives on an isolated branch (see the
# HW-Abstraktions-Strategie note, revision 2026-07-14). Configure with
#   -DMIMIRMIND_ENABLE_L0=OFF   to skip the entire Level Zero build
#                               (mimirmind binary, munin, spv_kernels,
#                                gpu_tests, prefill_bench, l0_ipc_testrig
#                                are omitted). Useful on hosts without
#                                Intel HW / ocloc / IGC libs.
#   -DMIMIRMIND_ENABLE_HIP=ON   placeholder — no HIP backend impl yet,
#                               the option exists so callers can opt in
#                               once the isolated branch merges. Toggling
#                               ON without HIP sources present is a no-op
#                               plus a status message.
# With both OFF, only the pure-CPU test binaries build. A configure will
# succeed but produce nothing that can run a model.
option(MIMIRMIND_ENABLE_L0   "Build the Level Zero backend and all L0-tied consumers" ON)
option(MIMIRMIND_ENABLE_HIP  "Build the HIP backend (placeholder — no impl on main yet)" OFF)
option(MIMIRMIND_ENABLE_CUDA "Build the CUDA backend skeleton (DGX Spark bringup)" OFF)
# cuDNN 9 SDPA (fused flash attention) — the D256 prefill-attn path that the
# hand-rolled tensor-core kernels cannot beat on sm_121 (99 KiB smem cap).
# Opt-in; needs cuDNN 9.x + cudnn-frontend headers (see MIMIRMIND_CUDNN_ROOT /
# MIMIRMIND_CUDNN_FE_ROOT). Requires MIMIRMIND_ENABLE_CUDA.
option(MIMIRMIND_ENABLE_CUDNN "Build the cuDNN SDPA attention path (GB10 prefill)" OFF)
set(MIMIRMIND_CUDNN_ROOT    "" CACHE PATH "cuDNN install root (has include/ and lib/)")
set(MIMIRMIND_CUDNN_FE_ROOT "" CACHE PATH "cudnn-frontend include root (has cudnn_frontend.h)")

# C++23 required — std::expected in src/core/ipc/ for the M-Munin
# error-return convention (see decisions/2026-07-13-m-munin-scope.md).
# GCC 13+ and Clang 16+ both ship it in <expected>. If a build host
# stalls on this, upgrading the toolchain is preferable to reverting
# the ipc layer to an ad-hoc Result<T,E> substitute.
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_compile_options(
    -Wall
    -Wextra
    -Wpedantic
    -Wshadow
    -Wnon-virtual-dtor
    -Wold-style-cast
    -Wcast-align
    -Wunused
    -Woverloaded-virtual
    -Wconversion
    -Wsign-conversion
    -Wnull-dereference
    -Wdouble-promotion
    -Wformat=2
)

# ---- Level Zero loader + SPIR-V toolchain -----------------------------------
#
# Both blocks only run when the L0 backend is enabled. FATAL_ERROR remains
# fatal in that case — an explicit opt-in must find its dependencies. With
# MIMIRMIND_ENABLE_L0=OFF nothing here executes, no L0 headers or ocloc
# need to be installed on the host.

if(MIMIRMIND_ENABLE_L0)
    find_path(LEVEL_ZERO_INCLUDE_DIR ze_api.h
        PATHS /usr/include /usr/local/include
        PATH_SUFFIXES level_zero
        DOC "Path to <level_zero/ze_api.h>"
    )

    find_library(LEVEL_ZERO_LIBRARY
        NAMES ze_loader
        PATHS /usr/lib /usr/lib/x86_64-linux-gnu /usr/local/lib
        DOC "Path to libze_loader.so"
    )

    if(NOT LEVEL_ZERO_INCLUDE_DIR OR NOT LEVEL_ZERO_LIBRARY)
        message(FATAL_ERROR
            "\n  Level Zero loader not found (MIMIRMIND_ENABLE_L0=ON requested it).\n"
            "  On Debian/Ubuntu, install with:\n"
            "    sudo apt install level-zero level-zero-dev\n"
            "  For recent versions, use Intel's APT repo:\n"
            "    https://dgpu-docs.intel.com/driver/client/overview.html\n"
            "  Or build the loader from source (github.com/oneapi-src/level-zero) into /usr/local.\n"
            "  Configure with -DMIMIRMIND_ENABLE_L0=OFF to skip the Level Zero build entirely.\n"
        )
    endif()

    message(STATUS "Level Zero headers: ${LEVEL_ZERO_INCLUDE_DIR}")
    message(STATUS "Level Zero library: ${LEVEL_ZERO_LIBRARY}")

    find_program(OCLOC_EXECUTABLE
        NAMES ocloc
        DOC "Intel OpenCL Offline Compiler — compiles .cl to .spv")

    if(NOT OCLOC_EXECUTABLE)
        message(FATAL_ERROR
            "\n  ocloc not found (MIMIRMIND_ENABLE_L0=ON requires it for SPV kernel build).\n"
            "  On Debian/Ubuntu via Intel repo: apt install intel-ocloc libigc2 libigdfcl2\n"
            "  (or the Intel client driver bundle from\n"
            "   https://dgpu-docs.intel.com/driver/client/overview.html)\n"
            "  Configure with -DMIMIRMIND_ENABLE_L0=OFF to skip.\n")
    endif()

    message(STATUS "ocloc: ${OCLOC_EXECUTABLE}")
endif()

if(MIMIRMIND_ENABLE_HIP)
    # HIP CMake package ships with ROCm at /opt/rocm/lib/cmake/hip. Consumers
    # on non-default ROCm installs can override via -DHIP_DIR=... or by
    # exporting HIP_PATH. Once found, `hip::host` provides the include dirs
    # + libamdhip64 link line for host-side HIP runtime consumers.
    #
    # The skeleton only uses host-side HIP (hipGetDeviceCount, hipSetDevice,
    # hipGetDeviceProperties). Actual kernel compilation (setting
    # CMAKE_HIP_ARCHITECTURES + enabling the HIP language) comes with the
    # first kernel port on this branch, not with the skeleton.
    if(NOT DEFINED HIP_PATH AND NOT DEFINED ENV{HIP_PATH})
        set(HIP_PATH "/opt/rocm" CACHE PATH "Path to the ROCm/HIP install")
    endif()
    list(APPEND CMAKE_PREFIX_PATH "${HIP_PATH}")
    find_package(hip QUIET CONFIG)
    if(NOT hip_FOUND)
        message(FATAL_ERROR
            "\n  HIP not found (MIMIRMIND_ENABLE_HIP=ON requested it).\n"
            "  On Ubuntu with ROCm installed via amdgpu-install, HIP CMake\n"
            "  configs live at /opt/rocm/lib/cmake/hip. Override with\n"
            "    -DHIP_PATH=/path/to/rocm\n"
            "  or export HIP_PATH before configure.\n"
            "  Configure with -DMIMIRMIND_ENABLE_HIP=OFF to skip.\n")
    endif()
    message(STATUS "HIP found at: ${HIP_PATH} (version ${hip_VERSION})")

    # hipcc — for compiling .hip source into standalone hsaco code
    # objects that HipModule loads at runtime via hipModuleLoadData.
    # `--genco` is the hipcc mode that produces one .hsaco per input.
    find_program(HIPCC_EXECUTABLE
        NAMES hipcc
        HINTS "${HIP_PATH}/bin" /usr/bin /usr/local/bin
        DOC "hipcc — compiles .hip to .hsaco (with --genco)")
    if(NOT HIPCC_EXECUTABLE)
        message(FATAL_ERROR
            "\n  hipcc not found (MIMIRMIND_ENABLE_HIP=ON requires it for\n"
            "  .hip -> .hsaco kernel builds). Install via ROCm's\n"
            "  amdgpu-install --usecase=rocm, or add -DHIPCC_EXECUTABLE=<path>.\n")
    endif()
    message(STATUS "hipcc: ${HIPCC_EXECUTABLE}")

    # Target arch(s) for hipcc --genco. Default targets our home-lab
    # Radeon RX 7800 XT (Navi 32). Override with e.g.
    #   -DMIMIRMIND_HIP_ARCHS="gfx1101;gfx1100;gfx1102"
    # once the kernel port validates on multiple boards.
    set(MIMIRMIND_HIP_ARCHS "gfx1101"
        CACHE STRING "HIP offload archs for hipcc --genco (semicolon list)")
endif()

if(MIMIRMIND_ENABLE_CUDA)
    # Pre-check for nvcc so we can emit an actionable error with the
    # exact override flag before `enable_language(CUDA)` fires cmake's
    # own stock "Failed to find nvcc" message. Same pattern as the HIP
    # block's hipcc probe above.
    find_program(NVCC_EXECUTABLE
        NAMES nvcc
        HINTS ${CUDAToolkit_ROOT} $ENV{CUDAToolkit_ROOT}
              /usr/local/cuda/bin /opt/cuda/bin
        DOC "nvcc — NVIDIA CUDA compiler driver")
    if(NOT NVCC_EXECUTABLE)
        message(FATAL_ERROR
            "\n  nvcc not found (MIMIRMIND_ENABLE_CUDA=ON requires the CUDA Toolkit).\n"
            "  On Debian/Ubuntu ARM64 (DGX Spark) via NVIDIA's apt repo:\n"
            "    sudo apt install cuda-toolkit-12-6\n"
            "  Or point us at an existing install:\n"
            "    -DCUDAToolkit_ROOT=/path/to/cuda\n"
            "  Configure with -DMIMIRMIND_ENABLE_CUDA=OFF to skip the CUDA build entirely.\n")
    endif()
    message(STATUS "nvcc: ${NVCC_EXECUTABLE}")

    # CUDAToolkit provides cudart, cuBLAS/cuBLASLt, nvrtc etc. On DGX
    # Spark (Grace ARM + Blackwell GB10) CUDA 12.6+ ships via NVIDIA's
    # arm64 apt repo. Kernel files (.cu) arrive with Track 4 — the
    # skeleton compiles pure C++ against CUDA::cudart only.
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    # Per ds4/DwarfStar scan (Synaipse: research/ds4-dwarfstar-scan-2026-07-16.md)
    # we keep CMAKE_CUDA_ARCHITECTURES OFF so nvcc emits PTX and the
    # driver JITs on the target — Blackwell (sm_120) is too new for
    # stable hard-coding today. Override with e.g.
    #   -DCMAKE_CUDA_ARCHITECTURES="90-real;120-virtual"
    # once we have a stable Spark baseline.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES OFF)
    endif()

    message(STATUS "CUDA Toolkit: ${CUDAToolkit_VERSION} at ${CUDAToolkit_INCLUDE_DIRS}")
endif()

if(MIMIRMIND_ENABLE_L0)

set(KERNEL_SOURCES
    kernels/cl/common/rmsnorm.cl
    kernels/cl/common/matmul_f32_vec.cl
    kernels/cl/common/matmul_q3k_vec.cl
    kernels/cl/common/matmul_q4k_vec.cl
    kernels/cl/common/matmul_q5k_vec.cl
    kernels/cl/common/matmul_q6k_vec.cl
    kernels/cl/common/matmul_q8_0_vec.cl
    kernels/cl/common/matmul_q6k_gemm.cl
    kernels/cl/common/matmul_q4k_gemm.cl
    kernels/cl/common/matmul_q8_0_gemm.cl
    kernels/cl/llm/qkv_split.cl
    kernels/cl/common/add_bias.cl
    kernels/cl/common/add_residual.cl
    kernels/cl/common/silu_mul.cl
    kernels/cl/llm/rope_inplace.cl
    kernels/cl/llm/rope_inplace_interleaved.cl
    kernels/cl/llm/rope_mrope.cl
    kernels/cl/llm/split_head_pair.cl
    kernels/cl/common/sigmoid_gate_mul.cl
    kernels/cl/common/l2_norm.cl
    kernels/cl/llm/ssm_conv1d.cl
    kernels/cl/llm/gated_deltanet_ar.cl
    kernels/cl/llm/deltanet_gate.cl
    kernels/cl/common/sigmoid_inplace.cl
    kernels/cl/llm/gather_heads_from_channels.cl
    kernels/cl/common/mul_scalar.cl
    kernels/cl/common/gelu_mul.cl
    kernels/cl/common/layernorm.cl
    kernels/cl/common/gelu_erf.cl
    kernels/cl/common/tanh_inplace.cl
    kernels/cl/common/encoder_embed_add.cl
    kernels/cl/llm/attention_encoder.cl
    kernels/cl/llm/attention_encoder_batched.cl
    kernels/cl/common/rmsnorm_gemma.cl
    kernels/cl/common/rmsnorm_no_weight.cl
    kernels/cl/llm/rmsnorm_qkv.cl
    kernels/cl/common/add_rmsnorm.cl
    kernels/cl/llm/rope_inplace_ff.cl
    kernels/cl/llm/rope_inplace_ff_interleaved.cl
    kernels/cl/llm/attention.cl
    kernels/cl/llm/attention_flash_partial.cl
    kernels/cl/llm/attention_flash_merge.cl
    kernels/cl/llm/attention_prefill_flash.cl
    kernels/cl/llm/attention_fp16.cl
    kernels/cl/llm/attention_flash_partial_fp16.cl
    kernels/cl/llm/attention_prefill_flash_fp16.cl
    kernels/cl/llm/rmsnorm_qkv_fp16.cl
    kernels/cl/llm/qkv_split_fp16.cl
    kernels/cl/llm/rope_inplace_fp16.cl
    kernels/cl/llm/rope_inplace_ff_fp16.cl
    kernels/cl/llm/kv_quant_commit_q8_0.cl
    kernels/cl/llm/attention_q8_0.cl
    kernels/cl/llm/attention_flash_partial_q8_0.cl
    kernels/cl/llm/attention_prefill_flash_q8_0.cl
    kernels/cl/llm/attention_prefill_flash_q8_0_gqa.cl
    kernels/cl/common/scaled_add_residual.cl
    kernels/cl/common/x_quant_i8.cl
    kernels/cl/common/matmul_q8_0_vec_dp4a.cl
    kernels/cl/common/matmul_q4k_vec_dp4a.cl
    kernels/cl/common/matmul_q8_0_gemm_v2.cl
    kernels/cl/common/matmul_q6k_gemm_v2.cl
    kernels/cl/common/matmul_q4k_gemm_v2.cl
    kernels/cl/common/matmul_q8_0_vec_reorder.cl
    kernels/cl/llm/moe_down_fused_k_q6k.cl
    kernels/cl/llm/moe_down_fused_k_q8_0.cl
    kernels/cl/llm/moe_gateup_fused_k_q6k.cl
    kernels/cl/llm/moe_topk.cl
)

set(KERNEL_SPV_FILES "")
set(SPV_OUTPUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/spv)
file(MAKE_DIRECTORY ${SPV_OUTPUT_DIR})

foreach(src IN LISTS KERNEL_SOURCES)
    get_filename_component(kname ${src} NAME_WE)
    set(spv ${SPV_OUTPUT_DIR}/${kname}.spv)
    add_custom_command(
        OUTPUT ${spv}
        # ocloc -spv_only writes <name>_<device>.spv by default; without
        # -device the suffix is just "_" so we'd get rmsnorm_.spv.
        # -output_no_suffix drops that, but it still uses the input file's
        # basename — exactly what we want.
        COMMAND ${OCLOC_EXECUTABLE} compile
                -file ${CMAKE_CURRENT_SOURCE_DIR}/${src}
                -options "-cl-std=CL3.0"
                -spv_only
                -output_no_suffix
                -out_dir ${SPV_OUTPUT_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${src}
        WORKING_DIRECTORY ${SPV_OUTPUT_DIR}
        COMMENT "ocloc -> ${kname}.spv"
        VERBATIM
    )
    list(APPEND KERNEL_SPV_FILES ${spv})
endforeach()

# Second build of attention_prefill_flash_q8_0_gqa.cl with a smaller
# K-tile. Same source, ocloc gets `-D ATTN_FLASH_PREFILL_KTILE=64` so
# the `#ifndef` in the kernel picks up the override. We copy the source
# to a distinct basename first because ocloc's -output_no_suffix names
# the SPV after the input basename — that lets both variants coexist
# in the same spv/ directory. Dispatch picks at runtime via
# `features.flashPrefillKTileQ8` in config.json.
set(GQA_KTILE64_CL  ${CMAKE_CURRENT_BINARY_DIR}/attention_prefill_flash_q8_0_gqa_ktile64.cl)
set(GQA_KTILE64_SPV ${SPV_OUTPUT_DIR}/attention_prefill_flash_q8_0_gqa_ktile64.spv)
add_custom_command(
    OUTPUT ${GQA_KTILE64_CL}
    COMMAND ${CMAKE_COMMAND} -E copy
            ${CMAKE_CURRENT_SOURCE_DIR}/kernels/cl/llm/attention_prefill_flash_q8_0_gqa.cl
            ${GQA_KTILE64_CL}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/cl/llm/attention_prefill_flash_q8_0_gqa.cl
    VERBATIM
)
add_custom_command(
    OUTPUT ${GQA_KTILE64_SPV}
    COMMAND ${OCLOC_EXECUTABLE} compile
            -file ${GQA_KTILE64_CL}
            -options "-cl-std=CL3.0 -D ATTN_FLASH_PREFILL_KTILE=64"
            -spv_only
            -output_no_suffix
            -out_dir ${SPV_OUTPUT_DIR}
    DEPENDS ${GQA_KTILE64_CL}
    WORKING_DIRECTORY ${SPV_OUTPUT_DIR}
    COMMENT "ocloc -> attention_prefill_flash_q8_0_gqa_ktile64.spv (KTILE=64)"
    VERBATIM
)
list(APPEND KERNEL_SPV_FILES ${GQA_KTILE64_SPV})

add_custom_target(spv_kernels ALL DEPENDS ${KERNEL_SPV_FILES})

endif() # MIMIRMIND_ENABLE_L0 (SPV kernel block)

# cpp-httplib pulls in <thread> and <pthread> for its server loop; also
# used by mimirmind_core_common::Log for its background file sink.
find_package(Threads REQUIRED)

# OpenSSL — in-process TLS (httplib SSLServer) + CSPRNG for API-key
# generation and X509/EC self-signed cert minting (src/core/security/).
find_package(OpenSSL REQUIRED)

# ---- mimirmind_core_common — pure-CPU foundation library --------------------
#
# The pieces that never touch Level Zero: config parsing, GGUF loading,
# logging, on-wire IPC serde (framing, TensorManifest, WireOps), MuninClient
# (pure serde against the wire), MappedFile (mmap wrapper), governor-lock
# helpers. Buildable on any host, no GPU SDK required. Pure-CPU unit tests
# link only this library.

add_library(mimirmind_core_common STATIC
    src/core/backend/BackendPool.cpp
    src/core/backend/BackendRegistry.cpp
    src/core/backend/HwFingerprint.cpp
    src/core/config/Config.cpp
    src/core/cpu/CpuContext.cpp
    src/core/gguf/GgufReader.cpp
    src/core/gguf/GgufReaderShmChunks.cpp
    src/core/gguf/GgufTypes.cpp
    src/core/gguf/TensorFingerprint.cpp
    src/core/gguf/WeightsMap.cpp
    src/core/ipc/MuninClient.cpp
    src/core/ipc/ShmIpcExporter.cpp
    src/core/ipc/ShmIpcImporter.cpp
    src/core/ipc/SharedWeightArena.cpp
    src/core/ipc/TensorManifest.cpp
    src/core/ipc/UnixSocketFrame.cpp
    src/core/ipc/WeightArenaExporter.cpp
    src/core/ipc/WeightArenaManifest.cpp
    src/core/ipc/WireOps.cpp
    src/munin/ShmAttachSession.cpp
    src/munin/ShmChunkAllocator.cpp
    src/munin/ShmDaemon.cpp
    src/munin/ShmLoadedModel.cpp
    src/munin/ShmModelStore.cpp
    src/munin/ShmSocketServer.cpp
    src/core/modelopt/BlockScaleSwizzle.cpp
    src/core/modelopt/HfQuantConfig.cpp
    src/core/modelopt/ModelOptQuant.cpp
    src/core/modelopt/ModelOptWeightLayout.cpp
    src/core/modelopt/ModelOptWeightAssembler.cpp
    src/core/modelopt/NvFp4Reference.cpp
    src/core/modelopt/CompressedTensorsConfig.cpp
    src/core/modelopt/Qwen3_5MoeGgufMap.cpp
    src/core/modelopt/Qwen3_5MoeMaterializer.cpp
    src/core/modelopt/Qwen3_5DenseMaterializer.cpp
    src/core/modelopt/Gemma4Materializer.cpp
    src/core/modelopt/Kolibri1Materializer.cpp
    src/core/safetensors/SafetensorsDtype.cpp
    src/core/safetensors/SafetensorsHeader.cpp
    src/core/safetensors/SafetensorsIndex.cpp
    src/core/safetensors/SafetensorsModel.cpp
    src/core/safetensors/SafetensorsReader.cpp
    src/core/safetensors/CheckpointFingerprint.cpp
    src/core/rune/Futhark.cpp
    src/core/rune/RuneApplier.cpp
    src/core/rune/RuneFile.cpp
    src/core/rune/RuneFormat.cpp
    src/core/os/MappedFile.cpp
    src/core/log/Log.cpp
    src/core/log/LogRing.cpp
    src/core/log/StreamCapture.cpp
    src/core/os/GovernorLock.cpp
    src/core/security/ApiKeyStore.cpp
    src/core/security/KeyHash.cpp
    src/core/security/SelfSignedCert.cpp
    src/runtime/serving/BatchCapacityProbe.cpp
    src/runtime/serving/PagedKvBlockAllocator.cpp
    src/runtime/serving/SlotBlockTable.cpp
    src/runtime/serving/PagedKvSequence.cpp
    src/runtime/serving/PagedKvPool.cpp
    src/runtime/serving/KvCacheSlabPool.cpp
    src/runtime/serving/SlabDecodeStepper.cpp
    src/runtime/serving/ChunkedPrefillScheduler.cpp
    src/runtime/serving/RequestScheduler.cpp
    src/runtime/serving/PreemptionPolicy.cpp
    src/runtime/nvfp4/NvFp4Model.cpp
    src/runtime/nvfp4/NvFp4Materializer.cpp
    src/runtime/nvfp4/NvFp4WeightsMap.cpp
    src/runtime/nvfp4/SharedArenaWeights.cpp
    src/runtime/nvfp4/PleNgramTable.cpp
    src/runtime/nvfp4/Qwen3_5MoeConfig.cpp
    src/runtime/nvfp4/Gemma4Config.cpp
    src/runtime/nvfp4/Kolibri1Config.cpp
    src/runtime/nvfp4/ModelFormatResolver.cpp
    src/compute/dsp/MelSpectrogram.cpp
    src/runtime/audio/WhisperModel.cpp
    src/runtime/audio/WhisperConvStem.cpp
    src/runtime/audio/WhisperDecode.cpp
    src/runtime/audio/WhisperRunner.cpp
    src/runtime/audio/WavReader.cpp
    src/runtime/audio/WavWriter.cpp
    src/runtime/audio/SnacDecoder.cpp
    src/runtime/audio/OrpheusCodes.cpp
    src/runtime/audio/AudioEngine.cpp
    src/runtime/encoder/EncoderModel.cpp
    src/runtime/encoder/EncoderRunner.cpp
    src/runtime/encoder/laya/LayaTokenizer.cpp
    src/runtime/encoder/laya/LayaEncoderModel.cpp
    src/runtime/encoder/laya/LayaEncoderRunner.cpp
    src/runtime/encoder/laya/LayaDecisionHead.cpp
    src/runtime/encoder/laya/LayaDecisionRunner.cpp
    src/runtime/encoder/laya/LayaSystemOne.cpp
    src/runtime/encoder/RerankEngine.cpp
    src/runtime/encoder/EmbedEngine.cpp
    src/runtime/encoder/DecisionHead.cpp
    src/runtime/encoder/DecideEngine.cpp
    src/runtime/encoder/LinearProbeTrainer.cpp
    src/runtime/dflash/DFlashDraftModel.cpp
    src/runtime/dflash/DFlashDraftRunner.cpp
    src/model/XlmRobertaTokenizer.cpp
)

target_include_directories(mimirmind_core_common PUBLIC src)

# Vendored nlohmann/json (Config). SYSTEM so upstream code does not trip
# our strict warning flags in consumers.
target_include_directories(mimirmind_core_common SYSTEM PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)

target_link_libraries(mimirmind_core_common PUBLIC
    Threads::Threads
    OpenSSL::SSL
    OpenSSL::Crypto
)

# BackendRegistry::probeAll() forward-declares
# `mimirmind::core::l0::probeBackend()` and
# `mimirmind::core::hip::probeBackend()` behind these defines. Their
# implementations live in mimirmind_core_l0 / mimirmind_core_hip
# respectively — pure-preprocessor gating here, no header or link
# dep on the backend libs. PUBLIC so binaries that include
# BackendRegistry.hpp see the same picture as _common.cpp does.
if(MIMIRMIND_ENABLE_L0)
    target_compile_definitions(mimirmind_core_common PUBLIC MIMIRMIND_HAVE_L0=1)
endif()
if(MIMIRMIND_ENABLE_HIP)
    target_compile_definitions(mimirmind_core_common PUBLIC MIMIRMIND_HAVE_HIP=1)
endif()
if(MIMIRMIND_ENABLE_CUDA)
    target_compile_definitions(mimirmind_core_common PUBLIC MIMIRMIND_HAVE_CUDA=1)
endif()

# ---- dflash_loader_test — DFlash drafter safetensors inventory validation ---
# Phase 1 of the DFlash spec-decode track: asserts the full expected tensor
# inventory of the DFlashDraftModel checkpoint loads with correct shapes/dtype.
# CPU-only (no CUDA / device upload). Run against the on-box checkpoint:
#   cmake --build build-cuda --target dflash_loader_test &&
#   ./build-cuda/dflash_loader_test /opt/mimirmind/models/qwen3.6-35b-a3b-dflash-drafter
add_executable(dflash_loader_test tests/dflash_loader_test.cpp)
target_link_libraries(dflash_loader_test PRIVATE mimirmind_core_common)

# ---- dflash_device_upload_test — DFlash drafter H2D upload validation -------
# Phase 1b: loads the BF16 drafter onto the CUDA device via DFlashDraftModel,
# asserts derived dims + non-null device handles + a byte-identical round-trip.
# Needs a CUDA device (run on the box). Guarded on the CUDA backend.
#   cmake --build build-cuda --target dflash_device_upload_test &&
#   ./build-cuda/dflash_device_upload_test /opt/mimirmind/models/qwen3.6-35b-a3b-dflash-drafter
if(MIMIRMIND_ENABLE_CUDA)
    # compute::cuda::GpuOps lives only in the main binary, not in a static lib
    # — so (like cuda_parity_tests) compile GpuOps.cpp + its compute deps
    # straight into this test.
    add_executable(dflash_device_upload_test
        tests/dflash_device_upload_test.cpp
        src/compute/cuda/GpuOps.cpp
        src/compute/cuda/CudaMoeGroupedOps.cpp
        src/compute/cuda/CudaPagedAttentionOps.cpp
        src/compute/cuda/MoeTopKRouteDevice.cpp
        src/compute/cuda/GpuMatmul.cpp
        src/compute/GatedDeltaNet.cpp
        src/compute/Rope.cpp
        src/compute/Norm.cpp
        src/compute/Activations.cpp
        src/compute/Attention.cpp
        src/compute/Embedding.cpp
        src/compute/Matmul.cpp
        src/compute/Dequant.cpp
        src/compute/QuantTypeRegistry.cpp
        src/compute/quant/Bfloat16.cpp
        src/compute/quant/Float16.cpp
        src/compute/quant/Float32.cpp
        src/compute/quant/Q3K.cpp
        src/compute/quant/Q4K.cpp
        src/compute/quant/Q5K.cpp
        src/compute/quant/Q4_0.cpp
        src/compute/quant/Q4_1.cpp
        src/compute/quant/Q5_0.cpp
        src/compute/quant/Q5_1.cpp
        src/compute/quant/Q6K.cpp
        src/compute/quant/Q8_0.cpp
    )
    add_dependencies(dflash_device_upload_test cuda_kernels)
    target_include_directories(dflash_device_upload_test PRIVATE tests)
    target_link_libraries(dflash_device_upload_test PRIVATE
        mimirmind_core_cuda mimirmind_core_common)

    # ---- gemma4_nvfp4_materialize_repro — GB10 materialise illegal-access ----
    # Minimal repro (roadmap 5.12 blocker): synthetic big-then-small widen
    # probes + a real gemma load with per-tensor widen. Needs a CUDA device.
    #   cmake --build build-cuda --target gemma4_nvfp4_materialize_repro &&
    #   ./build-cuda/gemma4_nvfp4_materialize_repro /opt/mimirmind/models/gemma-4-12b-it-nvfp4
    add_executable(gemma4_nvfp4_materialize_repro
        tests/gemma4_nvfp4_materialize_repro.cpp
        src/compute/cuda/GpuOps.cpp
        src/compute/cuda/CudaMoeGroupedOps.cpp
        src/compute/cuda/CudaPagedAttentionOps.cpp
        src/compute/cuda/CudaMaterializerOps.cpp
        src/compute/cuda/MoeTopKRouteDevice.cpp
        src/compute/cuda/GpuMatmul.cpp
        src/compute/GatedDeltaNet.cpp
        src/compute/Rope.cpp
        src/compute/Norm.cpp
        src/compute/Activations.cpp
        src/compute/Attention.cpp
        src/compute/Embedding.cpp
        src/compute/Matmul.cpp
        src/compute/Dequant.cpp
        src/compute/QuantTypeRegistry.cpp
        src/compute/quant/Bfloat16.cpp
        src/compute/quant/Float16.cpp
        src/compute/quant/Float32.cpp
        src/compute/quant/Q3K.cpp
        src/compute/quant/Q4K.cpp
        src/compute/quant/Q5K.cpp
        src/compute/quant/Q4_0.cpp
        src/compute/quant/Q4_1.cpp
        src/compute/quant/Q5_0.cpp
        src/compute/quant/Q5_1.cpp
        src/compute/quant/Q6K.cpp
        src/compute/quant/Q8_0.cpp
    )
    add_dependencies(gemma4_nvfp4_materialize_repro cuda_kernels)
    target_include_directories(gemma4_nvfp4_materialize_repro PRIVATE tests)
    target_link_libraries(gemma4_nvfp4_materialize_repro PRIVATE
        mimirmind_core_cuda mimirmind_core_common)

    # ---- dflash_forward_parity_test — DFlash draft-forward vs z-lab golden ---
    # Phase 3: validates DFlashDraftRunner against the reference golden
    # (tools/dflash_golden.py). P3.1 = materializeContext (fc -> hidden_norm).
    #   cmake --build build-cuda --target dflash_forward_parity_test &&
    #   ./build-cuda/dflash_forward_parity_test <drafter_dir> <golden_dir>
    add_executable(dflash_forward_parity_test
        tests/dflash_forward_parity_test.cpp
        src/compute/cuda/GpuOps.cpp
        src/compute/cuda/CudaMoeGroupedOps.cpp
        src/compute/cuda/CudaPagedAttentionOps.cpp
        src/compute/cuda/MoeTopKRouteDevice.cpp
        src/compute/cuda/GpuMatmul.cpp
        src/compute/GatedDeltaNet.cpp
        src/compute/Rope.cpp
        src/compute/Norm.cpp
        src/compute/Activations.cpp
        src/compute/Attention.cpp
        src/compute/Embedding.cpp
        src/compute/Matmul.cpp
        src/compute/Dequant.cpp
        src/compute/QuantTypeRegistry.cpp
        src/compute/quant/Bfloat16.cpp
        src/compute/quant/Float16.cpp
        src/compute/quant/Float32.cpp
        src/compute/quant/Q3K.cpp
        src/compute/quant/Q4K.cpp
        src/compute/quant/Q5K.cpp
        src/compute/quant/Q4_0.cpp
        src/compute/quant/Q4_1.cpp
        src/compute/quant/Q5_0.cpp
        src/compute/quant/Q5_1.cpp
        src/compute/quant/Q6K.cpp
        src/compute/quant/Q8_0.cpp
    )
    add_dependencies(dflash_forward_parity_test cuda_kernels)
    target_include_directories(dflash_forward_parity_test PRIVATE tests)
    target_link_libraries(dflash_forward_parity_test PRIVATE
        mimirmind_core_cuda mimirmind_core_common)

    # ---- gated_deltanet_fold_test — GDN ReplaySSM fold-kernel golden ---------
    # Phase-4 Teil 1: gated_deltanet_fold replays the accepted verify prefix into
    # the committed state; parity vs the CPU recurrence + the device AR kernel.
    #   cmake --build build-cuda --target gated_deltanet_fold_test &&
    #   MIMIRMIND_HSACO_DIR=build-cuda/ptx ./build-cuda/gated_deltanet_fold_test
    add_executable(gated_deltanet_fold_test
        tests/gated_deltanet_fold_test.cpp
        src/compute/cuda/GpuOps.cpp
        src/compute/cuda/CudaMoeGroupedOps.cpp
        src/compute/cuda/CudaPagedAttentionOps.cpp
        src/compute/cuda/MoeTopKRouteDevice.cpp
        src/compute/cuda/GpuMatmul.cpp
        src/compute/GatedDeltaNet.cpp
        src/compute/Rope.cpp
        src/compute/Norm.cpp
        src/compute/Activations.cpp
        src/compute/Attention.cpp
        src/compute/Embedding.cpp
        src/compute/Matmul.cpp
        src/compute/Dequant.cpp
        src/compute/QuantTypeRegistry.cpp
        src/compute/quant/Bfloat16.cpp
        src/compute/quant/Float16.cpp
        src/compute/quant/Float32.cpp
        src/compute/quant/Q3K.cpp
        src/compute/quant/Q4K.cpp
        src/compute/quant/Q5K.cpp
        src/compute/quant/Q4_0.cpp
        src/compute/quant/Q4_1.cpp
        src/compute/quant/Q5_0.cpp
        src/compute/quant/Q5_1.cpp
        src/compute/quant/Q6K.cpp
        src/compute/quant/Q8_0.cpp
    )
    add_dependencies(gated_deltanet_fold_test cuda_kernels)
    target_include_directories(gated_deltanet_fold_test PRIVATE tests)
    target_link_libraries(gated_deltanet_fold_test PRIVATE
        mimirmind_core_cuda mimirmind_core_common)
endif()

# ---- mimirmind_core_l0 — Level Zero-tied foundation ------------------------
#
# Everything that touches Level Zero handles directly: L0Context, USM
# allocation, IPC handle export/import, MuninClient's L0 wrapper surface
# (transitively — the header includes L0Context.hpp), ChunkAllocator (same).
# Links against libze_loader and PUBLIC-links mimirmind_core_common so
# consumers only need one target to depend on.
#
# Only built when MIMIRMIND_ENABLE_L0=ON.

if(MIMIRMIND_ENABLE_L0)
    add_library(mimirmind_core_l0 STATIC
        src/core/gpu/l0/L0Context.cpp
        src/core/gpu/l0/L0ComputeContext.cpp
        src/core/gpu/l0/UsmAllocator.cpp
        src/core/gpu/l0/CommandQueue.cpp
        src/core/gpu/l0/GpuKernel.cpp
        src/core/gpu/l0/GpuModule.cpp
        src/core/ipc/IpcExporter.cpp
        src/core/ipc/IpcImporter.cpp
        src/core/ipc/L0IpcImporter.cpp
        src/core/gguf/GgufReaderChunks.cpp
        src/munin/ChunkAllocator.cpp
    )

    target_include_directories(mimirmind_core_l0 PUBLIC
        ${LEVEL_ZERO_INCLUDE_DIR}
    )

    target_link_libraries(mimirmind_core_l0 PUBLIC
        mimirmind_core_common
        ${LEVEL_ZERO_LIBRARY}
    )

    # Legacy alias so existing target_link_libraries(... mimirmind_core)
    # calls below keep working during the transition. Once every
    # executable is migrated to explicit _common / _l0, this alias can
    # be removed.
    add_library(mimirmind_core ALIAS mimirmind_core_l0)
endif()

# ---- mimirmind_core_hip — AMD HIP-tied foundation --------------------------
#
# Peer to `mimirmind_core_l0`: HipContext + (later, on this branch) HIP
# stream/module/allocator wrappers. PUBLIC-links `mimirmind_core_common`
# so consumers only need one target to depend on for the neutral +
# HIP-native surface. Kernels come as follow-up commits on the same
# feat/hip-backend-skeleton branch — the skeleton only carries the
# device-enumeration + feature-probe layer today.
#
# Only built when MIMIRMIND_ENABLE_HIP=ON.

if(MIMIRMIND_ENABLE_HIP)
    add_library(mimirmind_core_hip STATIC
        src/core/gpu/hip/HipContext.cpp
        src/core/gpu/hip/HipComputeContext.cpp
        src/core/gpu/hip/HipEvent.cpp
        src/core/gpu/hip/HipKernel.cpp
        src/core/gpu/hip/HipMemoryAllocator.cpp
        src/core/gpu/hip/HipModule.cpp
        src/core/gpu/hip/HipStream.cpp

        # Schritt 3b sub-A: HipGpuOps skeleton — implements the
        # backend-neutral ComputeOps interface for the HIP path.
        # All kernel-launch methods currently throw; feature-flag
        # accessors + Q8_0 reorder counters + module loading are
        # real. Follow-up commits fill launches group-by-group.
        src/compute/hip/GpuOps.cpp

        # Schritt 3b sub-F: HipGpuMatmul skeleton — the ComputeMatmul
        # peer to HipGpuOps. Loads the 5 Q8_0 matmul kernels
        # (vec / gemm / gemm_v2 / vec_dp4a / moe_down_fused_k).
        # supports/dp4aAvailable/moeDownFusedKAvailable/sync/
        # autotuneReport are real; matmul launches throw pending
        # follow-up fill-in commits.
        src/compute/hip/GpuMatmul.cpp
    )

    target_link_libraries(mimirmind_core_hip PUBLIC
        mimirmind_core_common
        hip::host
    )

    # Schicht 4 — when both L0 and HIP are compiled in, the L0 lib carries
    # InferenceEngine.cpp which #ifdefs into compute/hip/GpuOps.hpp and
    # core/gpu/hip/HipComputeContext.hpp for the factory dispatch. Pull
    # the HIP lib in as a link dep so the transitive `hip::host` include
    # paths and libs reach mimirmind_core_l0 and its dependents (the
    # mimirmind binary, gpu_tests, prefill_bench). No-op when L0=OFF.
    if(MIMIRMIND_ENABLE_L0)
        target_link_libraries(mimirmind_core_l0 PUBLIC mimirmind_core_hip)
    endif()

    # ---- HIP kernel code objects (.hip → .hsaco via hipcc --genco) ---
    #
    # Parallel to the ocloc-based L0 spv_kernels custom target. Each .hip
    # source lands as one .hsaco file in ${CMAKE_BINARY_DIR}/hsaco/
    # which HipModule loads at runtime. Multi-arch fat-binary support
    # ships automatically if MIMIRMIND_HIP_ARCHS lists more than one arch.
    set(HIP_KERNEL_SOURCES
        kernels/hip/llm/hip_probe_kernel.hip
        kernels/hip/common/add_bias.hip
        kernels/hip/common/add_residual.hip
        kernels/hip/common/add_rmsnorm.hip
        kernels/hip/llm/attention.hip
        kernels/hip/llm/attention_flash_merge.hip
        kernels/hip/llm/attention_flash_partial.hip
        kernels/hip/llm/attention_flash_partial_fp16.hip
        kernels/hip/llm/attention_flash_partial_q8_0.hip
        kernels/hip/llm/attention_fp16.hip
        kernels/hip/llm/attention_prefill_flash.hip
        kernels/hip/llm/attention_prefill_flash_fp16.hip
        kernels/hip/llm/attention_prefill_flash_q8_0.hip
        kernels/hip/llm/attention_prefill_flash_q8_0_gqa.hip
        kernels/hip/llm/attention_q8_0.hip
        kernels/hip/llm/kv_quant_commit_q8_0.hip
        kernels/hip/common/matmul_q8_0_gemm.hip
        kernels/hip/common/matmul_q8_0_gemm_v2.hip
        kernels/hip/common/matmul_f32_vec.hip
        kernels/hip/common/matmul_q3k_vec.hip
        kernels/hip/common/matmul_q4k_vec.hip
        kernels/hip/common/matmul_q5_0_vec.hip
        kernels/hip/common/matmul_q5k_vec.hip
        kernels/hip/common/matmul_q6k_vec.hip
        kernels/hip/common/matmul_q8_0_vec.hip
        kernels/hip/common/matmul_q8_0_vec_dp4a.hip
        kernels/hip/common/matmul_q8_0_vec_reorder.hip
        kernels/hip/llm/deltanet_chunk_cumgate.hip
        kernels/hip/llm/deltanet_chunk_forward.hip
        kernels/hip/llm/deltanet_kkt_solve.hip
        kernels/hip/llm/ffn_gate_up_fused_q8_0.hip
        kernels/hip/llm/moe_gate_up_fused_k_q4k.hip
        kernels/hip/llm/moe_down_fused_k_q6k.hip
        kernels/hip/llm/moe_down_fused_k_q8_0.hip
        kernels/hip/llm/moe_topk.hip
        kernels/hip/common/mul_scalar.hip
        kernels/hip/llm/qkv_split.hip
        kernels/hip/llm/qkv_split_fp16.hip
        kernels/hip/common/rmsnorm.hip
        kernels/hip/common/rmsnorm_gemma.hip
        kernels/hip/common/rmsnorm_no_weight.hip
        kernels/hip/llm/rmsnorm_qkv.hip
        kernels/hip/llm/rmsnorm_qkv_fp16.hip
        kernels/hip/llm/rope_inplace.hip
        kernels/hip/llm/rope_mrope.hip
        kernels/hip/llm/split_head_pair.hip
        kernels/hip/common/sigmoid_gate_mul.hip
        kernels/hip/common/l2_norm.hip
        kernels/hip/llm/ssm_conv1d.hip
        kernels/hip/llm/gated_deltanet_ar.hip
        kernels/hip/llm/deltanet_gate.hip
        kernels/hip/common/sigmoid_inplace.hip
        kernels/hip/llm/gather_heads_from_channels.hip
        kernels/hip/llm/rope_inplace_fp16.hip
        kernels/hip/llm/rope_inplace_ff.hip
        kernels/hip/common/scaled_add_residual.hip
        kernels/hip/common/gelu_mul.hip
        kernels/hip/common/x_quant_i8.hip
        kernels/hip/common/silu_mul.hip
    )

    set(HSACO_OUTPUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/hsaco)
    file(MAKE_DIRECTORY ${HSACO_OUTPUT_DIR})

    # Turn MIMIRMIND_HIP_ARCHS ("gfx1101" or "gfx1101;gfx1100") into the
    # hipcc CLI form "--offload-arch=gfx1101 --offload-arch=gfx1100".
    set(HIP_OFFLOAD_ARGS "")
    foreach(arch IN LISTS MIMIRMIND_HIP_ARCHS)
        list(APPEND HIP_OFFLOAD_ARGS "--offload-arch=${arch}")
    endforeach()

    set(HIP_HSACO_FILES "")
    foreach(src IN LISTS HIP_KERNEL_SOURCES)
        get_filename_component(kname ${src} NAME_WE)
        set(hsaco ${HSACO_OUTPUT_DIR}/${kname}.hsaco)
        add_custom_command(
            OUTPUT ${hsaco}
            COMMAND ${HIPCC_EXECUTABLE}
                    --genco
                    ${HIP_OFFLOAD_ARGS}
                    ${CMAKE_CURRENT_SOURCE_DIR}/${src}
                    -o ${hsaco}
            DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${src}
            WORKING_DIRECTORY ${HSACO_OUTPUT_DIR}
            COMMENT "hipcc --genco -> ${kname}.hsaco"
            VERBATIM
        )
        list(APPEND HIP_HSACO_FILES ${hsaco})
    endforeach()

    # Second build of attention_prefill_flash_q8_0_gqa.hip with a
    # smaller K-tile. Same source, hipcc gets
    # `-DATTN_FLASH_PREFILL_KTILE=64` so the `#ifndef` in the kernel
    # picks up the override. Copy the source to a distinct basename
    # first because hipcc names the code object after the input
    # filename — that lets both variants coexist in the same hsaco/
    # dir. Kernel symbol stays `attention_prefill_flash_q8_0_gqa`
    # (unchanged by the macro) so HipModule::getKernel finds it under
    # the same name from either .hsaco. Dispatch picks between the two
    # at runtime via `features.flashPrefillKTileQ8` in config.json.
    # Mirrors the L0 ocloc `-D ATTN_FLASH_PREFILL_KTILE=64` block above.
    set(HIP_GQA_KTILE64_HIP
        ${CMAKE_CURRENT_BINARY_DIR}/attention_prefill_flash_q8_0_gqa_ktile64.hip)
    set(HIP_GQA_KTILE64_HSACO
        ${HSACO_OUTPUT_DIR}/attention_prefill_flash_q8_0_gqa_ktile64.hsaco)
    add_custom_command(
        OUTPUT ${HIP_GQA_KTILE64_HIP}
        COMMAND ${CMAKE_COMMAND} -E copy
                ${CMAKE_CURRENT_SOURCE_DIR}/kernels/hip/llm/attention_prefill_flash_q8_0_gqa.hip
                ${HIP_GQA_KTILE64_HIP}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/hip/llm/attention_prefill_flash_q8_0_gqa.hip
        VERBATIM
    )
    add_custom_command(
        OUTPUT ${HIP_GQA_KTILE64_HSACO}
        COMMAND ${HIPCC_EXECUTABLE}
                --genco
                ${HIP_OFFLOAD_ARGS}
                -DATTN_FLASH_PREFILL_KTILE=64
                ${HIP_GQA_KTILE64_HIP}
                -o ${HIP_GQA_KTILE64_HSACO}
        DEPENDS ${HIP_GQA_KTILE64_HIP}
        WORKING_DIRECTORY ${HSACO_OUTPUT_DIR}
        COMMENT "hipcc --genco -> attention_prefill_flash_q8_0_gqa_ktile64.hsaco (KTILE=64)"
        VERBATIM
    )
    list(APPEND HIP_HSACO_FILES ${HIP_GQA_KTILE64_HSACO})

    add_custom_target(hip_kernels ALL DEPENDS ${HIP_HSACO_FILES})
endif()

# ---- CUDA kernel code objects (.cu -> .ptx via nvcc --ptx) -----------------
#
# Parallel to the ocloc-based L0 spv_kernels custom target and the
# hipcc-based hip_kernels custom target. Each .cu source lands as one
# .ptx file in ${CMAKE_BINARY_DIR}/ptx/ which CudaModule loads at
# runtime via cuModuleLoadData.
#
# `-arch=compute_80` is the PTX baseline — Ampere. Chosen over
# compute_70 (Volta) because DGX Spark SM 12.1 is Ampere-programmer-
# model-near per Synaipse `reference_dgx_spark_engine_fit.md`;
# compute_80 unlocks cp.async, ldmatrix, and bf16 tensor cores at
# native perf. PTX-JIT forward-compat carries it to Blackwell client
# (sm_120) without a fixed sm hard-code. Override with
#   -DCMAKE_CUDA_ARCHITECTURES="90-real;120-virtual"
# for a stable Spark baseline once we have one.

if(MIMIRMIND_ENABLE_CUDA)
    set(CUDA_KERNEL_SOURCES
        kernels/cuda/llm/moe_topk.cu
        kernels/cuda/llm/moe_topk_sigmoid_bias.cu
        kernels/cuda/llm/moe_group_build.cu
        kernels/cuda/llm/moe_oea.cu
        kernels/cuda/llm/moe_gather_rows.cu
        kernels/cuda/llm/moe_scatter_expert_out.cu
        kernels/cuda/llm/kv_write_tokens_batched.cu
        kernels/cuda/llm/moe_group_tiles.cu
        kernels/cuda/llm/moe_grouped_gemm_nvfp4blk.cu
        kernels/cuda/llm/moe_grouped_gemm_nvfp4blk_tc.cu
        kernels/cuda/llm/kv_gather_paged.cu
        kernels/cuda/llm/matmul_nvfp4blk_deint_vec.cu
        kernels/cuda/llm/moe_act_quant_nvfp4.cu
        kernels/cuda/llm/moe_weight_sf_swizzle.cu
        kernels/cuda/llm/moe_pad.cu
        kernels/cuda/llm/moe_gate_up_fused_k_nvfp4tc_batched.cu
        kernels/cuda/llm/moe_down_fused_k_nvfp4tc_batched.cu
        kernels/cuda/llm/cuda_probe_kernel.cu
        kernels/cuda/llm/attention_paged_v1.cu
        kernels/cuda/llm/attention_paged_v2.cu
        kernels/cuda/llm/attention_paged_prefill_causal.cu
        kernels/cuda/common/add_bias.cu
        kernels/cuda/common/add_residual.cu
        kernels/cuda/common/rune_steer.cu
        kernels/cuda/common/add_rmsnorm.cu
        kernels/cuda/llm/attention.cu
        kernels/cuda/llm/sparse_attention.cu
        kernels/cuda/llm/attention_encoder.cu
        kernels/cuda/llm/attention_encoder_windowed.cu
        kernels/cuda/llm/attention_encoder_batched.cu
        kernels/cuda/llm/attention_flash_merge.cu
        kernels/cuda/llm/attention_flash_partial.cu
        kernels/cuda/llm/attention_flash_partial_batched.cu
        kernels/cuda/llm/attention_flash_merge_batched.cu
        kernels/cuda/llm/attention_flash_partial_fp16.cu
        kernels/cuda/llm/attention_flash_partial_q8_0.cu
        kernels/cuda/llm/attention_fp16.cu
        kernels/cuda/llm/attention_prefill_flash.cu
        kernels/cuda/llm/attention_prefill_flash_fp16.cu
        kernels/cuda/llm/attention_prefill_flash_q8_0.cu
        kernels/cuda/llm/attention_prefill_flash_q8_0_gqa.cu
        kernels/cuda/llm/attention_prefill_flash_q8_0_gqa_bq.cu
        kernels/cuda/llm/attention_prefill_flash_f32_gqa.cu
        kernels/cuda/llm/attention_prefill_flash_f32_gqa_tc.cu
        kernels/cuda/llm/attention_prefill_flash_f32_gqa_mwtc.cu
        kernels/cuda/llm/attention_prefill_flash_fp16_tc.cu
        kernels/cuda/llm/attention_prefill_flash_fp16_gqa_tc.cu
        kernels/cuda/llm/attention_q8_0.cu
        kernels/cuda/llm/kv_quant_commit_q8_0.cu
        kernels/cuda/llm/kv_commit_fp16.cu
        kernels/cuda/llm/kv_commit_fp8.cu
        kernels/cuda/common/matmul_q8_0_gemm.cu
        kernels/cuda/common/matmul_q8_0_gemm_v2.cu
        kernels/cuda/common/matmul_q8_0_mmq.cu
        kernels/cuda/common/matmul_q8_0_mmq_tc.cu
        kernels/cuda/common/matmul_q4k_mmq.cu
        kernels/cuda/common/matmul_q5k_mmq.cu
        kernels/cuda/common/matmul_f32_vec.cu
        kernels/cuda/common/matmul_bf16_vec.cu
        kernels/cuda/common/matmul_bf16_gemm.cu
        kernels/cuda/common/matmul_bf16_gemm_tc.cu
        kernels/cuda/common/matmul_bf16_gemm_tf32_tc.cu
        kernels/cuda/common/quantize_bf16_to_q8_0.cu
        kernels/cuda/common/quantize_bf16_to_q4k.cu
        kernels/cuda/common/quantize_bf16_to_q6k.cu
        kernels/cuda/common/quantize_bf16_to_fp8.cu
        kernels/cuda/common/matmul_fp8_vec.cu
        kernels/cuda/common/matmul_fp8_gemm.cu
        kernels/cuda/common/repackage_nvfp4_to_blk.cu
        kernels/cuda/common/gdn_regroup.cu
        kernels/cuda/common/matmul_nvfp4blk_vec.cu
        kernels/cuda/common/matmul_nvfp4blk_gemm.cu
        kernels/cuda/llm/moe_gate_up_fused_k_nvfp4blk_batched.cu
        kernels/cuda/llm/moe_down_fused_k_nvfp4blk_batched.cu
        kernels/cuda/llm/moe_gate_up_fused_k_bf16_batched.cu
        kernels/cuda/llm/moe_down_fused_k_bf16_batched.cu
        kernels/cuda/common/matmul_q3k_vec.cu
        kernels/cuda/common/matmul_q4k_vec.cu
        kernels/cuda/common/matmul_q5_0_vec.cu
        kernels/cuda/common/matmul_q5k_vec.cu
        kernels/cuda/common/matmul_q6k_vec.cu
        kernels/cuda/common/matmul_q8_0_vec.cu
        kernels/cuda/common/matmul_q8_0_vec_dp4a.cu
        kernels/cuda/common/matmul_q6k_vec_dp4a.cu
        kernels/cuda/common/matmul_q8_0_vec_reorder.cu
        kernels/cuda/llm/moe_down_fused_k_q5k.cu
        kernels/cuda/llm/moe_down_fused_k_q5k_batched.cu
        kernels/cuda/llm/moe_down_fused_k_q6k_batched.cu
        kernels/cuda/llm/moe_down_fused_k_q6k.cu
        kernels/cuda/llm/moe_down_fused_k_q8_0.cu
        kernels/cuda/llm/moe_gate_up_fused_k_q4k.cu
        kernels/cuda/llm/moe_gate_up_fused_k_q4k_batched.cu
        kernels/cuda/llm/ffn_gate_up_fused_q8_0.cu
        kernels/cuda/common/mul_scalar.cu
        kernels/cuda/llm/qkv_split.cu
        kernels/cuda/llm/qkv_split_fp16.cu
        kernels/cuda/common/rmsnorm.cu
        kernels/cuda/common/layernorm.cu
        kernels/cuda/common/rmsnorm_gemma.cu
        kernels/cuda/common/rmsnorm_no_weight.cu
        kernels/cuda/llm/rmsnorm_qkv.cu
        kernels/cuda/llm/rmsnorm_qkv_fp16.cu
        kernels/cuda/llm/rmsnorm_qkv_f32in_fp16out.cu
        kernels/cuda/llm/rope_inplace.cu
        kernels/cuda/llm/rope_inplace_interleaved.cu
        kernels/cuda/llm/rope_mrope.cu
        kernels/cuda/llm/rope_mrope_fp16.cu
        kernels/cuda/llm/rope_mrope_batched.cu
        kernels/cuda/llm/split_head_pair.cu
        kernels/cuda/common/sigmoid_gate_mul.cu
        kernels/cuda/common/l2_norm.cu
        kernels/cuda/llm/ssm_conv1d.cu
        kernels/cuda/llm/ssm_conv1d_batched.cu
        kernels/cuda/llm/gated_deltanet_ar.cu
        kernels/cuda/llm/gated_deltanet_ar_r2.cu
        kernels/cuda/llm/gated_deltanet_ar_batched.cu
        kernels/cuda/llm/gated_deltanet_ar_batched_v2.cu
        kernels/cuda/llm/gated_deltanet_ar_batched_v3.cu
        kernels/cuda/llm/gated_deltanet_ar_batched_v3_bf16.cu
        kernels/cuda/llm/gated_deltanet_verify_batched.cu
        kernels/cuda/llm/gated_deltanet_fold.cu
        kernels/cuda/llm/argmax_rows.cu
        kernels/cuda/llm/deltanet_gate.cu
        kernels/cuda/llm/deltanet_chunk_cumgate.cu
        kernels/cuda/llm/deltanet_chunk_forward.cu
        kernels/cuda/llm/deltanet_chunk_cumgate_batched.cu
        kernels/cuda/llm/deltanet_chunk_forward_batched.cu
        kernels/cuda/llm/deltanet_chunk_forward_batched_tc.cu
        kernels/cuda/llm/deltanet_kkt_solve.cu
        kernels/cuda/common/sigmoid_inplace.cu
        kernels/cuda/llm/gather_heads_from_channels.cu
        kernels/cuda/llm/rope_inplace_fp16.cu
        kernels/cuda/llm/rope_inplace_ff.cu
        kernels/cuda/llm/rope_inplace_ff_interleaved.cu
        kernels/cuda/common/scaled_add_residual.cu
        kernels/cuda/common/gelu_mul.cu
        kernels/cuda/common/gelu_erf.cu
        kernels/cuda/common/gelu_erf_mul.cu
        kernels/cuda/common/relu.cu
        kernels/cuda/common/encoder_embed_add.cu
        kernels/cuda/common/tanh_inplace.cu
        kernels/cuda/common/silu_mul.cu
        kernels/cuda/common/silu_mul_split.cu
        kernels/cuda/common/x_quant_i8.cu
        kernels/cuda/common/x_quant_q8_1_blocks.cu
        kernels/cuda/common/dequant_nvfp4.cu
        kernels/cuda/common/dequant_fp8.cu
        kernels/cuda/common/dequant_fp8_perchannel.cu
        kernels/cuda/common/dequant_fp8_block128.cu
        kernels/cuda/common/cast_to_f32.cu
        kernels/cuda/common/ssm_round_bf16.cu
        kernels/cuda/common/cublas_fp8_quant.cu
        kernels/cuda/llm/neg_exp.cu
        kernels/cuda/llm/add_one.cu
        kernels/cuda/llm/hyper_connection.cu
        kernels/cuda/llm/ple_forward.cu
    )

    set(PTX_OUTPUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/ptx)
    file(MAKE_DIRECTORY ${PTX_OUTPUT_DIR})

    set(CUDA_PTX_FILES "")
    foreach(src IN LISTS CUDA_KERNEL_SOURCES)
        get_filename_component(kname ${src} NAME_WE)
        set(ptx ${PTX_OUTPUT_DIR}/${kname}.ptx)
        add_custom_command(
            OUTPUT ${ptx}
            COMMAND ${NVCC_EXECUTABLE}
                    --ptx
                    -arch=compute_80
                    ${CMAKE_CURRENT_SOURCE_DIR}/${src}
                    -o ${ptx}
            DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${src}
            WORKING_DIRECTORY ${PTX_OUTPUT_DIR}
            COMMENT "nvcc --ptx -> ${kname}.ptx"
            VERBATIM
        )
        list(APPEND CUDA_PTX_FILES ${ptx})
    endforeach()

    # Second build of attention_prefill_flash_q8_0_gqa.cu with a smaller
    # K-tile — same source, nvcc gets -DATTN_FLASH_PREFILL_KTILE=64 so
    # the #ifndef in the kernel picks up the override. Copy the source
    # to a distinct basename first because nvcc names the PTX after the
    # input filename — lets both variants coexist in the same ptx/
    # directory. Kernel symbol stays `attention_prefill_flash_q8_0_gqa`
    # (unchanged by the macro) so CudaModule::getFunction finds it under
    # the same name from either .ptx. Mirrors the HIP hipcc -D block
    # above and the L0 ocloc -D block above that. Dispatch picks at
    # runtime via `features.flashPrefillKTileQ8` in config.json.
    set(CUDA_GQA_KTILE64_CU
        ${CMAKE_CURRENT_BINARY_DIR}/attention_prefill_flash_q8_0_gqa_ktile64.cu)
    set(CUDA_GQA_KTILE64_PTX
        ${PTX_OUTPUT_DIR}/attention_prefill_flash_q8_0_gqa_ktile64.ptx)
    add_custom_command(
        OUTPUT ${CUDA_GQA_KTILE64_CU}
        COMMAND ${CMAKE_COMMAND} -E copy
                ${CMAKE_CURRENT_SOURCE_DIR}/kernels/cuda/llm/attention_prefill_flash_q8_0_gqa.cu
                ${CUDA_GQA_KTILE64_CU}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/cuda/llm/attention_prefill_flash_q8_0_gqa.cu
        VERBATIM
    )
    add_custom_command(
        OUTPUT ${CUDA_GQA_KTILE64_PTX}
        COMMAND ${NVCC_EXECUTABLE}
                --ptx
                -arch=compute_80
                -DATTN_FLASH_PREFILL_KTILE=64
                ${CUDA_GQA_KTILE64_CU}
                -o ${CUDA_GQA_KTILE64_PTX}
        DEPENDS ${CUDA_GQA_KTILE64_CU}
        WORKING_DIRECTORY ${PTX_OUTPUT_DIR}
        COMMENT "nvcc --ptx -> attention_prefill_flash_q8_0_gqa_ktile64.ptx (KTILE=64)"
        VERBATIM
    )
    list(APPEND CUDA_PTX_FILES ${CUDA_GQA_KTILE64_PTX})

    # 5.27 I-3: second build of moe_topk.cu with -DMOE_TOPK_MAX_EXPERTS=512 for
    # qwen4_exp's 512 routed experts -> moe_topk_e512.ptx. Kernel symbol stays
    # `moe_topk`, so getFunction finds it from either .ptx; MoeTopKRouteDevice
    # dispatches by nExperts (<=256 uses the base moe_topk.ptx, byte- and
    # perf-identical for qwen3.6/gemma4). Mirrors the KTILE64 dual-compile above.
    set(CUDA_MOE_TOPK_E512_CU
        ${CMAKE_CURRENT_BINARY_DIR}/moe_topk_e512.cu)
    set(CUDA_MOE_TOPK_E512_PTX
        ${PTX_OUTPUT_DIR}/moe_topk_e512.ptx)
    add_custom_command(
        OUTPUT ${CUDA_MOE_TOPK_E512_CU}
        COMMAND ${CMAKE_COMMAND} -E copy
                ${CMAKE_CURRENT_SOURCE_DIR}/kernels/cuda/llm/moe_topk.cu
                ${CUDA_MOE_TOPK_E512_CU}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/cuda/llm/moe_topk.cu
        VERBATIM
    )
    add_custom_command(
        OUTPUT ${CUDA_MOE_TOPK_E512_PTX}
        COMMAND ${NVCC_EXECUTABLE}
                --ptx
                -arch=compute_80
                -DMOE_TOPK_MAX_EXPERTS=512
                ${CUDA_MOE_TOPK_E512_CU}
                -o ${CUDA_MOE_TOPK_E512_PTX}
        DEPENDS ${CUDA_MOE_TOPK_E512_CU}
        WORKING_DIRECTORY ${PTX_OUTPUT_DIR}
        COMMENT "nvcc --ptx -> moe_topk_e512.ptx (MAX_EXPERTS=512)"
        VERBATIM
    )
    list(APPEND CUDA_PTX_FILES ${CUDA_MOE_TOPK_E512_PTX})

    # Second build of moe_group_build.cu with -DMOE_GROUP_MAX_EXPERTS=512 for
    # 512-routed-expert models (qwen3-coder-next) -> moe_group_build_e512.ptx.
    # Kernel symbol stays `moe_group_build`; GpuOps::moeGroupBuildAsync
    # dispatches by nExperts (<=256 keeps the base .ptx, byte-identical).
    # Mirrors the moe_topk_e512 dual-compile above.
    set(CUDA_MOE_GROUP_E512_CU
        ${CMAKE_CURRENT_BINARY_DIR}/moe_group_build_e512.cu)
    set(CUDA_MOE_GROUP_E512_PTX
        ${PTX_OUTPUT_DIR}/moe_group_build_e512.ptx)
    add_custom_command(
        OUTPUT ${CUDA_MOE_GROUP_E512_CU}
        COMMAND ${CMAKE_COMMAND} -E copy
                ${CMAKE_CURRENT_SOURCE_DIR}/kernels/cuda/llm/moe_group_build.cu
                ${CUDA_MOE_GROUP_E512_CU}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/cuda/llm/moe_group_build.cu
        VERBATIM
    )
    add_custom_command(
        OUTPUT ${CUDA_MOE_GROUP_E512_PTX}
        COMMAND ${NVCC_EXECUTABLE}
                --ptx
                -arch=compute_80
                -DMOE_GROUP_MAX_EXPERTS=512
                ${CUDA_MOE_GROUP_E512_CU}
                -o ${CUDA_MOE_GROUP_E512_PTX}
        DEPENDS ${CUDA_MOE_GROUP_E512_CU}
        WORKING_DIRECTORY ${PTX_OUTPUT_DIR}
        COMMENT "nvcc --ptx -> moe_group_build_e512.ptx (MAX_EXPERTS=512)"
        VERBATIM
    )
    list(APPEND CUDA_PTX_FILES ${CUDA_MOE_GROUP_E512_PTX})

    # Same for moe_group_tiles.cu (device-driven grouped-GEMM schedule) ->
    # moe_group_tiles_e512.ptx with -DMOE_TILES_MAX_EXPERTS=512.
    set(CUDA_MOE_TILES_E512_CU
        ${CMAKE_CURRENT_BINARY_DIR}/moe_group_tiles_e512.cu)
    set(CUDA_MOE_TILES_E512_PTX
        ${PTX_OUTPUT_DIR}/moe_group_tiles_e512.ptx)
    add_custom_command(
        OUTPUT ${CUDA_MOE_TILES_E512_CU}
        COMMAND ${CMAKE_COMMAND} -E copy
                ${CMAKE_CURRENT_SOURCE_DIR}/kernels/cuda/llm/moe_group_tiles.cu
                ${CUDA_MOE_TILES_E512_CU}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/cuda/llm/moe_group_tiles.cu
        VERBATIM
    )
    add_custom_command(
        OUTPUT ${CUDA_MOE_TILES_E512_PTX}
        COMMAND ${NVCC_EXECUTABLE}
                --ptx
                -arch=compute_80
                -DMOE_TILES_MAX_EXPERTS=512
                ${CUDA_MOE_TILES_E512_CU}
                -o ${CUDA_MOE_TILES_E512_PTX}
        DEPENDS ${CUDA_MOE_TILES_E512_CU}
        WORKING_DIRECTORY ${PTX_OUTPUT_DIR}
        COMMENT "nvcc --ptx -> moe_group_tiles_e512.ptx (MAX_EXPERTS=512)"
        VERBATIM
    )
    list(APPEND CUDA_PTX_FILES ${CUDA_MOE_TILES_E512_PTX})

    add_custom_target(cuda_kernels ALL DEPENDS ${CUDA_PTX_FILES})
endif()

# ---- microbench_nvfp4blk — isolated single-kernel NVFP4 GEMV harness --------
#
# Roadmap 5.18.6: the sanctioned, zero-reboot-risk replacement for an "ncu
# probe" (ncu itself stays banned — 2x physical reboot on the GB10 box). It
# compiles the EXACT prod dense NVFP4 decode kernel (matmul_nvfp4blk_vec)
# straight into a standalone CUDA-event-timed harness — no HTTP / threads /
# model loader / KV / graph / serving — and reports us/launch + effective
# GB/s per dense-projection shape. This is the A/B baseline for the 5.18.3
# TC-dense / fused-norm+quant kernel work. NOT part of cuda_kernels (that
# target emits runtime PTX); this links the kernel as a device function.
#   cmake --build build-cuda --target microbench_nvfp4blk &&
#   ./build-cuda/microbench_nvfp4blk            # built-in dense-shape sweep
#   ./build-cuda/microbench_nvfp4blk <K> <N> <iters>
if(MIMIRMIND_ENABLE_CUDA)
    add_executable(microbench_nvfp4blk
        tools/microbench/nvfp4blk_gemv_bench.cu
        kernels/cuda/common/matmul_nvfp4blk_vec.cu)
    # This is the first CMake CUDA-language target (the kernels elsewhere are
    # compiled to PTX via custom commands, bypassing CMake's CUDA dialect), so
    # pin the dialect explicitly — nvcc 13's CMake integration cannot map the
    # inferred "CUDA23" default.
    set_target_properties(microbench_nvfp4blk PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON)
    target_link_libraries(microbench_nvfp4blk PRIVATE CUDA::cudart)

    # microbench_fp8_dense — isolated FP8 (E4M3) dense GEMV at the gdn.proj M=1
    # shapes (5.18.30.6). Self-contained (kernels in the .cu); measures %roofline
    # vs the ~38%peak cuBLASLt-FP8 the engine runs today. Real sm_121a SASS so
    # the FP8 intrinsics lower (compute_121a, like the cutlass-moe target).
    #   cmake --build build-cudnn --target microbench_fp8_dense &&
    #   ./build-cudnn/microbench_fp8_dense          # gdn.proj shape sweep
    add_executable(microbench_fp8_dense
        tools/microbench/fp8_dense_gemv_bench.cu)
    set_target_properties(microbench_fp8_dense PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        CUDA_ARCHITECTURES OFF)
    target_compile_options(microbench_fp8_dense PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_121a,code=sm_121a>)
    target_link_libraries(microbench_fp8_dense PRIVATE CUDA::cudart)

    # microbench_nvfp4blk_repack — A/B the dense NVFP4 GEMV load pipeline
    # (prod 20-byte in-place vs repacked 16-aligned nibble/scale streams),
    # roadmap 5.18.3(a)/5.18.5. Links the prod kernel as the v0 reference +
    # correctness oracle. See tools/microbench/nvfp4blk_gemv_repack_bench.cu.
    add_executable(microbench_nvfp4blk_repack
        tools/microbench/nvfp4blk_gemv_repack_bench.cu
        kernels/cuda/common/matmul_nvfp4blk_vec.cu)
    set_target_properties(microbench_nvfp4blk_repack PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON)
    target_link_libraries(microbench_nvfp4blk_repack PRIVATE CUDA::cudart)

    # microbench_nvfp4blk_occ — occupancy / latency-hiding A/B (rows-per-warp
    # MLP + split-K) on the repacked-aligned layout, roadmap 5.18.3(a) brick 2.
    add_executable(microbench_nvfp4blk_occ
        tools/microbench/nvfp4blk_gemv_occ_bench.cu
        kernels/cuda/common/matmul_nvfp4blk_vec.cu)
    set_target_properties(microbench_nvfp4blk_occ PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON)
    target_link_libraries(microbench_nvfp4blk_occ PRIVATE CUDA::cudart)

    # microbench_moe_gemv_m1 — isolated M=1 routed-MoE decode-GEMV bandwidth probe
    # (links the real prod _m1reg kernel), roadmap 5.18.5. Answers whether the
    # real-decode moe.gemm 22%-peak is the kernel or a small-per-expert/grid-fill
    # effect (grouping = a batch lever that does not transfer to single-user M=1).
    add_executable(microbench_moe_gemv_m1
        tools/microbench/moe_gemv_m1_bench.cu
        kernels/cuda/llm/moe_grouped_gemm_nvfp4blk.cu)
    set_target_properties(microbench_moe_gemv_m1 PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON)
    target_link_libraries(microbench_moe_gemv_m1 PRIVATE CUDA::cudart)

    # microbench_moe_gemm_widem — isolated WIDE-M routed-MoE PREFILL-GEMM roofline
    # probe (links the real prod M16 grouped kernel), roadmap 5.21.5 / Option 1
    # gate. Answers whether the current M16 CUDA-core prefill GEMM is compute-,
    # bandwidth-, or latency-bound -> the go/no-go for a wide-M FP4-TC prefill GEMM.
    #   cmake --build build-cuda --target microbench_moe_gemm_widem &&
    #   ./build-cuda/microbench_moe_gemm_widem            # M-sweep, gate/up + down
    add_executable(microbench_moe_gemm_widem
        tools/microbench/moe_gemm_widem_bench.cu
        kernels/cuda/llm/moe_grouped_gemm_nvfp4blk.cu)
    set_target_properties(microbench_moe_gemm_widem PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON)
    target_link_libraries(microbench_moe_gemm_widem PRIVATE CUDA::cudart)

    # microbench_moe_gemm_tc — parity + perf for the wide-M FP16 tensor-core
    # prefill MoE-GEMM (moe_grouped_gemm_nvfp4blk_tc) vs the CUDA-core oracle,
    # roadmap 5.21.6 Increment I. Links both kernels.
    #   cmake --build build-cuda --target microbench_moe_gemm_tc &&
    #   ./build-cuda/microbench_moe_gemm_tc            # parity table + M-sweep perf
    add_executable(microbench_moe_gemm_tc
        tools/microbench/moe_gemm_tc_bench.cu
        kernels/cuda/llm/moe_grouped_gemm_nvfp4blk.cu
        kernels/cuda/llm/moe_grouped_gemm_nvfp4blk_tc.cu)
    set_target_properties(microbench_moe_gemm_tc PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON)
    target_link_libraries(microbench_moe_gemm_tc PRIVATE CUDA::cudart)

    # microbench_moe_serving — isolated SERVING-decode grouped-MoE GEMM roofline
    # probe (links the real prod _m4 / _m1reg kernels), roadmap 5.18.9 Inc-2.
    # Drives the conc64 shape (E=256 experts all active, M rows/expert) to settle
    # whether the ~2.7x-above-roofline decode moe.gemm is the _m4 kernel's weight-
    # bandwidth efficiency at the real serving shape.
    #   cmake --build build-cudnn --target microbench_moe_serving &&
    #   ./build-cudnn/microbench_moe_serving            # E=256 M-sweep, gate/up + down
    add_executable(microbench_moe_serving
        tools/microbench/moe_grouped_serving_bench.cu
        kernels/cuda/llm/moe_grouped_gemm_nvfp4blk.cu)
    set_target_properties(microbench_moe_serving PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON)
    target_link_libraries(microbench_moe_serving PRIVATE CUDA::cudart)

    # microbench_gdn_chunk_tc — chunked-GDN prefill K2 head-to-head probe
    # (links the real scalar + tensor-core batched chunk-forward kernels),
    # roadmap 5.21.9 v4. Safe ncu target per the ncu-canary runbook.
    #   cmake --build build-cudnn --target microbench_gdn_chunk_tc &&
    #   ./build-cudnn/microbench_gdn_chunk_tc [nSeq] [T] [iters]
    add_executable(microbench_gdn_chunk_tc
        tools/microbench/gdn_chunk_tc_bench.cu
        kernels/cuda/llm/deltanet_chunk_forward_batched.cu
        kernels/cuda/llm/deltanet_chunk_forward_batched_tc.cu)
    set_target_properties(microbench_gdn_chunk_tc PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON
        # BF16 wmma needs >= compute_80 (the PTX kernel build sets this via
        # its own flags; an executable target must pin it explicitly).
        CUDA_ARCHITECTURES 80)
    target_link_libraries(microbench_gdn_chunk_tc PRIVATE CUDA::cudart)

    # microbench_gdn_recur — isolated GatedDeltaNet DECODE recurrence roofline
    # probe (links the real prod v3_gatefused kernel), roadmap 5.18.10 Inc-1.
    # Settles whether gdn.recur (~16% of conc64 decode) is at the SSM-state
    # bandwidth floor (=> BF16-state lever) or has kernel headroom.
    add_executable(microbench_gdn_recur
        tools/microbench/gdn_recur_bench.cu
        kernels/cuda/llm/gated_deltanet_ar_batched_v3.cu)
    set_target_properties(microbench_gdn_recur PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON)
    target_link_libraries(microbench_gdn_recur PRIVATE CUDA::cudart)
endif()

# ---- mimirmind_core_cuda — NVIDIA CUDA-tied foundation --------------------
#
# Peer to `mimirmind_core_l0` / `mimirmind_core_hip`. Track 1 lands
# only the BackendRegistry hook (probeBackend + createComputeContext
# stub); the actual context/stream/module/allocator wrappers arrive
# with Track 2 on this same branch.
#
# Only built when MIMIRMIND_ENABLE_CUDA=ON. Design + roadmap:
# Synaipse `research/ds4-dwarfstar-scan-2026-07-16.md` and
# `research/hw-abstraction-strategy.md`.

if(MIMIRMIND_ENABLE_CUDA)
    add_library(mimirmind_core_cuda STATIC
        src/core/gpu/cuda/CudaProbe.cpp
        src/core/gpu/cuda/CudaContext.cpp
        src/core/gpu/cuda/CudaStream.cpp
        src/core/gpu/cuda/CudaMemoryAllocator.cpp
        src/core/gpu/cuda/CudaEvent.cpp
        src/core/gpu/cuda/CudaKernel.cpp
        src/core/gpu/cuda/CudaModule.cpp
        src/core/gpu/cuda/CudaComputeContext.cpp
        src/core/gpu/cuda/PagedAttentionV1.cpp
        src/core/gpu/cuda/PagedAttentionV2.cpp
        src/core/gpu/cuda/CudaGraph.cpp
        # NVML-based GPU telemetry (power/temp/clock/mem observability).
        src/runtime/thermal/NvmlTelemetry.cpp
    )

    target_link_libraries(mimirmind_core_cuda PUBLIC
        mimirmind_core_common
        # CUDA::nvml = NVIDIA Management Library (read-only telemetry). Links the
        # toolkit stub; the real libnvidia-ml.so.1 is injected at runtime by the
        # NVIDIA container runtime (--gpus all).
        CUDA::nvml
        # CUDA::cudart      = runtime API (streams, memory, events).
        # CUDA::cuda_driver = driver API (CUmodule, CUfunction,
        #                     cuLaunchKernel) — needed by CudaModule +
        #                     CudaKernel for runtime PTX module load.
        CUDA::cudart
        CUDA::cuda_driver
        # CUDA::cublasLt = cuBLASLt (part of the CUDA Toolkit). Drives the
        # dense BF16 matmul path in GpuMatmul (tensor-core GEMM/GEMV) as an
        # opt-in alternative to the hand-written matmul_bf16_* kernels.
        CUDA::cublasLt
    )
endif()

# ---- mimirmind_cutlass_moe — CUTLASS block-scaled NVFP4 grouped GEMM -------
#
# M-Cuda.MoeGroup Sub-Step E-d.3 (Bragi). The FP4-tensor-core grouped MoE
# GEMM that beats batched fused-K on GB10. Compiled as REAL sm_121a SASS (not
# the --ptx compute_80 path the other kernels use), because the CUTLASS host
# API needs a concrete SASS instantiation linked into the binary. Header-only
# CUTLASS is fetched to third_party/cutlass on the build box (v4.7.1, ~200 MiB,
# NOT committed; validated on GB10/sm_121a 2026-09-20, perf-neutral vs 4.4.2 but
# kept as the vLLM-aligned base); the whole target is skipped when it is absent,
# and callers fall back to the scalar grouped / batched path.
#
# Arch is pinned explicitly (compute_121a/sm_121a) rather than via
# CMAKE_CUDA_ARCHITECTURES so the block-scaled fp4 mma lowers; keep the target
# ARCHITECTURES OFF to stop CMake from adding a second -arch.

set(MIMIRMIND_CUTLASS_DIR "${CMAKE_SOURCE_DIR}/third_party/cutlass"
    CACHE PATH "CUTLASS checkout for the NVFP4 tensor-core grouped MoE GEMM")

if(MIMIRMIND_ENABLE_CUDA AND EXISTS "${MIMIRMIND_CUTLASS_DIR}/include/cutlass/cutlass.h")
    message(STATUS "CUTLASS found at ${MIMIRMIND_CUTLASS_DIR} — building mimirmind_cutlass_moe (sm_121a)")

    add_library(mimirmind_cutlass_moe STATIC
        kernels/cuda/cutlass/MoeGroupedGemmNvfp4Tc.cu
    )

    set_target_properties(mimirmind_cutlass_moe PROPERTIES
        CUDA_ARCHITECTURES OFF
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON
    )

    target_include_directories(mimirmind_cutlass_moe PRIVATE
        "${MIMIRMIND_CUTLASS_DIR}/include"
        "${MIMIRMIND_CUTLASS_DIR}/tools/util/include"
        "${CMAKE_SOURCE_DIR}/kernels/cuda/cutlass"
    )

    target_compile_options(mimirmind_cutlass_moe PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_121a,code=sm_121a>
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>
    )

    target_link_libraries(mimirmind_cutlass_moe PUBLIC CUDA::cudart)

    # Expose the header + a feature macro to the rest of the CUDA foundation.
    target_include_directories(mimirmind_core_cuda PUBLIC
        "${CMAKE_SOURCE_DIR}/kernels/cuda/cutlass")
    target_link_libraries(mimirmind_core_cuda PUBLIC mimirmind_cutlass_moe)
    target_compile_definitions(mimirmind_core_cuda PUBLIC MIMIRMIND_HAVE_CUTLASS_MOE=1)
else()
    if(MIMIRMIND_ENABLE_CUDA)
        message(STATUS "CUTLASS not found at ${MIMIRMIND_CUTLASS_DIR} — "
                       "mimirmind_cutlass_moe skipped (grouped NVFP4-TC MoE off)")
    endif()
endif()

# ---- L0-backed targets: mimirmind binary, munin daemon, GPU tests ---------
#
# All of these consume L0Context / GpuOps / GpuMatmul / CommandQueue directly
# and cannot link without libze_loader. Gated on MIMIRMIND_ENABLE_L0.

# mimirmind server binary — buildable under any of {L0, HIP, CPU-only}.
# Consumer sources referenced below are backend-agnostic (talk to
# `ComputeOps`/`ComputeMatmul`); backend-native compute TUs are gated
# by `#ifdef MIMIRMIND_HAVE_L0` / `MIMIRMIND_HAVE_HIP` inside their
# own sources when they exist as separate files, so listing them here
# unconditionally would drag in a compile dep on the backend SDK. To
# keep the exec buildable on a host without either SDK we gate the
# per-backend source additions here.

# Engine sources (everything but the CLI driver) as an OBJECT library, so the
# serving binary and the Hugin companion (roadmap 7.2) link the SAME forward —
# no second forward implementation. Object files, not a static archive, so
# static registrars are never dropped by the linker.
add_library(mimirmind_engine OBJECT
    src/compute/Activations.cpp
    src/compute/Attention.cpp
    src/compute/Dequant.cpp
    src/compute/Embedding.cpp
    src/compute/cpu/GpuMatmul.cpp
    src/compute/cpu/GpuOps.cpp
    src/compute/Matmul.cpp
    src/compute/MoeRouting.cpp
    src/compute/Norm.cpp
    src/compute/QuantTypeRegistry.cpp
    src/compute/GatedDeltaNet.cpp
    src/compute/Rope.cpp
    src/compute/Sampling.cpp
    src/compute/Softmax.cpp
    src/compute/SpeculativeSampler.cpp
    src/compute/quant/Bfloat16.cpp
    src/compute/quant/Float16.cpp
    src/compute/quant/Float32.cpp
    src/compute/quant/Q3K.cpp
    src/compute/quant/Q4K.cpp
    src/compute/quant/Q5K.cpp
    src/compute/quant/Q4_0.cpp
    src/compute/quant/Q4_1.cpp
    src/compute/quant/Q5_0.cpp
    src/compute/quant/Q5_1.cpp
    src/compute/quant/Q6K.cpp
    src/compute/quant/Q8_0.cpp
    src/model/ChatTemplate.cpp
    src/model/chat/ChatEncoderCommon.cpp
    src/model/chat/QwenChatEncoder.cpp
    src/model/chat/Llama3ChatEncoder.cpp
    src/model/chat/GemmaChatEncoder.cpp
    src/model/chat/JinjaChatTemplate.cpp
    src/model/ToolCallParser.cpp
    src/model/ToolCallConstraint.cpp
    src/model/ToolCallStreamDetector.cpp
    src/model/FusedQkvWeights.cpp
    src/model/LlmConfig.cpp
    src/model/ResponseCleaner.cpp
    src/model/Tokenizer.cpp
    src/runtime/BlockBuffers.cpp
    src/runtime/InferenceEngine.cpp
    src/runtime/RequestTelemetryScope.cpp
    src/runtime/audio/SpeakEngine.cpp
    src/runtime/ProbeConfig.cpp
    src/runtime/ProfileOverlayApplier.cpp
    src/runtime/ComputeStack.cpp
    src/runtime/engine/Nvfp4Loader.cpp
    src/runtime/engine/MtpDecoder.cpp
    src/runtime/engine/DFlashDecoder.cpp
    src/runtime/engine/ServingSession.cpp
    src/runtime/serving/SlotSampling.cpp
    src/runtime/serving/ContinuousBatcher.cpp
    src/runtime/KvCache.cpp
    src/runtime/SsmState.cpp
    src/runtime/perf/OpProfiler.cpp
    src/runtime/perf/PerfRegressionDetector.cpp
    src/runtime/spec/ModelDrafter.cpp
    src/runtime/spec/NGramDrafter.cpp
    src/runtime/spec/SpeculativeDecoder.cpp
    src/runtime/thermal/FanController.cpp
    src/runtime/thermal/GpuClockGovernor.cpp
    src/runtime/thermal/PowerMonitor.cpp
    src/runtime/thermal/SystemMonitor.cpp
    src/runtime/thermal/ThermalGuard.cpp
    src/runtime/thermal/ThermalProfile.cpp
    src/runtime/arch/ArchBackend.cpp
    src/runtime/arch/GemmaBaseBackend.cpp
    src/runtime/arch/Gemma4Backend.cpp
    src/runtime/arch/Gemma4DenseBackend.cpp
    src/runtime/arch/Gemma4E4BBackend.cpp
    src/runtime/arch/Gemma4MoeBackend.cpp
    src/runtime/arch/Kolibri1Backend.cpp
    src/runtime/arch/MoeGroupedTcRunner.cpp
    src/runtime/arch/Qwen2Backend.cpp
    src/runtime/arch/Qwen3_5Backend.cpp
    src/runtime/arch/Qwen3_5DenseBackend.cpp
    src/runtime/arch/Qwen3_5MoeBackend.cpp
    src/runtime/arch/Qwen4ExpBackend.cpp
    src/server/ApiHelpers.cpp
    src/server/ApiServer.cpp
    src/server/ChatCompletionHandler.cpp
    src/server/ThinkingPolicy.cpp
    src/server/HermesToolCallStreamer.cpp
    src/server/AdminAuditLog.cpp
    src/server/AdminKeyHandler.cpp
    src/server/InflightKeyRegistry.cpp
    src/server/IsoTime.cpp
    src/server/KeyUsageMetrics.cpp
    src/server/SessionTracker.cpp
    src/server/AdminSessionHandler.cpp
    src/server/HostProbe.cpp
    src/server/SystemTimeseries.cpp
    src/server/SystemSampleSource.cpp
    src/server/AdminLoginSessions.cpp
    src/server/AdminModelsView.cpp
    src/server/AdminLogsHandler.cpp
    src/server/AdminTraceHandler.cpp
    src/server/HuginClient.cpp
    src/server/ModelArchitectureJson.cpp
    src/server/ModelSettingsJson.cpp
    src/server/ChatResponseBuilder.cpp
    src/server/ToolCallExtractor.cpp
    src/server/ToolCallSalvage.cpp
    src/server/QwenToolParser.cpp
    src/server/GemmaToolParser.cpp
    src/server/ToolCallParserRegistry.cpp
    src/server/BatcherRunner.cpp
    src/server/LogprobsBuilder.cpp
    src/server/RerankHandler.cpp
    src/server/EmbeddingsHandler.cpp
    src/server/DecideHandler.cpp
    src/server/SystemOneHandler.cpp
    src/server/TranscriptionsHandler.cpp
    src/server/SpeechHandler.cpp
    src/server/ChatRequestParser.cpp
    src/server/PromptTrimmer.cpp
    src/server/RequestDispatcher.cpp
    src/server/RequestTracker.cpp
    src/server/SseEncoder.cpp
    src/server/SystemStatusBuilder.cpp
    src/server/TenantMetrics.cpp
)

add_executable(mimirmind
    src/mimirmind/main.cpp
    src/mimirmind/CliParser.cpp
    src/mimirmind/ParityMode.cpp
    src/mimirmind/QualityGateMode.cpp
    src/mimirmind/ServeMode.cpp
    src/mimirmind/ServerBootstrap.cpp
    src/mimirmind/ServingBenchModes.cpp
    src/mimirmind/SmokeMode.cpp
    src/mimirmind/diagnostics/SmokeSuite.cpp
)

if(MIMIRMIND_ENABLE_L0)
    target_sources(mimirmind_engine PRIVATE
        src/compute/l0/GpuMatmul.cpp
        src/compute/l0/GpuOps.cpp
        src/compute/l0/L0GpuOpsSelfTest.cpp
        src/compute/l0/MoeTopKRouteDevice.cpp
        src/compute/l0/MoeGateUpFusedKDevice.cpp
    )
    target_sources(mimirmind PRIVATE
        # L0-tied support code — Formatting prints Level-Zero device
        # type strings. Only reachable from L0-guarded call sites, so
        # add it only when L0 is on. OpProfiler + FusedQkvWeights are
        # always compiled with `#ifdef`-split impls: L0 build gets the
        # real bodies, non-L0 build gets trivial stubs.
        src/mimirmind/diagnostics/Formatting.cpp
    )
    add_dependencies(mimirmind_engine spv_kernels)
    add_dependencies(mimirmind spv_kernels)
endif()

if(MIMIRMIND_ENABLE_HIP)
    target_sources(mimirmind_engine PRIVATE
        src/compute/hip/GpuMatmul.cpp
        src/compute/hip/GpuOps.cpp
    )
    add_dependencies(mimirmind_engine hip_kernels)
    add_dependencies(mimirmind hip_kernels)
endif()

if(MIMIRMIND_ENABLE_CUDA)
    # CUDA compute layer — mirrors the HIP block above. GpuOps +
    # GpuMatmul dispatch on CUfunction handles held by CudaModule
    # (Track 2 primitives). Kernel symbols are identical to the HIP
    # names — Track 4 preserves them so `cuModuleGetFunction("rmsnorm")`
    # resolves against the same string `hipModuleGetFunction("rmsnorm")`
    # uses on the HIP side.
    target_sources(mimirmind_engine PRIVATE
        src/compute/cuda/GpuMatmul.cpp
        src/compute/cuda/GpuOps.cpp
        src/compute/cuda/CudaMoeGroupedOps.cpp
        src/compute/cuda/CudaPagedAttentionOps.cpp
        src/compute/cuda/MoeTopKRouteDevice.cpp
        src/compute/cuda/CudaMaterializerOps.cpp
    )
    target_sources(mimirmind PRIVATE
        # CUDA-only microbenchmark subcommands (attnbench/gdnbench/moebench).
        # They #include the CUDA compute-context headers unconditionally, so
        # they must not be compiled into an L0-/HIP-only executable.
        src/mimirmind/AttnBenchMode.cpp
        src/mimirmind/GdnBenchMode.cpp
        src/mimirmind/MoeBenchMode.cpp
    )
    add_dependencies(mimirmind_engine cuda_kernels)
    add_dependencies(mimirmind cuda_kernels)
endif()

# cpp-httplib is only used by the server, not by mimirmind_core. SYSTEM so
# upstream code does not trip our strict warning flags.
target_include_directories(mimirmind_engine SYSTEM PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/httplib
)

# In-process TLS: compile httplib's SSLServer path and link OpenSSL. The
# security helpers already come in transitively via mimirmind_core_common's
# PUBLIC OpenSSL link, but the exec also compiles ApiServer.cpp against
# httplib, which needs the macro defined at that TU.
target_compile_definitions(mimirmind_engine PUBLIC CPPHTTPLIB_OPENSSL_SUPPORT)
# 8.19.13.2 — vendored xgrammar (MIT, NOT llama.cpp/ggml) for grammar-constrained
# tool decoding. Header-only picojson/dlpack, cpptrace/python/tests all off.
if(NOT TARGET xgrammar)
    add_subdirectory(third_party/xgrammar)
endif()
target_link_libraries(mimirmind_engine PUBLIC xgrammar)

target_link_libraries(mimirmind_engine PUBLIC OpenSSL::SSL OpenSSL::Crypto)

# Always link the common lib; add backend-specific libs when they exist.
target_link_libraries(mimirmind_engine PUBLIC mimirmind_core_common)
if(MIMIRMIND_ENABLE_L0)
    target_link_libraries(mimirmind_engine PUBLIC mimirmind_core_l0)
endif()
if(MIMIRMIND_ENABLE_HIP)
    target_link_libraries(mimirmind_engine PUBLIC mimirmind_core_hip)
endif()
if(MIMIRMIND_ENABLE_CUDA)
    target_link_libraries(mimirmind_engine PUBLIC mimirmind_core_cuda)
endif()
# Executables linking the engine repeat the core libs DIRECTLY, in this order:
# mimirmind_core_common (BackendRegistry) references the backend libs'
# probeBackend()/createComputeContext(), and the backend libs depend on
# common — through the OBJECT lib alone CMake would order backend-before-common
# and the static link leaves the registry hooks unresolved.
set(MIMIRMIND_ENGINE_LINK_LIBS mimirmind_engine mimirmind_core_common)
foreach(_mm_backend mimirmind_core_l0 mimirmind_core_hip mimirmind_core_cuda)
    if(TARGET ${_mm_backend})
        list(APPEND MIMIRMIND_ENGINE_LINK_LIBS ${_mm_backend})
    endif()
endforeach()
target_link_libraries(mimirmind PRIVATE ${MIMIRMIND_ENGINE_LINK_LIBS})

# ---- munin — persistent model-memory daemon (M-Munin Schritt 7) -------------
#
# The Munin daemon holds N models in USM(host) and exports them over an
# AF_UNIX socket to attached mimirmind workers via L0 IPC (SCM_RIGHTS +
# zeMemOpenIpcHandle). L0-tied by design (per M-Munin ADR
# `decisions/2026-07-13-m-munin-scope.md`) — HIP has no equivalent
# IPC-handle export, so this stays under the L0 gate.
#
# Run via:
#   docker compose run --rm munin --config /etc/mimirmind/config.json

if(MIMIRMIND_ENABLE_L0)
    add_executable(munin
        src/munin/main.cpp
        src/munin/AttachSession.cpp
        src/munin/Daemon.cpp
        src/munin/ModelStore.cpp
        src/munin/SocketServer.cpp
    )

    target_link_libraries(munin PRIVATE mimirmind_core_l0)
endif()

# ---- munin-shm — the CUDA/GB10 (POSIX-shm) Munin daemon ---------------------
#
# The counterpart to `munin` for the shm transport (ADR 2026-08-14). Holds
# models in memfd host RAM and exports them over an AF_UNIX socket to attached
# workers, which mmap the memfds and hand the pointers straight to CUDA kernels
# (GB10 pageableMemAccess + hostPageTables). The daemon itself touches no GPU —
# ShmModelStore / ShmAttachSession / ShmSocketServer / ShmDaemon are pure host
# code in mimirmind_core_common — so it builds and runs on any host (no L0, no
# CUDA gate). Only the attaching worker needs the CUDA backend.
#
# Run via:
#   docker compose run --rm munin-shm --config /etc/mimirmind/config.json
add_executable(munin_shm
    src/munin/main_shm.cpp
)
target_link_libraries(munin_shm PRIVATE mimirmind_core_common)

# ---- Pure-CPU test binaries — always built ---------------------------------
#
# These need no L0, so they build on any host (Ryzen/Apple/ARM). They link
# only mimirmind_core_common. On hosts without L0 they are the only smoke
# signal that the build+toolchain is healthy.

# ---- quant_tests — pure-CPU unit tests for compute::QuantType ---------------
#
# Standalone test binary. No Level Zero, no SPV kernels — exercises the
# dequant logic via hand-crafted byte blocks. Useful to verify the
# refactor preserves behaviour and to catch regressions in new quant
# types without needing the iGPU.
#
# Run via:   cmake --build build --target quant_tests && build/quant_tests

add_executable(quant_tests
    tests/quant_tests.cpp
    src/compute/Dequant.cpp
    src/compute/QuantTypeRegistry.cpp
    src/compute/quant/Bfloat16.cpp
    src/compute/quant/Float16.cpp
    src/compute/quant/Float32.cpp
    src/compute/quant/Q3K.cpp
    src/compute/quant/Q4K.cpp
    src/compute/quant/Q5K.cpp
    src/compute/quant/Q4_0.cpp
    src/compute/quant/Q4_1.cpp
    src/compute/quant/Q5_0.cpp
    src/compute/quant/Q5_1.cpp
    src/compute/quant/Q6K.cpp
    src/compute/quant/Q8_0.cpp
)

target_include_directories(quant_tests PRIVATE tests)

target_link_libraries(quant_tests PRIVATE mimirmind_core_common)

# ---- nvfp4_weight_parity — host weight-stats probe (diagnostic) -------------
#
# Dequantises NVFP4/FP8/passthrough weights on the host and compares stats +
# leading elements against the GGUF checkpoint of the same model, to localise
# a wrong weight class. No CUDA; needs the two model files at runtime.
#
# Run via:  cmake --build build --target nvfp4_weight_parity && \
#           build/nvfp4_weight_parity <nvfp4_dir> <gguf_file>

add_executable(nvfp4_weight_parity
    tools/nvfp4_weight_parity.cpp
    src/compute/Dequant.cpp
    src/compute/QuantTypeRegistry.cpp
    src/compute/quant/Bfloat16.cpp
    src/compute/quant/Float16.cpp
    src/compute/quant/Float32.cpp
    src/compute/quant/Q3K.cpp
    src/compute/quant/Q4K.cpp
    src/compute/quant/Q5K.cpp
    src/compute/quant/Q4_0.cpp
    src/compute/quant/Q4_1.cpp
    src/compute/quant/Q5_0.cpp
    src/compute/quant/Q5_1.cpp
    src/compute/quant/Q6K.cpp
    src/compute/quant/Q8_0.cpp
)

target_link_libraries(nvfp4_weight_parity PRIVATE mimirmind_core_common)

# ---- modelopt_tests — pure-CPU unit tests for ModelOpt/NVFP4/FP8 schemes ----
#
# Standalone test binary. No CUDA, no model file — locks the ModelOpt
# scheme descriptors (NVFP4_E2M1_BLK16, FP8_E4M3), the hf_quant_config
# quant_algo string mapping, and the packed-weight byte-size math against
# the shapes verified on nvidia/Qwen3.6-35B-A3B-NVFP4's safetensors index.
#
# Run via:   cmake --build build --target modelopt_tests && build/modelopt_tests

add_executable(modelopt_tests
    tests/modelopt_tests.cpp
)

target_include_directories(modelopt_tests PRIVATE tests)

target_link_libraries(modelopt_tests PRIVATE mimirmind_core_common)

# ---- safetensors_tests — pure-CPU unit tests for the safetensors reader -----
#
# Standalone test binary. No CUDA, no model file — exercises the dtype
# parsing and the mmap-free header parser (parseSafetensorsHeader) against
# hand-crafted safetensors buffers, including every malformation branch.
#
# Run via:   cmake --build build --target safetensors_tests && build/safetensors_tests

add_executable(safetensors_tests
    tests/safetensors_tests.cpp
)

target_include_directories(safetensors_tests PRIVATE tests)

target_link_libraries(safetensors_tests PRIVATE mimirmind_core_common)

# ---- rune_tests — Rune format + host-side applier (Futhark core, 7.1) ---------
#
# Pure-CPU: hand-built Runes applied to host buffers. Covers the container
# round trip, every manifest rejection, exact op math, all-or-nothing apply,
# hash chaining for stacked runes, and rollback.
#
# Run via:   cmake --build build --target rune_tests && build/rune_tests

add_executable(rune_tests
    tests/rune_tests.cpp
)

target_include_directories(rune_tests PRIVATE tests)

target_link_libraries(rune_tests PRIVATE mimirmind_core_common)

# ---- hugin — adaptation companion: MCP server + inspect tools (7.2) ----------
#
# Separate process Claude talks to over stdio (MCP). Inc-1 is host-only (GGUF
# mmap, dequant, Futhark dry run) — no device, no forward pass. The library
# holds everything but main() so hugin_tests can drive the tools in-process.
#
#   cmake --build build --target hugin hugin_tests && build/hugin_tests
#   claude mcp add hugin -- $PWD/build/hugin --model /path/to/model.gguf

# 7.2 Inc-2: Hugin links the engine OBJECT library (the same forward as the
# serving binary) — so the quant/dequant sources come from there, not twice.
# OBJECT libs on both sides: every object is linked, nothing dropped.
add_library(mimirmind_hugin OBJECT
    src/hugin/ForwardReport.cpp
    src/hugin/ForwardSupport.cpp
    src/hugin/ExpertSaliency.cpp
    src/hugin/ForwardTools.cpp
    src/hugin/GenerationCheck.cpp
    src/hugin/InspectTools.cpp
    src/hugin/HostDequant.cpp
    src/hugin/LogitMath.cpp
    src/hugin/McpServer.cpp
    src/hugin/McpSocketDaemon.cpp
    src/hugin/ModelView.cpp
    src/hugin/RuneStaging.cpp
    src/hugin/SeparationMath.cpp
    src/hugin/TreeParzenEstimator.cpp
    src/hugin/SurgeryTools.cpp
    src/hugin/TrainTools.cpp
    # 7.4 backward core (CPU reference ops)
    src/hugin/train/AdamW.cpp
    src/hugin/train/AttentionGrad.cpp
    src/hugin/train/CrossEntropyGrad.cpp
    src/hugin/train/DenseBlock.cpp
    src/hugin/train/KlDivGrad.cpp
    src/hugin/train/LinearGrad.cpp
    src/hugin/train/MoeBlock.cpp
    src/hugin/train/MoeCombineGrad.cpp
    src/hugin/train/Parallel.cpp
    src/hugin/train/RmsNormGrad.cpp
    src/hugin/train/RopeGrad.cpp
    src/hugin/train/SwiGluGrad.cpp
    src/hugin/train/TrainBlock.cpp
    src/hugin/train/TrainModel.cpp
)
target_link_libraries(mimirmind_hugin PUBLIC mimirmind_engine)

add_executable(hugin src/hugin/main.cpp)
target_link_libraries(hugin PRIVATE mimirmind_hugin ${MIMIRMIND_ENGINE_LINK_LIBS})

add_executable(hugin_tests tests/hugin_tests.cpp)
target_include_directories(hugin_tests PRIVATE tests)
target_link_libraries(hugin_tests PRIVATE mimirmind_hugin ${MIMIRMIND_ENGINE_LINK_LIBS})

# 7.4.1: train ops — forward parity with compute:: + finite-difference gradient checks.
add_executable(hugin_train_tests tests/hugin_train_tests.cpp)
target_include_directories(hugin_train_tests PRIVATE tests)
target_link_libraries(hugin_train_tests PRIVATE mimirmind_hugin ${MIMIRMIND_ENGINE_LINK_LIBS})

# ---- nvfp4_tests — NVFP4 runtime integration (format resolve + loader) ------
#
# Standalone test binary. No CUDA — the loader is exercised against a
# hand-built miniature ModelOpt checkpoint in a temp dir, uploaded through a
# malloc/memcpy FakeUploader (DeviceUploader test double).
#
# Run via:   cmake --build build --target nvfp4_tests && build/nvfp4_tests

add_executable(nvfp4_tests
    tests/nvfp4_tests.cpp
)

target_include_directories(nvfp4_tests PRIVATE tests)

target_link_libraries(nvfp4_tests PRIVATE mimirmind_core_common)

# ---- backend_tests — pure-CPU tests for BackendPool + BackendRegistry ------
#
# Covers the config-facing token grammar (`tokenFor`,
# `BackendPool::selectByToken`), the pool discovery + select-Auto flow,
# and `BackendRegistry::parseKind` / `probeAll`. Doesn't touch any GPU;
# BackendPool + BackendRegistry both live in `mimirmind_core_common`.
#
# Run via:   cmake --build build --target backend_tests && build/backend_tests

add_executable(backend_tests
    tests/backend_tests.cpp
)

target_include_directories(backend_tests PRIVATE tests)

# BackendRegistry forward-declares `mimirmind::core::{l0,hip}::probeBackend()`
# behind their MIMIRMIND_HAVE_* defines. When those backends are compiled in
# their probe/createContext symbols live in the concrete backend libs, so
# `backend_tests` has to link against them too.
target_link_libraries(backend_tests PRIVATE mimirmind_core_common)
if(MIMIRMIND_ENABLE_L0)
    target_link_libraries(backend_tests PRIVATE mimirmind_core_l0)
endif()
if(MIMIRMIND_ENABLE_HIP)
    target_link_libraries(backend_tests PRIVATE mimirmind_core_hip)
endif()
if(MIMIRMIND_ENABLE_CUDA)
    target_link_libraries(backend_tests PRIVATE mimirmind_core_cuda)
endif()

# ---- arch_tests — pure-CPU tests for arch-related logic ---------------------
#
# Covers the testable surface of the architecture backends without GPU:
#   - isSupportedArchitecture()  string predicate
#   - compute::softmaxRows       row-wise stable softmax + causal mask
#   - compute::multiHeadAttention  GQA causal MHA (pure CPU, double-acc)
#
# Building runBlock() of the concrete backends would need real USM + SPV
# modules — that stays an integration test, not in this binary.
#
# Run via:   cmake --build build --target arch_tests && build/arch_tests

add_executable(arch_tests
    tests/arch_tests.cpp
    src/compute/Sampling.cpp
    src/runtime/serving/SlotSampling.cpp
    src/compute/Attention.cpp
    src/compute/MoeRouting.cpp
    src/compute/Softmax.cpp
    src/model/ResponseCleaner.cpp
    src/model/ChatTemplate.cpp
    src/model/chat/ChatEncoderCommon.cpp
    src/model/chat/QwenChatEncoder.cpp
    src/model/chat/Llama3ChatEncoder.cpp
    src/model/chat/GemmaChatEncoder.cpp
    src/model/chat/JinjaChatTemplate.cpp
    src/model/ToolCallParser.cpp
    src/model/ToolCallConstraint.cpp
    src/model/ToolCallStreamDetector.cpp
    src/model/Tokenizer.cpp
    src/server/ToolCallExtractor.cpp
    src/server/QwenToolParser.cpp
    src/server/GemmaToolParser.cpp
    src/server/ToolCallParserRegistry.cpp
    src/server/ToolCallSalvage.cpp
    src/server/ThinkingPolicy.cpp
    src/server/HermesToolCallStreamer.cpp
    src/runtime/thermal/GpuClockGovernor.cpp
    src/runtime/thermal/PowerMonitor.cpp
    src/runtime/thermal/SystemMonitor.cpp
    src/runtime/thermal/ThermalGuard.cpp
    src/runtime/thermal/ThermalProfile.cpp
)

target_include_directories(arch_tests PRIVATE tests)

target_link_libraries(arch_tests PRIVATE mimirmind_core_common)
if(NOT TARGET xgrammar)
    add_subdirectory(third_party/xgrammar)
endif()
target_link_libraries(arch_tests PRIVATE xgrammar)

# ---- ipc_tests — pure-CPU tests for src/core/ipc primitives ---------------
#
# Foundation for the M-Munin daemon (see decisions/2026-07-13-m-munin-scope.md):
# covers UnixSocketFrame length-prefix framing + SCM_RIGHTS fd passing over a
# socketpair, plus TensorManifest JSON serde round-trip and error paths. The
# L0-side IPC wrappers (IpcExporter / IpcImporter) live in mimirmind_core and
# are exercised end-to-end by the existing tools/l0-ipc-testrig on real
# hardware; there is no way to unit-test them without a live Level Zero
# device, so we don't try.
#
# Run via:   cmake --build build --target ipc_tests && build/ipc_tests

add_executable(ipc_tests
    tests/ipc_tests.cpp
)

target_include_directories(ipc_tests PRIVATE tests)

target_link_libraries(ipc_tests PRIVATE mimirmind_core_common)

# ---- serving_tests — pure-CPU tests for the M-Munin.3 model cache ----------
#
# runtime::serving::AttachedModelPool (per-request model switch: LRU
# materialize/evict cache) is a header-only template exercised with a fake
# payload — no GPU. Covers hit/switch/evict, LRU with K>1, pin-blocks-eviction,
# concurrent-same-model-materializes-once, and factory-failure recovery.
#
# Run via:   cmake --build build --target serving_tests && build/serving_tests

add_executable(serving_tests
    tests/serving_tests.cpp
)

target_include_directories(serving_tests PRIVATE tests)

target_link_libraries(serving_tests PRIVATE mimirmind_core_common)

# ---- security_tests — pure-CPU tests for the API key store (8.34.2) ---------
#
# Runtime-mutable ApiKeyStore: hash-only persistence (0600, atomic), legacy
# keyfile migration + tombstones, pinned config keys, last-admin guard,
# expiry, read-only on a damaged store, concurrent match during mutation.
#
# Run via:   cmake --build build --target security_tests && build/security_tests

add_executable(security_tests
    tests/security_tests.cpp
)

target_include_directories(security_tests PRIVATE tests)

target_link_libraries(security_tests PRIVATE mimirmind_core_common)

# ---- admin_api_tests — pure-CPU tests for the admin key API (8.34.3) -------
#
# AdminKeyHandler (JSON in/out, no HTTP server), InflightKeyRegistry +
# RequestAbort (per-key abort), IsoTime, AdminAuditLog.
#
# Run via:   cmake --build build --target admin_api_tests && build/admin_api_tests

add_executable(admin_api_tests
    tests/admin_api_tests.cpp
    src/server/ApiHelpers.cpp
    src/server/AdminAuditLog.cpp
    src/server/AdminKeyHandler.cpp
    src/server/InflightKeyRegistry.cpp
    src/server/IsoTime.cpp
    src/server/KeyUsageMetrics.cpp
    src/server/SessionTracker.cpp
    src/server/AdminSessionHandler.cpp
    src/server/HostProbe.cpp
    src/server/SystemTimeseries.cpp
    src/server/AdminLoginSessions.cpp
    src/server/AdminModelsView.cpp
    src/server/AdminLogsHandler.cpp
    src/server/AdminTraceHandler.cpp
    src/server/HuginClient.cpp
    src/server/ModelArchitectureJson.cpp
    src/server/ModelSettingsJson.cpp
)

target_include_directories(admin_api_tests PRIVATE tests)
# 8.25.8: ApiHelpers (tool-call / request ids) includes the header-only httplib.
target_include_directories(admin_api_tests SYSTEM PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/httplib)

target_link_libraries(admin_api_tests PRIVATE mimirmind_core_common)

# ---- gdn_prefix_cache_tests — roadmap 5.28.1.0 Inc-0 correctness gate -------
#
# Pure-CPU gate proving the property Inc 1's GDN prefix-cache reuse relies on:
# checkpointing the recurrent SSM + conv state at position L and resuming over
# [L, T) reproduces a single continuous forward over [0, T) — bit-exact for the
# recurrence (decode) and conv paths, bit-exact for the chunked prefill when the
# split is chunkSize-aligned. Also reproduces the cross-request contamination
# bug (the reason reuse is force-disabled today) as a standing regression. Runs
# against the compute::GatedDeltaNet CPU golden — no GPU, no model.
#
# Run via:   cmake --build build --target gdn_prefix_cache_tests && \
#            build/gdn_prefix_cache_tests
add_executable(gdn_prefix_cache_tests
    tests/gdn_prefix_cache_tests.cpp
    src/compute/GatedDeltaNet.cpp
)

# GatedDeltaNet.cpp is dependency-free (own header + STL), so this gate needs
# only the src/ include root — NOT mimirmind_core_common. Kept standalone on
# purpose: the correctness gate must build and run on any C++20 compiler,
# including a bare dev host, without the full backend toolchain image.
target_include_directories(gdn_prefix_cache_tests PRIVATE
    tests
    ${CMAKE_CURRENT_SOURCE_DIR}/src)

# ---- gdn_prefix_index_tests — roadmap 5.28.1.2.b cross-slot prefix index gate -
#
# Pure-CPU gate for the host-side keyed prefix index (GdnPrefixIndex, header-only):
# largest-block-aligned-prefix match, the exact-token guard vs hash collisions
# (wrong-prefix restore = contamination), refcount pinning, bounded LRU eviction.
# No GPU, no model, header-only dep -> builds+runs on a bare host.
# Run via:   cmake --build build --target gdn_prefix_index_tests && \
#            build/gdn_prefix_index_tests
add_executable(gdn_prefix_index_tests
    tests/gdn_prefix_index_tests.cpp
)
target_include_directories(gdn_prefix_index_tests PRIVATE
    tests
    ${CMAKE_CURRENT_SOURCE_DIR}/src)

# ---- kv_token_budget_tests — roadmap 5.34.35 serving KV-token budget ---------
#
# Pure-CPU gate for the admission policy (KvTokenBudget, header-only): budget
# fill + wait, high-water bookkeeping, covering-slot choice, idle-slot reclaim.
# Run via:   cmake --build build --target kv_token_budget_tests && \
#            build/kv_token_budget_tests
add_executable(kv_token_budget_tests
    tests/kv_token_budget_tests.cpp
)
target_include_directories(kv_token_budget_tests PRIVATE
    tests
    ${CMAKE_CURRENT_SOURCE_DIR}/src)

# ---- chat_request_parser_test — OpenAI /v1/chat/completions request parsing -
#
# Pure-CPU (8.19 Increment 1): parseChatRequest robustness helpers + tool_choice
# object form + malformed->param. Compiles the parser TU directly; the test
# provides parseChatRole locally so it does not drag in the Tokenizer/
# ChatTemplate encode machinery (every other model type it uses is header-only).
#
# Run via:   cmake --build build --target chat_request_parser_test && \
#            build/chat_request_parser_test
add_executable(chat_request_parser_test
    tests/chat_request_parser_test.cpp
    src/server/ChatRequestParser.cpp
)

target_include_directories(chat_request_parser_test PRIVATE tests)

target_link_libraries(chat_request_parser_test PRIVATE mimirmind_core_common)

# ---- munin_tests — Munin wire-op layer + ChunkAllocator layout math --------
#
# Covers RequestEnvelope, HealthzResponse, error-envelope helpers, and
# ChunkAllocator::layoutInsideChunk (arithmetic-only path, but the class
# lives in mimirmind_core_l0 because its .hpp includes L0Context). Gated
# on MIMIRMIND_ENABLE_L0 for that reason; the socket integration
# (AttachSession + SocketServer) still needs a live L0 device + peer
# worker and lives in the docker-based smoke tests from Schritt 8.
#
# Run via:   cmake --build build --target munin_tests && build/munin_tests

if(MIMIRMIND_ENABLE_L0)
    add_executable(munin_tests
        tests/munin_tests.cpp
    )
    target_include_directories(munin_tests PRIVATE tests)
    target_link_libraries(munin_tests PRIVATE mimirmind_core_l0)
endif()

# ---- compute_tests — pure-CPU tests for CPU compute primitives -------------
#
# Covers what's testable in compute/ without GPU or model file:
#   - Sampler              (greedy / top-k / top-p / seed determinism)
#   - matmul (CPU)         (F32 / Q8_0 / Q6_K hand-crafted blocks)
#   - embeddingLookup      (F32 / Q6_K / out-of-range zero-fill)
#
# Run via:   cmake --build build --target compute_tests && build/compute_tests

add_executable(compute_tests
    tests/compute_tests.cpp
    tests/mel_spectrogram_tests.cpp
    tests/whisper_model_tests.cpp
    tests/whisper_forward_tests.cpp
    tests/wav_reader_tests.cpp
    tests/wav_writer_tests.cpp
    tests/snac_decoder_tests.cpp
    tests/orpheus_codes_tests.cpp
    src/compute/Dequant.cpp
    src/compute/Embedding.cpp
    src/compute/GatedDeltaNet.cpp
    src/compute/Matmul.cpp
    src/compute/QuantTypeRegistry.cpp
    src/compute/Rope.cpp
    src/compute/Sampling.cpp
    src/compute/quant/Bfloat16.cpp
    src/compute/quant/Float16.cpp
    src/compute/quant/Float32.cpp
    src/compute/quant/Q3K.cpp
    src/compute/quant/Q4K.cpp
    src/compute/quant/Q5K.cpp
    src/compute/quant/Q4_0.cpp
    src/compute/quant/Q4_1.cpp
    src/compute/quant/Q5_0.cpp
    src/compute/quant/Q5_1.cpp
    src/compute/quant/Q6K.cpp
    src/compute/quant/Q8_0.cpp
    src/runtime/spec/NGramDrafter.cpp
)

target_include_directories(compute_tests PRIVATE tests)

target_link_libraries(compute_tests PRIVATE mimirmind_core_common)

# ---- thermal_tests — pure-CPU tests for the GPU clock governor -------------
#
# Covers the M9.6.6.2 adaptive up-gain: the pure ramp function plus
# adjustForTemp + overshoot watchdog + kill-switch driven against a
# synthetic /sys/class/drm tree (plain files). No GPU, no model, no L0.
#
# Run via:   cmake --build build --target thermal_tests && build/thermal_tests

add_executable(thermal_tests
    tests/thermal_tests.cpp
    src/runtime/thermal/GpuClockGovernor.cpp
    src/runtime/thermal/SystemMonitor.cpp
)
target_include_directories(thermal_tests PRIVATE tests)
target_link_libraries(thermal_tests PRIVATE mimirmind_core_common)

# ---- probe_config_tests — per-HW profile keys + lookup (5.19.1) -------------
add_executable(probe_config_tests
    tests/probe_config_tests.cpp
    src/runtime/ProbeConfig.cpp
)
target_include_directories(probe_config_tests PRIVATE tests)
# HwFingerprint lives in core_common next to BackendRegistry, whose backend
# probe symbols come from the concrete backend libs (same as backend_tests).
target_link_libraries(probe_config_tests PRIVATE mimirmind_core_common)
if(MIMIRMIND_ENABLE_L0)
    target_link_libraries(probe_config_tests PRIVATE mimirmind_core_l0)
endif()
if(MIMIRMIND_ENABLE_HIP)
    target_link_libraries(probe_config_tests PRIVATE mimirmind_core_hip)
endif()
if(MIMIRMIND_ENABLE_CUDA)
    target_link_libraries(probe_config_tests PRIVATE mimirmind_core_cuda)
endif()

# ---- L0-backed integration binaries ----------------------------------------
#
# gpu_tests / prefill_bench / l0_ipc_testrig all need libze_loader plus the
# compiled SPV kernels. Gated on MIMIRMIND_ENABLE_L0.

if(MIMIRMIND_ENABLE_L0)

# ---- gpu_tests — verify GPU kernels match CPU reference math ---------------
#
# Integration-level: requires an Intel iGPU reachable via /dev/dri plus the
# SPV kernels under /usr/local/share/mimirmind/spv. We're NOT testing the
# GPU hardware — we verify our SPV kernels compute the same values as the
# CPU references in compute::rmsNorm / siluInPlace / applyRopeInPlace /
# compute::matmul. Each test allocates USM, dispatches the kernel, and
# compares output element-wise with a tolerance.
#
# Run via:   docker compose run --rm mimirmind /usr/local/bin/gpu_tests

add_executable(gpu_tests
    tests/gpu_tests.cpp
    src/compute/Activations.cpp
    src/compute/Attention.cpp
    src/compute/Dequant.cpp
    src/compute/Embedding.cpp
    src/compute/cpu/GpuMatmul.cpp
    src/compute/cpu/GpuOps.cpp
    src/compute/l0/GpuMatmul.cpp
    src/compute/l0/GpuOps.cpp
    src/compute/l0/L0GpuOpsSelfTest.cpp
    src/compute/l0/MoeTopKRouteDevice.cpp
    src/compute/l0/MoeGateUpFusedKDevice.cpp
    src/compute/Matmul.cpp
    src/compute/MoeRouting.cpp
    src/compute/Norm.cpp
    src/compute/QuantTypeRegistry.cpp
    src/compute/GatedDeltaNet.cpp
    src/compute/Rope.cpp
    src/compute/Sampling.cpp
    src/compute/Softmax.cpp
    src/compute/quant/Bfloat16.cpp
    src/compute/quant/Float16.cpp
    src/compute/quant/Float32.cpp
    src/compute/quant/Q3K.cpp
    src/compute/quant/Q4K.cpp
    src/compute/quant/Q5K.cpp
    src/compute/quant/Q4_0.cpp
    src/compute/quant/Q4_1.cpp
    src/compute/quant/Q5_0.cpp
    src/compute/quant/Q5_1.cpp
    src/compute/quant/Q6K.cpp
    src/compute/quant/Q8_0.cpp
)

add_dependencies(gpu_tests spv_kernels)

target_include_directories(gpu_tests PRIVATE tests)

target_link_libraries(gpu_tests PRIVATE mimirmind_core)

# ---- prefill_bench — wall-clock micro-benchmark for GpuOps::attentionAsync -
#
# Integration-level micro-benchmark for the flash-prefill path landed in
# M9.8b. Not a unit test: it measures wall-clock latency at a caller-
# configurable T_k and prints a ledger-ready Markdown row plus one NDJSON
# line for programmatic aggregation. Same L0/USM/GpuOps stack as gpu_tests
# so the build closure mirrors it.
#
# Run via:
#   docker compose run --rm mimirmind /usr/local/bin/prefill_bench --tk 24576
#   docker compose run --rm mimirmind /usr/local/bin/prefill_bench --tk 32768

add_executable(prefill_bench
    tests/prefill_bench.cpp
    src/compute/Activations.cpp
    src/compute/Attention.cpp
    src/compute/Dequant.cpp
    src/compute/Embedding.cpp
    src/compute/cpu/GpuMatmul.cpp
    src/compute/cpu/GpuOps.cpp
    src/compute/l0/GpuMatmul.cpp
    src/compute/l0/GpuOps.cpp
    src/compute/l0/L0GpuOpsSelfTest.cpp
    src/compute/l0/MoeTopKRouteDevice.cpp
    src/compute/l0/MoeGateUpFusedKDevice.cpp
    src/compute/Matmul.cpp
    src/compute/MoeRouting.cpp
    src/compute/Norm.cpp
    src/compute/QuantTypeRegistry.cpp
    src/compute/GatedDeltaNet.cpp
    src/compute/Rope.cpp
    src/compute/Sampling.cpp
    src/compute/Softmax.cpp
    src/compute/quant/Bfloat16.cpp
    src/compute/quant/Float16.cpp
    src/compute/quant/Float32.cpp
    src/compute/quant/Q3K.cpp
    src/compute/quant/Q4K.cpp
    src/compute/quant/Q5K.cpp
    src/compute/quant/Q4_0.cpp
    src/compute/quant/Q4_1.cpp
    src/compute/quant/Q5_0.cpp
    src/compute/quant/Q5_1.cpp
    src/compute/quant/Q6K.cpp
    src/compute/quant/Q8_0.cpp
)

add_dependencies(prefill_bench spv_kernels)

target_include_directories(prefill_bench PRIVATE tests)

target_link_libraries(prefill_bench PRIVATE mimirmind_core)

# ---- l0_ipc_testrig — go/no-go gate for M-Munin ----------------------------
#
# Standalone diagnostic: two-process test of zeMemGetIpcHandle /
# zeMemOpenIpcHandle on the target iGPU. Independent of mimirmind_core
# (uses raw L0 API only) so a failure here isolates the question to
# Level Zero itself, not our wrapper.
#
# Not installed in the runtime image — this is a hardware-verification
# tool, not a shipped component. Build + run inside the builder
# container on the target host:
#
#   docker compose run --rm builder bash -lc '
#       cmake --build /src/build --target l0_ipc_testrig &&
#       /src/tools/l0-ipc-testrig.sh /src/build/l0_ipc_testrig
#   '
#
# The runner in tools/l0-ipc-testrig.sh launches owner + attacher and
# reports TESTRIG: PASS or TESTRIG: FAIL.

add_executable(l0_ipc_testrig
    tools/l0-ipc-testrig.cpp
)

target_include_directories(l0_ipc_testrig PRIVATE
    ${LEVEL_ZERO_INCLUDE_DIR}
)

target_link_libraries(l0_ipc_testrig PRIVATE
    ${LEVEL_ZERO_LIBRARY}
)

endif() # MIMIRMIND_ENABLE_L0 (gpu_tests + prefill_bench + l0_ipc_testrig)

# ---- cuda_ipc_testrig — CUDA-IPC go/no-go gate for the M-Munin GB10 port ----
#
# The CUDA analogue of l0_ipc_testrig: does same-host cross-process CUDA
# memory sharing work on DGX Spark GB10 (unified memory)? Tests classic
# runtime IPC on cudaMalloc (device) + cudaMallocManaged (managed) memory,
# the low-level VMM POSIX-FD path (cuMemExportToShareableHandle), AND the
# chosen M-Munin path shm (memfd mmap'd host pointer dereffed directly by a
# real kernel — the linchpin of the POSIX-shm plan, ADR 2026-08-14). The shm
# kernel means this is a .cu (nvcc), not a plain .cpp. Not installed in any
# runtime image — a bringup diagnostic. Run owner + attacher concurrently,
# or use tools/cuda-ipc-testrig.sh.
#
#   cmake --build build-cuda --target cuda_ipc_testrig
#   ./tools/cuda-ipc-testrig.sh ./build-cuda/cuda_ipc_testrig
if(MIMIRMIND_ENABLE_CUDA)
    add_executable(cuda_ipc_testrig
        tools/cuda-ipc-testrig.cu
    )
    # Match the project's other .cu targets: nvcc + the CMake on the GB10
    # builder does not enable the CUDA23 dialect that a bare .cu target would
    # otherwise inherit from CMAKE_CXX_STANDARD, so pin CUDA17 explicitly.
    set_target_properties(cuda_ipc_testrig PROPERTIES
        CUDA_ARCHITECTURES OFF
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
    target_link_libraries(cuda_ipc_testrig PRIVATE
        CUDA::cudart
        CUDA::cuda_driver
    )
endif()

# ---- hip_probe — HIP-side "toolchain is live end-to-end" diagnostic --------
#
# Enumerates all HIP-visible devices, instantiates HipContext on the
# auto-selected one, prints the portable BackendDeviceInfo + the HIP-
# native superset, and evaluates every BackendFeature flag. Companion to
# l0_ipc_testrig for the AMD side.
#
# Not installed in any runtime image — this is a bringup diagnostic, not
# a shipped component. Build + run once the HIP backend skeleton lands:
#
#   cmake --build build --target hip_probe && ./build/hip_probe

if(MIMIRMIND_ENABLE_HIP)
    add_executable(hip_probe
        tools/hip-probe.cpp
    )

    target_link_libraries(hip_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_mem_probe — round-trip sanity for HipMemoryAllocator -----
    #
    # Alloc + H2D + D2H + byte-compare per HipAllocKind. Companion to
    # hip_probe: hip_probe proves the runtime + toolchain, this proves
    # the memory-layer + RAII wrapper. Not installed in any runtime image.

    add_executable(hip_mem_probe
        tools/hip-mem-probe.cpp
    )

    target_link_libraries(hip_mem_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_module_probe — end-to-end HipModule + HipKernel sanity ---
    #
    # Loads the hip_probe_kernel.hsaco produced by hipcc --genco, resolves
    # the write_pattern symbol, launches on a HipStream with HipEvent
    # timing, and byte-compares the device output against the host
    # reference. First tool that exercises the full HIP path: context +
    # allocator + stream + event + module + kernel + launch.

    add_executable(hip_module_probe
        tools/hip-module-probe.cpp
    )

    add_dependencies(hip_module_probe hip_kernels)

    target_link_libraries(hip_module_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_rmsnorm_probe — first real HIP kernel bit-parity test ----
    #
    # Loads rmsnorm.hsaco (compiled from kernels/hip/common/rmsnorm.hip via
    # hipcc --genco), runs RMSNorm on synthetic M×K input, compares
    # against an inline double-precision CPU reference within abs/rel
    # 1e-4. First concrete "GPU output matches expected" signal from
    # the HIP backend — foundation for the parity harness the rest of
    # the kernel-set will be validated against.

    add_executable(hip_rmsnorm_probe
        tools/hip-rmsnorm-probe.cpp
    )

    add_dependencies(hip_rmsnorm_probe hip_kernels)

    target_link_libraries(hip_rmsnorm_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_matmul_q8_probe — Q8_0 dequant + matmul bit-parity -------
    #
    # Second real HIP kernel. Loads matmul_q8_0_vec.hsaco, runs it on a
    # random Q8_0-packed weight matrix and a random X vector, compares
    # against a double-precision CPU reference that dequantizes the
    # same weights + does the dot product. First tool that exercises
    # the on-the-fly dequantization path — the bit-parity signal here
    # covers both the fp16 scale load and the int8 quant multiply.

    add_executable(hip_matmul_q8_probe
        tools/hip-matmul-q8-probe.cpp
    )

    add_dependencies(hip_matmul_q8_probe hip_kernels)

    target_link_libraries(hip_matmul_q8_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_rope_probe — RoPE (rotary embedding) parity check --------
    #
    # Third kernel port: element-wise, no LDS, but the first that
    # exercises the "runtime int slot via device pointer" launch-arg
    # pattern (startPosPtr) which the L0 side needs for CLR replay and
    # the HIP side will need for the same reason once we bring up
    # command-list-replay-equivalent (hipGraph capture) on RDNA3.

    add_executable(hip_rope_probe
        tools/hip-rope-probe.cpp
    )

    add_dependencies(hip_rope_probe hip_kernels)

    target_link_libraries(hip_rope_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_mrope_probe — IMRoPE partial-rotary parity check ---------
    #
    # Same launch-arg pattern as hip_rope_probe (startPosPtr device slot),
    # but exercises rope_mrope with dimension sections summing to
    # rotary_dim/2 — the Qwen3-Next / Qwen3.5-MoE partial_rotary_factor
    # = 0.25 path. Guards the norm-blind directional bug that shipped
    # incoherent long-gen on Qwen3.6-NVFP4. Mirrors the L0 (gpu_tests)
    # and CUDA (cuda_parity_tests) partial-rotary cases.

    add_executable(hip_mrope_probe
        tools/hip-mrope-probe.cpp
    )

    add_dependencies(hip_mrope_probe hip_kernels)

    target_link_libraries(hip_mrope_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_silu_mul_probe — SwiGLU fused step parity check ----------
    #
    # Trivial element-wise kernel (one thread per element, no LDS, no
    # reduction), but it's the FFN backbone in Llama / Qwen / Gemma —
    # every layer runs it. Uses the combined-tolerance pattern from
    # rope_probe (|diff| <= abs_tol + rel_tol * |ref|) since silu
    # passes through zero for negative inputs.

    add_executable(hip_silu_mul_probe
        tools/hip-silu-mul-probe.cpp
    )

    add_dependencies(hip_silu_mul_probe hip_kernels)

    target_link_libraries(hip_silu_mul_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_add_residual_probe — in-place residual add parity check --
    #
    # Trivial 1D element-wise (y += x). Every transformer block calls
    # this twice (post-attn, post-ffn). Combined-tolerance with tight
    # bounds — a single add should have essentially zero drift.

    add_executable(hip_add_residual_probe
        tools/hip-add-residual-probe.cpp
    )

    add_dependencies(hip_add_residual_probe hip_kernels)

    target_link_libraries(hip_add_residual_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_add_bias_probe — broadcast bias add parity check ---------
    #
    # Flat-1D thread index across (M, K), inner modulo picks bias slot.
    # Tight combined-tolerance; the interesting bit is that the index
    # math is exercised (modulo K per thread).

    add_executable(hip_add_bias_probe
        tools/hip-add-bias-probe.cpp
    )

    add_dependencies(hip_add_bias_probe hip_kernels)

    target_link_libraries(hip_add_bias_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_mul_scalar_probe — in-place scalar multiply parity ------
    #
    # First HIP probe to bind a plain-float POD via
    # HipKernel::setValue<float> — Gemma 4 layer_output_scale relies on
    # this by-value arg path. Otherwise trivially element-wise.

    add_executable(hip_mul_scalar_probe
        tools/hip-mul-scalar-probe.cpp
    )

    add_dependencies(hip_mul_scalar_probe hip_kernels)

    target_link_libraries(hip_mul_scalar_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_rmsnorm_gemma_probe — Gemma (1+weight) rmsnorm variant --
    #
    # Same tree reduction as vanilla rmsnorm, applies (1 + weight[k])
    # instead of weight[k]. Used for every proper Gemma 4 norm weight.

    add_executable(hip_rmsnorm_gemma_probe
        tools/hip-rmsnorm-gemma-probe.cpp
    )

    add_dependencies(hip_rmsnorm_gemma_probe hip_kernels)

    target_link_libraries(hip_rmsnorm_gemma_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_rmsnorm_no_weight_probe — Gemma V-norm rmsnorm variant --
    #
    # Same tree reduction, drops the multiplicative weight — Gemma 4's
    # V projection passes through a bare ggml_rms_norm before entering
    # the KV cache.

    add_executable(hip_rmsnorm_no_weight_probe
        tools/hip-rmsnorm-no-weight-probe.cpp
    )

    add_dependencies(hip_rmsnorm_no_weight_probe hip_kernels)

    target_link_libraries(hip_rmsnorm_no_weight_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_rmsnorm_qkv_probe — fused Q + K + V rmsnorm --------------
    #
    # One dispatch normalizes all three streams. Routes workgroups to
    # Q / K / V by grid index, writes K/V into their caches at the
    # curLen offset. Uses the RoPE-style device-int slot for curLen.
    # Probe additionally checks that pre-curLen cache slots are not
    # touched.

    add_executable(hip_rmsnorm_qkv_probe
        tools/hip-rmsnorm-qkv-probe.cpp
    )

    add_dependencies(hip_rmsnorm_qkv_probe hip_kernels)

    target_link_libraries(hip_rmsnorm_qkv_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_deltanet_probe — GatedDeltaNet gate + AR recurrence parity --
    #
    # GPU-vs-CPU parity for the Qwen3-Next linear-attention HIP kernels
    # (deltanet_gate, gated_deltanet_ar) via compute::hip::GpuOps against the
    # compute::GatedDeltaNet reference — verifies the recurrence on gfx1101
    # (wave32), which the CUDA cuda_parity suite covered but HIP did not.

    add_executable(hip_deltanet_probe
        tools/hip-deltanet-probe.cpp
        src/compute/GatedDeltaNet.cpp
    )

    add_dependencies(hip_deltanet_probe hip_kernels)

    target_link_libraries(hip_deltanet_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_moe_topk_probe — device-side MoE top-K router parity ------
    #
    # Wires the (already-committed, low-level) moe_topk parity probe into the
    # build: drives moe_topk.hsaco via the raw HIP module API against the CPU
    # golden compute::moeTopKRoute across three shapes (top-8, scaled, T=1
    # decode). Verifies the Qwen3-Next MoE routing on gfx1101 (wave32).

    add_executable(hip_moe_topk_probe
        tools/hip-moe-topk-probe.cpp
        src/compute/MoeRouting.cpp
    )

    add_dependencies(hip_moe_topk_probe hip_kernels)

    target_link_libraries(hip_moe_topk_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_ffn_gate_up_q8_probe — fused shared-expert gate+up parity -
    #
    # Drives ffn_gate_up_fused_q8_0.hsaco (the always-on Qwen3-Next shared
    # expert, Q8_0) against a self-contained CPU reference that dequantises
    # the same Q8_0 bytes. Verifies the 32-lane warp reduce on gfx1101
    # (wave32) — the one place a CDNA-derived shuffle width would break.

    add_executable(hip_ffn_gate_up_q8_probe
        tools/hip-ffn-gate-up-q8-probe.cpp
    )

    add_dependencies(hip_ffn_gate_up_q8_probe hip_kernels)

    target_link_libraries(hip_ffn_gate_up_q8_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_moe_gate_up_fused_k_q4k_probe — routed-expert gate+up -----
    #
    # Exercises the new HIP GpuMatmul::moeGateUpFusedKAsync wiring (Q4_K)
    # AND the ported kernel against a self-contained CPU reference that
    # dequantises the same random Q4_K banks. Verifies the 32-lane warp
    # reduce + super-block unpack on gfx1101 (wave32).

    add_executable(hip_moe_gate_up_fused_k_q4k_probe
        tools/hip-moe-gate-up-fused-k-q4k-probe.cpp
        # GpuMatmul.cpp references compute::matmul + compute::quantType
        # (CPU fallback / quant registry) — not part of mimirmind_core_hip.
        src/compute/Matmul.cpp
        src/compute/Dequant.cpp
        src/compute/QuantTypeRegistry.cpp
        src/compute/quant/Bfloat16.cpp
        src/compute/quant/Float16.cpp
        src/compute/quant/Float32.cpp
        src/compute/quant/Q3K.cpp
        src/compute/quant/Q4K.cpp
        src/compute/quant/Q5K.cpp
        src/compute/quant/Q4_0.cpp
        src/compute/quant/Q4_1.cpp
        src/compute/quant/Q5_0.cpp
        src/compute/quant/Q5_1.cpp
        src/compute/quant/Q6K.cpp
        src/compute/quant/Q8_0.cpp
    )

    add_dependencies(hip_moe_gate_up_fused_k_q4k_probe hip_kernels)

    target_link_libraries(hip_moe_gate_up_fused_k_q4k_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_qkv_split_probe — fused-QKV output scatter ---------------
    #
    # First scatter/layout-transform kernel (no reduction, no LDS).
    # Splits a fused matmul output [M, Nq + 2*Nkv] into Q workspace +
    # K cache + V cache, K/V land at (curLen + m) * Nkv. Uses the
    # RoPE-style device-int slot for curLen. Scatter is a pure copy —
    # tolerance is 0 (bit-exact), any diff is a routing/offset bug.
    # Includes the cache-stomp check inherited from rmsnorm_qkv.

    add_executable(hip_qkv_split_probe
        tools/hip-qkv-split-probe.cpp
    )

    add_dependencies(hip_qkv_split_probe hip_kernels)

    target_link_libraries(hip_qkv_split_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_qkv_split_fp16_probe — fp16-KV variant of qkv_split ------
    #
    # Same scatter but K/V destinations are fp16 (__float2half on the
    # store). Q workspace stays fp32. Bit-exact against a CPU-computed
    # __float2half of the corresponding fused slice — both sides use
    # round-to-nearest-even.

    add_executable(hip_qkv_split_fp16_probe
        tools/hip-qkv-split-fp16-probe.cpp
    )

    add_dependencies(hip_qkv_split_fp16_probe hip_kernels)

    target_link_libraries(hip_qkv_split_fp16_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_rmsnorm_qkv_fp16_probe — fp16-KV variant of fused qkv ----
    #
    # Q branch: fp32 identical to rmsnorm_qkv. K/V branches promote
    # fp16 cache reads to fp32, compute the reduction and scale in fp32,
    # then round-trip results back to fp16. Combined-tolerance 1e-4/1e-4
    # for Q, 1e-3/1e-3 for K/V (fp16 store granularity + fp32 drift).
    # Cache-stomp check on the fp16 pre-curLen region.

    add_executable(hip_rmsnorm_qkv_fp16_probe
        tools/hip-rmsnorm-qkv-fp16-probe.cpp
    )

    add_dependencies(hip_rmsnorm_qkv_fp16_probe hip_kernels)

    target_link_libraries(hip_rmsnorm_qkv_fp16_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_attention_flash_partial_probe — FlashAttention K-tile ---
    #
    # First non-trivial reduction+softmax+GEMV composite kernel in the
    # port. 2D grid (nHeads, nKTiles), wgSize=16 (half-wave on gfx1101).
    # Warp16 butterfly reduction replaces the L0 sub_group_reduce_max
    # / _add. Two-case probe: full-attention (both tiles valid) + SWA
    # (tile 0 hits the -INFINITY neutral-emission path). Bit-exact
    # match required on the neutral slots; combined-tolerance 1e-4/1e-4
    # on the numeric slots.

    add_executable(hip_attention_flash_partial_probe
        tools/hip-attention-flash-partial-probe.cpp
    )

    add_dependencies(hip_attention_flash_partial_probe hip_kernels)

    target_link_libraries(hip_attention_flash_partial_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_attention_flash_merge_probe — FlashAttention merge ------
    #
    # Companion to the partial probe. Feeds a CPU-computed partial
    # tensor into the merge kernel, compares against a MONOLITHIC
    # (no-tiling) attention fp64 reference. Validates the online-
    # softmax identity round-trip. Two-case: A full-attention,
    # B SWA=32 (tile 0 neutral — merge must handle beta=0 slots).

    add_executable(hip_attention_flash_merge_probe
        tools/hip-attention-flash-merge-probe.cpp
    )

    add_dependencies(hip_attention_flash_merge_probe hip_kernels)

    target_link_libraries(hip_attention_flash_merge_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_attention_flash_partial_fp16_probe — fp16-KV partial ----
    #
    # fp16-KV variant of the flash partial kernel. K/V are __half; the
    # kernel promotes via __half2float per load. Output partials stay
    # fp32 so the merge kernel is reused unchanged. Same two-case probe
    # pattern as the f32 variant (full-attention + SWA-with-neutral-
    # emission).

    add_executable(hip_attention_flash_partial_fp16_probe
        tools/hip-attention-flash-partial-fp16-probe.cpp
    )

    add_dependencies(hip_attention_flash_partial_fp16_probe hip_kernels)

    target_link_libraries(hip_attention_flash_partial_fp16_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_attention_probe — untiled M5f.3 variant (a) --------------
    #
    # Non-flash attention kernel. 2D grid (nHeads, T_q), 64 KiB static
    # LDS for scores[MAX_TK=16384]. Two-case probe (full-causal + SWA)
    # exercises the causal-offset math across multiple query positions.

    add_executable(hip_attention_probe
        tools/hip-attention-probe.cpp
    )

    add_dependencies(hip_attention_probe hip_kernels)

    target_link_libraries(hip_attention_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_attention_fp16_probe — fp16-KV untiled attention --------
    #
    # Same as hip_attention_probe but with fp16-typed K and V, promoted
    # via __half2float per load. Q and OUT stay fp32.

    add_executable(hip_attention_fp16_probe
        tools/hip-attention-fp16-probe.cpp
    )

    add_dependencies(hip_attention_fp16_probe hip_kernels)

    target_link_libraries(hip_attention_fp16_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_kv_quant_commit_q8_0_probe — fp32 → Q8_0 KV writer -----
    #
    # First write-side quantization kernel. Byte-exact vs a CPU Q8_0
    # quantiser that follows the same absmax + __float2half + roundf-
    # to-int8 recipe. Runs at wgSize=32 (full wave on gfx1101) — no
    # width scoping. Includes cache-stomp check on pre-curLen bytes.

    add_executable(hip_kv_quant_commit_q8_0_probe
        tools/hip-kv-quant-commit-q8-0-probe.cpp
    )

    add_dependencies(hip_kv_quant_commit_q8_0_probe hip_kernels)

    target_link_libraries(hip_kv_quant_commit_q8_0_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_attention_q8_0_probe — Q8_0-KV untiled attention -------
    #
    # Same as hip_attention_probe but K/V are ggml-style Q8_0 blocks
    # (2 B fp16 scale + 32 B int8 quants). CPU reference dequantises
    # the exact same bytes the kernel does.

    add_executable(hip_attention_q8_0_probe
        tools/hip-attention-q8-0-probe.cpp
    )

    add_dependencies(hip_attention_q8_0_probe hip_kernels)

    target_link_libraries(hip_attention_q8_0_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_attention_flash_partial_q8_0_probe — Q8_0 flash-partial -
    #
    # Q8_0-KV variant of the flash partial kernel. Partials stay fp32
    # so the merge kernel is reused unchanged for the Q8_0 KV path.

    add_executable(hip_attention_flash_partial_q8_0_probe
        tools/hip-attention-flash-partial-q8-0-probe.cpp
    )

    add_dependencies(hip_attention_flash_partial_q8_0_probe hip_kernels)

    target_link_libraries(hip_attention_flash_partial_q8_0_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_attention_prefill_flash_probe — streaming prefill (f32) --
    #
    # Single-workgroup streaming online-softmax for T_q > 1. Small SLM
    # (~2.5 KiB) so occupancy is unconstrained. 2-case probe (full
    # causal + SWA) vs monolithic CPU attention.

    add_executable(hip_attention_prefill_flash_probe
        tools/hip-attention-prefill-flash-probe.cpp
    )

    add_dependencies(hip_attention_prefill_flash_probe hip_kernels)

    target_link_libraries(hip_attention_prefill_flash_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_attention_prefill_flash_fp16_probe — fp16-KV prefill ----

    add_executable(hip_attention_prefill_flash_fp16_probe
        tools/hip-attention-prefill-flash-fp16-probe.cpp
    )

    add_dependencies(hip_attention_prefill_flash_fp16_probe hip_kernels)

    target_link_libraries(hip_attention_prefill_flash_fp16_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_attention_prefill_flash_q8_0_probe — Q8_0-KV prefill ----

    add_executable(hip_attention_prefill_flash_q8_0_probe
        tools/hip-attention-prefill-flash-q8-0-probe.cpp
    )

    add_dependencies(hip_attention_prefill_flash_q8_0_probe hip_kernels)

    target_link_libraries(hip_attention_prefill_flash_q8_0_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_attention_prefill_flash_q8_0_gqa_probe — GQA-packed ----
    #
    # Colfax-style query-head packing over KV-groups. Grid changes to
    # (nKvHeads, T_q, 1); output layout unchanged. Per-Q-head state
    # arrays with #pragma unroll bounded by N_Q_PER_KV_MAX. K/V blocks
    # loaded once per tile step, reused across every Q-head in the
    # group — GQA-ratio KV-bandwidth reduction.

    add_executable(hip_attention_prefill_flash_q8_0_gqa_probe
        tools/hip-attention-prefill-flash-q8-0-gqa-probe.cpp
    )

    add_dependencies(hip_attention_prefill_flash_q8_0_gqa_probe hip_kernels)

    target_link_libraries(hip_attention_prefill_flash_q8_0_gqa_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_matmul_q8_gemm_probe — M-way GEMM with Q8_0 weights -----
    #
    # M-way generalisation of matmul_q8_0_vec. First multi-sub-group
    # kernel in the port: WgSize=64 with 4 explicit 16-lane sub-groups
    # via tid/16 and tid%16, warp16_reduce_sum over `__shfl_xor(v, off,
    # width=16)`. SLM 32 KiB (X-tile 1024 × M_TILE 8).

    add_executable(hip_matmul_q8_gemm_probe
        tools/hip-matmul-q8-gemm-probe.cpp
    )

    add_dependencies(hip_matmul_q8_gemm_probe hip_kernels)

    target_link_libraries(hip_matmul_q8_gemm_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_matmul_q8_gemm_v2_probe — 4× smaller SLM revision ------
    #
    # Identical semantics, X-tile shrunk from 1024 → 256 (SLM 32 → 8
    # KiB). Same parity check with different load-pattern; useful for
    # bench-comparison.

    add_executable(hip_matmul_q8_gemm_v2_probe
        tools/hip-matmul-q8-gemm-v2-probe.cpp
    )

    add_dependencies(hip_matmul_q8_gemm_v2_probe hip_kernels)

    target_link_libraries(hip_matmul_q8_gemm_v2_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_matmul_q8_vec_reorder_probe — layout-transformed matvec -
    #
    # Reorder splits each row into scales-first + quants-later. Total
    # row size unchanged (nBlocks * 34 B). The probe validates that the
    # reorder is correctness-neutral: same math, different load layout.

    add_executable(hip_matmul_q8_vec_reorder_probe
        tools/hip-matmul-q8-vec-reorder-probe.cpp
    )

    add_dependencies(hip_matmul_q8_vec_reorder_probe hip_kernels)

    target_link_libraries(hip_matmul_q8_vec_reorder_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_matmul_q8_vec_dp4a_probe — DP4A matvec, first intrinsic -
    #
    # FIRST use of a HIP compiler intrinsic in the port:
    # __builtin_amdgcn_sdot4(a, b, c, false) mapped to gfx1101 v_dot4.
    # Pre-quantised int8 X + Q8_0 W, one int32 dot per 4-element chunk,
    # single fp32 multiply per block for d × xScale.

    add_executable(hip_matmul_q8_vec_dp4a_probe
        tools/hip-matmul-q8-vec-dp4a-probe.cpp
    )

    add_dependencies(hip_matmul_q8_vec_dp4a_probe hip_kernels)

    target_link_libraries(hip_matmul_q8_vec_dp4a_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_moe_down_fused_k_q8_0_probe — MoE down-projection ------
    #
    # Fused over k active experts. First read-modify-write kernel in
    # the port — accum starts seeded and gets summed into. Probe pre-
    # seeds accum with random content and verifies GPU output equals
    # seed + computed_delta.

    add_executable(hip_moe_down_fused_k_q8_0_probe
        tools/hip-moe-down-fused-k-q8-0-probe.cpp
    )

    add_dependencies(hip_moe_down_fused_k_q8_0_probe hip_kernels)

    target_link_libraries(hip_moe_down_fused_k_q8_0_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_matmul_q3k_probe — Q3_K vec parity check -----------------
    #
    # Q3_K super-block (110 B / 256 elements) — 32 B hmask + 64 B qs +
    # 12 B packed scales + fp16 d. Extra bit-parity signal here covers
    # the kmask1/kmask2 scales-unpack trick in addition to the standard
    # dequant + FMA path. Unblocks Gemma 4 26B-A4B on the HIP path for
    # the 16 GB gfx1101 testbed where only Q3_K_* quants fit into VRAM.

    add_executable(hip_matmul_q3k_probe
        tools/hip-matmul-q3k-probe.cpp
    )

    add_dependencies(hip_matmul_q3k_probe hip_kernels)

    target_link_libraries(hip_matmul_q3k_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_moe_down_fused_k_q6k_probe — Q6_K MoE-down parity --------
    #
    # Same shape as the Q8_0 sibling but on Q6_K super-blocks (210 B,
    # 256 elements). Kahan compensation in the kernel keeps FP32 error
    # inside abs/rel 1e-3 despite the ×40 magnitude of Q6_K terms vs
    # Q8_0. Unblocks Gemma 4 26B-A4B MoE-down on the HIP path.

    add_executable(hip_moe_down_fused_k_q6k_probe
        tools/hip-moe-down-fused-k-q6k-probe.cpp
    )

    add_dependencies(hip_moe_down_fused_k_q6k_probe hip_kernels)

    target_link_libraries(hip_moe_down_fused_k_q6k_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_gelu_mul_probe — GELU-tanh SwiGLU parity check -----------
    #
    # Same shape as silu_mul, GELU-tanh activation instead of SiLU.
    # Used by Gemma 3 / Gemma 4 FFN paths (LLM_FFN_GELU parallel form).
    # Combined-tolerance; tanh drift keeps rel-tol at 1e-5 vs 1e-6 for
    # the plain SiLU probe.

    add_executable(hip_gelu_mul_probe
        tools/hip-gelu-mul-probe.cpp
    )

    add_dependencies(hip_gelu_mul_probe hip_kernels)

    target_link_libraries(hip_gelu_mul_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_scaled_add_residual_probe — MoE fused-accumulate check ---
    #
    # Trivial 1D fmaf: dst[i] += scale * src[i]. Replaces the L0 kernel
    # of the same name; used by the Gemma 4 MoE per-expert loop to
    # collapse mulScalar + addResidual into one launch per expert.
    # Tight combined-tolerance (scale ~ 0.2, both operands in [-1, 1]).

    add_executable(hip_scaled_add_residual_probe
        tools/hip-scaled-add-residual-probe.cpp
    )

    add_dependencies(hip_scaled_add_residual_probe hip_kernels)

    target_link_libraries(hip_scaled_add_residual_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_x_quant_i8_probe — per-row int8 quant parity check --------
    #
    # Same shape as rmsnorm: one WG per row, tree reduction over amax,
    # per-thread strided quantise pass. Feeds the DP4A Q8_0 matvec path.
    # Byte-exact quant compare (0 slack) — `roundf` matches ggml's
    # quantize_row_q8_0_ref. Row M-1 is all-zeros to exercise the amax=0
    # sentinel that stores scale=0 + all-zero quants.

    add_executable(hip_x_quant_i8_probe
        tools/hip-x-quant-i8-probe.cpp
    )

    add_dependencies(hip_x_quant_i8_probe hip_kernels)

    target_link_libraries(hip_x_quant_i8_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_add_rmsnorm_probe — fused residual + RMSNorm parity check
    #
    # Same reduction shape as rmsnorm. Verifies both outputs the fused
    # kernel writes: the in-place-updated `x` (post-add) and the
    # normalised `y`. Two separate combined-tolerance envelopes since
    # the `x` update is a plain sum (tight) while `y` rides the RMS
    # reduction + rsqrt (looser, like base rmsnorm).

    add_executable(hip_add_rmsnorm_probe
        tools/hip-add-rmsnorm-probe.cpp
    )

    add_dependencies(hip_add_rmsnorm_probe hip_kernels)

    target_link_libraries(hip_add_rmsnorm_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_rope_fp16_probe — fp16-KV RoPE parity check --------------
    #
    # Kernel body promotes each fp16 pair to fp32 registers, rotates,
    # demotes back on store. Reference does the same fp16 round-trip
    # so drift is entirely from sin/cos + multiply-subtract + the two
    # fp16 stores. Tolerance widened (5e-4 abs / 5e-3 rel) vs the fp32
    # rope probe to cover ~2^-11 fp16 quantisation.

    add_executable(hip_rope_fp16_probe
        tools/hip-rope-fp16-probe.cpp
    )

    add_dependencies(hip_rope_fp16_probe hip_kernels)

    target_link_libraries(hip_rope_fp16_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_rope_ff_probe — freq-factors RoPE parity check -----------
    #
    # Adds a [halfDim] `freq_factors` buffer that divides the per-pair
    # theta. Same numerics envelope as the base rope probe since the
    # only change is one extra multiply on the frequency computation.

    add_executable(hip_rope_ff_probe
        tools/hip-rope-ff-probe.cpp
    )

    add_dependencies(hip_rope_ff_probe hip_kernels)

    target_link_libraries(hip_rope_ff_probe PRIVATE
        mimirmind_core_hip
    )

    # ---- hip_tests — CI-visible aggregator over hip_*_probe ------------
    #
    # Wraps each parity probe as a TestFramework TEST() case that fork-
    # execs the probe binary and surfaces exit code + captured stdout on
    # failure. Turns N independent binaries into ONE ctest-visible target
    # with N sub-cases — matches the shape of `gpu_tests` on the L0 side.
    #
    # Coverage is intentionally narrower than the full probe list (~40
    # binaries): one representative per kernel family. Adding more is
    # cheap — one TEST() line per probe.
    #
    # A future revision will migrate the parity math into the TEST()
    # bodies directly and drop the subprocess layer. That's a ~2-3 week
    # refactor per the plan and out of scope here — see Synaipse
    # `todos/hip-tests-inline-migration.md`.

    add_executable(hip_tests
        tests/hip_tests.cpp
    )

    target_include_directories(hip_tests PRIVATE tests)
    target_link_libraries(hip_tests PRIVATE mimirmind_core_common)

    # hip_tests spawns the individual probe binaries; ensure they're
    # built before the test target so a fresh `cmake --build ... --target hip_tests`
    # gets a complete environment. Each probe already depends on hip_kernels.
    add_dependencies(hip_tests
        hip_rmsnorm_probe
        hip_rmsnorm_gemma_probe
        hip_add_residual_probe
        hip_silu_mul_probe
        hip_gelu_mul_probe
        hip_rope_probe
        hip_mrope_probe
        hip_qkv_split_probe
        hip_matmul_q8_probe
        hip_matmul_q8_gemm_probe
        hip_matmul_q3k_probe
        hip_moe_down_fused_k_q8_0_probe
        hip_moe_down_fused_k_q6k_probe
        hip_moe_topk_probe
        hip_ffn_gate_up_q8_probe
        hip_moe_gate_up_fused_k_q4k_probe
        hip_deltanet_probe
        hip_attention_probe
        hip_attention_prefill_flash_probe
    )
endif()

# ---- backend_probe — neutral backend enumeration diagnostic ---------------
#
# Prints one line per BackendKind mimirmind knows about, whether it was
# compiled in, whether a device is visible at runtime, and a short detail
# string. Always built (needs no backend sources beyond the common
# BackendRegistry itself) — but only sees `available=yes` for backends
# that were also compiled in. When both L0 and HIP are on it links to
# both concrete backend libs so their `probeBackend()` symbols resolve.

add_executable(backend_probe
    tools/backend-probe.cpp
)

target_link_libraries(backend_probe PRIVATE
    mimirmind_core_common
)

if(TARGET mimirmind_core_l0)
    target_link_libraries(backend_probe PRIVATE mimirmind_core_l0)
endif()

if(TARGET mimirmind_core_hip)
    target_link_libraries(backend_probe PRIVATE mimirmind_core_hip)
endif()

if(TARGET mimirmind_core_cuda)
    target_link_libraries(backend_probe PRIVATE mimirmind_core_cuda)
endif()

# ---- backend_select_probe — runtime backend-selection demo --------------
#
# End-to-end: reads MIMIRMIND_BACKEND (falling back to LevelZero),
# resolves via BackendRegistry::resolveKind(), constructs the concrete
# ComputeContext via BackendRegistry::createContext(), and prints the
# device info + feature flags observed through the neutral interface.
#
# Same link surface as backend_probe — links both concrete backend libs
# when they're compiled in so createContext() can reach the free-fn
# factories via the file-scope forward decls in BackendRegistry.cpp.

add_executable(backend_select_probe
    tools/backend-select-probe.cpp
)

target_link_libraries(backend_select_probe PRIVATE
    mimirmind_core_common
)

if(TARGET mimirmind_core_l0)
    target_link_libraries(backend_select_probe PRIVATE mimirmind_core_l0)
endif()

if(TARGET mimirmind_core_hip)
    target_link_libraries(backend_select_probe PRIVATE mimirmind_core_hip)
endif()

if(TARGET mimirmind_core_cuda)
    target_link_libraries(backend_select_probe PRIVATE mimirmind_core_cuda)
endif()

# ---- mimirmind_probe — offline probe-driven config generation (M-Probe.1) --
#
# Increment 1: HW-fingerprint + config-artefact contract. Constructs the
# active ComputeContext (same link surface as backend_select_probe), reads
# the neutral device info + feature flags, and emits
# configs/hw/{fingerprint}/probe-result.json. The sweep / correctness-gate /
# margin logic (M-Probe.1.B-F) land in later increments.

add_executable(mimirmind_probe
    tools/mimirmind-probe.cpp
)

target_link_libraries(mimirmind_probe PRIVATE
    mimirmind_core_common   # PUBLIC-exposes third_party/ (vendored nlohmann/json)
)

if(TARGET mimirmind_core_l0)
    # The op-sweep (--sweep) drives the concrete L0 compute layer, which this
    # repo compiles per-consumer (same pattern as prefill_bench) rather than
    # bundling in a shared lib. Pull in the compute sources it needs + SPV.
    target_sources(mimirmind_probe PRIVATE
        src/compute/Activations.cpp
        src/compute/Attention.cpp
        src/compute/Dequant.cpp
        src/compute/Embedding.cpp
        src/compute/cpu/GpuMatmul.cpp
        src/compute/cpu/GpuOps.cpp
        src/compute/l0/GpuMatmul.cpp
        src/compute/l0/GpuOps.cpp
        src/compute/l0/L0GpuOpsSelfTest.cpp
        src/compute/l0/MoeTopKRouteDevice.cpp
        src/compute/l0/MoeGateUpFusedKDevice.cpp
        src/compute/Matmul.cpp
        src/compute/MoeRouting.cpp
        src/compute/Norm.cpp
        src/compute/QuantTypeRegistry.cpp
        src/compute/GatedDeltaNet.cpp
        src/compute/Rope.cpp
        src/compute/Sampling.cpp
        src/compute/Softmax.cpp
        src/compute/quant/Bfloat16.cpp
        src/compute/quant/Float16.cpp
        src/compute/quant/Float32.cpp
        src/compute/quant/Q3K.cpp
        src/compute/quant/Q4K.cpp
        src/compute/quant/Q5K.cpp
        src/compute/quant/Q4_0.cpp
        src/compute/quant/Q4_1.cpp
        src/compute/quant/Q5_0.cpp
        src/compute/quant/Q5_1.cpp
        src/compute/quant/Q6K.cpp
        src/compute/quant/Q8_0.cpp
    )
    add_dependencies(mimirmind_probe spv_kernels)
    target_link_libraries(mimirmind_probe PRIVATE mimirmind_core_l0)
    # Enables the L0 op-sweep (--sweep) in tools/mimirmind-probe.cpp.
    target_compile_definitions(mimirmind_probe PRIVATE MIMIRMIND_PROBE_HAS_L0=1)
endif()

if(TARGET mimirmind_core_hip)
    target_link_libraries(mimirmind_probe PRIVATE mimirmind_core_hip)
endif()

if(TARGET mimirmind_core_cuda)
    target_link_libraries(mimirmind_probe PRIVATE mimirmind_core_cuda)
endif()

# ---- install rules --------------------------------------------------------
#
# Consolidated install layout so `cmake --install build` (or `make install`)
# produces a self-contained deployment tree:
#
#   ${CMAKE_INSTALL_PREFIX}/bin/mimirmind
#   ${CMAKE_INSTALL_PREFIX}/share/mimirmind/{spv,hsaco,ptx}/*
#
# Runtime lookup for kernel code-objects:
#   - L0 SpvDir default is `runtime.spvDir` in config.json, falling back
#     to `/usr/local/share/mimirmind/spv` when unset (see GpuModule
#     fallback path).
#   - HIP hsaco lookup falls back to
#     `/usr/local/share/mimirmind/hsaco` when MIMIRMIND_HSACO_DIR
#     env-var is unset (see the "cannot find rmsnorm.hsaco — set
#     MIMIRMIND_HSACO_DIR or install to /usr/local/share/mimirmind/hsaco"
#     error we caught on radeon-testbed).
#   - CUDA PTX mirrors the pattern under `share/mimirmind/ptx`.
#
# Default `CMAKE_INSTALL_PREFIX` on Linux is `/usr/local`, so a plain
# `cmake --install build` lands everything at the well-known fallback
# paths and mimirmind runs without any MIMIRMIND_*_DIR env-vars.
# Override with `cmake --install build --prefix /opt/mimirmind` for a
# non-standard tree.

include(GNUInstallDirs)

# Binary
install(TARGETS mimirmind
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    COMPONENT runtime)

# INSTALL_RPATH — make the installed binaries self-sufficient without
# LD_LIBRARY_PATH gymnastics. Backend SDK libs (ROCm libamdhip64,
# CUDA libcudart, Intel libze_loader) tend to live in non-standard
# paths that aren't in the system's ldconfig cache on minimal ROCm/
# CUDA/L0 installs. CMake strips build-tree RPATH on install by
# default; we re-add the SDK lib dir explicitly so `/usr/local/bin/
# mimirmind` runs standalone.
#
# find_package(...) has already populated the concrete lib dir at
# ${HIP_PATH}/lib / equivalent by this point. Build a semicolon-
# separated list of all backend lib dirs so multi-backend builds
# (e.g. HIP + L0) stack their rpaths without depending on APPEND
# semantics of set_property (which was observed to no-op on some
# CMake versions when the property was previously unset).
set(_MIMIRMIND_INSTALL_RPATH "")
if(MIMIRMIND_ENABLE_HIP)
    list(APPEND _MIMIRMIND_INSTALL_RPATH "${HIP_PATH}/lib")
endif()
if(MIMIRMIND_ENABLE_CUDA)
    # CUDA runtime typically lives at /usr/local/cuda/lib64 (or the
    # active `cuda` symlink) on driver-managed installs.
    list(APPEND _MIMIRMIND_INSTALL_RPATH "/usr/local/cuda/lib64")
endif()
if(_MIMIRMIND_INSTALL_RPATH)
    set_target_properties(mimirmind PROPERTIES
        INSTALL_RPATH "${_MIMIRMIND_INSTALL_RPATH}"
        INSTALL_RPATH_USE_LINK_PATH TRUE)
endif()

# Munin persistent-memory daemon, when compiled in (L0-only today).
if(TARGET munin)
    install(TARGETS munin
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        COMPONENT runtime)
endif()

# L0 SPV kernels — the spv_kernels target owns the compiled .spv files
# in ${SPV_OUTPUT_DIR}. Install as a directory to preserve any future
# subdirectory structure without needing to re-list.
if(MIMIRMIND_ENABLE_L0)
    install(DIRECTORY ${SPV_OUTPUT_DIR}/
        DESTINATION ${CMAKE_INSTALL_DATADIR}/mimirmind/spv
        COMPONENT runtime
        FILES_MATCHING PATTERN "*.spv")
endif()

# HIP hsaco kernels — same shape as SPV.
if(MIMIRMIND_ENABLE_HIP)
    install(DIRECTORY ${HSACO_OUTPUT_DIR}/
        DESTINATION ${CMAKE_INSTALL_DATADIR}/mimirmind/hsaco
        COMPONENT runtime
        FILES_MATCHING PATTERN "*.hsaco")
endif()

# CUDA PTX kernels — Bragi-side, loaded by CudaModule::loadPtx.
if(MIMIRMIND_ENABLE_CUDA)
    install(DIRECTORY ${PTX_OUTPUT_DIR}/
        DESTINATION ${CMAKE_INSTALL_DATADIR}/mimirmind/ptx
        COMPONENT runtime
        FILES_MATCHING PATTERN "*.ptx")
endif()

# Config sample — landed alongside the binary so operators have a
# copy-and-edit starting point.
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/config.example.json
    DESTINATION ${CMAKE_INSTALL_DATADIR}/mimirmind
    COMPONENT runtime)

# ---- cuda_parity_tests — M-Q3N.3/.4 CUDA GPU parity ----------------------
#
# Built only with the CUDA backend. Two families:
#   * GatedDeltaNet GPU ops vs the compute/GatedDeltaNet CPU golden (M-Q3N.3).
#   * Fused-K MoE decode kernels (M-Q3N.4c/.4d) vs the sequential per-expert
#     ComputeMatmul path -- GPU-vs-GPU, so GpuMatmul + the compute matmul /
#     dequant / quant-type closure it needs are compiled in here.
# Box-only (needs a CUDA device to run):
#   cmake --build build-cuda --target cuda_parity_tests && ./build-cuda/cuda_parity_tests
if(MIMIRMIND_ENABLE_CUDA)
    add_executable(cuda_parity_tests
        tests/cuda_parity_tests.cpp
        src/compute/cuda/GpuOps.cpp
        src/compute/cuda/CudaMoeGroupedOps.cpp
        src/compute/cuda/CudaPagedAttentionOps.cpp
        src/compute/cuda/MoeTopKRouteDevice.cpp
        src/compute/cuda/GpuMatmul.cpp
        src/compute/GatedDeltaNet.cpp
        # CPU golden reference for the IMRoPE partial-rotary parity test.
        src/compute/Rope.cpp
        # CPU golden reference for the LayerNorm (EncoderRunner) parity test.
        src/compute/Norm.cpp
        # CPU golden reference for the erf-GELU (EncoderRunner) parity test.
        src/compute/Activations.cpp
        # CPU golden reference for the non-causal encoder MHA parity test.
        src/compute/Attention.cpp
        # CPU golden reference for the encoder embeddings (pos+type) parity test.
        src/compute/Embedding.cpp
        # GpuMatmul closure: CPU-fallback matmul + dequant + quant-type registry.
        src/compute/Matmul.cpp
        src/compute/Dequant.cpp
        src/compute/QuantTypeRegistry.cpp
        src/compute/quant/Bfloat16.cpp
        src/compute/quant/Float16.cpp
        src/compute/quant/Float32.cpp
        src/compute/quant/Q3K.cpp
        src/compute/quant/Q4K.cpp
        src/compute/quant/Q5K.cpp
        src/compute/quant/Q4_0.cpp
        src/compute/quant/Q4_1.cpp
        src/compute/quant/Q5_0.cpp
        src/compute/quant/Q5_1.cpp
        src/compute/quant/Q6K.cpp
        src/compute/quant/Q8_0.cpp
    )
    add_dependencies(cuda_parity_tests cuda_kernels)
    target_include_directories(cuda_parity_tests PRIVATE tests)
    target_link_libraries(cuda_parity_tests PRIVATE mimirmind_core_cuda)
endif()

# ---- laya_parity — native ModernBERT (Laya) backbone parity harness (8.27.2) -
#
# Runs LayaEncoderModel/LayaEncoderRunner on fixed token ids and prints the
# mean-pooled embedding, to diff against the upstream python ModernBERT ref.
# Box-only (CUDA device). LayaEncoderModel/Runner come from mimirmind_core_cuda;
# the explicit compute sources mirror cuda_parity_tests' link closure.
#   docker run --rm --gpus all -v /opt/mimirmind:/src -w /src mimirmind:builder-cuda \
#     bash -lc "cmake --build build-cudnn -j16 --target laya_parity"
#   ./build-cudnn/laya_parity <model_dir> [ids_file]
if(MIMIRMIND_ENABLE_CUDA)
    add_executable(laya_parity
        tools/laya_parity.cpp
        src/compute/cuda/GpuOps.cpp
        src/compute/cuda/CudaMoeGroupedOps.cpp
        src/compute/cuda/CudaPagedAttentionOps.cpp
        src/compute/cuda/MoeTopKRouteDevice.cpp
        src/compute/cuda/GpuMatmul.cpp
        src/compute/GatedDeltaNet.cpp
        src/compute/Rope.cpp
        src/compute/Norm.cpp
        src/compute/Activations.cpp
        src/compute/Attention.cpp
        src/compute/Embedding.cpp
        src/compute/Matmul.cpp
        src/compute/Dequant.cpp
        src/compute/QuantTypeRegistry.cpp
        src/compute/quant/Bfloat16.cpp
        src/compute/quant/Float16.cpp
        src/compute/quant/Float32.cpp
        src/compute/quant/Q3K.cpp
        src/compute/quant/Q4K.cpp
        src/compute/quant/Q5K.cpp
        src/compute/quant/Q4_0.cpp
        src/compute/quant/Q4_1.cpp
        src/compute/quant/Q5_0.cpp
        src/compute/quant/Q5_1.cpp
        src/compute/quant/Q6K.cpp
        src/compute/quant/Q8_0.cpp
    )
    add_dependencies(laya_parity cuda_kernels)
    target_link_libraries(laya_parity PRIVATE mimirmind_core_cuda)
endif()

# ---- laya_decide_parity — Laya decision-head parity harness (8.27.3) --------
if(MIMIRMIND_ENABLE_CUDA)
    add_executable(laya_decide_parity
        tools/laya_decide_parity.cpp
        src/compute/cuda/GpuOps.cpp
        src/compute/cuda/CudaMoeGroupedOps.cpp
        src/compute/cuda/CudaPagedAttentionOps.cpp
        src/compute/cuda/MoeTopKRouteDevice.cpp
        src/compute/cuda/GpuMatmul.cpp
        src/compute/GatedDeltaNet.cpp
        src/compute/Rope.cpp
        src/compute/Norm.cpp
        src/compute/Activations.cpp
        src/compute/Attention.cpp
        src/compute/Embedding.cpp
        src/compute/Matmul.cpp
        src/compute/Dequant.cpp
        src/compute/QuantTypeRegistry.cpp
        src/compute/quant/Bfloat16.cpp
        src/compute/quant/Float16.cpp
        src/compute/quant/Float32.cpp
        src/compute/quant/Q3K.cpp
        src/compute/quant/Q4K.cpp
        src/compute/quant/Q5K.cpp
        src/compute/quant/Q4_0.cpp
        src/compute/quant/Q4_1.cpp
        src/compute/quant/Q5_0.cpp
        src/compute/quant/Q5_1.cpp
        src/compute/quant/Q6K.cpp
        src/compute/quant/Q8_0.cpp
    )
    add_dependencies(laya_decide_parity cuda_kernels)
    target_link_libraries(laya_decide_parity PRIVATE mimirmind_core_cuda)
endif()

# ---- laya_tok_parity — native LayaTokenizer parity harness (8.27.4) ---------
# Pure CPU (no CUDA used); links mimirmind_core_cuda only for LayaTokenizer +
# nlohmann/include resolution.
if(MIMIRMIND_ENABLE_CUDA)
    add_executable(laya_tok_parity tools/laya_tok_parity.cpp)
    target_link_libraries(laya_tok_parity PRIVATE mimirmind_core_cuda)
endif()

# ---- kolibri_tok_parity — native Tokenizer parity harness (I-2 / 5.34.3) ----
# Pure CPU; encodes a DE+EN corpus with the native byte-level BPE for id-parity
# vs the HF tokenizers oracle + a decode round-trip check.
if(MIMIRMIND_ENABLE_CUDA)
    # model::Tokenizer is compiled per-executable (not in a lib), so pull its TU
    # directly; mimirmind_core_cuda covers its helper/json symbols.
    add_executable(kolibri_tok_parity tools/kolibri_tok_parity.cpp src/model/Tokenizer.cpp)
    target_link_libraries(kolibri_tok_parity PRIVATE mimirmind_core_cuda)
endif()

# ---- laya_systemone_parity — end-to-end Laya decision parity (8.27.4) --------
if(MIMIRMIND_ENABLE_CUDA)
    add_executable(laya_systemone_parity
        tools/laya_systemone_parity.cpp
        src/compute/cuda/GpuOps.cpp
        src/compute/cuda/CudaMoeGroupedOps.cpp
        src/compute/cuda/CudaPagedAttentionOps.cpp
        src/compute/cuda/MoeTopKRouteDevice.cpp
        src/compute/cuda/GpuMatmul.cpp
        src/compute/GatedDeltaNet.cpp
        src/compute/Rope.cpp
        src/compute/Norm.cpp
        src/compute/Activations.cpp
        src/compute/Attention.cpp
        src/compute/Embedding.cpp
        src/compute/Matmul.cpp
        src/compute/Dequant.cpp
        src/compute/QuantTypeRegistry.cpp
        src/compute/quant/Bfloat16.cpp
        src/compute/quant/Float16.cpp
        src/compute/quant/Float32.cpp
        src/compute/quant/Q3K.cpp
        src/compute/quant/Q4K.cpp
        src/compute/quant/Q5K.cpp
        src/compute/quant/Q4_0.cpp
        src/compute/quant/Q4_1.cpp
        src/compute/quant/Q5_0.cpp
        src/compute/quant/Q5_1.cpp
        src/compute/quant/Q6K.cpp
        src/compute/quant/Q8_0.cpp
    )
    add_dependencies(laya_systemone_parity cuda_kernels)
    target_link_libraries(laya_systemone_parity PRIVATE mimirmind_core_cuda)
endif()

# ---- cudnn_sdpa_parity — cuDNN 9 SDPA (D256 GQA causal prefill) parity/latency
# Standalone gate: proves our build links cuDNN on aarch64 + the frontend headers
# compile + the kernel finalizes/runs/is-correct on sm_121. No engine deps.
#   cmake --build build-cuda --target cudnn_sdpa_parity && ./build-cuda/cudnn_sdpa_parity [seqlen]
if(MIMIRMIND_ENABLE_CUDA AND MIMIRMIND_ENABLE_CUDNN)
    if(NOT MIMIRMIND_CUDNN_ROOT OR NOT MIMIRMIND_CUDNN_FE_ROOT)
        message(FATAL_ERROR
            "MIMIRMIND_ENABLE_CUDNN=ON needs -DMIMIRMIND_CUDNN_ROOT=<cudnn dir (include/,lib/)> "
            "and -DMIMIRMIND_CUDNN_FE_ROOT=<dir with cudnn_frontend.h>.")
    endif()

    # ---- mimirmind_cudnn_sdpa — the CudnnSdpaPrefill wrapper as a linkable lib.
    # Isolates the heavy cudnn-frontend headers into one TU (like the CUTLASS MoE
    # lib). Exposes MIMIRMIND_HAVE_CUDNN_SDPA + the clean .hpp to the mimirmind
    # binary so GpuOps can call it behind the macro.
    add_library(mimirmind_cudnn_sdpa STATIC src/compute/cuda/CudnnSdpaPrefill.cu)
    target_include_directories(mimirmind_cudnn_sdpa PRIVATE
        src "${MIMIRMIND_CUDNN_ROOT}/include" "${MIMIRMIND_CUDNN_FE_ROOT}")
    target_link_directories(mimirmind_cudnn_sdpa PUBLIC "${MIMIRMIND_CUDNN_ROOT}/lib")
    target_link_libraries(mimirmind_cudnn_sdpa PUBLIC
        -l:libcudnn.so.9 CUDA::cudart CUDA::nvrtc)
    set_target_properties(mimirmind_cudnn_sdpa PROPERTIES
        CUDA_ARCHITECTURES OFF CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
        POSITION_INDEPENDENT_CODE ON)
    # Wire into the serving binary: link + feature macro so GpuOps compiles the
    # cuDNN prefill-attn path. Opt-in at runtime via MIMIRMIND_ATTN_CUDNN=1.
    if(TARGET mimirmind)
        target_link_libraries(mimirmind_engine PUBLIC mimirmind_cudnn_sdpa)
        target_compile_definitions(mimirmind_engine PUBLIC MIMIRMIND_HAVE_CUDNN_SDPA=1)
        # Bake the cuDNN lib dir into the binary's RPATH so it resolves
        # libcudnn.so.9 without a runtime LD_LIBRARY_PATH (the wheel ships no
        # system-path .so). The binary runs in-place from the build tree, so
        # BUILD_RPATH is what applies. ${MIMIRMIND_CUDNN_ROOT}/lib is the same
        # path the container mounts at runtime (/src/... == /opt/mimirmind/...).
        set_property(TARGET mimirmind APPEND PROPERTY
            BUILD_RPATH "${MIMIRMIND_CUDNN_ROOT}/lib")
        if(TARGET hugin)
            set_property(TARGET hugin APPEND PROPERTY
                BUILD_RPATH "${MIMIRMIND_CUDNN_ROOT}/lib")
        endif()
    endif()

    add_executable(cudnn_sdpa_parity tests/cudnn_sdpa_parity.cu)
    target_include_directories(cudnn_sdpa_parity PRIVATE
        "${MIMIRMIND_CUDNN_ROOT}/include" "${MIMIRMIND_CUDNN_FE_ROOT}")
    target_link_directories(cudnn_sdpa_parity PRIVATE "${MIMIRMIND_CUDNN_ROOT}/lib")
    # libcudnn ships as libcudnn.so.9 (no bare .so symlink in the wheel) — link the
    # soname directly; -lnvrtc for the frontend's JIT path.
    target_link_libraries(cudnn_sdpa_parity PRIVATE
        -l:libcudnn.so.9 CUDA::cudart CUDA::nvrtc)
    # cudnn-frontend is C++17; pin the dialect (the CUDA target otherwise inherits
    # the project's higher default) and emit PTX (arch off, like the kernels).
    set_target_properties(cudnn_sdpa_parity PROPERTIES
        CUDA_ARCHITECTURES OFF
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON)

    # Inc 2 — the reusable CudnnSdpaPrefill wrapper (F32 in/out) vs a CPU ref.
    add_executable(cudnn_sdpa_wrapper_test
        tests/cudnn_sdpa_wrapper_test.cu
        src/compute/cuda/CudnnSdpaPrefill.cu)
    target_include_directories(cudnn_sdpa_wrapper_test PRIVATE
        src "${MIMIRMIND_CUDNN_ROOT}/include" "${MIMIRMIND_CUDNN_FE_ROOT}")
    target_link_directories(cudnn_sdpa_wrapper_test PRIVATE "${MIMIRMIND_CUDNN_ROOT}/lib")
    target_link_libraries(cudnn_sdpa_wrapper_test PRIVATE
        -l:libcudnn.so.9 CUDA::cudart CUDA::nvrtc)
    set_target_properties(cudnn_sdpa_wrapper_test PROPERTIES
        CUDA_ARCHITECTURES OFF
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON)
endif()

# ============================================================================
# CTest registration — thin wrapper over the standalone test executables.
#
# Each test above is a self-contained binary that returns non-zero on
# failure. This block makes them visible to `ctest` so CI (and humans) can
# get a single green/red summary instead of invoking every binary by hand:
#
#   cmake --build build          # build the test targets as usual
#   ctest --test-dir build --output-on-failure
#
# Registration is guarded by `if(TARGET ...)` inside mm_register_test(), so
# the backend gating above (L0 / HIP / CUDA) is respected automatically — a
# target that was never defined is simply skipped, never a hard error.
#
# Labels let a runner execute only the subset its hardware supports:
#   ctest --test-dir build -L cpu     # pure-CPU, runs on any machine
#   ctest --test-dir build -L l0      # needs an Intel Level-Zero device
#   ctest --test-dir build -L hip     # needs an AMD GPU
#   ctest --test-dir build -L cuda    # needs an NVIDIA GPU
#
# Deliberately NOT registered: prefill_bench (wall-clock benchmark),
# nvfp4_weight_parity and l0_ipc_testrig (diagnostic rigs taking required
# argv). Those are not pass/fail gates and would only produce false reds.
# ============================================================================
enable_testing()

# Register `target` with ctest under the labels passed as extra args, but
# only when the target actually exists in this configuration.
function(mm_register_test target)
    if(TARGET ${target})
        add_test(NAME ${target} COMMAND ${target})
        set_tests_properties(${target} PROPERTIES
            LABELS "${ARGN}"
            WORKING_DIRECTORY "${CMAKE_BINARY_DIR}")
    endif()
endfunction()

# Pure-CPU unit / parity tests — safe to run on any runner.
foreach(mm_cpu_test
        quant_tests
        modelopt_tests
        safetensors_tests
        nvfp4_tests
        backend_tests
        arch_tests
        ipc_tests
        compute_tests
        thermal_tests
        probe_config_tests)
    mm_register_test(${mm_cpu_test} cpu)
endforeach()
# Hugin (7.x) — CPU-only, in-process MCP tool tests and the backward core.
mm_register_test(hugin_tests       cpu hugin)
mm_register_test(hugin_train_tests cpu hugin)

# Accelerator-gated tests — need the matching device present at run time.
mm_register_test(gpu_tests         l0)
mm_register_test(munin_tests       l0)
mm_register_test(hip_tests         hip)
mm_register_test(cuda_parity_tests cuda)
