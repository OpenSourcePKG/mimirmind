// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Stefan Werfling
//
// kvwritebench — paged-KV write microbench for qwen3.6 on GB10 (5.21.25).
//
// The serving prefill profile shows attn.kvwrite at ~2.8 ms per attention layer for a
// 2048-row chunk (4 MiB of fp16), i.e. ~1.4 GB/s. This bench runs the engine kernel
// (kv_write_tokens_batched_fp16, #included verbatim) against a pool of the production
// geometry (32768 blocks x 16 tokens x 512 kv_dim, fp16 = 512 MiB per K / V pool) placed
//   device   — cudaMalloc
//   managed  — cudaMallocManaged, first touched by the GPU (what GpuOps::allocate does)
//   mgd-cpu  — cudaMallocManaged, first touched by the CPU (memset on the host)
// with all other buffers (projections, block ids, slots) in the same kind of memory.
// Block ids are contiguous (a fresh request) or random (a fragmented pool).
//
// Build: nvcc -O3 -std=c++17 -arch=sm_121a -I. tools/kvwritebench/kvwritebench.cu -o kvwritebench

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "kernels/cuda/llm/kv_write_tokens_batched.cu"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

enum class Kind { Device, Managed, ManagedCpu };

static void* alloc(Kind k, size_t bytes) {
    void* p = nullptr;
    if (k == Kind::Device) {
        CK(cudaMalloc(&p, bytes));
        CK(cudaMemset(p, 0, bytes));
    } else {
        CK(cudaMallocManaged(&p, bytes, cudaMemAttachGlobal));
        if (k == Kind::ManagedCpu) std::memset(p, 0, bytes);
        else CK(cudaMemset(p, 0, bytes));
    }
    CK(cudaDeviceSynchronize());
    return p;
}

int main(int argc, char** argv) {
    const int nRow = argc > 1 ? std::atoi(argv[1]) : 2048;
    const int iters = argc > 2 ? std::atoi(argv[2]) : 20;
    constexpr int kBlocks = 32768, kBlockSize = 16, kWidth = 512;
    const size_t poolBytes = size_t{kBlocks} * kBlockSize * kWidth * sizeof(__half);
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::printf("[kvwritebench] nRow=%d pool=%zu MiB per K/V iters=%d\n", nRow, poolBytes >> 20, iters);
    const char* names[] = {"device", "managed", "mgd-cpu"};
    for (Kind k : {Kind::Device, Kind::Managed, Kind::ManagedCpu}) {
        auto* kPool = static_cast<__half*>(alloc(k, poolBytes));
        auto* vPool = static_cast<__half*>(alloc(k, poolBytes));
        auto* kProj = static_cast<float*>(alloc(k, sizeof(float) * nRow * kWidth));
        auto* vProj = static_cast<float*>(alloc(k, sizeof(float) * nRow * kWidth));
        auto* blk = static_cast<unsigned*>(alloc(k, sizeof(unsigned) * nRow));
        auto* slot = static_cast<int*>(alloc(k, sizeof(int) * nRow));
        for (int pattern = 0; pattern < 2; ++pattern) {
            std::vector<unsigned> hb(nRow); std::vector<int> hs(nRow);
            std::vector<unsigned> perm(kBlocks); std::iota(perm.begin(), perm.end(), 0u);
            std::shuffle(perm.begin(), perm.end(), std::mt19937(7));
            for (int r = 0; r < nRow; ++r) {
                const unsigned logical = static_cast<unsigned>(r / kBlockSize) + 1000u;
                hb[r] = pattern == 0 ? logical : perm[logical];
                hs[r] = r % kBlockSize;
            }
            CK(cudaMemcpy(blk, hb.data(), sizeof(unsigned) * nRow, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(slot, hs.data(), sizeof(int) * nRow, cudaMemcpyHostToDevice));
            auto run = [&] {
                kv_write_tokens_batched_fp16<<<nRow, 256>>>(kProj, vProj, blk, slot, kPool, vPool,
                                                           nRow, kBlockSize, kWidth, nullptr);
            };
            run(); CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(a));
            for (int i = 0; i < iters; ++i) run();
            CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
            float ms = 0; CK(cudaEventElapsedTime(&ms, a, b)); ms /= iters;
            const double bytes = double(nRow) * kWidth * (2 * 4 + 2 * 2);
            std::printf("[kvwritebench] %-8s %-10s %8.4f ms  %7.1f GB/s\n", names[int(k)],
                        pattern == 0 ? "contiguous" : "random", ms, bytes / (ms * 1e6));
        }
        if (k == Kind::Managed) {
            // First touch: a fresh, never-touched managed pool; every iteration writes a new
            // block range, as successive requests do on a pool that has not wrapped yet.
            auto* fk = static_cast<__half*>(nullptr); auto* fv = static_cast<__half*>(nullptr);
            CK(cudaMallocManaged(reinterpret_cast<void**>(&fk), poolBytes, cudaMemAttachGlobal));
            CK(cudaMallocManaged(reinterpret_cast<void**>(&fv), poolBytes, cudaMemAttachGlobal));
            const int blocksPerIter = (nRow + kBlockSize - 1) / kBlockSize;
            float tot = 0; int n = 0;
            for (int i = 0; i < iters && (i + 1) * blocksPerIter < kBlocks; ++i, ++n) {
                std::vector<unsigned> hb(nRow); std::vector<int> hs(nRow);
                for (int r = 0; r < nRow; ++r) { hb[r] = unsigned(i * blocksPerIter + r / kBlockSize); hs[r] = r % kBlockSize; }
                CK(cudaMemcpy(blk, hb.data(), sizeof(unsigned) * nRow, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(slot, hs.data(), sizeof(int) * nRow, cudaMemcpyHostToDevice));
                CK(cudaDeviceSynchronize());
                CK(cudaEventRecord(a));
                kv_write_tokens_batched_fp16<<<nRow, 256>>>(kProj, vProj, blk, slot, fk, fv, nRow,
                                                           kBlockSize, kWidth, nullptr);
                CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
                float ms = 0; CK(cudaEventElapsedTime(&ms, a, b)); tot += ms;
            }
            std::printf("[kvwritebench] %-8s %-10s %8.4f ms  (first touch, mean of %d)\n", "managed",
                        "fresh", tot / n, n);
            CK(cudaFree(fk)); CK(cudaFree(fv));
        }
        for (void* p : {static_cast<void*>(kPool), static_cast<void*>(vPool), static_cast<void*>(kProj),
                        static_cast<void*>(vProj), static_cast<void*>(blk), static_cast<void*>(slot)})
            CK(cudaFree(p));
    }
    return 0;
}
