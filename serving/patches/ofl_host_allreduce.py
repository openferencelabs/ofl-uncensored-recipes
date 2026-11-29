"""Two-GPU all-reduce through pinned host memory, for boxes without GPU peer-to-peer (the OFL 2x RTX 3090 servers).

WHY. NCCL has no P2P path here, so a 590 KB decode all-reduce (128 rows x 2304 bf16) takes ~172 us and an 8-row one
~38 us, 104 times per decode step (24 layers run as 48 visits, two all-reduces per visit): 18 ms of a 70 ms step at
32 users and 4 ms of a 20 ms step for one user. Here each rank's kernel writes its slice straight into a pinned
host buffer the other rank's kernel reads (zero-copy over PCIe, both directions at once), so the cost is one PCIe
crossing plus a flag round trip instead of NCCL's staged copies.

HOW. One shared-memory file (like ofl_tp_gather.ShmAllGather), registered mapped+portable in both processes. A kernel
grid of up to 48 CTAs; CTA g of rank r owns slice g of the tensor and only ever talks to CTA g of the other rank,
through a private region of the slot (so one ack per CTA is enough to reuse a slot). A slice moves in 16 KiB
sub-chunks, software-pipelined so PCIe carries my writes and my reads at the same time:
  1. wait until the peer finished reading the slot I wrote two calls ago (double buffer),
  2. for j in 0..n: copy my sub-chunk j into my host slot, fence, publish `pub[g]` (release store, cumulative count);
     then wait (acquire) for the peer's sub-chunk j-1 and compute out = mine + peer's (fp32 add, one rounding to the
     input dtype: both ranks compute the same commutative sum, bit-identical, same as NCCL for two ranks),
  3. publish `ack[g] = call` once every thread has finished reading the peer's slot.
The counters (calls, sub-chunks published) live in device memory, so the same captured CUDA-graph kernel works on
every replay and eager calls interleave with graph calls (both ranks run the same all-reduce sequence, so the
counters agree). A wait that does not finish in ~6 s traps the kernel (the engine dies loudly and the supervisor
restarts it) instead of hanging the GPU forever.

SCOPE. Exactly two ranks, the TP group, bf16/fp16, 16-byte multiples up to MAX_BYTES (16 MiB: every decode graph
size and a 2048-token prefill chunk). Calls must not overlap on the GPU: vLLM's DBO runs every TP all-reduce on one
comm stream in a fixed hand-off order, which satisfies that. Anything unexpected returns None and the caller uses
NCCL. Opt-in: nothing happens unless OFL_HOST_AR=1 is in the environment (our serve script reads it from /workspace/.env).

Build: the CUDA source below is compiled once with torch's cpp_extension (nvcc, sm_86 only unless the GPU differs)
into OFL_HOST_AR_BUILD (default /workspace/.cache/ofl-host-ar). `python ofl_host_allreduce.py --build` pre-builds it.
Imports only torch/numpy/vllm.logger when used inside vLLM; the module has no import-time side effects.
"""
import mmap
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except ImportError:  # the standalone verify script runs without vLLM
    import logging

    logger = logging.getLogger(__name__)

ENABLED = os.environ.get("OFL_HOST_AR", "0") == "1"  # opt-in, read at import (restart to change)
MAX_BYTES = int(os.environ.get("OFL_HOST_AR_MAX_BYTES", str(16 << 20)))  # per call; bigger tensors stay on NCCL
BYTES_PER_CTA = int(os.environ.get("OFL_HOST_AR_BYTES_PER_CTA", "8192"))
SUB_BYTES = int(os.environ.get("OFL_HOST_AR_SUB_BYTES", "16384"))  # pipeline granule of a CTA (multiple of 16)
MAX_CTAS = 48  # <= the kernel's MAX_CTAS (64); one wave on a 3090 (82 SMs)
HEADER = 32768  # two ranks x (64 publish + 64 ack flags, one per 128-byte line)
BUILD_DIR = os.environ.get("OFL_HOST_AR_BUILD", "/workspace/.cache/ofl-host-ar")
_UNSET = object()
_ext = None

CPP_DECLARATIONS = """
int64_t register_host(int64_t host_ptr, int64_t nbytes);
void host_ar(torch::Tensor x, torch::Tensor out, torch::Tensor ctr, int64_t base, int64_t region_bytes,
             int64_t rank, int64_t ctas, int64_t sub_bytes);
"""

CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdio.h>

namespace {
constexpr int THREADS = 256;
constexpr int MAX_CTAS = 64;
constexpr int FLAG_STRIDE = 16;                  // u64 words: one flag per 128-byte line
constexpr int64_t HEADER = 32768;                // 2 ranks x 16384
constexpr int64_t RANK_FLAGS = 16384;            // 64 publish flags then 64 ack flags
constexpr long long TIMEOUT_CYCLES = 10000000000LL;  // ~6 s at 1.7 GHz

__device__ __forceinline__ unsigned long long ld_acquire(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_release(unsigned long long* p, unsigned long long v) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ uint4 ld_volatile16(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ void wait_flag(const unsigned long long* p, unsigned long long at_least, int tag) {
  long long start = clock64();
  while (ld_acquire(p) < at_least) {
    if (clock64() - start > TIMEOUT_CYCLES) {
      printf("ofl host all-reduce: timed out waiting for the other rank (block %d, wait %d)\n", blockIdx.x, tag);
      __trap();
    }
  }
}

struct Bf16 {
  static __device__ __forceinline__ unsigned add2(unsigned a, unsigned b) {
    __nv_bfloat162 x = *reinterpret_cast<__nv_bfloat162*>(&a);
    __nv_bfloat162 y = *reinterpret_cast<__nv_bfloat162*>(&b);
    float2 fx = __bfloat1622float2(x), fy = __bfloat1622float2(y);
    __nv_bfloat162 r = __floats2bfloat162_rn(fx.x + fy.x, fx.y + fy.y);
    return *reinterpret_cast<unsigned*>(&r);
  }
};
struct Fp16 {
  static __device__ __forceinline__ unsigned add2(unsigned a, unsigned b) {
    __half2 x = *reinterpret_cast<__half2*>(&a);
    __half2 y = *reinterpret_cast<__half2*>(&b);
    float2 fx = __half22float2(x), fy = __half22float2(y);
    __half2 r = __floats2half2_rn(fx.x + fy.x, fx.y + fy.y);
    return *reinterpret_cast<unsigned*>(&r);
  }
};

template <typename Ops>
__global__ void host_ar_kernel(const uint4* __restrict__ x, uint4* __restrict__ out, int64_t nvec, int64_t per_cta,
                               int64_t sub_vecs, uint4* mine, const uint4* peer, int64_t slot_vecs,
                               int64_t region_vecs, unsigned long long* pub_me, const unsigned long long* pub_peer,
                               unsigned long long* ack_me, const unsigned long long* ack_peer,
                               unsigned long long* ctr) {
  __shared__ unsigned long long s_calls, s_pubs;
  const int g = blockIdx.x;
  const int64_t lo = (int64_t)g * per_cta;
  const int64_t hi = min(nvec, lo + per_cta);
  const int64_t nsub = (hi - lo + sub_vecs - 1) / sub_vecs;  // the same on both ranks: same size, same slicing
  if (threadIdx.x == 0) {
    unsigned long long calls = ctr[g] + 1, pubs = ctr[MAX_CTAS + g];
    ctr[g] = calls;
    ctr[MAX_CTAS + g] = pubs + nsub;
    s_calls = calls;
    s_pubs = pubs;
    if (calls > 2) wait_flag(&ack_peer[g * FLAG_STRIDE], calls - 2, 1);  // the peer has read my slot from two calls ago
  }
  __syncthreads();
  const unsigned long long calls = s_calls, pubs = s_pubs;
  // CTA g always uses region g of the slot, whatever the call size, and only CTA g of either rank ever touches it,
  // so the per-CTA ack alone makes reuse safe.
  uint4* my_slot = mine + (calls & 1) * slot_vecs + (int64_t)g * region_vecs;
  const uint4* peer_slot = peer + (calls & 1) * slot_vecs + (int64_t)g * region_vecs;
  // Software pipeline over sub-chunks: iteration j publishes my sub-chunk j and then consumes the peer's j - 1, so
  // PCIe carries my writes and my reads at the same time instead of one after the other. A wait only ever needs
  // the peer's sub-chunk j - 1, published in its iteration j - 1, which needed nothing newer from me: no cycle.
  for (int64_t j = 0; j <= nsub; ++j) {
    if (j < nsub) {
      const int64_t a = lo + j * sub_vecs, b = min(hi, a + sub_vecs);
      for (int64_t i = a + threadIdx.x; i < b; i += THREADS) my_slot[i - lo] = x[i];
      __threadfence_system();
      __syncthreads();
      if (threadIdx.x == 0) st_release(&pub_me[g * FLAG_STRIDE], pubs + j + 1);
    }
    if (j >= 1) {
      if (threadIdx.x == 0) wait_flag(&pub_peer[g * FLAG_STRIDE], pubs + j, 2);
      __syncthreads();
      const int64_t a = lo + (j - 1) * sub_vecs, b = min(hi, a + sub_vecs);
      for (int64_t i = a + threadIdx.x; i < b; i += THREADS) {
        uint4 u = x[i];
        uint4 v = ld_volatile16(peer_slot + (i - lo));
        uint4 r;
        r.x = Ops::add2(u.x, v.x);
        r.y = Ops::add2(u.y, v.y);
        r.z = Ops::add2(u.z, v.z);
        r.w = Ops::add2(u.w, v.w);
        out[i] = r;
      }
    }
  }
  __syncthreads();  // every thread has consumed the peer's slice
  if (threadIdx.x == 0) st_release(&ack_me[g * FLAG_STRIDE], calls);
}
}  // namespace

int64_t register_host(int64_t host_ptr, int64_t nbytes) {
  void* ptr = reinterpret_cast<void*>(host_ptr);
  cudaError_t err = cudaHostRegister(ptr, nbytes, cudaHostRegisterPortable | cudaHostRegisterMapped);
  TORCH_CHECK(err == cudaSuccess, "cudaHostRegister failed: ", cudaGetErrorString(err));
  void* dev = nullptr;
  err = cudaHostGetDevicePointer(&dev, ptr, 0);
  TORCH_CHECK(err == cudaSuccess, "cudaHostGetDevicePointer failed: ", cudaGetErrorString(err));
  return reinterpret_cast<int64_t>(dev);
}

void host_ar(torch::Tensor x, torch::Tensor out, torch::Tensor ctr, int64_t base, int64_t region_bytes, int64_t rank,
             int64_t ctas, int64_t sub_bytes) {
  TORCH_CHECK(x.is_cuda() && out.is_cuda() && x.is_contiguous() && out.is_contiguous(), "contiguous CUDA tensors");
  TORCH_CHECK(x.scalar_type() == out.scalar_type() && x.numel() == out.numel(), "x and out must match");
  TORCH_CHECK(ctr.is_cuda() && ctr.scalar_type() == torch::kInt64 && ctr.numel() >= 2 * MAX_CTAS, "counter tensor");
  const int64_t nbytes = x.numel() * x.element_size();
  TORCH_CHECK(nbytes > 0 && nbytes % 16 == 0, "unsupported size ", nbytes);
  TORCH_CHECK(ctas >= 1 && ctas <= MAX_CTAS, "bad CTA count ", ctas);
  TORCH_CHECK(sub_bytes >= 4096 && sub_bytes % 16 == 0, "bad sub-chunk size ", sub_bytes);
  const int64_t nvec = nbytes / 16;
  const int64_t per_cta = (nvec + ctas - 1) / ctas;
  TORCH_CHECK(per_cta * 16 <= region_bytes, "slice of ", per_cta * 16, " bytes does not fit its region");
  const int64_t grid = (nvec + per_cta - 1) / per_cta;
  const int64_t slot_bytes = region_bytes * MAX_CTAS;  // one parity slot of one rank
  char* b = reinterpret_cast<char*>(base);
  const int64_t peer = 1 - rank;
  auto* pub_me = reinterpret_cast<unsigned long long*>(b + rank * RANK_FLAGS);
  auto* ack_me = pub_me + MAX_CTAS * FLAG_STRIDE;
  auto* pub_peer = reinterpret_cast<unsigned long long*>(b + peer * RANK_FLAGS);
  auto* ack_peer = pub_peer + MAX_CTAS * FLAG_STRIDE;
  uint4* mine = reinterpret_cast<uint4*>(b + HEADER + rank * 2 * slot_bytes);
  const uint4* peer_slots = reinterpret_cast<const uint4*>(b + HEADER + peer * 2 * slot_bytes);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  auto* ctr_ptr = reinterpret_cast<unsigned long long*>(ctr.data_ptr<int64_t>());
  const uint4* xv = reinterpret_cast<const uint4*>(x.data_ptr());
  uint4* ov = reinterpret_cast<uint4*>(out.data_ptr());
  if (x.scalar_type() == torch::kBFloat16) {
    host_ar_kernel<Bf16><<<grid, THREADS, 0, stream>>>(xv, ov, nvec, per_cta, sub_bytes / 16, mine, peer_slots,
                                                       slot_bytes / 16, region_bytes / 16, pub_me, pub_peer, ack_me,
                                                       ack_peer, ctr_ptr);
  } else if (x.scalar_type() == torch::kHalf) {
    host_ar_kernel<Fp16><<<grid, THREADS, 0, stream>>>(xv, ov, nvec, per_cta, sub_bytes / 16, mine, peer_slots,
                                                       slot_bytes / 16, region_bytes / 16, pub_me, pub_peer, ack_me,
                                                       ack_peer, ctr_ptr);
  } else {
    TORCH_CHECK(false, "only bf16 and fp16");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


def _device_flags():
    major, minor = torch.cuda.get_device_capability()
    return [f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"]


def load_extension():
    """Compile (first time only) and import the kernel extension. Raises if nvcc / ninja are unavailable."""
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline

        os.makedirs(BUILD_DIR, exist_ok=True)
        _ext = load_inline(
            name="ofl_host_ar",
            cpp_sources=[CPP_DECLARATIONS],
            cuda_sources=[CUDA_SOURCE],
            functions=["register_host", "host_ar"],
            extra_cuda_cflags=["-O3", *_device_flags()],
            build_directory=BUILD_DIR,
            verbose=False,
        )
    return _ext


class HostAllReduce:
    """Collective constructor for the two ranks of the TP group: shared-memory file, mapped registration, counters."""

    def __init__(self, group, ranks, rank, max_bytes=MAX_BYTES):
        self.ext = load_extension()
        # Region g of a parity slot belongs to CTA g for good; a slice never exceeds ceil(max_bytes / 16 / MAX_CTAS).
        self.rank, self.region_bytes = rank, -(-(max_bytes // 16) // MAX_CTAS) * 16
        slot_bytes = self.region_bytes * 64  # the kernel strides slots by its own MAX_CTAS (64)
        name = [f"/dev/shm/ofl-ar-{os.getpid()}-{time.time_ns()}"]
        dist.broadcast_object_list(name, src=ranks[0], group=group)
        total = HEADER + 4 * slot_bytes
        if rank == 0:
            with open(name[0], "wb") as fh:
                fh.truncate(total)
        dist.barrier(group)
        self.file = open(name[0], "r+b")
        self.map = mmap.mmap(self.file.fileno(), total)
        dist.barrier(group)
        if rank == 0:
            os.unlink(name[0])  # both ranks hold it open; nothing is left behind, even after a crash
        view = np.frombuffer(self.map, dtype=np.uint8)
        self.base = self.ext.register_host(view.ctypes.data, total)
        self.view = view  # keep the mapping alive
        self.ctr = torch.zeros(128, dtype=torch.int64, device="cuda")  # per CTA: calls, then published sub-chunks
        torch.cuda.synchronize()
        dist.barrier(group)

    def ctas_for(self, nbytes):
        return max(1, min(MAX_CTAS, max(-(-nbytes // BYTES_PER_CTA), -(-nbytes // self.region_bytes))))

    def all_reduce(self, x):
        out = torch.empty_like(x)
        self.ext.host_ar(
            x, out, self.ctr, self.base, self.region_bytes, self.rank, self.ctas_for(x.numel() * x.element_size()), SUB_BYTES
        )
        return out


def create(comm):
    """Collective for the TP group: a HostAllReduce on every rank, or None on every rank if any rank failed."""
    try:
        reducer, ok = HostAllReduce(comm.cpu_group, comm.ranks, comm.rank), True
    except Exception as err:  # noqa: BLE001 - any failure must end in the NCCL fallback, on both ranks
        logger.warning("host-memory all-reduce unavailable on rank %s (%s); using NCCL", comm.rank, err)
        reducer, ok = None, False
    oks = [None] * comm.world_size
    dist.all_gather_object(oks, ok, group=comm.cpu_group)
    if not all(oks):
        return None
    logger.info("host-memory all-reduce enabled (%d KiB per slot, up to %d CTAs)", MAX_BYTES >> 10, MAX_CTAS)
    return reducer


def maybe_all_reduce(comm, x):
    """The sum of `x` over the two TP ranks (a new tensor), or None to let the caller use NCCL / custom paths."""
    if not ENABLED or comm.world_size != 2 or not x.is_cuda or comm.unique_name.split(":")[0] != "tp":
        return None
    if x.dtype not in (torch.bfloat16, torch.float16) or not x.is_contiguous():
        return None
    nbytes = x.numel() * x.element_size()
    # Every input of this decision is the same on both ranks, so both take the same route.
    if nbytes == 0 or nbytes % 16 != 0 or nbytes > MAX_BYTES:
        return None
    reducer = getattr(comm, "ofl_host_ar", _UNSET)
    if reducer is _UNSET:
        if torch.cuda.is_current_stream_capturing():
            return None  # collective setup cannot run inside a capture; the eager warm-up creates it first
        reducer = comm.ofl_host_ar = create(comm)
    if reducer is None:
        return None
    return reducer.all_reduce(x)


if __name__ == "__main__" and "--build" in sys.argv:
    load_extension()
    print(f"built {BUILD_DIR}")
