#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.

"""Message-passing example with optional noav (no availability/visibility) mode.

When --noav is set, atomic flag operations suppress the AMDGPU MakeAvailable
(cache writeback on release) and MakeVisible (cache invalidation on acquire)
operations.  This is safe here because:

  - Data is written by the producer with cache_modifier=".wt" (write-through),
    bypassing L1 and L2 so the payload never sits in private GPU caches.
    MakeAvailable on the release flag is therefore redundant.

  - Data is read by the consumer with cache_modifier=".cv" (cache volatile),
    bypassing all GPU caches so stale lines cannot be observed.
    MakeVisible on the acquire flag is therefore redundant.

Both flag and data live in the iris symmetric heap (fine-grained, fabric-mapped
memory), which satisfies the coherence requirement for noav correctness.
"""

import argparse
import random

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import triton
import triton.language as tl

import iris


@triton.jit
def producer_kernel(
    source_buffer,             # pointer to local source data
    target_buffer,             # pointer to remote target data
    flag,                      # pointer to per-block flags
    buffer_size,               # int32: total number of elements
    producer_rank: tl.constexpr,
    consumer_rank: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NOAV: tl.constexpr,        # suppress availability/visibility cache ops on flag atomics
    heap_bases_ptr,            # pointer to heap base addresses
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < buffer_size

    # Load payload from local source buffer (always cached — local read)
    values = iris.load(source_buffer + offsets, producer_rank, producer_rank, heap_bases_ptr, mask=mask)

    # Store payload to consumer's buffer.
    # When NOAV: use write-through (.wt) to bypass L1/L2 so the data reaches
    # fabric-coherent memory without needing a MakeAvailable writeback later.
    # The release flag atomic can then safely omit MakeAvailable (noav=NOAV).
    if NOAV:
        iris.store(
            target_buffer + offsets,
            values,
            producer_rank,
            consumer_rank,
            heap_bases_ptr,
            mask=mask,
            cache_modifier=".wt",
        )
    else:
        iris.store(
            target_buffer + offsets,
            values,
            producer_rank,
            consumer_rank,
            heap_bases_ptr,
            mask=mask,
        )

    # Signal consumer. noav=NOAV skips MakeAvailable; ordering wait is preserved.
    iris.atomic_cas(
        flag + pid, 0, 1,
        producer_rank, consumer_rank, heap_bases_ptr,
        sem="release", scope="sys", noav=NOAV,
    )


@triton.jit
def consumer_kernel(
    buffer,                    # pointer to local buffer written by producer
    flag,                      # pointer to per-block flags
    buffer_size,               # int32: total number of elements
    consumer_rank: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NOAV: tl.constexpr,        # suppress availability/visibility cache ops on flag atomics
    heap_bases_ptr,            # pointer to heap base addresses
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < buffer_size

    # Spin-wait until producer sets flag[pid] = 1.
    # noav=NOAV skips MakeVisible; ordering wait is preserved.
    done = 0
    while done == 0:
        done = iris.atomic_cas(
            flag + pid, 1, 0,
            consumer_rank, consumer_rank, heap_bases_ptr,
            sem="acquire", scope="sys", noav=NOAV,
        )

    # Read payload from local buffer (written remotely by producer).
    # When NOAV: use cache-volatile (.cv) to bypass all GPU caches and read
    # fresh data directly from fabric-coherent memory, making MakeVisible
    # on the acquire flag redundant.
    if NOAV:
        values = iris.load(
            buffer + offsets, consumer_rank, consumer_rank, heap_bases_ptr,
            mask=mask, cache_modifier=".cv",
        )
    else:
        values = iris.load(
            buffer + offsets, consumer_rank, consumer_rank, heap_bases_ptr,
            mask=mask,
        )

    values = values * 2

    iris.store(
        buffer + offsets,
        values,
        consumer_rank,
        consumer_rank,
        heap_bases_ptr,
        mask=mask,
    )

    tl.store(flag + pid, 0)


torch.manual_seed(123)
random.seed(123)


def torch_dtype_from_str(datatype: str) -> torch.dtype:
    dtype_map = {
        "fp16": torch.float16,
        "fp32": torch.float32,
        "int8": torch.int8,
        "bf16": torch.bfloat16,
    }
    try:
        return dtype_map[datatype]
    except KeyError:
        print(f"Unknown datatype: {datatype}")
        exit(1)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Message passing with optional noav mode.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-t", "--datatype",
        type=str, default="fp32",
        choices=["fp16", "fp32", "int8", "bf16"],
        help="Datatype of computation",
    )
    parser.add_argument("-s", "--buffer_size", type=int, default=4096, help="Buffer size in elements")
    parser.add_argument("-b", "--block_size",  type=int, default=512,  help="Block size in elements")
    parser.add_argument("-p", "--heap_size",   type=int, default=1 << 33, help="Iris heap size in bytes")
    parser.add_argument("-r", "--num_ranks",   type=int, default=2,    help="Number of ranks/processes")
    parser.add_argument(
        "--noav",
        action="store_true",
        default=False,
        help=(
            "Suppress availability/visibility cache ops on flag atomics. "
            "Data stores use write-through (.wt) and data loads use "
            "cache-volatile (.cv) to maintain correctness without "
            "MakeAvailable/MakeVisible."
        ),
    )
    return vars(parser.parse_args())


def _worker(local_rank: int, world_size: int, init_url: str, args: dict):
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(
        backend=backend,
        init_method=init_url,
        world_size=world_size,
        rank=local_rank,
        device_id=torch.device(f"cuda:{local_rank}"),
    )

    shmem = iris.iris(args["heap_size"])
    dtype = torch_dtype_from_str(args["datatype"])
    cur_rank = shmem.get_rank()
    world_size = shmem.get_num_ranks()
    noav = args["noav"]

    source_buffer = shmem.zeros(args["buffer_size"], device="cuda", dtype=dtype)
    if dtype.is_floating_point:
        destination_buffer = shmem.randn(args["buffer_size"], device="cuda", dtype=dtype)
    else:
        ii = torch.iinfo(dtype)
        destination_buffer = shmem.randint(ii.min, ii.max, (args["buffer_size"],), device="cuda", dtype=dtype)

    if world_size != 2:
        raise ValueError("This example requires exactly two processes.")

    producer_rank = 0
    consumer_rank = 1

    n_elements = source_buffer.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    num_blocks = triton.cdiv(n_elements, args["block_size"])

    flags = shmem.zeros((num_blocks,), device="cuda", dtype=torch.int32)

    mode_str = "noav=True (write-through data, cache-volatile load, no MakeAvailable/MakeVisible)" if noav else "noav=False (default cache management)"
    shmem.info(f"Running with {mode_str}")

    if cur_rank == producer_rank:
        shmem.info(f"Rank {cur_rank} sending to rank {consumer_rank}.")
        producer_kernel[grid](
            source_buffer,
            destination_buffer,
            flags,
            n_elements,
            producer_rank,
            consumer_rank,
            args["block_size"],
            noav,
            shmem.get_heap_bases(),
        )
    else:
        shmem.info(f"Rank {cur_rank} receiving from rank {producer_rank}.")
        consumer_kernel[grid](
            destination_buffer,
            flags,
            n_elements,
            consumer_rank,
            args["block_size"],
            noav,
            shmem.get_heap_bases(),
        )

    shmem.barrier()
    shmem.info(f"Rank {cur_rank} finished. Validating...")

    if cur_rank == consumer_rank:
        expected = source_buffer * 2
        diff_mask = ~torch.isclose(destination_buffer, expected, atol=1)
        breaking_indices = torch.nonzero(diff_mask, as_tuple=False)

        if not torch.allclose(destination_buffer, expected, atol=1):
            max_diff = (destination_buffer - expected).abs().max().item()
            shmem.info(f"Max absolute difference: {max_diff}")
            for idx in breaking_indices:
                idx = tuple(idx.tolist())
                shmem.error(f"Mismatch at {idx}: got {destination_buffer[idx]}, expected {expected[idx]}")
                break
            shmem.error("Validation FAILED.")
        else:
            shmem.info("Validation successful.")

    shmem.barrier()
    dist.barrier()
    dist.destroy_process_group()


def main():
    args = parse_args()
    init_url = "tcp://127.0.0.1:29500"
    mp.spawn(
        fn=_worker,
        args=(args["num_ranks"], init_url, args),
        nprocs=args["num_ranks"],
        join=True,
    )


if __name__ == "__main__":
    main()
