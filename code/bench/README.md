# bench/ — Microbenchmark Harness

A small kernel microbenchmark with the discipline **Chapter 15** prescribes:

- Explicit warmup before timing.
- Many iterations per timed run (so timer noise is amortized).
- Multiple runs (default 11), with median + sample stdev reported.
- Min/max range printed alongside the median to flag instability.
- Fixed-seed input for reproducibility.
- A `volatile` sink in the inner loop to keep the optimizer from deleting the work.

## Build and run

```bash
make run
```

Sample output:

```
bench_kernel: vec_len=4096, runs=11, iters/run=50000
kernel times reported per single call:

  dot_f32       median=  395.18 ns   stdev=  4.21 ns   range=[391.20, 405.66]
  saxpy_f32     median=  482.10 ns   stdev=  6.32 ns   range=[478.40, 502.88]
```

If the stdev is more than a few percent of the median, your environment has too much noise — pin the CPU governor and check what else is running on the box.

## Replacing the demo kernels

The `kernel_dot_f32` and `kernel_saxpy` functions in `bench_kernel.c` are placeholders. Replace them with the kernel you want to measure. The harness around them (warmup, timing, statistics) is the productive part.

A common pattern: copy this file, swap in a new kernel, and use it to validate that a proposed optimization actually helps. **Chapter 15, Section 15.6.1** ("Wrong build") is the first failure mode you will catch this way.

## Discipline checklist

Before believing a measurement:

- [ ] CPU governor set to `performance` (Linux: `cpupower frequency-set -g performance`).
- [ ] Build is `Release` with `-O3 -march=native`.
- [ ] Threads pinned (`taskset -c 0 ./bench_kernel`).
- [ ] Other processes on the box quiet.
- [ ] Variance below 5% of median.
- [ ] Reproducer captured (the exact command line, the binary's hash).

A median that fails any of these checks is informational, not load-bearing.
