# GPU-accelerated Cuckoo Search in MATLAB

A vectorized implementation of the Cuckoo Search optimizer. The same function runs on the CPU or on an NVIDIA GPU, where MATLAB's `gpuArray` executes it through CUDA.

With 500,000 nests, the GPU version is **14.8x faster** than the CPU version on a laptop RTX 4050.

![Final population on the test function](results/demo.png)

*Population after 100 iterations. The red star is the best nest.*

## Benchmark

100 iterations, 2-D problem, double precision. Each time is the median of 5 runs after a warm-up run.

| Nests | CPU (s) | GPU (s) | Speedup |
|---:|---:|---:|---:|
| 1,000 | 0.159 | 0.582 | 0.27x |
| 10,000 | 0.505 | 0.520 | 0.97x |
| 100,000 | 3.929 | 0.763 | 5.2x |
| 500,000 | 18.533 | 1.249 | 14.8x |

The GPU only pays off for large populations. Below about 10,000 nests, the overhead of launching GPU operations outweighs the gain.

Hardware: AMD Ryzen 5 7535HS, NVIDIA GeForce RTX 4050 Laptop GPU, MATLAB R2026b.

## Reliability

The test function is a sum of 19 Gaussian terms with several local minima. In 100 independent runs with 50 nests and 100 iterations, every run ended within 0.05 of the reference minimum.

| Best | Mean | Worst | Std | Reference |
|---:|---:|---:|---:|---:|
| -9.4743 | -9.4724 | -9.4496 | 0.0041 | -9.4743 |

The reference comes from a fine grid search refined with `fminsearch`.

## How it works

Each iteration has three steps, all applied to the whole population at once:

1. **Lévy flights.** Mantegna's algorithm generates heavy-tailed steps that move nests relative to the current best.
2. **Abandonment.** Each nest is abandoned with probability `Pa` and moved along the difference of two random nests.
3. **Greedy selection.** A new position is kept only if it lowers the cost.

On the GPU, random numbers and shuffling are generated on the device, so the population stays there during the search. Only the optional per-iteration callback copies it back to the CPU.

## Usage

```matlab
addpath src
[best, cost] = cuckoo_search(@gauss19, [-6 -6], [6 6], Nests=500000, UseGPU=true);
```

To use your own objective, pass a function that takes an N-by-D matrix and returns an N-by-1 vector of costs.

| Script | Purpose |
|---|---|
| `demo.m` | Animated run on the test function |
| `benchmark.m` | CPU vs. GPU timing |
| `monte_carlo.m` | 100-run reliability check |

GPU mode needs Parallel Computing Toolbox and a supported NVIDIA GPU. `benchmark.m` needs both. The rest runs on the CPU without extra toolboxes.

## Reference

X.-S. Yang and S. Deb, "Cuckoo Search via Lévy Flights," *World Congress on Nature & Biologically Inspired Computing (NaBIC)*, 2009, pp. 210-214.

## License

MIT. See [LICENSE](LICENSE).
