# CS-DNO theoretical training roofline

The current d384 NorMuon trainer at batch 48 has a **14.87 ms modeled floor per update** at the normal rollout cadence. The [RTX 6000 Ada specifications](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/rtx-6000/proviz-print-rtx6000-datasheet-web-2504660.pdf#page=2) give 91.1 TFLOP/s FP32 and 960 GB/s. With intensity I in FLOP/byte the roof is min(91.1, 0.960 I) TFLOP/s. The crossover is 94.9 FLOP/byte.

![Theoretical FP32 roofline and traced kernel times](figures/training_roofline_20261212.png)

| Work | Matrix GFLOP | Modeled GB | FLOP/B | Compute ms | Memory ms | Roof TFLOP/s | Measured ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Filter forward | 176.97 | 2.23 | 79.4 | 1.94 | 2.32 | 76.2 | 4.68 |
| Filter backward | 177.71 | 2.63 | 67.6 | 1.95 | 2.74 | 64.9 | 5.08 |
| Filter weight gradient | 175.87 | 2.38 | 74.0 | 1.93 | 2.47 | 71.1 | 4.49 |
| Ordinary update | 590.46 | 13.57 | 43.5 | 6.48 | 14.14 | 41.8 | 24.62 |
| With rollout | 629.37 | 21.94 | 28.7 | 6.91 | 22.85 | 27.5 | 48.58 |
| 15 ordinary per rollout, mixed depths | 606.16 | 14.27 | 42.5 | 6.65 | 14.87 | 40.8 | 29.06 |

Use the larger of compute and memory time. This assumes each distinct input and output at an optimized XLA operation boundary crosses DRAM once, excluding workspaces. Cache hits, slices and repeated reads can change traffic. Nsight Compute denied counter access. These estimates place the workload on the bandwidth side under this assumption. They cannot establish DRAM saturation.

The first five rows use 31 distinct depths. Each hidden matrix pass costs 2 × 9 networks × 6 layers × 320² × rows FLOPs. Forward and backward round 31 × 513 rows up to 15,936. Weight gradients use 15,903. Counts include end projections, cuBLAS and dot products with loop trip counts expanded. The CUDA model counts touched activations, weights, gradients and eight split outputs. FFTs, nonlinearities and scalar arithmetic contribute time and traffic but are excluded from matrix FLOPs.

GPU 1 replay used fresh fixed state with small random nonzero correction weights, discarding each result. Single-update medians use 28 repeats. Kernel means use six separate Nsight Systems captures per case. The mix uses 32 timed cycles over the first 256 shuffled training batches twice, including 14 fallback batches per pass, with a metric read per cycle. Compilation, loading, validation and checkpoints are excluded. The code used by the ongoing GPU 0 job took 38.36 ms in the same replay. Local measurements are in `outputs/training_roofline_20261212/`.
