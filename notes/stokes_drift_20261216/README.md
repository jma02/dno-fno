# Stokes drift and surface error at T = 200

**Activation rounding in the deployed CUDA inference kernel seeds sidebands that grow on steep waves.** Keeping the rounding residuals in two matrix products reduced all 12 terminal errors above 100% to between 0.48% and 3.20%. The test used the same projected FB384 epoch-10 EMA weights, time integrator, 128-mode state cutoff and padded M6 reference. A separate high-drift wave, case 649, is sensitive to the spectral cutoff even in M6.

![Time histories of nonharmonic amplitude, surface error and energy drift, plus a cutoff test on case 649](diagnosis.png)

## Original panel

All 1,024 projected Stokes runs stayed finite with positive depth at every saved time. Here “large error” refers to departure from the reference. Of these waves, 54 ended above 10% relative surface error and contributed 89.9% of the arithmetic mean error. Twelve ended above 100% error. Twelve exceeded 1% absolute relative Hamiltonian drift at some saved time, eight at the end. Eleven cases belong to both groups.

For a carrier of wavenumber $k_0$, define $r(t)$ as the Fourier norm of the surface modes outside the integer multiples of $k_0$, divided by the full surface Fourier norm. We used the one-sided real FFT and took $k_0$ from the largest nonzero initial amplitude. Panel A shows $r$. As an exploratory split, 46 M6 trajectories had $r(200)>10^{-3}$. These account for 83.7% of projected surface error and 85.0% of projected absolute drift at the final time.

| Stokes cases | Original epoch 10 ×M3 | Projected epoch 10 ×M3 |
|---|---:|---:|
| All 1,024 | 0.1057 | 0.0978 |
| 46 with large final M6 nonharmonic amplitude | 2.779 | 4.319 |
| Remaining 978 | 0.0907 | 0.0819 |

Both columns use the production kernel. The split uses the final reference and cannot serve as a prospective classifier. It explains how typical accuracy can improve while the mean deteriorates. The tests below isolate an inference effect for the projected checkpoint. They do not establish why training changed sensitivity to that effect.

## Paired replays

All errors use the relative surface $L^2$ norm against the same M6 trajectory with eightfold padding. The ×M3 metric is the geometric mean of per-wave error ratios to M3. Drift is $|H(t)/H(0)-1|$, evaluating the padded M6 Hamiltonian on each trajectory. The table gives terminal values. Rows overlap.

| Selection | Cases | Production ×M3 | Higher precision ×M3 | Median error, before → after | Median drift, before → after |
|---|---:|---:|---:|---:|---:|
| Seven largest terminal drifts | 7 | 13.789 | 0.1733 | 148.52% → 1.96% | 4.475% → 0.0605% |
| Every terminal error above 100% | 12 | 13.593 | 0.1439 | 130.52% → 1.44% | 3.344% → 0.0603% |
| First 32 of the expanded panel | 32 | 0.1313 | 0.0747 | 0.0480% → 0.0436% | 0.00182% → 0.00182% |

The first 32 comprise eight cases from each depth and steepness group and differ from the older standalone 32-case panel. Higher precision reduced error on 24 of the 32. Eight worsened, with a maximum absolute increase of $2.71\times10^{-5}$. The maximum error in this group fell from 119.27% to 7.69%. The [paired results](paired.csv) cover 47 distinct cases, including selected failures. They do not estimate an overall improvement on all 1,024 waves.

### Sequence of events

The seven worst terminal drifts occurred on indices 699, 651, 59, 919, 815, 909 and 363, also the seven largest errors. Their carrier wavenumbers were 20–26. In panels A–C each line is a pointwise median across these same seven waves.

1. At the first saved time $t=0.8$, median $r$ was $5.34\times10^{-7}$ in production and $1.58\times10^{-8}$ at higher precision. By $t=100$, production $r$ was 80–294 times the corresponding M6 value.
2. Between the first 1% and 10% error crossings, the fitted slopes of $\log r$ agreed with M6 within 4.3% on each wave. At the first 10% crossing, 96.4–98.7% of squared surface error lay outside the carrier harmonics. The two largest error modes were $k_0\pm7$ or $k_0\pm8$. This pattern is consistent with amplification of larger initial perturbations. A horizontal phase shift alone cannot account for it.
3. The seven surface errors crossed 10% at $t=142.4$–$156.8$. Their absolute energy drifts first crossed 1% at $t=171.2$–$186.4$. The drift becomes large after pronounced surface error is already present.
4. Removing all nonharmonic modes from both initial fields alone left 147.72% median error. Restricting the initial fields, increments and steps to carrier harmonics reduced it to 4.16% against the original M6 reference. This artificial restriction suppresses genuine modulation. The higher precision experiment kept all modes and the unmodified initial data.

### What changed in the kernel

The mix and head use activations rounded to TF32 and packed in FP16. For an input $v$, the experimental kernel keeps the original high part and stores $2^{12}(v-v_{\rm hi})$ in a second FP16 array. It multiplies both parts by the same packed weights, accumulates in FP32 and adds the scaled residual before the next operation. The filters, weights, FFTs, nonlinear terms, stage count, time step and state projection stay fixed. This addresses inference arithmetic independently of the earlier training input projection.

Ten unmodified replays (the seven above plus 649, 795 and 605) reproduced every stored error and signed drift value exactly across all 251 frames. Case 605 has carrier 16, which divides the grid length. Nonharmonic amplitude remained zero, and its final error changed little, from 0.471% to 0.466%.

## Separate cutoff sensitivity on case 649

Case 649, simulation 2611642, has carrier 9. In M6 the fourteenth harmonic, mode 126, reached 3.73% of the initial carrier amplitude at $t=148$ for $K=128$. With $K=135$ its peak fell to $3.32\times10^{-6}$ of the initial carrier. Panel D shows the norm of modes 97 through $K$ divided by the initial carrier amplitude. This sensitivity also occurs in a one-wavelength calculation restricted to carrier harmonics. Halving the time step or increasing padding from twofold to eightfold barely moved the 3.73% peak. At order eight it was still 3.37%.

| State cutoff $K$ | M6 terminal difference from K=144 | Higher precision error vs matched M6 | Higher precision absolute drift |
|---|---:|---:|---:|
| 117 | 0.00462% | 0.103% | 0.0124% |
| 125 | 7.84% | 10.08% | 0.0171% |
| 128 | 6.57% | 7.43% | 1.871% |
| 135 | 0.00697% | — | — |
| 144 | 0 | — | — |

The full-domain cutoff study used CPU FP64 M6 with twofold product padding. At $K=128$ the maximum relative surface difference from the archived eightfold-padded reference was $1.28\times10^{-8}$ or less. We used $K=144$ as a comparison point. Its convergence remains unverified. The original production drift at $K=128$ was 1.784%. Changing activation precision alone does not resolve this case. The low drift at $K=125$ also coexists with a 10% surface error.

## Runtime check

On a shared RTX 6000 Ada, higher precision added **2.03%** to total wall time over 16 warmed 2,000-step runs per kernel on case 699. Each of eight blocks ran production, higher precision, higher precision, production, synchronizing after each call. The block overhead ranged from 1.03% to 3.46%. Both kernels reproduced their respective saved surface and potential arrays exactly through $t=20$. This estimate is specific to the short run while another job was training. The paper timing still needs an idle GPU and the full 20,000 steps.

## Reproduction and scope

Use the Stokes archive in `outputs/test_panel_s004_1024_T200` and the projected EMA in `outputs/fb384_projected/epoch10`. The CSV lists zero-based panel indices, simulation IDs and the measured first-harmonic steepness $k_0 A_1$. The diagnostic [CUDA patch](activation_precision.patch) applies to the solver source in this revision. To build a separate library on an RTX 6000 Ada from the repository root, run

```bash
out=outputs/fb384_projected/epoch10/stokes_diagnostic
mkdir -p "$out"
patch -s -o "$out/residual.cu" scripts/classical_optimized.cu < notes/stokes_drift_20261216/activation_precision.patch
uv run --no-sync python - "$out" <<'PY'
import sys
from pathlib import Path
from scripts import classical_optimized as solver
out = Path(sys.argv[1])
solver.SOURCE = out / "residual.cu"
solver.build(library=out / "residual.so")
PY
```

In a fresh process point `scripts.classical_optimized.LIBRARY` to that library before the first registration. Follow the epoch-10 EMA case loop in `final-paper-plots/error_vs_time.py` on the listed indices with 64 network blocks, 80 substeps per saved interval, $\Delta t=0.01$, four GL2 iterations and no change to the 128-mode mask. Save results under the diagnostic directory. Use a new process to switch libraries. The raw replays and analysis remain in that directory on the experiment machine.

This is a diagnostic patch. The production kernel and paper figures are unchanged. Both GPUs were training during the checks. No isolated runtime was measured. A full-panel comparison and fresh timing measurements are needed before adopting it for the paper.
