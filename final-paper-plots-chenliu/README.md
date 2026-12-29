# Paper figures

**Laboratory comparison.** The [HEADSOL handoff](head-on-collision-handoff.md)
includes the six-panel collision figure, LaTeX caption, all 16 frames,
per-frame errors and suggested manuscript text.

The two wave-example figures use distinct selections of eight profiles. Each renderer reads its own archived `profiles/wave-profile-examples-data.npz` so both figures retain their original curves and labels.

[Browse all 12 figures](all-figures.pdf) using the PDF bookmarks. Each figure also has a vector PDF and a 300 dpi PNG. The filenames mirror `final-paper-plots/`. Typography, line weights, and colors follow [Chen Liu’s scientific figure guide](https://github.com/ChenLiu-1996/figures4papers/tree/main/scientific-figure-making).

From the repository root, run `uv run --no-sync final-paper-plots-chenliu/build.py`. The build reads local data from `outputs/`. The translation plot uses Tanaka case 3686647 from the Ada timing archive in `outputs/steep_stokes_figures_20261105/reference_T200/`. It recomputes the first-order Tanaka trajectory and the two mode-balance simulations on CPU.

- The RTX 6000 Ada comparison and both time histories use the projected FB384 epoch-10 weight EMA on 1,024 test cases per family. The standalone `accuracy-vs-runtime.pdf` and H100 figures retain their original 128-case and 32-case comparisons, respectively.
- The held-out comparison pools the 16 finite-depth and 16 deep-water focused groups at $T=50$. Six of the 32 groups reach a crest of at least $1.25H_s$ by then, where $H_s$ is four times the initial standard deviation of the surface. The second panel shows 32 shallow-water Gaussian humps at $T=200$.
- The error is the median relative surface error against M6. All 32 focused references pass the energy and depth checks through $T=50$. In longer runs, cases 9 and 16 first exceed the relative energy tolerance of $10^{-3}$ at $t=54.4$ and have NaNs at $t=55.2$.
- Both held-out panels use a single runtime per method for M1–M6 and the learned surrogate. We divide each of the four original Ada benchmark times by 20 and take the median across families.
- The Tanaka translation plot compares $G_0 + G_1$ with M6 for a single wave. The Fourier mode-share figure is archived in `temp-paper-plots/chenliu/`.
- The two mode-balance figures (manuscript Figures 6–7) have no counterpart in `final-paper-plots/`. They follow one Benjamin–Feir run and one two-way JONSWAP/TMA sea at order six. They keep the 6.5 in layout drawn for the manuscript, with bold panel letters.

## Compact wave profiles

The [four-family figure](profiles/four-families.pdf) compares M6 and the projected epoch-10 weight EMA on one case per family. The reference solutions determine the cases and events. Each row shows the same spatial domain and uses a fixed elevation scale. Labels after $t=0$ give the relative errors $L_p=\|\eta_\theta-\eta\|_p/\|\eta\|_p$ for $p=2,\infty$ over all 1,024 grid points.

| Family | Times | Reference event |
| --- | --- | --- |
| Stokes | 0, 80, 127.2, 200 | Steepest face at 127.2 |
| Tanaka | 0, 1.11, 3.2, 200 | Peak collision at 1.11, followed by separation at 3.2 |
| Benjamin–Feir | 0, 80, 153.58, 200 | Peak carrier envelope at 153.58 |
| JONSWAP/TMA | 0, 80, 101.6, 200 | Highest crest at 101.6 |

To regenerate the trajectories, run `uv run --no-sync final-paper-plots/profile_snapshots.py --gpu 0 --severe` before building the gallery. The [LaTeX snippet](four-families.tex) includes the figure at manuscript width.

The [held-out figure](profiles/ood-families.pdf) and its [LaTeX caption](ood-families.tex) use the same layout. For focused waves, M6 determines the largest crest relative to the initial $H_s$ among 16 cases in each depth regime. The Gaussian hump ranks 17th of 32 by increasing terminal relative $L_2$ error.

| Example | Times |
| --- | --- |
| Focused waves (finite depth) | 0, 20, 37.2, 50 |
| Focused waves (deep water) | 0, 20, 38.4, 50 |
| Gaussian hump (shallow water) | 0, 2.4, 40, 200 |

The [full-page archive](profiles/old-full-page-profiles/) holds the 11 earlier six-panel comparisons in PDF and PNG. The gallery build leaves them untouched.

## Accuracy, runtime and Hamiltonian drift

In every accuracy–runtime panel, the filled dot labeled $M=6$ marks the measured reference runtime on the horizontal axis. M6 supplies the reference, so its error against itself is zero and has no position on the logarithmic error axis.

The three figures read the [rescored histories](../scripts/README.md#fb384-training-and-evaluation) from `outputs/fb384_projected/epoch10/activation_precision/test_panel_s004_1024_T200/`. Each method uses its own fixed set of completed trajectories throughout. M1 completed 1,020 of the 1,024 Stokes cases. The runtime plot reports median relative surface error at $T=200$. The time histories show mean relative surface error and mean absolute relative Hamiltonian drift. We use M6 to compute the reference surface and evaluate the Hamiltonian on each trajectory. Drift is relative to that trajectory’s initial energy.

The horizontal coordinates use the same projected EMA and CUDA kernel as the histories. Each is the median of three warm runs on one separate case per family. To collect the timings, set `CUDA_VISIBLE_DEVICES` to the UUID of one idle RTX 6000 Ada and run

```bash
run=outputs/fb384_projected/epoch10
hero=$(sed -n 's/^HERO = "\(.*\)"$/\1/p' scripts/classical_optimized.py)
for family in stokes tanaka benjamin_feir jonswap_tma; do
    uv run --no-sync python scripts/time_single_rollouts.py --require-idle-gpu --families "$family" \
        --trajectories outputs/steep_stokes_figures_20261105/reference_T200 \
        --candidate-run "$run" --checkpoint weight_ema --reference cached_M6 \
        --methods "${hero}_spectral_all_boundaries_stages_carry_local" M{1..6}_boundaries_stages_carry_local \
        --batch-size 1 --repeats 3 --pad-factor 1 --classical-backend optimized --hero-nnet 64 \
        --graph-fft --unroll-stages --bernoulli-fft cufftdx_both --materialize-spectra --pack-saved-inputs \
        --output "$run/activation_precision/ada_timing_T200/ada_${family}.json"
done
```

To rebuild these three figures and refresh the gallery from the repository root, run

```bash
PYTHONPATH=final-paper-plots-chenliu uv run --no-sync python -c 'from build import runtime, histories, gallery; runtime(); histories(); gallery()'
```

## Steepness outside the training range

At $T=200$, let $e$ be the relative $L^2$ error in the surface elevation against M6.
`steepness-vs-M3.pdf` shows individual $e_{G_\theta}/e_{M3}$ values and their median at each steepness. Values below one favor the surrogate.
`error-vs-steepness.pdf` shows median errors on the cases where all four methods and M6 succeeded.
Both figures use the projected FB384 epoch-10 weight EMA. The shading marks the marginal training range of each family.

The figures pool the original pilot with the additional cases described below. Each comparison uses one initial condition at one steepness. Within a controlled sweep, waves at different steepnesses can share the same carrier, phase or other parameters.

| Family | M6 references | Below range, surrogate and M3 | In range | Above range | Total ratios | All four methods |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stokes | 575 | 264 | 40 | 270 | 574 | 574 |
| Tanaka, single crest | 564 | 272 | 30 | 262 | 564 | 564 |
| Benjamin–Feir | 1,101 | 272 | 550 | 264 | 1,086 | 1,085 |
| JONSWAP/TMA | 673 | 288 | 39 | 346 | 673 | 673 |
| Total | 2,913 | 1,096 | 659 | 1,142 | 2,897 | 2,896 |

Of the waves that passed the M6 checks, one Stokes case failed with the surrogate. On Benjamin–Feir waves, M3 failed on 15 and M2 failed on those 15 plus one more.

- Stokes spans both deep and finite water. Tanaka uses single crests with varying depth, position and propagation direction.
- Benjamin–Feir medians pool completed cases at each carrier steepness. The green band spans the whole family. Each carrier and sideband pair has a narrower training interval. For instance, at $\Delta n=1$ the training ceiling for carriers 12–19 varies from about 0.082 to 0.084. At $\Delta n=n_c/3$ the interval is approximately 0.118–0.130. Six pilot waves inside the green band are outside their own mode-specific training intervals.
- JONSWAP/TMA pools all 27 depth, spectral and direction groups. Each sea has equal weight. The slope is the initial RMS slope of the stronger propagation direction before adjustment. The markers use median slopes and errors or ratios in bins of width 0.01.

The curves describe accuracy conditional on completion. At each of 251 saved times both fields must be finite and water depth positive everywhere. M6 must also stay within $10^{-3}$ relative energy drift. The M6 solver uses twofold padding for time stepping and eightfold padding for energy, except for the archived JONSWAP/TMA pilot references which use eightfold padding throughout. The renderer writes per-case errors and summary counts to `outputs/fb384_projected/epoch10/activation_precision/steepness_T200/`. The `paired` column counts finite surrogate/M3 ratios, and `all_methods` counts the common cases for the absolute errors. Both curves require at least two cases per median.

### Pilot runs

The pilot contributed 63 Stokes, 52 single-crest Tanaka, 75 Benjamin–Feir and 161 JONSWAP/TMA comparisons. Of the 199 pilot sea draws above the training range, 90 passed the adjustment and production screens.

To rebuild the panels, start with the projected EMA, optimized CUDA library and the two slope pilots. The pilot commands use the default settings for `outputs/jonswap_slope_pilot_20261114_b` and `--seed 20261115 --per-bin 2 --edges .065 .07 .075 .08` for `outputs/jonswap_slope_pilot_steep_20261114` with `scripts/jonswap_slope_pilot.py`.

```bash
panel=scripts/steepness_panel.py
uv run --no-sync python "$panel" seas
JAX_PLATFORMS=cpu uv run --no-sync python "$panel" waves
for worker in 0 1; do
    JAX_PLATFORMS=cpu uv run --no-sync python "$panel" reference --worker "$worker"
done
export DNO_CLASSICAL_LIBRARY="$PWD/outputs/classical_optimized/activation_precision_ada.so"
for order in 2 3 4; do
    uv run --no-sync python "$panel" classical --order "$order"
done
uv run --no-sync python "$panel" model stokes tanaka benjamin_feir benjamin_feir_wide jonswap_tma
PYTHONPATH=final-paper-plots-chenliu uv run --no-sync python -c 'from steepness import render; render(expanded=False)'
```

### Additional steepness cases

For each family we draw 256 new cases below the training range and 256 above it. Each controlled sweep uses 64 initial conditions per steepness. The lower and upper Benjamin–Feir cases use narrow and wide sidebands respectively. The Benjamin–Feir curves pool all eligible cases at each steepness. The mix of sideband spacings varies across levels. JONSWAP/TMA uses 128 accepted seas per slope bin and the current dataset generator. Its pilot used an older adjustment and production solver.

When a reference fails we draw additional cases at the same steepness or in the same slope bin. Only M6 determines eligibility. The first successful references in draw order fill the deficit, so carrier and depth distributions can change with steepness. Failed surrogate or Craig–Sulem runs stay in the case files. The summary rows `new_below` and `new_above` isolate the expansion. The figures pool it with the pilot.

The first 512 draws per family yielded 488 Stokes, 380 Tanaka and 500 Benjamin–Feir references. Of the additional draws at the affected steepnesses, 29 of 39 Stokes, 160 of 309 Tanaka and 17 of 19 Benjamin–Feir passed. We retained 24, 132 and 12 in draw order within each level. For JONSWAP/TMA, 536 of 544 seas passed adjustment and production. All 512 selected seas passed M6. The case files include the first draws and retained replacements, so their row counts omit discarded draws.

The additional Benjamin–Feir controls span 0.055 to 0.130 in steps of 0.005. At each steepness we distribute 32 waves as evenly as possible across the carrier and sideband combinations allowed by the training sampler. The controls cover all 66 combinations across the full sweep. All 512 in-range draws completed with every method. They are separate from the 512 out-of-range reference cases.

The following results isolate the 512 new out-of-range references per family. Wins count cases with lower surrogate error than M3 among the available comparisons. Each ratio is the median of the casewise surrogate error divided by M3 error.

| Family | Below range, wins / comparisons | Median ratio | Above range, wins / comparisons | Median ratio |
| --- | ---: | ---: | ---: | ---: |
| Stokes | 0 / 256 | 60.35 | 236 / 255 | 0.192 |
| Tanaka, single crest | 16 / 256 | 2.951 | 256 / 256 | 0.117 |
| Benjamin–Feir | 0 / 256 | 4.456 | 243 / 243 | 0.0324 |
| JONSWAP/TMA | 161 / 256 | 0.708 | 256 / 256 | 0.0708 |

After building the pilot, run these commands from the repository root with the same CUDA library. The reference workers can run concurrently.

```bash
ood=scripts/steepness_ood.py
extra=outputs/fb384_projected/epoch10/activation_precision/steepness_T200/ood512/extra
families=(stokes tanaka benjamin_feir benjamin_feir_wide jonswap_tma)
JAX_PLATFORMS=cpu uv run --no-sync python "$ood" prepare stokes benjamin_feir benjamin_feir_wide
uv run --no-sync python "$ood" prepare tanaka jonswap_tma
controls=outputs/fb384_projected/epoch10/activation_precision/steepness_T200/controls
JAX_PLATFORMS=cpu uv run --no-sync python "$ood" controls benjamin_feir --out "$controls"
for worker in 0 1; do
    JAX_PLATFORMS=cpu uv run --no-sync python "$ood" reference "${families[@]}" --worker "$worker"
    JAX_PLATFORMS=cpu uv run --no-sync python "$ood" reference benjamin_feir --out "$controls" --worker "$worker"
done
uv run --no-sync python "$ood" replenish "${families[@]}"
for stage in model classical; do
    uv run --no-sync python "$ood" "$stage" benjamin_feir --out "$controls"
    for family in "${families[@]}"; do
        uv run --no-sync python "$ood" "$stage" "$family"
        if test -f "$extra/$family.npz"; then
            uv run --no-sync python "$ood" "$stage" "$family" --out "$extra"
        fi
    done
done
uv run --no-sync python final-paper-plots-chenliu/steepness.py
```

## Held-out comparisons

To reproduce the two panels from the repository root, use the epoch-10 checkpoint and the four Ada timing files in `outputs/ada_e10_timing_T200_exact_w128/`. The focused simulation saves every 40 steps and the hump simulation every 80. Both use $\Delta t=0.01$.

```bash
export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
tag=s004_c45_had0_normuon_fb_d384_e10_f32
for family in focused hump; do
    if [[ $family == focused ]]; then
        panel=outputs/focused_test_panel_32_T50
        horizon=50
        frames=126
    else
        panel=outputs/hump_shallow_test_panel_32_T200
        horizon=200
        frames=251
    fi
    uv run --no-sync scripts/build_test_panel.py --family "$family" --n-ics 32 --tmax "$horizon" --output "$panel"
    uv run --no-sync scripts/eval_classical_panel.py --families "$family" --frames "$frames" \
        --reference "$panel" --orders 1 2 3 4 5 --optimized --output "$panel/classical_optimized"
    uv run --no-sync scripts/eval_classical_panel.py --families "$family" --frames "$frames" \
        --reference "$panel" --orders --hero-nnet 64 --output "$panel/$tag" \
        --hero-run "outputs/c27_nested_b16_$tag" \
        --hero-checkpoint-dir "outputs/jonswap_slope_panel_20261114/${tag}_ckpts/epoch10"
    uv run --no-sync final-paper-plots/held_out_profiles.py --family "$family" --gpu 0
done
uv run --no-sync final-paper-plots/accuracy_vs_runtime.py --held-out
uv run --no-sync final-paper-plots-chenliu/build.py
```

## Long-time comparisons

The three pages of `long-time-comparisons.pdf` use the projected epoch-10 EMA. Each family has 1,024 initial conditions.

- Page one shows the percentage of all 4,096 test cases for which both $\eta$ and $\xi$ remain finite through each observation, spaced 0.8 time units apart. The green band spans the rollouts used to tune the surrogate, scored at $T=200$. Training snapshot times vary by family. A case leaves a method's curve at the first NaN or infinity for that method. At $T=1000$, the surrogate retains 3,789 cases and M1–M6 retain 3,808, 3,735, 3,672, 3,740, 3,644 and 3,619, respectively.
- Page two measures relative surface error against M6 on the intersection of cases passing all methods' checks through $T=1000$. This leaves 607 Stokes, 991 Tanaka, 929 Benjamin–Feir and 1,024 JONSWAP/TMA cases. M6 also requires finite Neumann data and relative Hamiltonian drift at most $10^{-3}$. Runtime in milliseconds per 1,000 steps is the median of three warm 20,000-step RTX 6000 Ada measurements divided by 20.
- Page three shows survival rates for M1–M6 and the surrogate. Each bar gives the percentage of all 1,024 initial conditions in that family for which both fields remain finite and depth stays positive at every saved time through $T=1000$. This criterion retains 627 Stokes, 999 Tanaka, 969 Benjamin–Feir and 1,024 JONSWAP/TMA trajectories for M6. The extra M6 checks on Neumann data and Hamiltonian drift apply only to the accuracy comparison.

`accuracy-vs-runtime-two-horizons.pdf` (manuscript Figure 2, full text width) shows the accuracy comparisons at $T=200$ and $T=1000$ side by side, with one row per family. The cases and medians are those of `accuracy-vs-runtime-1024.pdf` and `accuracy-vs-runtime-T1000.pdf`. Both columns give runtime in seconds per 20,000 steps, and each row shares one error scale. The committed PDF was drawn from the values plotted in those two figures. `long_time.py` redraws it from the results in `outputs/`.

For the manuscript, include `last-finite-times.tex` at full text width (6.5 inches). The snippet uses `graphicx` and reads `last-finite-times.pdf` from the graphics search path.

The surrogate and M6 times come from saved fields. Of the 530 M6 trajectories flagged by the broader reference checks, 53 remain finite. The compact M1–M5 archives combine loss of positive depth and loss of finiteness in one flag. For each of the 1,881 flagged trajectories we replayed the final segment on CPU to estimate the delay from the first failed check to the first nonfinite field. The delay was one saved interval in 35 cases and zero in the others. The first failed check shifted on replay in 49 M1, one M2 and two M3 cases. We therefore add the estimated delay to the original recorded time.

With the long panel, initial depths from the $T=200$ panel, reference tails and Ada timings in place, run the following from the repository root. The first command fills missing entries in `replay.csv`. The second caches the surrogate and M6 endpoints and M6 survival flags in `finite-frames.csv` and writes `runtime-T1000.csv` in the panel's `continuations` directory. Use `--collect` to refresh a cache that lacks `M6_survived`. The M6 row has a blank error field because M6 supplies the reference.

```bash
panel=outputs/fb384_projected/epoch10/activation_precision/test_panel_s004_1024_T1000
JAX_PLATFORMS=cpu uv run --no-sync python -m scripts.replay_finite_times "$panel" --workers 31
uv run --no-sync python final-paper-plots-chenliu/long_time.py
```
