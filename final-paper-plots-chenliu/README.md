# Paper figures

The two wave-example figures use distinct selections of eight profiles. Each renderer reads its own archived `profiles/wave-profile-examples-data.npz` so both figures retain their original curves and labels.

[Browse all 20 figures](all-figures.pdf) using the PDF bookmarks. Each figure also has a vector PDF and a 300 dpi PNG. The filenames mirror `final-paper-plots/`. Typography, line weights, and colors follow [Chen Liu’s scientific figure guide](https://github.com/ChenLiu-1996/figures4papers/tree/main/scientific-figure-making).

From the repository root, run `uv run --no-sync final-paper-plots-chenliu/build.py`. The build reads local data from `outputs/` and `paper-plots/plot-data.npz`. It recomputes the first-order Tanaka trajectory and the two mode-balance simulations on CPU.

- The RTX 6000 Ada comparison uses the epoch-10 weight EMA and orders M1–M5 on 128 test cases per family. Both styles read the same per-family histories from `outputs/test_panel_s004_128_T200/`. The runtime plot shows the median surface error at $T=200$ and the median time of three warm runs on a separate case per family. The time histories show mean surface error and mean absolute relative Hamiltonian drift. The standalone H100 figures still use 32 cases per family and are outside this gallery.
- The eight snapshot figures use the epoch-10 weight EMA. The near-median case ranks 65th out of 128 by increasing terminal error in each family. The severe examples retain the original cases and event times selected from M6 independently of the new comparisons. Each inset magnifies the largest pointwise gap near the worst grid point using Fourier interpolation. The panel label reports relative L² error over the full surface. To regenerate the trajectories, run `uv run --no-sync final-paper-plots/profile_snapshots.py --gpu 0` once with and once without `--severe` before building this gallery.
- The held-out comparison pools the 16 finite-depth and 16 deep-water focused groups at $T=50$. Six of the 32 groups reach a crest of at least $1.25H_s$ by then, where $H_s$ is four times the initial standard deviation of the surface. The second panel shows 32 shallow-water Gaussian humps at $T=200$.
- The error is the median relative surface error against M6 with eightfold padding. All 32 focused references pass the energy and depth checks through $T=50$. In longer runs, cases 9 and 16 first exceed the relative energy tolerance of $10^{-3}$ at $t=54.4$ and have NaNs at $t=55.2$.
- The vertical line gives the runtime of unpadded M6. This solver produced NaNs in focused cases 10 and 24, first recorded at $t=38.4$ and $t=44.8$, respectively. Both panels use the same cost per 1,000 steps. We divide each of the four Ada benchmark times above by 20 and take the median across families.
- The focused profiles show the largest crest relative to initial significant wave height in each depth group through $T=50$. We select the case and saved time using padded M6 alone. The hump example ranks 17th of 32 by terminal surface error. Both styles read the same snapshots through `scripts/held_out_figures.py`.
- The Tanaka translation plot compares $G_0 + G_1$ with M6 for a single wave. The Fourier mode-share figure is archived in `temp-paper-plots/chenliu/`.
- The two mode-balance figures (manuscript Figures 6–7) have no counterpart in `final-paper-plots/`. They follow one Benjamin–Feir run and one two-way JONSWAP/TMA sea at order six. They keep the 6.5 in layout drawn for the manuscript, with bold panel letters.

## Expanded accuracy and runtime comparison

The separate 1,024-case figure uses the same RTX 6000 Ada timings as the 128-case figure. It reports median surface errors at $T=200$ over the valid trajectories for each method. M1 completed 1,020 Stokes cases. Every other comparison uses 1,024 cases per family. To regenerate the expanded figure from the project root, run

```bash
PYTHONPATH=final-paper-plots-chenliu uv run --no-sync python -c 'from comparisons import runtime; runtime(cases=1024)'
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
        --reference "$panel" --orders 1 2 3 4 5 6 --optimized --output "$panel/classical_optimized"
    uv run --no-sync scripts/eval_classical_panel.py --families "$family" --frames "$frames" \
        --reference "$panel" --orders --hero-nnet 64 --output "$panel/$tag" \
        --hero-run "outputs/c27_nested_b16_$tag" \
        --hero-checkpoint-dir "outputs/jonswap_slope_panel_20261114/${tag}_ckpts/epoch10"
    uv run --no-sync final-paper-plots/held_out_profiles.py --family "$family" --gpu 0
done
uv run --no-sync final-paper-plots/accuracy_vs_runtime.py --held-out
uv run --no-sync final-paper-plots-chenliu/build.py
```
