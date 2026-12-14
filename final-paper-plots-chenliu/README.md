# Paper figures

[Browse all 19 figures](all-figures.pdf) using the PDF bookmarks. Each figure also has a vector PDF and a 300 dpi PNG. The filenames mirror `final-paper-plots/`. Typography, line weights, and colors follow [Chen Liu’s scientific figure guide](https://github.com/ChenLiu-1996/figures4papers/tree/main/scientific-figure-making).

From the repository root, run `uv run --no-sync final-paper-plots-chenliu/build.py`. The build reads local data from `outputs/` and `paper-plots/plot-data.npz`. It recomputes the first-order Tanaka trajectory and the two mode-balance simulations on CPU.

- The Ada and H100 plots use the epoch-10 weight EMA. Each GPU runs the same 32 test cases per family for the surrogate's median terminal error. Both plots use the same classical errors. For runtime, each GPU runs one separate case per family three times after warmup. The plots show median wall-clock seconds to reach dimensionless time $T=200$. The time histories report means.
- The eight snapshot figures use the epoch-10 weight EMA. The near-median case ranks 17th out of 32 by increasing terminal error in each family. The severe cases and event times were selected from M6. Each inset magnifies the largest pointwise gap near the worst grid point using Fourier interpolation. The panel label reports relative L² error over the full surface. To regenerate the trajectories, run `uv run --no-sync final-paper-plots/profile_snapshots.py --gpu 0` once with and once without `--severe` before building this gallery.
- The Fourier bars show changes in fractional shares. The Tanaka translation plot shows a single wave compared with M6. The separate MLP plot shows the median-error example among completed cases.
- The two mode-balance figures (manuscript Figures 6–7) have no counterpart in `final-paper-plots/`. They follow one Benjamin–Feir run and one two-way JONSWAP/TMA sea at order six. They keep the 6.5 in layout drawn for the manuscript, with bold panel letters.
