# Paper figures

[Browse all 17 figures](all-figures.pdf) using the PDF bookmarks. Each figure also has a vector PDF and a 300 dpi PNG. The filenames mirror `final-paper-plots/`. Typography, line weights, and colors follow [Chen Liu’s scientific figure guide](https://github.com/ChenLiu-1996/figures4papers/tree/main/scientific-figure-making).

From the repository root, run `uv run --no-sync final-paper-plots-chenliu/build.py`. The build reads local data from `outputs/` and `paper-plots/plot-data.npz`. It recomputes the first-order Tanaka trajectory on CPU.

The figures retain their original runs and statistics.

- The Ada timing plot reports median terminal errors for the epoch-10 model. The H100 plot uses its own model evaluation and timings. The time histories report means. Wall-clock runtimes are in seconds and simulation time is dimensionless.
- The eight snapshot figures use epoch 3. Each inset magnifies the largest pointwise gap near the worst grid point using Fourier interpolation. The panel label reports relative L² error over the full surface.
- The Fourier bars show changes in fractional shares. The Tanaka translation plot shows a single wave compared with M6. The separate MLP plot shows the median-error example among completed cases.
