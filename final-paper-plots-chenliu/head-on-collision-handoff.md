# HEADSOL laboratory comparison for the paper

Add a short subsection on the head-on collision of two solitary waves after
the numerical wave-profile comparisons. This is **one laboratory experiment**
with 16 recordings. The surrogate closely follows sixth-order Craig–Sulem
(M6) through the collision. Both solvers underestimate the largest observed crest.

## What to include

1. Use the [six-panel vector figure](profiles/head-on-collision.pdf) and the
   [LaTeX figure and caption](head-on-collision.tex). Preserve the `profiles/`
   directory relative to the manuscript or adjust the graphics path. Load
   `graphicx` and use `\input{head-on-collision}`. The label is
   `fig:head-on-collision`. A [PNG preview](profiles/head-on-collision.png)
   is available for review.
2. Use the [16-page comparison](profiles/head-on-collision-all-frames.pdf)
   for review or supplementary material. Each lower panel shows the signed
   surrogate minus M6 difference in micrometers.
3. Confirm the experimental citation or acknowledgment with the data
   provider before submission. The supplied archive gives no bibliographic
   reference. HEADSOL is the dataset label.

## Suggested manuscript text

```tex
We compared both solvers with laboratory measurements of two solitary
waves colliding head-on in water of depth $5$\,cm
(Fig.~\ref{fig:head-on-collision}). We used the two crest heights and
positions in the first recording to construct incoming Tanaka waves.
Both solvers started from the same surface elevation and velocity
potential. Across the 160 measurement positions in each of the 15
subsequent recordings, the root-mean-square discrepancy in surface
elevation was $0.508$\,mm for each solver relative to the measurements
and $0.122\,\mu\mathrm{m}$ between solvers. At $19.00957$\,s, the largest
recorded crest reached $2.642$\,cm at $x=179$\,cm. Evaluated at the
measurement positions, both solvers predicted a maximum of $2.429$\,cm
at $x=180$\,cm, about $8\%$ below the measured maximum.
```

## Methods and scoring notes

- Use the paper default, the projected FB384 epoch-10 weight EMA trained
  with weighted data loss and the impulse penalty. The laboratory comparison
  uses the same trained surrogate without fitting to later frames.
- At 18.29993 s, the left crest (1.063 cm at 126 cm) travels right and the
  right crest (1.217 cm at 235 cm) travels left. Their heights in depth
  units are 0.2126 and 0.2434. The Tanaka solutions supply the initial
  potential. Only the two measured crest heights and locations constrain
  the initial profiles, so the initial laboratory discrepancy is nonzero.
- The recordings span 18.29993–19.99876 s ($t^*=0$ to $23.79575$).
  With $h=0.05$ m and $g=9.81$ m/s², divide lengths by $h$ and elapsed
  time by $\sqrt{h/g}=0.07139216$ s. The solvers use $h=g=1$ on a
  64-depth periodic domain (320 cm), 1,024 grid points and Fourier modes
  through 128. Both take the same 754 GL2 steps, ending a step at each
  recording time. To represent still water, remove the uniform current
  introduced by periodizing the potential using its initial far-field
  slope. Apply this correction to both solutions without fitting shifts.
- The [frame table](head-on-collision-results.csv) gives the two time
  coordinates, panel letters, spatial RMS errors, and each profile's
  maximum and location on the 160 measured positions (100–259 cm in
  1 cm increments). Panels (a)–(f) show frames 1, 5, 6, 8, 12 and 16.
  The crest comparison uses sampled maxima, each at its own position.
- To recover each pooled RMS, square the corresponding RMS column for
  frames 2–16, take its arithmetic mean, then take the square root.
  Each of the 2,400 observations has equal weight despite irregular
  sampling times. The two laboratory columns are in **mm**. The
  solver-to-solver column is in **µm**.

The agreement between solvers shows that replacing the operator introduces
little additional discrepancy in this case. The measurements alone do not
identify the cause of the shared crest underestimate.
