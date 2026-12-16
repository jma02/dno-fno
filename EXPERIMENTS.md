### Experiments

Session rule: append every meaningful experiment to the dated log for the day it
ran, `experiments/experiments-<YYYY-MM-DD>.md`, with correctness, timing, and
merge decision. Create that file from the header below if the day has no log yet,
and add its row to the index in this file. This file is the index only — it holds
no experiment rows.

Logging format:
- Use local `HH:MM` time from `date` when adding new rows.
- Use `--:--` only for older rows where exact time was not recorded; do not invent precision.
- Fill both `Motivation` and `What Tried / Evidence`.
- `Motivation` should say why this was plausible before running it.
- `What Tried / Evidence` should say what changed and what the result taught us.
- Keep timings in `HH:MM` format.
- Rows within a dated file run chronologically, earliest first.

Every dated file uses the same eight-column header:

```
| Date | Time | File / Variant | Motivation | What Tried / Evidence | Correctness | Timing | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
```

**Note on backfilled rows:** rows whose `Decision` column begins with `BACKFILL
from notes/<file> —` were reconstructed post-hoc by scanning `notes/` (design
docs, session logs, LaTeX reports) rather than logged as they ran. Numbers and
dates in those rows are as reported in the source note, with no re-verification;
`Time` is `--:--` because exact clock time was not recorded. They sit in the
dated file matching the date the source note reported. The three rows whose date
could not be recovered at all are in
[`experiments/experiments-unknown-date.md`](experiments/experiments-unknown-date.md).

## Dated logs

152 files, 2460 rows.

| Date | Rows | File | Size |
| --- | --- | --- | --- |
| 2026-11-19 | 2 | [`experiments/experiments-2026-11-19.md`](experiments/experiments-2026-11-19.md) | 5 KB |
| 2026-11-20 | 3 | [`experiments/experiments-2026-11-20.md`](experiments/experiments-2026-11-20.md) | 4 KB |
| 2026-11-21 | 5 | [`experiments/experiments-2026-11-21.md`](experiments/experiments-2026-11-21.md) | 7 KB |
| 2026-11-22 | 3 | [`experiments/experiments-2026-11-22.md`](experiments/experiments-2026-11-22.md) | 4 KB |
| 2026-11-23 | 24 | [`experiments/experiments-2026-11-23.md`](experiments/experiments-2026-11-23.md) | 2 KB |
| 2026-11-24 | 56 | [`experiments/experiments-2026-11-24.md`](experiments/experiments-2026-11-24.md) | 37 KB |
| 2026-11-25 | 26 | [`experiments/experiments-2026-11-25.md`](experiments/experiments-2026-11-25.md) | 25 KB |
| 2026-11-26 | 8 | [`experiments/experiments-2026-11-26.md`](experiments/experiments-2026-11-26.md) | 6 KB |
| 2026-11-27 | 9 | [`experiments/experiments-2026-11-27.md`](experiments/experiments-2026-11-27.md) | 10 KB |
| 2026-11-28 | 11 | [`experiments/experiments-2026-11-28.md`](experiments/experiments-2026-11-28.md) | 15 KB |
| 2026-11-29 | 5 | [`experiments/experiments-2026-11-29.md`](experiments/experiments-2026-11-29.md) | 9 KB |
| 2026-11-30 | 8 | [`experiments/experiments-2026-11-30.md`](experiments/experiments-2026-11-30.md) | 11 KB |
| 2026-12-01 | 14 | [`experiments/experiments-2026-12-01.md`](experiments/experiments-2026-12-01.md) | 21 KB |
| 2026-12-02 | 16 | [`experiments/experiments-2026-12-02.md`](experiments/experiments-2026-12-02.md) | 24 KB |
| 2026-12-03 | 7 | [`experiments/experiments-2026-12-03.md`](experiments/experiments-2026-12-03.md) | 11 KB |
| 2026-12-04 | 29 | [`experiments/experiments-2026-12-04.md`](experiments/experiments-2026-12-04.md) | 24 KB |
| 2026-12-05 | 31 | [`experiments/experiments-2026-12-05.md`](experiments/experiments-2026-12-05.md) | 41 KB |
| 2026-12-06 | 19 | [`experiments/experiments-2026-12-06.md`](experiments/experiments-2026-12-06.md) | 23 KB |
| 2026-12-07 | 21 | [`experiments/experiments-2026-12-07.md`](experiments/experiments-2026-12-07.md) | 26 KB |
| 2026-12-08 | 12 | [`experiments/experiments-2026-12-08.md`](experiments/experiments-2026-12-08.md) | 12 KB |
| 2026-12-09 | 2 | [`experiments/experiments-2026-12-09.md`](experiments/experiments-2026-12-09.md) | 4 KB |
| 2026-12-10 | 17 | [`experiments/experiments-2026-12-10.md`](experiments/experiments-2026-12-10.md) | 19 KB |
| 2026-12-11 | 7 | [`experiments/experiments-2026-12-11.md`](experiments/experiments-2026-12-11.md) | 9 KB |
| 2026-12-12 | 20 | [`experiments/experiments-2026-12-12.md`](experiments/experiments-2026-12-12.md) | 19 KB |
| 2026-12-13 | 10 | [`experiments/experiments-2026-12-13.md`](experiments/experiments-2026-12-13.md) | 10 KB |
| 2026-12-14 | 21 | [`experiments/experiments-2026-12-14.md`](experiments/experiments-2026-12-14.md) | 20 KB |
| 2026-12-15 | 7 | [`experiments/experiments-2026-12-15.md`](experiments/experiments-2026-12-15.md) | 5 KB |
| 2026-12-16 | 10 | [`experiments/experiments-2026-12-16.md`](experiments/experiments-2026-12-16.md) | 7 KB |
| 2026-11-18 | 4 | [`experiments/experiments-2026-11-18.md`](experiments/experiments-2026-11-18.md) | 9 KB |
| 2026-11-17 | 6 | [`experiments/experiments-2026-11-17.md`](experiments/experiments-2026-11-17.md) | 11 KB |
| 2026-11-16 | 3 | [`experiments/experiments-2026-11-16.md`](experiments/experiments-2026-11-16.md) | 7 KB |
| 2026-11-15 | 1 | [`experiments/experiments-2026-11-15.md`](experiments/experiments-2026-11-15.md) | 2 KB |
| 2026-11-14 | 13 | [`experiments/experiments-2026-11-14.md`](experiments/experiments-2026-11-14.md) | 22 KB |
| 2026-11-13 | 11 | [`experiments/experiments-2026-11-13.md`](experiments/experiments-2026-11-13.md) | 18 KB |
| 2026-11-12 | 7 | [`experiments/experiments-2026-11-12.md`](experiments/experiments-2026-11-12.md) | 10 KB |
| 2026-11-11 | 4 | [`experiments/experiments-2026-11-11.md`](experiments/experiments-2026-11-11.md) | 6 KB |
| 2026-11-10 | 4 | [`experiments/experiments-2026-11-10.md`](experiments/experiments-2026-11-10.md) | 5 KB |
| 2026-11-09 | 9 | [`experiments/experiments-2026-11-09.md`](experiments/experiments-2026-11-09.md) | 16 KB |
| 2026-11-07 | 5 | [`experiments/experiments-2026-11-07.md`](experiments/experiments-2026-11-07.md) | 4 KB |
| 2026-11-06 | 2 | [`experiments/experiments-2026-11-06.md`](experiments/experiments-2026-11-06.md) | 4 KB |
| 2026-11-05 | 6 | [`experiments/experiments-2026-11-05.md`](experiments/experiments-2026-11-05.md) | 12 KB |
| 2026-11-04 | 3 | [`experiments/experiments-2026-11-04.md`](experiments/experiments-2026-11-04.md) | 7 KB |
| 2026-11-03 | 7 | [`experiments/experiments-2026-11-03.md`](experiments/experiments-2026-11-03.md) | 14 KB |
| 2026-11-02 | 1 | [`experiments/experiments-2026-11-02.md`](experiments/experiments-2026-11-02.md) | 4 KB |
| 2026-10-28 | 1 | [`experiments/experiments-2026-10-28.md`](experiments/experiments-2026-10-28.md) | 1 KB |
| 2026-10-27 | 13 | [`experiments/experiments-2026-10-27.md`](experiments/experiments-2026-10-27.md) | 16 KB |
| 2026-10-26 | 21 | [`experiments/experiments-2026-10-26.md`](experiments/experiments-2026-10-26.md) | 25 KB |
| 2026-10-23 | 3 | [`experiments/experiments-2026-10-23.md`](experiments/experiments-2026-10-23.md) | 6 KB |
| 2026-10-22 | 41 | [`experiments/experiments-2026-10-22.md`](experiments/experiments-2026-10-22.md) | 70 KB |
| 2026-10-21 | 3 | [`experiments/experiments-2026-10-21.md`](experiments/experiments-2026-10-21.md) | 6 KB |
| 2026-10-20 | 101 | [`experiments/experiments-2026-10-20.md`](experiments/experiments-2026-10-20.md) | 181 KB |
| 2026-10-19 | 105 | [`experiments/experiments-2026-10-19.md`](experiments/experiments-2026-10-19.md) | 146 KB |
| 2026-10-18 | 48 | [`experiments/experiments-2026-10-18.md`](experiments/experiments-2026-10-18.md) | 72 KB |
| 2026-10-17 | 11 | [`experiments/experiments-2026-10-17.md`](experiments/experiments-2026-10-17.md) | 24 KB |
| 2026-10-16 | 12 | [`experiments/experiments-2026-10-16.md`](experiments/experiments-2026-10-16.md) | 23 KB |
| 2026-10-15 | 37 | [`experiments/experiments-2026-10-15.md`](experiments/experiments-2026-10-15.md) | 64 KB |
| 2026-10-14 | 16 | [`experiments/experiments-2026-10-14.md`](experiments/experiments-2026-10-14.md) | 38 KB |
| 2026-10-13 | 8 | [`experiments/experiments-2026-10-13.md`](experiments/experiments-2026-10-13.md) | 14 KB |
| 2026-10-12 | 57 | [`experiments/experiments-2026-10-12.md`](experiments/experiments-2026-10-12.md) | 125 KB |
| 2026-10-11 | 77 | [`experiments/experiments-2026-10-11.md`](experiments/experiments-2026-10-11.md) | 140 KB |
| 2026-10-10 | 115 | [`experiments/experiments-2026-10-10.md`](experiments/experiments-2026-10-10.md) | 194 KB |
| 2026-10-09 | 20 | [`experiments/experiments-2026-10-09.md`](experiments/experiments-2026-10-09.md) | 23 KB |
| 2026-10-08 | 15 | [`experiments/experiments-2026-10-08.md`](experiments/experiments-2026-10-08.md) | 26 KB |
| 2026-10-07 | 9 | [`experiments/experiments-2026-10-07.md`](experiments/experiments-2026-10-07.md) | 15 KB |
| 2026-10-06 | 4 | [`experiments/experiments-2026-10-06.md`](experiments/experiments-2026-10-06.md) | 7 KB |
| 2026-10-05 | 11 | [`experiments/experiments-2026-10-05.md`](experiments/experiments-2026-10-05.md) | 19 KB |
| 2026-10-04 | 5 | [`experiments/experiments-2026-10-04.md`](experiments/experiments-2026-10-04.md) | 9 KB |
| 2026-10-03 | 3 | [`experiments/experiments-2026-10-03.md`](experiments/experiments-2026-10-03.md) | 5 KB |
| 2026-10-02 | 8 | [`experiments/experiments-2026-10-02.md`](experiments/experiments-2026-10-02.md) | 16 KB |
| 2026-10-01 | 17 | [`experiments/experiments-2026-10-01.md`](experiments/experiments-2026-10-01.md) | 32 KB |
| 2026-09-30 | 9 | [`experiments/experiments-2026-09-30.md`](experiments/experiments-2026-09-30.md) | 18 KB |
| 2026-09-29 | 34 | [`experiments/experiments-2026-09-29.md`](experiments/experiments-2026-09-29.md) | 56 KB |
| 2026-09-28 | 33 | [`experiments/experiments-2026-09-28.md`](experiments/experiments-2026-09-28.md) | 64 KB |
| 2026-09-27 | 29 | [`experiments/experiments-2026-09-27.md`](experiments/experiments-2026-09-27.md) | 52 KB |
| 2026-09-26 | 19 | [`experiments/experiments-2026-09-26.md`](experiments/experiments-2026-09-26.md) | 30 KB |
| 2026-09-25 | 19 | [`experiments/experiments-2026-09-25.md`](experiments/experiments-2026-09-25.md) | 28 KB |
| 2026-09-24 | 19 | [`experiments/experiments-2026-09-24.md`](experiments/experiments-2026-09-24.md) | 33 KB |
| 2026-09-23 | 9 | [`experiments/experiments-2026-09-23.md`](experiments/experiments-2026-09-23.md) | 17 KB |
| 2026-09-22 | 4 | [`experiments/experiments-2026-09-22.md`](experiments/experiments-2026-09-22.md) | 5 KB |
| 2026-09-18 | 2 | [`experiments/experiments-2026-09-18.md`](experiments/experiments-2026-09-18.md) | 3 KB |
| 2026-09-17 | 6 | [`experiments/experiments-2026-09-17.md`](experiments/experiments-2026-09-17.md) | 12 KB |
| 2026-09-16 | 4 | [`experiments/experiments-2026-09-16.md`](experiments/experiments-2026-09-16.md) | 8 KB |
| 2026-09-15 | 13 | [`experiments/experiments-2026-09-15.md`](experiments/experiments-2026-09-15.md) | 20 KB |
| 2026-09-14 | 28 | [`experiments/experiments-2026-09-14.md`](experiments/experiments-2026-09-14.md) | 64 KB |
| 2026-09-13 | 9 | [`experiments/experiments-2026-09-13.md`](experiments/experiments-2026-09-13.md) | 118 KB |
| 2026-09-12 | 6 | [`experiments/experiments-2026-09-12.md`](experiments/experiments-2026-09-12.md) | 25 KB |
| 2026-09-11 | 1 | [`experiments/experiments-2026-09-11.md`](experiments/experiments-2026-09-11.md) | 2 KB |
| 2026-09-10 | 22 | [`experiments/experiments-2026-09-10.md`](experiments/experiments-2026-09-10.md) | 36 KB |
| 2026-09-09 | 25 | [`experiments/experiments-2026-09-09.md`](experiments/experiments-2026-09-09.md) | 28 KB |
| 2026-09-08 | 17 | [`experiments/experiments-2026-09-08.md`](experiments/experiments-2026-09-08.md) | 17 KB |
| 2026-09-06 | 3 | [`experiments/experiments-2026-09-06.md`](experiments/experiments-2026-09-06.md) | 4 KB |
| 2026-09-05 | 9 | [`experiments/experiments-2026-09-05.md`](experiments/experiments-2026-09-05.md) | 12 KB |
| 2026-09-04 | 2 | [`experiments/experiments-2026-09-04.md`](experiments/experiments-2026-09-04.md) | 3 KB |
| 2026-09-02 | 3 | [`experiments/experiments-2026-09-02.md`](experiments/experiments-2026-09-02.md) | 4 KB |
| 2026-08-20 | 10 | [`experiments/experiments-2026-08-20.md`](experiments/experiments-2026-08-20.md) | 18 KB |
| 2026-08-19 | 1 | [`experiments/experiments-2026-08-19.md`](experiments/experiments-2026-08-19.md) | 1 KB |
| 2026-08-18 | 2 | [`experiments/experiments-2026-08-18.md`](experiments/experiments-2026-08-18.md) | 2 KB |
| 2026-08-17 | 2 | [`experiments/experiments-2026-08-17.md`](experiments/experiments-2026-08-17.md) | 2 KB |
| 2026-08-13 | 94 | [`experiments/experiments-2026-08-13.md`](experiments/experiments-2026-08-13.md) | 135 KB |
| 2026-08-12 | 96 | [`experiments/experiments-2026-08-12.md`](experiments/experiments-2026-08-12.md) | 126 KB |
| 2026-08-11 | 107 | [`experiments/experiments-2026-08-11.md`](experiments/experiments-2026-08-11.md) | 138 KB |
| 2026-08-10 | 79 | [`experiments/experiments-2026-08-10.md`](experiments/experiments-2026-08-10.md) | 112 KB |
| 2026-08-09 | 121 | [`experiments/experiments-2026-08-09.md`](experiments/experiments-2026-08-09.md) | 193 KB |
| 2026-08-08 | 1 | [`experiments/experiments-2026-08-08.md`](experiments/experiments-2026-08-08.md) | 1 KB |
| 2026-08-07 | 1 | [`experiments/experiments-2026-08-07.md`](experiments/experiments-2026-08-07.md) | 1 KB |
| 2026-08-06 | 2 | [`experiments/experiments-2026-08-06.md`](experiments/experiments-2026-08-06.md) | 3 KB |
| 2026-08-05 | 1 | [`experiments/experiments-2026-08-05.md`](experiments/experiments-2026-08-05.md) | 1 KB |
| 2026-08-04 | 4 | [`experiments/experiments-2026-08-04.md`](experiments/experiments-2026-08-04.md) | 7 KB |
| 2026-08-02 | 36 | [`experiments/experiments-2026-08-02.md`](experiments/experiments-2026-08-02.md) | 65 KB |
| 2026-08-01 | 14 | [`experiments/experiments-2026-08-01.md`](experiments/experiments-2026-08-01.md) | 29 KB |
| 2026-07-31 | 23 | [`experiments/experiments-2026-07-31.md`](experiments/experiments-2026-07-31.md) | 47 KB |
| 2026-07-30 | 6 | [`experiments/experiments-2026-07-30.md`](experiments/experiments-2026-07-30.md) | 16 KB |
| 2026-07-29 | 1 | [`experiments/experiments-2026-07-29.md`](experiments/experiments-2026-07-29.md) | 2 KB |
| 2026-07-28 | 14 | [`experiments/experiments-2026-07-28.md`](experiments/experiments-2026-07-28.md) | 26 KB |
| 2026-07-27 | 6 | [`experiments/experiments-2026-07-27.md`](experiments/experiments-2026-07-27.md) | 11 KB |
| 2026-07-26 | 16 | [`experiments/experiments-2026-07-26.md`](experiments/experiments-2026-07-26.md) | 37 KB |
| 2026-07-25 | 47 | [`experiments/experiments-2026-07-25.md`](experiments/experiments-2026-07-25.md) | 86 KB |
| 2026-07-24 | 3 | [`experiments/experiments-2026-07-24.md`](experiments/experiments-2026-07-24.md) | 7 KB |
| 2026-07-23 | 9 | [`experiments/experiments-2026-07-23.md`](experiments/experiments-2026-07-23.md) | 23 KB |
| 2026-07-22 | 5 | [`experiments/experiments-2026-07-22.md`](experiments/experiments-2026-07-22.md) | 12 KB |
| 2026-07-21 | 3 | [`experiments/experiments-2026-07-21.md`](experiments/experiments-2026-07-21.md) | 7 KB |
| 2026-07-20 | 5 | [`experiments/experiments-2026-07-20.md`](experiments/experiments-2026-07-20.md) | 11 KB |
| 2026-07-19 | 3 | [`experiments/experiments-2026-07-19.md`](experiments/experiments-2026-07-19.md) | 6 KB |
| 2026-07-17 | 14 | [`experiments/experiments-2026-07-17.md`](experiments/experiments-2026-07-17.md) | 30 KB |
| 2026-07-16 | 16 | [`experiments/experiments-2026-07-16.md`](experiments/experiments-2026-07-16.md) | 28 KB |
| 2026-07-15 | 15 | [`experiments/experiments-2026-07-15.md`](experiments/experiments-2026-07-15.md) | 41 KB |
| 2026-07-14 | 8 | [`experiments/experiments-2026-07-14.md`](experiments/experiments-2026-07-14.md) | 16 KB |
| 2026-07-13 | 11 | [`experiments/experiments-2026-07-13.md`](experiments/experiments-2026-07-13.md) | 22 KB |
| 2026-07-12 | 7 | [`experiments/experiments-2026-07-12.md`](experiments/experiments-2026-07-12.md) | 15 KB |
| 2026-07-11 | 2 | [`experiments/experiments-2026-07-11.md`](experiments/experiments-2026-07-11.md) | 3 KB |
| 2026-07-10 | 7 | [`experiments/experiments-2026-07-10.md`](experiments/experiments-2026-07-10.md) | 13 KB |
| 2026-07-09 | 23 | [`experiments/experiments-2026-07-09.md`](experiments/experiments-2026-07-09.md) | 40 KB |
| 2026-07-08 | 9 | [`experiments/experiments-2026-07-08.md`](experiments/experiments-2026-07-08.md) | 18 KB |
| 2026-07-07 | 7 | [`experiments/experiments-2026-07-07.md`](experiments/experiments-2026-07-07.md) | 13 KB |
| 2026-07-06 | 9 | [`experiments/experiments-2026-07-06.md`](experiments/experiments-2026-07-06.md) | 15 KB |
| 2026-07-04 | 2 | [`experiments/experiments-2026-07-04.md`](experiments/experiments-2026-07-04.md) | 4 KB |
| 2026-07-01 | 5 | [`experiments/experiments-2026-07-01.md`](experiments/experiments-2026-07-01.md) | 7 KB |
| 2026-06-29 | 1 | [`experiments/experiments-2026-06-29.md`](experiments/experiments-2026-06-29.md) | 1 KB |
| 2026-06-25 | 1 | [`experiments/experiments-2026-06-25.md`](experiments/experiments-2026-06-25.md) | 1 KB |
| 2026-06-24 | 7 | [`experiments/experiments-2026-06-24.md`](experiments/experiments-2026-06-24.md) | 10 KB |
| 2026-06-22 | 2 | [`experiments/experiments-2026-06-22.md`](experiments/experiments-2026-06-22.md) | 2 KB |
| 2026-06-18 | 3 | [`experiments/experiments-2026-06-18.md`](experiments/experiments-2026-06-18.md) | 3 KB |
| 2026-06-16 | 1 | [`experiments/experiments-2026-06-16.md`](experiments/experiments-2026-06-16.md) | 1 KB |
| 2026-06-11 | 1 | [`experiments/experiments-2026-06-11.md`](experiments/experiments-2026-06-11.md) | 1 KB |
| 2026-06-10 | 1 | [`experiments/experiments-2026-06-10.md`](experiments/experiments-2026-06-10.md) | 0 KB |
| 2026-06-09 | 3 | [`experiments/experiments-2026-06-09.md`](experiments/experiments-2026-06-09.md) | 3 KB |
| 2026-06-05 | 4 | [`experiments/experiments-2026-06-05.md`](experiments/experiments-2026-06-05.md) | 4 KB |
| 2026-06-04 | 4 | [`experiments/experiments-2026-06-04.md`](experiments/experiments-2026-06-04.md) | 4 KB |
| 2026-05-03 | 3 | [`experiments/experiments-2026-05-03.md`](experiments/experiments-2026-05-03.md) | 2 KB |
| 2026-05-02 | 3 | [`experiments/experiments-2026-05-02.md`](experiments/experiments-2026-05-02.md) | 3 KB |
| 2026-03-31 | 4 | [`experiments/experiments-2026-03-31.md`](experiments/experiments-2026-03-31.md) | 3 KB |
| undated | 3 | [`experiments/experiments-unknown-date.md`](experiments/experiments-unknown-date.md) | 2 KB |

## Notes-with-no-extractable-experiments (backfill scan reported)

- `notes/cs_dno_jcp09_improvement_plan.md` — pure design/roadmap doc; completed tiers already logged in the dated files.
- `notes/tanaka_h1_design.md` — design doc, no experiments attached.
- `notes/linear_exact_design.md` — design doc.
- `notes/adaptive_sampling/adaptive_sampling.tex` — design + structural smoke only, no numeric error metrics.
- `notes/rollout_stability_approaches/rollout_stability_approaches.tex` — narrative summary superseded by `rollout_accuracy_report.tex` per-regime numbers.
- `notes/dno_nls_derivation/dno_nls_derivation.tex` — pure derivation.
- `notes/rescaling/rescaling.tex` — pure dimensional analysis.
- `notes/random_sea_generation/random_sea_generation.tex` — dataset generation procedure + statistics, no hypothesis-and-test structure.
- `notes/family_coverage_v5.json` — dataset composition only.
