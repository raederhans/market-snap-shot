# Session recovery, 2026-12-26

These files contain a retrospective calculation for 21 NYSE sessions from 2026-11-25 through 2026-12-24. The original archive contains 10 published sessions. Eleven were missed. This directory also holds a separate calculation for each of the 10 incomplete sessions. The original files, latest pointer and forward statistics are unchanged.

Keep each cross-section together. The percentiles depend on that day's eligible universe. A symbol present in an original file may be absent from its recalculation if the data provider no longer returns usable history. Do not append the supplemental rows to the original percentile pool or treat any of this directory as a live track record.

## Method

- Reuse the observed daily directory where available, including an archived preview for 2026-12-11. Other absent days use the nearest earlier observed directory. Membership can differ from the actual session.
- Truncate adjusted Yahoo Finance histories to each session close. Apply rules 1.1.0. Historical data may reflect later revisions. Alternate series, missing symbols and file checksums are recorded in the daily metadata. Only derived features are included.
- A returned row can still fail eligibility, for example due to incomplete history, price or trading volume. Missing means no row in that recalculation. The final two columns count only the original no-data failures and their matches in the new file, excluding original invalid bars.
- The separate outcomes use only originally published cohorts and the indicated session endpoints. Never carry a price through an unavailable endpoint. The windows and SHA-256 digests are in [outcomes.json](outcomes.json).

## Dated results

| Session | Directory | Original rows | Recalculated rows | Missing | Ranked | Original no data | Matched |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [2026-11-25](2026/2026-11-25.meta.json) | 2026-11-25 | 5640 | 5601 | 43 | 2620 | 0 | 0 |
| [2026-11-27](2026/2026-11-27.meta.json) | 2026-11-27 | 5614 | 5600 | 41 | 2618 | 0 | 0 |
| [2026-11-30](2026/2026-11-30.meta.json) | 2026-11-27 | - | 5603 | 38 | 2606 | - | - |
| [2026-12-01](2026/2026-12-01.meta.json) | 2026-11-27 | - | 5604 | 37 | 2613 | - | - |
| [2026-12-02](2026/2026-12-02.meta.json) | 2026-11-27 | - | 5609 | 32 | 2619 | - | - |
| [2026-12-03](2026/2026-12-03.meta.json) | 2026-12-03 | 5631 | 5604 | 31 | 2618 | 1 | 0 |
| [2026-12-04](2026/2026-12-04.meta.json) | 2026-12-03 | - | 5605 | 30 | 2611 | - | - |
| [2026-12-07](2026/2026-12-07.meta.json) | 2026-12-03 | - | 5606 | 29 | 2604 | - | - |
| [2026-12-08](2026/2026-12-08.meta.json) | 2026-12-08 | 5628 | 5607 | 24 | 2594 | 1 | 1 |
| [2026-12-09](2026/2026-12-09.meta.json) | 2026-12-09 | 5629 | 5611 | 21 | 2603 | 1 | 1 |
| [2026-12-10](2026/2026-12-10.meta.json) | 2026-12-10 | 5626 | 5610 | 19 | 2590 | 1 | 1 |
| [2026-12-11](2026/2026-12-11.meta.json) | 2026-12-11 | - | 5611 | 18 | 2591 | - | - |
| [2026-12-14](2026/2026-12-14.meta.json) | 2026-12-11 | - | 5614 | 15 | 2588 | - | - |
| [2026-12-15](2026/2026-12-15.meta.json) | 2026-12-11 | - | 5614 | 15 | 2588 | - | - |
| [2026-12-16](2026/2026-12-16.meta.json) | 2026-12-11 | - | 5615 | 14 | 2594 | - | - |
| [2026-12-17](2026/2026-12-17.meta.json) | 2026-12-17 | 5623 | 5614 | 11 | 2604 | 0 | 0 |
| [2026-12-18](2026/2026-12-18.meta.json) | 2026-12-17 | - | 5614 | 11 | 2624 | - | - |
| [2026-12-21](2026/2026-12-21.meta.json) | 2026-12-21 | 5559 | 5615 | 7 | 2634 | 62 | 62 |
| [2026-12-22](2026/2026-12-22.meta.json) | 2026-12-21 | - | 5616 | 6 | 2630 | - | - |
| [2026-12-23](2026/2026-12-23.meta.json) | 2026-12-23 | 5614 | 5616 | 1 | 2632 | 2 | 2 |
| [2026-12-24](2026/2026-12-24.meta.json) | 2026-12-24 | 5370 | 5616 | 1 | 2624 | 246 | 246 |

The recalculations contain 313 of 314 previously missing symbol-session pairs. NTH has no usable bar for 2026-12-03. AOMC on 2026-12-09 and RUBI on 2026-12-24 have rows but incomplete history. SVA failed bar validation. The original 2026-12-24 file had 2,509 ranked stocks and its recalculation has 2,624.

## Outcome coverage

| Published cohort | Horizon in sessions | Final session | Prior missing stocks | Recalculated missing stocks |
| --- | ---: | --- | ---: | ---: |
| 2026-11-25 | 20 | 2026-12-24 | 124 | 12 |
| 2026-11-27 | 5 | 2026-12-04 | No file | 9 |
| 2026-12-08 | 5 | 2026-12-15 | No file | 4 |
| 2026-12-09 | 5 | 2026-12-16 | No file | 4 |
| 2026-12-17 | 5 | 2026-12-24 | 117 | 2 |
