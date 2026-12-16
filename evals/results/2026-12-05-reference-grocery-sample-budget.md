# Does the reference help?

Job `grocery-sample`, rows [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], arms image, card, none, 1 repeat(s), profile `budget`.

## Per arm

| Arm | Images | Code checks passed | Background / margin failed | Fill (mean ± sd) | Background luma sd | Passed everything | style_match failed | Extra objects (inspector) | Leaks (person) | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| `image` | 12 | 3 (25%) | 0 / 6 | 90% ± 4.2% | 0.6 | 3 of 12 | 0 | 0 (rows —) | not labelled | $0.802 |
| `card` | 12 | 0 (0%) | 0 / 9 | 92% ± 3.2% | 0.0 | 0 of 12 | 0 | 0 (rows —) | not labelled | $0.713 |
| `none` | 12 | 1 (8%) | 0 / 10 | 92% ± 4.1% | 0.0 | 1 of 12 | 0 | 0 (rows —) | not labelled | $0.702 |

## Pairwise style judgements (both orders)

| Question | Arms (a vs b) | Comparisons | a wins | b wins | Ties | Orders disagreed | First position picked |
|---|---|---|---|---|---|---|---|
| consistency | `card` vs `none` | 10 | 7 | 0 | 3 | 1 | 44% |
| consistency | `image` vs `card` | 10 | 7 | 0 | 3 | 3 | 35% |
| consistency | `image` vs `none` | 10 | 8 | 1 | 1 | 1 | 45% |
| fidelity | `card` vs `none` | 12 | 7 | 1 | 4 | 3 | 61% |
| fidelity | `image` vs `card` | 12 | 9 | 0 | 3 | 3 | 62% |
| fidelity | `image` vs `none` | 12 | 10 | 0 | 2 | 2 | 58% |

Leaks are not labelled yet: fill the `leaked` column of `leak-labels.csv` (yes/no) and run `shotwright eval reference-report` again.
