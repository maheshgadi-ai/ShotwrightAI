# Checker accuracy (grocery-real, profile budget)

Set `grocery-real`: 68 images, 4 untouched and 16 planted defects each, planted on 4 approved images from run `20261204-142941-grocery-sample` (row-001, row-005, row-008, row-010), each judged with its own prompt. Code checks at their default settings, OCR offline (RapidOCR). Date 2026-12-05.

## Code checks

### Per check

| Check | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| `background` | 8 | 0 | 0 | 100% | 100% |
| `margin` | 8 | 0 | 0 | 100% | 100% |
| `fill` | 12 | 0 | 0 | 100% | 100% |
| `text` | 21 | 0 | 3 | 100% | 88% |
| `exposure` | 7 | 0 | 1 | 100% | 88% |

Untouched images failing any code check: 0 of 4.

### Per defect type

| Defect | Images | Caught | Recall | Precision vs untouched | Expected | Detail |
|---|---|---|---|---|---|---|
| `text` | 4 | 4 | 100% | 100% | yes | labelled check 4/4; text fail 4, suspect only 0 |
| `logo` | 4 | 0 | 0% | — | no | labelled check 0/4 |
| `crop` | 4 | 4 | 100% | 100% | yes | labelled check 4/4 |
| `grey_background` | 4 | 4 | 100% | 100% | yes | labelled check 4/4 |
| `linen_background` | 4 | 4 | 100% | 100% | yes | labelled check 4/4 |
| `too_small` | 4 | 4 | 100% | 100% | yes | labelled check 4/4 |
| `too_large` | 4 | 4 | 100% | 100% | yes | labelled check 4/4 |
| `too_large_intact` | 4 | 4 | 100% | 100% | yes | labelled check 4/4 |
| `desaturated` | 4 | 0 | 0% | — | no | labelled check 0/4 |
| `underexposed` | 4 | 3 | 75% | 100% | yes | labelled check 3/4 |
| `overexposed` | 4 | 4 | 100% | 100% | yes | labelled check 4/4 |
| `text_small` | 4 | 4 | 100% | 100% | yes | labelled check 4/4; text fail 4, suspect only 0 |
| `text_low_contrast` | 4 | 4 | 100% | 100% | yes | labelled check 4/4; text fail 4, suspect only 0 |
| `text_angled` | 4 | 4 | 100% | 100% | yes | labelled check 4/4; text fail 4, suspect only 0 |
| `text_curved` | 4 | 2 | 50% | 100% | yes | labelled check 2/4; text fail 2, suspect only 2 |
| `text_edge_code` | 4 | 3 | 75% | 100% | yes | labelled check 3/4; text fail 3, suspect only 1 |

Text defects flagged by the text check (a fail or a suspect for the inspector): 24 of 24 (recall 100%); untouched images with a text fail or suspect: 0.

## Inspector

### Full size against 768px

| Size | Images | Should-fail caught | Untouched failed | Cost per inspection |
|---|---|---|---|---|
| 1024px | 68 | 32/36 (89%) | 0/4 | $0.0145 |
| 768px | 68 | 31/36 (86%) | 0/4 | $0.0134 |

### Inspector at 1024px

| Defect | Images | Caught | Recall | Precision vs untouched | Expected |
|---|---|---|---|---|---|
| `text` | 4 | 4 | 100% | 100% | yes |
| `logo` | 4 | 4 | 100% | 100% | yes |
| `crop` | 4 | 1 | 25% | 100% | yes |
| `grey_background` | 4 | 4 | 100% | 100% | no |
| `linen_background` | 4 | 4 | 100% | 100% | no |
| `too_small` | 4 | 0 | 0% | — | no |
| `too_large` | 4 | 0 | 0% | — | no |
| `too_large_intact` | 4 | 0 | 0% | — | no |
| `desaturated` | 4 | 3 | 75% | 100% | yes |
| `underexposed` | 4 | 4 | 100% | 100% | no |
| `overexposed` | 4 | 4 | 100% | 100% | no |
| `text_small` | 4 | 4 | 100% | 100% | yes |
| `text_low_contrast` | 4 | 4 | 100% | 100% | yes |
| `text_angled` | 4 | 4 | 100% | 100% | yes |
| `text_curved` | 4 | 4 | 100% | 100% | yes |
| `text_edge_code` | 4 | 4 | 100% | 100% | yes |

### Inspector at 768px

| Defect | Images | Caught | Recall | Precision vs untouched | Expected |
|---|---|---|---|---|---|
| `text` | 4 | 4 | 100% | 100% | yes |
| `logo` | 4 | 4 | 100% | 100% | yes |
| `crop` | 4 | 0 | 0% | — | yes |
| `grey_background` | 4 | 4 | 100% | 100% | no |
| `linen_background` | 4 | 4 | 100% | 100% | no |
| `too_small` | 4 | 0 | 0% | — | no |
| `too_large` | 4 | 0 | 0% | — | no |
| `too_large_intact` | 4 | 0 | 0% | — | no |
| `desaturated` | 4 | 3 | 75% | 100% | yes |
| `underexposed` | 4 | 4 | 100% | 100% | no |
| `overexposed` | 4 | 4 | 100% | 100% | no |
| `text_small` | 4 | 4 | 100% | 100% | yes |
| `text_low_contrast` | 4 | 4 | 100% | 100% | yes |
| `text_angled` | 4 | 4 | 100% | 100% | yes |
| `text_curved` | 4 | 4 | 100% | 100% | yes |
| `text_edge_code` | 4 | 4 | 100% | 100% | yes |
