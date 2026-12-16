# Checker accuracy: code checks (synthetic)

Set `synthetic`: 102 images, 6 untouched and 16 planted defects each, planted on 6 synthetic studio images. Code checks at their default settings, OCR offline (RapidOCR). Date 2026-12-05.

### Per check

| Check | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| `background` | 12 | 0 | 0 | 100% | 100% |
| `margin` | 12 | 0 | 0 | 100% | 100% |
| `fill` | 18 | 0 | 0 | 100% | 100% |
| `text` | 30 | 0 | 6 | 100% | 83% |
| `exposure` | 12 | 0 | 0 | 100% | 100% |

Untouched images failing any code check: 0 of 6.

### Per defect type

| Defect | Images | Caught | Recall | Precision vs untouched | Expected | Detail |
|---|---|---|---|---|---|---|
| `text` | 6 | 6 | 100% | 100% | yes | labelled check 6/6; text fail 6, suspect only 0 |
| `logo` | 6 | 0 | 0% | — | no | labelled check 0/6 |
| `crop` | 6 | 6 | 100% | 100% | yes | labelled check 6/6 |
| `grey_background` | 6 | 6 | 100% | 100% | yes | labelled check 6/6 |
| `linen_background` | 6 | 6 | 100% | 100% | yes | labelled check 6/6 |
| `too_small` | 6 | 6 | 100% | 100% | yes | labelled check 6/6 |
| `too_large` | 6 | 6 | 100% | 100% | yes | labelled check 6/6 |
| `too_large_intact` | 6 | 6 | 100% | 100% | yes | labelled check 6/6 |
| `desaturated` | 6 | 0 | 0% | — | no | labelled check 0/6 |
| `underexposed` | 6 | 6 | 100% | 100% | yes | labelled check 6/6 |
| `overexposed` | 6 | 6 | 100% | 100% | yes | labelled check 6/6 |
| `text_small` | 6 | 6 | 100% | 100% | yes | labelled check 6/6; text fail 6, suspect only 0 |
| `text_low_contrast` | 6 | 6 | 100% | 100% | yes | labelled check 6/6; text fail 6, suspect only 0 |
| `text_angled` | 6 | 6 | 100% | 100% | yes | labelled check 6/6; text fail 6, suspect only 0 |
| `text_curved` | 6 | 2 | 33% | 100% | yes | labelled check 2/6; text fail 2, suspect only 3 |
| `text_edge_code` | 6 | 4 | 67% | 100% | yes | labelled check 4/6; text fail 4, suspect only 0 |

Text defects flagged by the text check (a fail or a suspect for the inspector): 33 of 36 (recall 92%); untouched images with a text fail or suspect: 0.
