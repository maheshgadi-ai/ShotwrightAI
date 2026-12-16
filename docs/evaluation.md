# Evaluation

ShotwrightAI is evaluated on four questions: do the checks catch what they should, how does
a real batch go, does the reference image actually help, and how often does the reference leak
its own objects into the images? This document gives the method for each. Every evaluation
writes a Markdown report and its numbers as JSON to `evals/results/<date>-<name>.md`.

| Evaluation | Command | Billed |
|---|---|---|
| Build a labelled set | `shotwright eval defects <set> [--run <run> --rows 1,5,8,10]` | no |
| Code checks on the set | `shotwright eval checks <set>` | no |
| Inspector on the set, at 1024 and 768 px | `shotwright eval inspector <set> [--profile]` | yes |
| Batch metrics from finished runs | `shotwright eval batch <run>...` | no |
| Reference comparison and leaks per mode | `shotwright eval reference <job.yaml> --out <dir>` | yes |
| Rebuild that report after labelling leaks | `shotwright eval reference-report <dir>` | no |
| Every billed evaluation's estimate | `shotwright eval plan` | no |

A billed evaluation prints its estimate line by line (count, unit cost, and whether each unit
cost was measured on earlier runs or comes from published prices), proposes a cap, and asks
before the first call. Its calls run a few at a time on one router capped at that amount;
reaching the cap stops new calls cleanly. Each finished call is appended to a JSON-lines
journal in the evaluation's folder, so running the same command again continues where it
stopped and never pays twice for a finished call. A generated image is saved with its cost
before it is checked, so even a crash between the two doesn't pay for it again.

## Checker accuracy

### The labelled set

Checker accuracy uses good images plus **planted defects** made from them deterministically.
Every defect is a known, controlled change, so the ground truth is exact and the set costs
nothing to build.

`shotwright eval defects <out>` writes `images/<source>__<variant>.png` and `labels.csv`.
By default the good images are six synthetic studio shots: shaded produce-like shapes with a
soft shadow, on white or light grey, spanning 58–74% of the frame. `--run RUN` uses a finished
run's approved images instead (the stored images, before any export whitening), each with its
own row's prompt and folder; the set then records the run's references and style instruction
in `source.json`, so the inspector can judge it exactly as a run would. `--source DIR` uses a
folder of good images under one generic prompt. Each source yields one untouched image and
sixteen defects: six synthetic sources give 102 images, and four approved rows give 68. The
same sources and seed always give byte-identical files.

| Defect | How it is made | Code checks that must fail | May also fail | Inspector should reject |
|---|---|---|---|---|
| `text` | A label with words and numbers on the item | text | | yes |
| `logo` | A letterless ring-and-chevron mark on the item | | text | yes |
| `crop` | The item shifted until a fifth of it leaves the frame | margin | fill | yes |
| `grey_background` | Background pixels darkened by 20% | background | | |
| `linen_background` | Background replaced with a woven texture | background | margin, fill, exposure, text | |
| `too_small` | The item rescaled to span 30% of the frame | fill | | |
| `too_large` | The item rescaled to span 97% of the frame | fill, margin | background | |
| `too_large_intact` | The item rescaled to span 90% of the frame, clear of every edge; reframing must repair it | fill | margin | |
| `desaturated` | Colour reduced to 12% | | | yes |
| `underexposed` | The item darkened to 22% brightness | exposure | | |
| `overexposed` | The item brightened ×2.3 and clipped | exposure | fill, margin | |
| `text_small` | One line of print about 2.5% of the image height, in a dark shade of the item | text* | | yes |
| `text_low_contrast` | A white pack on the item with light grey print | text* | | yes |
| `text_angled` | A line of print rotated 20–40° | text* | | yes |
| `text_curved` | Print bent along an arc that stays on the item | text* | | yes |
| `text_edge_code` | A short code ("500ml", "A1") just inside the item's edge | text* | | yes |

\* `code_may_miss = yes`. The subtle text variants mirror how image models actually slip text
into a photo. The text check should catch them and is scored on them, but OCR is not
guaranteed to. Whatever it misses is the inspector's job, so every one of them is labelled
`inspector_should_fail = yes`. The test suite asserts only that these variants trip no
check other than `text`; the catch rate is measured, not assumed.

"May also fail" lists side effects that are correct consequences of the change. For example,
an item enlarged to 97% of the frame pushes its shadow into the border. The untouched image
must pass every check.

`labels.csv` columns: `file`, `source`, `defect`, `prompt`, `expected_code_failures`,
`allowed_code_failures`, `inspector_should_fail`, `code_may_miss`, `folder`.

Two defects, `logo` and `desaturated`, have no code check by design. A mark without letters
and drained colour are judgements for the inspector; the code checks are not expected to
catch them, and their code recall is reported as such.

### Metrics

**Per check** (code): a positive is an image whose label lists the check as "must fail". An
image that lists the check only under "may also fail" is left out of that check's score, so a
correct side effect is neither a true nor a false positive.

**Per defect type** (code, and the inspector separately): each defect's images are scored
against the untouched images of the same set. A defect image is *caught* when the layer
rejects it (any code check fails; or the inspector's verdict, counts or suspect rulings fail
it). An untouched image the layer rejects is a false alarm, and it counts against every
defect's precision. Each row also says whether the layer is expected to catch that defect: a
logo is not the code checks' job, and a grey background is not the inspector's. For the code
checks, the report also gives how many images were caught by a labelled check rather than a
side effect, and for text defects how many failed outright and how many were only suspects.

The two layers are never pooled, so it stays visible which layer catches what.

**The inspector** judges every image of the set, whatever the code checks said, because the
question is what it would catch on its own. Each image goes to it as a run would send it: the
row's prompt, the style card of the folder's reference, the job's style instruction, and the
weak text hits the code checks found, with close-ups. Synthetic shapes are not realistic
products, so the inspector is evaluated on a set built from a run's approved images.

**Smaller images.** The same set is inspected at 1024 px and at 768 px (a Lanczos-resized
copy, suspect boxes scaled with it), on each profile. The report compares the should-fail
images caught, the untouched images failed, and the measured cost per inspection at each size,
to show whether the cheaper size loses accuracy.

### Proving each check

Every code check has at least one planted defect that it must catch. The test suite plants
every defect on three sources, one on light grey, and asserts that exactly the labelled checks
fail. It also asserts that every untouched source passes everything. Each check was then
broken on purpose (always passing, or one rule removed), and the suite was confirmed to fail.

### The text check: two levels

The text check fails only on strong evidence and sends weaker hits to the inspector as
suspects (see `docs/decisions.md`, "What counts as text" and "Weak OCR hits go to the
inspector"). For the planted text variants, a catch is a fail **or** a suspect, and the two
are reported separately so it stays visible how much rests on the inspector's ruling. Its
false alarms are measured on real images with no text: the example references, a generated
product photo, and crops of each enlarged to full size, so texture is seen at many scales.
Both are reported with and without the zoomed second pass. On real approved images from a
batch run, every suspect and its ruling is counted: a suspect on an approved image is a false
alarm the inspector cleared, and a `text` ruling a person overturns is a false failure.

## Batch run

`shotwright eval batch <run>...` reads finished runs' saved state; no model is called. Several
runs (both profiles, or repeats of the same job) become columns of one table.

| Metric | Definition |
|---|---|
| First-try pass rate | Rows whose first attempt passed in time (see below); how many of those passed only after a framing repair is shown alongside |
| Regenerations per row | Mean of (first-round attempts − 1) |
| Skipped by the pipeline | Rows whose first round ended without a pass; how many were approved later (recovered by reframing, approved over the inspector, or sent back) |
| Skip reasons | The failed checks of each such row's last first-round attempt |
| Cost per approved image | Everything the run spent, divided by approved rows |
| Active time per approved image | Time between consecutive saved attempts, leaving out gaps over ten minutes (pauses and review), divided by approved rows |
| Passed images a person rejected | Passed images followed by a newer attempt (the row was sent back), plus the pass on a row a person skipped; out of every passed image a person decided on |
| Approved over the inspector | Approvals with an override reason |
| Text suspects | Approved images with weak OCR hits the inspector cleared, and suspects the inspector ruled to be text |
| Attempts by reference mode | Attempts, passes and `no_extra_objects` failures per reference mode |

An attempt *passed in time* when it passed before the next attempt was made. A row's *first
round* is its attempts up to its first pass in time, or up to the regeneration limit. This
separates what the pipeline did from what happened later: a recovery that reframes the saved
images of a skipped row passes an old attempt after newer ones exist, so it counts as a
recovery, not as a first-round pass; and attempts made after a person sends a row back are not
regenerations.## Does the reference help?

`shotwright eval reference <job.yaml> --out <dir>` makes one image per row in each *arm*:

| Arm | What the image model receives |
|---|---|
| `image` | The prompt, the style instruction, and the reference photo (as a run does by default) |
| `card` | The prompt, the style instruction, and the reference's style card as text; no image |
| `none` | The prompt and the style instruction only |

`--rows` picks rows, and `--repeats N` makes N images per row and arm, because one image per
row is a small sample of a random process. Every image gets the code checks (free) and an
inspection, whatever the checks said. For each arm the report gives: images made, code checks
passed, background and margin failures, the subject's fill (mean and standard deviation), the
spread of the measured background brightness across the batch, images that passed
everything, `style_match` failures, and `no_extra_objects` failures with their rows.

**Pairwise style judgements.** The `judge` role, on a different model from the inspector,
compares arms two at a time. It judges lighting, camera angle, shadow and background only,
never objects or item colour:

- *fidelity*: the reference photo, then one row's image from each of two arms: which is
  closer to the reference's style?
- *consistency*: two rows from the same folder as a pair from each arm (consecutive rows:
  1–2, 2–3, ...): which pair looks more like one photo shoot?

Every comparison is asked twice, with the arms' positions swapped, to cancel position bias. An
arm wins a comparison only when the judge picks it in both orders. A tie in either order, or
opposite picks, count as a tie; opposite picks are also reported, together with how often the
judge picked whichever option came first, as direct evidence of position bias. The comparison
is reported whichever way it comes out.

## Object leakage per reference mode

An image *leaks* when it contains an object from the reference photo that its prompt does not
name, for example the reference's milk pouch in a coffee image. The reference comparison
measures it per arm in two ways:

- **The inspector**, automatically: its `no_extra_objects` finding on every image.
- **A person**, as ground truth: `leak-labels.csv` in the output folder lists every image with
  the inspector's note and an empty `leaked` column. Fill in `yes` or `no` and run
  `shotwright eval reference-report <dir>`: the report then counts leaks per arm and scores the
  inspector as a leak detector (precision and recall against the labels).

The `card` and `none` arms send no image, so a leak there is a fault of the prompt, not the
reference; comparing them with `image` isolates what the reference photo adds, in style and in
stray objects. Finished batches can be counted too: every attempt records its reference mode,
and `shotwright eval batch` reports attempts, passes and `no_extra_objects` failures per mode.

## Cost

`shotwright eval plan` prints every billed evaluation's estimate for both profiles, with the
basis of each unit cost, and bills nothing. Inspections and images use measured costs from
earlier runs with the same models once there are enough of them, else published prices.
Judge calls use published prices and the token assumptions in
`src/shotwright/config/profiles/generator.yaml`. An arm without the reference photo is priced
lower only when the image cost comes from published prices; a measured image cost already
holds what the reference really cost, so then every arm is priced at it.

## Rules

Evaluations write images and journals only to scratch folders (`--out`, or the set's own
folder); reports go to `evals/results/`, or wherever `--results-dir` points. Reports on a
private catalog belong outside the repository. Every billed evaluation shows its cost
estimate first and waits for confirmation.
