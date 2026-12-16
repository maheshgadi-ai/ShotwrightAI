# ShotwrightAI

[![CI](https://github.com/maheshgadi-ai/ShotwrightAI/actions/workflows/ci.yml/badge.svg)](https://github.com/maheshgadi-ai/ShotwrightAI/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**AI agents that turn a spreadsheet of prompts into a consistent, checked, correctly named
catalog of product photos.**

![A reference photo of two pears on the left, and twelve grocery product photos in the same style on the right](docs/images/gallery.jpg)

*One reference photo (left) and the twelve approved images from the example grocery batch (right).*

## The problem

Image models can make a good product photo. They struggle to make three hundred that belong
together. Across a large batch, the style drifts. Text and logos appear on packaging, items get
cropped at the frame edge, and backgrounds turn grey or textured. Then someone has to download
every file and rename it by hand to match the app it is for.

ShotwrightAI takes a CSV of prompts and one reference photo per output folder. It generates
exactly one square image per row, in row order, in the style of the matching reference. It
**checks every image before a person sees it**, and saves approved images under the exact
folder and file name the CSV specifies. A batch comes out consistent and verifiable. A stopped
batch resumes where it left off, and the images are ready to drop into an app.

## How it works

```mermaid
flowchart LR
    CSV[Prompt CSV + job.yaml] --> V[Validate<br/>before any billed call]
    REF[Reference photo<br/>per folder] --> SA[Style analyst<br/>style card, cached]
    V --> G[Generator<br/>prompt word for word<br/>+ reference + style instruction]
    REF --> G
    G --> C[Deterministic checks<br/>size, background, margin,<br/>fill, OCR text, exposure]
    C -- pass --> I[Inspector<br/>different provider]
    SA --> I
    C -- fail --> R{Retries left?}
    I -- fail --> R
    R -- yes --> G
    R -- no --> S[SKIPPED with reasons]
    I -- pass --> H[Human review<br/>approve / regenerate / skip]
    H -- approved --> E[Exporter<br/>folder/file_name, manifest,<br/>done column, zip]
```

| Step | What it is | What it does |
|---|---|---|
| Style analyst | Vision model, once per reference | Writes a style card: light, shadow, angle, background, colour rendering, framing; never the objects or their colours. Used by the inspector, and by the generator in `card` mode. |
| Generator | Image model behind a provider interface | One image per row from the prompt, the reference image (or, in `card` mode, the style card as text), and a fixed style instruction. |
| Deterministic checks | Code | Square and sized correctly, background, margins, fill, no OCR-detectable text, exposure. Code runs first, and a code failure always stands. |
| Inspector | Vision model on a **different provider** than the generator | Logos and brand marks, every named item present, no extra props or hands, natural colour, consistency with the style card. |
| Regeneration | Code | Same prompt and reference, up to a limit (default 2), every attempt kept. Then the row is skipped and the batch continues. |
| Human review | Streamlit | Approve, regenerate or skip. No agent can approve. |
| Exporter | Code | `<output>/<folder>/<file_name>`, `manifest.csv`, the CSV with `done` filled in, and a zip. |

### The prompt is sent word for word

The CSV `prompt` text reaches the image model exactly as written. No model rewrites,
summarises, translates or "improves" it. The request adds only two things, both shown in the
run log: the matching reference image, and a fixed style instruction from `job.yaml`. When the
prompt and the reference disagree, the prompt wins; the reference supplies only lighting,
camera angle, shadow and colour treatment.

If an image model copies the reference's objects into a row, that row can be sent back in
`card` mode: no image is sent, and the style card's lighting, shadow, angle and background are
added as text after the style instruction. The prompt still comes first, word for word. Each
attempt records which mode made it.

### What code checks, and what the inspector checks

Every image goes through deterministic checks first. They are plain code, free and offline,
and a code failure always stands: the inspector can add a failure, never remove one. The one
place the inspector has a say is weak OCR evidence (below): a faint hit doesn't fail an image
on its own, and the inspector must rule on it explicitly.

| Check | Passes when |
|---|---|
| `decode` | The file decodes completely as an image |
| `size` | Square, exactly the configured size (default 1024×1024) |
| `background` | Border and corner pixels match the background the prompt names ("on a pure white background"), within a tolerance, and are uniform (no linen, paper or gradients). The subject's own pixels are left out, so a cropped item is reported as a margin problem. |
| `margin` | The subject's bounding box leaves at least 4% clear on every side |
| `fill` | The subject's longer side spans 45–85% of the frame, matching "fills about 70%" prompts |
| `text` | Local OCR finds no strong text: three or more letters or digits, confidence 0.9 or above, in a box shaped like a line of print. Weaker hits are passed to the inspector as suspects (below). |
| `exposure` | The subject is not too dark, not flat or muddy, and not blown out |

The subject is every pixel that differs clearly from the border's own colour, so margins and
fill are measured correctly even when the background is the wrong colour. OCR runs on
[RapidOCR](https://github.com/RapidAI/RapidOCR) with ONNX Runtime and the models bundled in
the package: nothing is downloaded and no image leaves the machine. Every threshold is set in
`job.yaml` under `checks:`.

The inspector, a vision model on a different provider than the generator, covers what code
can't judge. It runs only on images that passed every code check, and returns six findings,
each with a specific detail:

| Finding | Fails when |
|---|---|
| `no_text_or_logos` | Any letters, numbers, logos, emblems, printed labels or barcodes, including small, faint, curved or angled print OCR can miss |
| `items_present` | An item the prompt names is missing or unrecognisable (listed in `missing_items`) |
| `no_extra_objects` | Props, plates, cloths, hands, people or items the prompt didn't ask for |
| `natural_colour` | Washed-out, dull, grey or oversaturated colour, judged against the prompt and the style instruction (never the reference) |
| `style_match` | Lighting, shadow, camera angle or background inconsistent with the style card; item colour never counts here |
| `realistic` | Melted, merged, duplicated or impossible shapes; rendering artefacts |

**Suspect text.** Real produce is full of texture that OCR half-reads: speckled pear skin,
walnut ridges, seeds, dal and spices. A hit with at least two letters or digits at confidence
0.5 or above that isn't strong enough to fail is a *suspect*. Up to six suspects, strongest
first, go to the inspector with their OCR text, confidence, box and an enlarged close-up, and
the inspector must rule `text` or `not text` on each one. Any `text` ruling fails the attempt,
and so does a suspect left without a ruling. The rulings are stored in the attempt's results as
the `text_suspects` check.

A "fail" verdict with no failed finding still fails. The style card the inspector compares
against is written once per reference image by the style analyst and cached by the image's
hash. It describes the light and the camera, never the reference's objects or their colours,
so a pale dairy reference can't fail a vivid tomato.

### Reframing instead of regenerating

Image models often fill 90% of the frame when the prompt asks for 70%. When an image's only
faults are margin and fill (too large), the border is one plain colour and nothing comes
within 0.5% of an edge, code shrinks the whole image, shadow included, centres the subject on
a canvas of the measured background colour, and feathers the pasted edge so no seam shows.
Every code check then runs again on the result, and the inspector judges it as usual. The
paid original is kept, and the attempt records the scale:

```
reframe: reframed: scale 0.77, fill 91% -> 70%; original attempts/5-1.png
```

An item that reaches the edge (it may be cut off), a wrong or textured background, any other
failure, or a result smaller than `reframe.min_subject_px` still means regenerating.
`shotwright reframe <run>` applies the same step to the saved images of skipped rows, so
they can be recovered for the price of an inspection, with no new image.

### Counts

The inspector reports every count the prompt gives, with the number it found; code judges
them. A count that is what is sold ("a pack of 6", "a dozen", "a pair", "two bottles") must
be exact. A loose group ("six carrots", "five tomatoes") may be off by
`checks.count_tolerance` (default 1): that is recorded as a note, not a failure.

```
count: carrots: found 7, asked 6 (loose, within 1): note
```

### Consistent subject size

With `reframe.normalize_fill` (on by default), a passing image whose subject fills more than
the target band (70% ± 5%) is shrunk to 70% with the same safety rules, so every image in a
batch shows its subject at about the same size. The attempt records it like any reframe.

### Regeneration

A failed image is generated again with the same prompt and the same reference, never a
rewritten prompt, up to `max_regenerations` times (default 2). Every attempt is kept with its
check results and cost. A row that still fails is **SKIPPED** with the last attempt's reasons
and the batch continues:

```
7 — SKIPPED (3 attempt(s) failed; last: no_text_or_logos: '500ml' printed on the lower left of the pouch)
```

```bash
shotwright check photo.png --prompt "Red apples on a pure white background"
```

## Architecture

```mermaid
flowchart TD
    interfaces[interfaces<br/>CLI, Streamlit app] --> orchestrator & evals
    orchestrator --> agents
    evals --> agents
    agents --> llm & tools
    llm --> foundation[schemas, config, observability]
    tools --> foundation
    llm -.-> agentkit[(mg-agentkit<br/>router, providers, image client,<br/>budget cap, tracing)]
```

Imports flow downward only, agents never import each other, and tools never call models. A test
enforces all three, along with the rule that only mg-agentkit's public packages are used. See
[docs/architecture.md](docs/architecture.md).

## Roles and profiles

| Role | `budget` (default) | `default` |
|---|---|---|
| `style_analyst` | `anthropic:claude-sonnet-5-5` | `anthropic:claude-opus-5-5` |
| `generator` | `openai:gpt-image-2.6-flare`, quality medium | `openai:gpt-image-2.6-sunburst`, quality high |
| `inspector` | `anthropic:claude-sonnet-5-5` | `anthropic:claude-opus-5-5` |
| `judge` (evals) | `openai:gpt-6.1-terra` | `openai:gpt-6.2-sol` |

Two rules hold for every profile and every environment override, and are checked at startup and
in tests:

- the inspector uses a different provider than the generator, so an image is never passed by
  the vendor whose model made it;
- the judge uses a different model from the inspector.

Deprecated or unknown models are refused at load time.

## Quickstart

Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/maheshgadi-ai/ShotwrightAI.git
cd ShotwrightAI
uv venv && uv pip install -e ".[dev]"
cp .env.example .env          # add OPENAI_API_KEY and ANTHROPIC_API_KEY
shotwright models             # which model serves each role (no API calls)
shotwright validate examples/grocery-sample/job.yaml   # checks everything, bills nothing
```

A batch, from CSV to files:

```bash
shotwright run job.yaml --max-cost 3.50        # estimate, confirm, then generate and check
shotwright review outputs/<run>                # list images awaiting review
shotwright review outputs/<run> --approve all --regenerate 7
shotwright review outputs/<run> --approve 3 --attempt 1 --reason "count off by one"
                                               # approve over the inspector (never over code)
shotwright review outputs/<run> --regenerate 31,35 --reference-mode card
                                               # send rows back with the style card, not the photo
shotwright resume outputs/<run>                # finish sent-back, stopped or capped rows
shotwright reframe outputs/<run> --dry-run     # skipped rows that reframing can recover (free)
shotwright reframe outputs/<run>               # ... then inspect them (inspections only)
shotwright reframe outputs/<run> --normalize   # shrink earlier passing images to the target size
shotwright export outputs/<run>                # files, manifest.csv, prompts-done.csv, zip
```

`run` takes `--from N --to N` to run part of a CSV, `--profile budget|default`, `--output
DIR`, and `--yes` to skip the confirmation. Progress prints one line per row, in row order:

```
1 — products/red-apples.jpg
2 — products/ripe-bananas.jpg
3 — SKIPPED (3 attempt(s) failed; last: margin: subject touches the right edge)
```

## Inputs

### The prompt CSV

UTF-8, with or without a byte-order mark. One row per image:

| Column | Required | Meaning |
|---|---|---|
| `no` | yes | Unique integer; rows run in ascending order |
| `folder` | yes | Output folder, one path component (e.g. `products`) |
| `file_name` | yes | Output file name ending in `.jpg`, `.jpeg`, `.png` or `.webp` |
| `prompt` | yes | Sent to the image model exactly as written |
| `done` | no | `yes`, `x`, `1`, `true` or `done` marks a row already in the catalog; it is skipped |
| anything else | no | Kept unchanged in every copy of the CSV that ShotwrightAI writes |

An optional `reference` column gives a row its own reference photo, as a path inside the
`reference_dir` folder set in `job.yaml` (for example `dairy/milk.jpg`). Rows that leave it
blank use their folder's reference.

Different column names are mapped in `job.yaml` under `columns`.

### `job.yaml`

```yaml
name: grocery-sample
csv: image-prompts.csv               # relative paths are resolved from this file's folder
references:                          # one reference photo per output folder
  products: reference-products.jpg
  categories: reference-categories.jpg
# reference_dir: photos              # folder for the CSV's optional per-row `reference` paths
columns: {}                          # e.g. {no: "No.", prompt: "Image prompt"}
image:
  size: 1024x1024                    # always square
output:
  format: auto                       # auto (from each file's extension) | jpeg | png | webp
  quality: 90                        # JPEG and WebP
  whiten_background: false           # map the measured background to pure white (255) in
                                     # exported files only; subject and shadow untouched
generation:
  concurrency: 3
  max_regenerations: 2               # after the first attempt
  max_cost_usd: 5.00                 # hard cap for the run (default 10.00)
  reference_mode: image              # image (send the reference photo) | card (send its
                                     # style card as text; no image, so no objects to copy)
checks:                              # thresholds for the code checks (defaults shown)
  background: auto                   # auto (from the prompt) | none | white | light_grey | grey | black
  margin_min: 0.04
  fill_min: 0.45
  fill_max: 0.85
  ocr_fail_confidence: 0.9            # strong text fails; weaker hits go to the inspector
  ocr_suspect_confidence: 0.5
  count_tolerance: 1                 # a loose group may be off by this many; sold counts exact
reframe:                             # or `reframe: false` to always regenerate
  target_fill: 0.70                  # subject's longer side after reframing
  min_subject_px: 512                # refuse a result smaller than this
  edge_clearance: 0.005              # refuse if the subject comes this close to an edge
  normalize_fill: true               # shrink passing images above target_fill + fill_band
  fill_band: 0.05
# style_instruction: "..."           # replaces the built-in style instruction
```

Unknown keys are rejected, so a misspelt setting fails loudly instead of being ignored.

### Validation before anything is billed

`shotwright validate` reads the job, the CSV and every reference image and reports **every**
problem at once. It creates nothing and bills nothing:

- `no` values are integers and unique;
- each `(folder, file_name)` pair is unique, compared case-insensitively (on macOS and Windows,
  `Apples.jpg` and `apples.jpg` are the same file);
- folder and file names are single safe path components: no separators, no `..`, no leading
  dot, no control characters, an allowed extension;
- no prompt is empty;
- every folder has a reference image that exists and decodes as JPEG, PNG or WebP;
- with a fixed output format, every file name uses that format's extension;
- the output folder exists, or can be created, and is writable.

References no row uses, unrecognised `done` values and fully done CSVs produce warnings.

### Cost estimate and the cap a batch needs

`validate` also estimates the batch for a profile (`--profile`, default `budget`) and states
the `--max-cost` it needs:

```
estimate:   profile budget: openai:gpt-image-2.6-flare (medium), inspector anthropic:claude-sonnet-5-5
            per image $0.093, per inspection $0.031, per reference analysis $0.032
            12 rows x 1.47 expected attempts (up to 3); 2 reference(s)
            expected $2.15; worst case $4.54; in-flight holds $1.13 (3 at a time)
max cost:   use --max-cost 3.50 (covers every regeneration: 6.00)
```

- **Per image** comes from the published token prices: output tokens for the quality and
  size, plus the reference image and the prompt as input.
- **Expected attempts** per row are 1 + f + … + f^R, for R regenerations and a first-try
  failure rate f (0.35 until measured). Reframing is part of an attempt, so a measured
  failure that could have been reframed counts as an inspection instead. The worst case is
  R + 1 for every row.
- **In-flight holds**: the cost cap reserves each call's maximum before sending it (an image
  holds $0.25 plus $0.05 per reference; a vision call its full input and `max_tokens` of
  output), `concurrency` calls at a time. The cap must leave room for them, or calls are
  refused before the money is actually spent.
- The recommended cap is expected spending plus the holds, rounded up to $0.50. The second
  figure covers every row using every regeneration.

When the job's cap (or `--max-cost`) is lower, `validate` and `run` warn and say how many
rows are expected to fit before the run stops. The assumptions live in
[`config/profiles/generator.yaml`](src/shotwright/config/profiles/generator.yaml). Once earlier
runs in the output folder, with the same models and image size, have measured enough images
(5), inspections (5) and attempts (20), their real costs and failure rate replace the
assumptions, and the estimate says so.

## Outputs and run folders

Each run gets its own folder, `<output>/<YYYYMMDD-HHMMSS>-<job-name>/`, so runs never
overwrite each other. The output folder defaults to `outputs/`, accepts `~`, and is checked for
writability before a run. Every write goes through one guard: the target must be
`<output>/<folder>/<file_name>` with safe names, and the final path, with symlinks resolved, must
stay inside the output folder. Files are written to a temporary name and renamed, so a crash
never leaves a half-written image.

When a file already exists, the interface asks once for the whole batch: **skip**,
**overwrite**, or **keep both** (`name-2.jpg`, `name-3.jpg`, ...).

A run folder after export:

```
20261204-093005-grocery-sample/
  products/red-apples.jpg, ...      approved images, named as the CSV says
  categories/fruits.jpg, ...
  manifest.csv                      every row: status, attempts, checks, override reason,
                                    reference mode, costs, hash, file
  prompts-done.csv                  the CSV with done = yes for exported rows
  20261204-093005-grocery-sample.zip
  run.log                           what was added to the prompts, then one line per row
  state.json                        every row's status, attempts, check results and cost
  job.yaml, input.csv, references/  the job, CSV and references as the run started
  attempts/                         every paid image, <no>-<attempt>.<ext>
```

`export --to DIR` writes somewhere else, `--no-zip` skips the zip, and `--update-source`
also fills in `done` in the original CSV, only if it hasn't changed since the run started.

### Costs per row

`manifest.csv` records each row's image cost, inspection cost and its share of the style
analysis (paid once per reference, split over that folder's rows). Each cost comes from the
call that incurred it, so concurrent rows never mix. The rows add up to the run total.

### Resuming, and one process per run

`state.json` is rewritten atomically after every change. Each attempt and its cost are saved
as soon as an image is paid for, before it is checked, then the image itself. After a crash,
a pause, a stop or the cost cap, `shotwright resume <run>` continues from the next unfinished
row. An image that was paid for but never checked is checked, not generated again; one that
never reached disk is marked lost, and its cost still counts. Spending so far counts against
the cap, which `resume --max-cost` can raise. Rate limits and outages are waited out (10 s to
2 minutes) without using up a row's attempts.

`run`, `resume`, `review` and `export` lock the run folder: a second process is refused with
the process id that holds it. The operating system releases the lock if the process dies, so
nothing is ever left to clean up. Later edits to the original CSV or references don't affect a
run in progress, and a run whose own CSV copy was changed refuses to resume.

## Configuration

Environment variables (or `.env`); blank values fall back to the defaults.

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | unset | OpenAI for the generator and judge, Anthropic for the vision roles |
| `SHOTWRIGHT_PROFILE` | `budget` | Routing profile: `budget` or `default` |
| `SHOTWRIGHT_OUTPUT_DIR` | `outputs` | Where runs are written (`--output` overrides) |
| `MODEL__<ROLE>` | unset | Override one vision role: `provider:model-id` |
| `IMAGE_MODEL` | profile's model | Override the generator's image model |
| `MODELS_CONFIG_PATH` | profile file | Replace the vision-role routing file |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` | unset | Optional tracing |
| `LLM_TIMEOUT_SECONDS`, `LLM_MAX_RETRIES`, `LOG_LEVEL` | `60`, `3`, `INFO` | Transport and logging |

Profiles live in [`src/shotwright/config/profiles/`](src/shotwright/config/profiles/).

## Results

Measured on 2026-12-05. Full reports are in [evals/results/](evals/results/), and the method in
[docs/evaluation.md](docs/evaluation.md).

**Code checks on planted defects.** Two labelled sets: 102 images from six synthetic studio
shots, and 68 from four approved example photos, each with sixteen planted defects. Every check
and every untouched image, offline and free:

| Check | Synthetic: precision / recall | Real photos: precision / recall |
|---|---|---|
| `background` | 100% / 100% | 100% / 100% |
| `margin` | 100% / 100% | 100% / 100% |
| `fill` | 100% / 100% | 100% / 100% |
| `text` (fails only) | 100% / 83% | 100% / 88% |
| `text` (fails and suspects for the inspector) | 100% / 92% | 100% / 100% |
| `exposure` | 100% / 100% | 100% / 88% |

The OCR figures were measured on arm64 (Apple silicon); on x86_64, ONNX Runtime reads some
borderline print with lower confidence, so a few hard fails become suspects that the inspector
rules on.

No untouched image failed any check. Text printed along a curve or as a short code at an item's
edge is the hardest for OCR: those it misses outright, or only flags as a suspect, are the
inspector's to catch.

**A twelve-row batch** (the example, budget profile, made with reframing switched off):

| Metric | Value |
|---|---|
| First-try pass rate | 0 of 12; 6 rows passed on a regeneration |
| Regenerations per row | 1.75 |
| Skipped by the pipeline | 6, every one for framing (fill 5, margin 3, items 1); all 6 recovered by reframing their saved images |
| Cost per approved image | $0.165 |
| Passed images a person rejected | 0 of 11 |
| Approved over the inspector | 1 (a count off by one) |

**Evaluations that call models** (`shotwright eval plan` prints their cost): the inspector's
recall on the planted defects at 1024 and 768 px; the reference comparison (`image`, `card` and
no reference) judged pairwise with positions swapped; and object leaks per reference mode.

```bash
shotwright eval defects sets/real --run outputs/<run> --rows 1,5,8,10   # free
shotwright eval checks sets/real                                         # free
shotwright eval batch outputs/<run>                                      # free
shotwright eval plan                                                     # estimates only
shotwright eval inspector sets/real                                      # billed, asks first
shotwright eval reference examples/grocery-sample/job.yaml --out scratch/ref   # billed
```

### In production

ShotwrightAI was used to build a 250+ photo catalog for a grocery app, including 131 additional
photos in one session for about $17 (about $0.13 each, as logged by the runs). Each passed the
code checks and the inspector, and every one was reviewed by a person.

### Limitations

- The exposure check missed a planted underexposure on a vivid vegetable arrangement: darkened
  to 22%, its subject's median brightness (44) stayed just above the threshold (40). Dark
  images of saturated items can pass.
- OCR catches curved text and short edge codes only half to three quarters of the time; the
  rest depends on the inspector.
- Precision on planted sets rests on ten untouched images; false alarms on real batches come
  from batch runs instead.
- Batch figures come from one twelve-row run on one profile, made with reframing off; first-try
  rates vary from run to run.

## Observability

Tracing through Langfuse is optional and is a no-op without keys. Every trace is tagged
`app:shotwright`. Tokens, images and cost are recorded per role and per run. Logs are JSON
lines.

## Tests

```bash
ruff check . && ruff format --check .
pytest              # never calls a real API
pytest -m live      # opt-in, billed
```

CI runs lint and tests on Python 3.11 and 3.12.

## Project structure

```
src/shotwright/
  interfaces/     CLI (Typer); Streamlit app
  orchestrator/   sessions, row order, concurrency, backoff, cost cap, the regeneration loop, recovery
  evals/          checker accuracy, batch metrics, reference comparison
  agents/         style analyst, generator, inspector, judge (one module each)
  llm/            role router, the generator's image provider, the cost estimate
  tools/          image checks, reframing, CSV and file handling, run state and lock, run log, export
  schemas/        pydantic models for the CSV, job.yaml, run state and results
  config/         settings, roles, routing profiles, routing rules
  observability/  tracing and logging
  prompts/        one prompt file per agent
examples/         the 12-row grocery sample, its reference prompts and generator script
tests/            unit tests, planted-defect matrix, architecture test, repository hygiene
docs/             architecture, decisions, evaluation
```

## Built on mg-agentkit

Settings, the model catalog and deprecation guard, the OpenAI and Anthropic providers, the role
router, the budget cap, the image client, tracing and logging come from
[mg-agentkit](https://github.com/maheshgadi-ai/mg-agentkit), pinned to `v0.3.1`.

## License

MIT, copyright 2026 Venkata SatyaMahesh Gadi. See [LICENSE](LICENSE).

## Author

Venkata SatyaMahesh Gadi:
[GitHub](https://github.com/maheshgadi-ai) ·
[LinkedIn](https://www.linkedin.com/in/maheshgadi/)
