# Decisions

Architecture decision records, grouped by topic. Each one gives the context, the decision,
and its consequences.

## Shared library

### mg-agentkit for the model and infrastructure layer

**Context.** ShotwrightAI needs settings, a model catalog with a deprecation guard, OpenAI and
Anthropic providers, role routing, cost accounting, a budget cap, vision inputs, an image
generation client, tracing and logging. The same building blocks serve other agent apps by the
same author.

**Decision.** Depend on [mg-agentkit](https://github.com/maheshgadi-ai/mg-agentkit) `v0.3.1`
(import package `agentkit`), pinned to the git tag in `pyproject.toml`
(`[tool.hatch.metadata] allow-direct-references = true`). Use only its public packages
(`agentkit`, `agentkit.config`, `agentkit.llm`, `agentkit.observability`, `agentkit.agents`,
`agentkit.tools`, and `agentkit.testing` in tests). Copy none of its modules. A capability the
library lacks is added to the library and released as a new tag; it is never worked around
here.

**Consequences.** Installs are reproducible from the tag. The architecture test fails on any
import of a library submodule such as `agentkit.llm.router`. ShotwrightAI owns only its roles,
routing profiles, image settings, prompts, agents, checks and a `Settings` subclass. Upgrading
means changing the pin and re-running the tests. Version 0.3.1 added
`structured_with_usage()`, which returns a structured result together with the usage and
cost of the call that produced it; ShotwrightAI's per-row vision costs depend on it.

## Models and routing

### Vision roles in a routing profile, the generator in its own file

**Context.** The library's routing profile maps chat roles to chat models and rejects unknown
keys. The generator is an image model served by the library's image client, which takes an
image model ID from the library's image model file.

**Decision.** Declare four roles: `style_analyst`, `generator`, `inspector`, `judge`. The
three vision roles are routed by `ModelRouter` from `config/profiles/<profile>.yaml`. The
generator's image model and quality, per profile, live in `config/profiles/generator.yaml`.
Each model there must be listed in, and not deprecated by, the library's image model file.
`IMAGE_MODEL` overrides it, as in the library. The router is built with only the three vision
roles, so `generator` can never be served by a chat model by mistake.

**Consequences.** Every role is visible in one command (`shotwright models`). A second image
provider means a new provider behind the generator interface plus a library release; the file
format already names the provider.

### Inspector on a different provider; judge on a different model

**Context.** A model is a weak judge of its own vendor's output: it shares the same blind spots.
The evaluation judge must not simply repeat the inspector's opinion.

**Decision.** The generator uses OpenAI's image models (the library's image client is OpenAI's
Images API), so the inspector uses Anthropic. The judge uses a different model from the
inspector (OpenAI in both profiles). `resolve_roles` checks both rules after environment
overrides, at startup and in tests, and refuses a profile or override that breaks one.

**Consequences.** `MODEL__INSPECTOR=openai:...` fails fast with a clear message instead of
silently weakening the checks.

### Image models: gpt-image-2.6-flare (budget) and gpt-image-2.6-sunburst (default)

**Context.** The generator needs an image model that takes reference images, makes 1024×1024
squares, and is not scheduled for retirement. OpenAI's image catalog lists
`gpt-image-2.6-flare` ("fast image generation") and `gpt-image-2.6-sunburst` ("detailed
compositions and image editing"). Both support `/v1/images/edits` with several PNG, JPEG or
WebP input images, 1024×1024, and quality `low` to `max`, at the same token prices: $30 per 1M
image output tokens, $8 per 1M image input tokens, $5 per 1M text input tokens. The previous
`gpt-image-2` is deprecated.

**Decision.** The budget profile uses flare at quality `medium`; the default profile uses
sunburst at quality `high`, since detailed editing from a reference is what the default
profile is for. Only `low`, `medium` and `high` are offered: output token counts are published
for those (through the earlier model's per-image prices), not for `xhigh` or `max`, so their
cost could not be estimated or capped sensibly. Each request has its own timeout (180 s on
budget, 240 s on default), above the "up to 2 minutes" the provider documents for complex
prompts and well above the library's 60-second default for chat calls.

**Consequences.** Model IDs live only in `generator.yaml` and the library's image model file;
`IMAGE_MODEL` swaps the model without a code change. If the reference turns out not to help
(see the evaluation), the generator can be switched to plain generation behind the same
interface.

### Two profiles, budget by default

**Context.** Most batches are run repeatedly while prompts are tuned, so cost per image matters
more than peak model quality; code checks run first and catch most defects for free.

**Decision.** Ship `budget` (the default in the CLI and the app) and `default` (stronger vision
models, high-quality images). `SHOTWRIGHT_PROFILE` or `--profile` switches.
`MODELS_CONFIG_PATH` still replaces the vision-role routing file, as in the library.

**Consequences.** Evaluations report both profiles so the trade-off is measured, not assumed.

### The inspector is not downgraded on the budget profile

**Context.** On the budget profile, the cheapest vision model (Claude Haiku 5.5) serves as the
fallback for any unlisted role. The inspector runs on every image that passes the code checks,
so it is tempting to make it the cheapest model too. But one inspection costs a small fraction
of the image it inspects. A weaker inspector costs more than it saves: a missed logo or a
missing item reaches the human reviewer, and a false failure pays for a needless
regeneration.

**Decision.** The budget profile routes the inspector to `claude-sonnet-5-5` at reasoning
effort `medium`. Haiku stays the budget profile's `default` entry. The default profile uses
`claude-opus-5-5`. The judge stays on OpenAI (`gpt-6.1-terra` on budget), so the
judge-differs-from-inspector rule still holds.

**Consequences.** Inspection costs a little more per image on the budget profile. The batch
evaluation reports inspector cost next to image cost, and human rejections of images that
passed the checks, so the choice can be revisited on evidence.

## Generation and inspection

### The request text: the prompt, then the style instruction

**Context.** The CSV prompt must reach the image model word for word, and the style
instruction must stay separate from it and visible.

**Decision.** The request text is the prompt exactly as read from the CSV (no trimming, no
normalisation), a blank line, then the job's style instruction. The reference image goes in
as the edit request's only input image. A test sends a prompt with quotes, Unicode, doubled
spaces and a trailing newline and asserts the exact string reaches the request.

**Consequences.** The prompt is always first and intact; the style instruction is the only
added text, and it is the same for every row of a job. The one exception is the `card`
reference mode (below), which appends the style card's description after the instruction.

### Reference mode: the photo, or its style card as text

**Context.** An image model given a reference photo sometimes copies its objects despite the
instruction "Do not copy its objects or layout": a products reference showing a milk pouch put
that pouch into the filter-coffee and buttermilk images on all three attempts. Regenerating
with the same inputs repeats the leak, and only a different input can stop it.

**Decision.** `generation.reference_mode` is `image` (the default: the reference photo is the
edit request's input image) or `card`. In `card` mode no image is sent: the request goes to
the text-only generation endpoint, and its text is the prompt word for word, a blank line, the
style instruction, a blank line, then the style card's light direction, light softness,
shadow, camera angle and background under a fixed heading. The card's colour, framing and
summary fields are never sent, so nothing describing the reference's objects reaches the
image model. The mode is set per run (`run --reference-mode`, saved with the run's job, so
`resume` keeps it) and per row sent back (`review --regenerate 31,35 --reference-mode card`;
sending a row back without the flag returns it to the run's mode). The mode used is recorded
on every attempt and in the manifest's `reference_mode` column. `--reference-mode` without
`--regenerate` is refused rather than ignored.

**Consequences.** A row whose reference leaks objects can be sent back without changing its
prompt. Card mode trades some style fidelity for no object leakage: words describe lighting
and angle less precisely than a photo, which the evaluation measures (leak rate and style
consistency per mode). The prompt still comes first and intact; the card text is a second,
visible addition. Card mode needs the folder's style card, which every run already makes; the
cost estimate still prices the reference image input, so it slightly overstates card mode.

### Code checks first, and they always win

**Context.** Vision models are slower, cost money and can be persuaded; code checks are free
and deterministic.

**Decision.** The inspector runs only on images that pass every code check. Its findings are
stored as check results with `source: inspector` next to the code results, and an attempt
passes only if both pass. A "fail" verdict with every finding passed still fails. Tests break
each rule on purpose (inspector run on a code failure, inspector able to pass a code failure)
and fail.

**Consequences.** A code failure triggers a new attempt without paying for an inspection,
unless the only fault is framing that can be repaired in code (see "Reframe an intact image
that is framed too tightly"); the repaired image is checked again in full. The inspector can
only add failures. One exception is deliberate: weak OCR hits don't fail an image
on their own but go to the inspector for an explicit ruling (see "Weak OCR hits go to the
inspector"). Strong text still fails in code, and nothing the inspector says can pass it.

### Regenerate with the same prompt and reference; skip after the limit

**Context.** A failed image could be "fixed" by rewording the prompt, but that would break
the word-for-word rule and make results hard to trust.

**Decision.** Every attempt uses the same request. A row gets 1 + `max_regenerations` paid
attempts; a generation call that returns no usable image uses one too. After the last, the
row is skipped with the last attempt's reasons. Each image is saved with its cost before it
is checked; on resume, an image that was never judged is judged, not paid for again. A cost
cap refusal or an inspector error stops the row where it is, to be finished on resume.

**Consequences.** Retries are bounded and predictable for the cost estimate. A prompt that
consistently fails is reported, not quietly altered.

### Reframe an intact image that is framed too tightly

**Context.** Image models often fill 86–97% of the frame when a prompt asks for 70%, even
with "clear space on every side". On the 12-row example, 29 of 33 attempts failed only on
margin and fill; regenerating with the same prompt reproduced the fault, so 8 rows were
skipped after three paid attempts each, although the images were otherwise sound. The prompt
may not be rewritten, so a new attempt cannot change the framing.

**Decision.** After the code checks, an image whose only failures are margin and/or fill
(too large) is reframed in code, within the same attempt: the whole image, shadow included,
is scaled so the subject's longer side reaches `reframe.target_fill` (default 70%), centred
on a canvas of the border's median colour, and pasted with an edge feathered only across the
verified-uniform border. It is refused when anything else failed (including any inspector
finding), when the border is not one plain colour, when any subject pixels come within
`reframe.edge_clearance` (0.5%) of an edge, by the subject's box or by a handful of pixels
in the outer band (an item that reaches the edge may be cut off there), when the subject is
too small rather than too large, and when the result would leave the subject shorter than
`reframe.min_subject_px` (512 px). Every code check then runs again on the reframed image,
and the inspector judges it as usual. The paid original is kept; the attempt records the
reframe with its scale, fills before and after, and the original's failed checks.
`reframe: false` in job.yaml turns it off. `shotwright reframe <run>` applies the same step to
the saved attempts of skipped rows, least shrinking first, at the cost of inspections only.

**Consequences.** Too-tight framing no longer costs regenerations: the estimate counts a
measured failure that could have been reframed as an inspection instead (failing at the
measured inspector rate, or 15% until there are 5 inspections). On the example, expected
attempts per row fall from 2.65 to 1.15. Shrinking discards detail: at 1024 px a 0.72 scale
leaves the subject about 717 px across. A larger generated size would keep more, but the
documentation lists only 1024×1024 among square sizes for gpt-image-2.6-flare (custom
`WIDTHxHEIGHT` sizes are documented for gpt-image-2 and 2.5 only), so the size is unchanged.
Code still decides: reframing never passes an image the checks would fail, and the planted
`crop` defect is never reframed while `too_large_intact` always is.

### Counts: loose groups get a tolerance, sold counts are exact

**Context.** Image models are loose with numbers: "a bunch of six carrots" came back with
seven in every attempt, and the inspector rightly said so. For loose produce one carrot more
or less doesn't matter to a customer; for "a pack of 6 eggs" or "two bottles of milk" the
number is the product.

**Decision.** The inspector no longer fails `items_present` for a wrong number. It reports
every count the prompt gives in `counts`: the prompt's exact words, the item, the number
asked and the number found. Code then decides, from those words alone: a count is *sold*
when the phrase names a pack, dozen, pair or container ("pack of 6", "a dozen", "a pair",
"two bottles", "three jars", "4-pack"), and must be exact; any other count is a loose group,
and being off by up to `checks.count_tolerance` (default 1) is a note in the `count` result,
not a failure. A phrase that isn't the prompt's own words is treated as sold, so a misquote
can only make the rule stricter. A "fail" verdict explained only by a count is left to this
rule; any other unexplained "fail" still fails.

**Consequences.** The found count is always recorded, so a person can see it at review.
The rule is deterministic and tested on both kinds of count. It reads the prompt's wording
and cannot know what the catalog sells beyond it, so a prompt for a sold quantity should
say so ("a bag of 6 apples", not "six apples").

### A person can override the inspector, never the code checks

**Context.** The inspector is sometimes strict where a person would not be (a count off by
one, a judgement call on style), and only a person approves.

**Decision.** `shotwright review <run> --approve <row> --attempt <n> --reason "..."` approves
an attempt the inspector failed. It is refused when the attempt failed any code check, has
no judged image, or passed (then a plain `--approve` is enough), and the reason is required.
The attempt records the override (reason, findings overridden, time); the row records which
attempt was chosen, and export uses that attempt. The manifest gains an `override_reason`
column, and its `checks` column reads "overridden by a person: <findings>". Sending the row
back for regeneration clears the choice.

**Consequences.** Code still always wins. Every override is visible in the manifest with its
reason.

### Every image normalized to the same subject size

**Context.** Images that pass can still differ in size: one at 84% of the frame next to one at
70% looks inconsistent in a catalog grid.

**Decision.** With `reframe.normalize_fill` (default on), a passing image whose fill is above
`target_fill + fill_band` (70% + 5%) is shrunk to the target with the same safety rules as a
repair (plain border, nothing near an edge, minimum subject size), before the inspector sees
it. The shrunk copy is kept only if it still passes every code check; otherwise the original
stands. The attempt records it as a reframe with reason `normalize` and its scale. For a run
made earlier, `shotwright reframe <run> --normalize` does the same for rows awaiting review:
each shrunk copy is inspected (billed) and replaces the original only if it passes. Rows a
person approved are never changed. Images below the band are left alone: enlarging would
invent detail.

**Consequences.** A batch shows its subjects at about the same size. The cost is detail: a
subject at 84% shrunk to 70% keeps 83% of its pixel width.

### Style cards cached by image hash

**Context.** Each folder's reference needs describing once, not once per run.

**Decision.** The style analyst's card is cached as JSON keyed by the SHA-256 of the image
bytes plus a hash of the analysing model and prompt. Changing any of the three analyses the
reference again; an unreadable cache entry is treated as missing.

**Consequences.** Re-runs with the same reference cost nothing for analysis. The card guides
the inspector, and in `card` reference mode its lighting, shadow, angle and background fields
also go to the image model as text. A change to the analyst's prompt analyses every reference
again on its next run (one vision call each).

### style_match judges light and angle; item colour is natural_colour's

**Context.** The style card had a `saturation` field, and the analyst described what it saw.
A reference of all-white dairy produced a card saying "muted, earthy", and the inspector's
`style_match` then failed vivid tomatoes and chillies for not matching it. The reference's
items say nothing about what colour other products should be.

**Decision.** `style_match` judges only lighting (direction and softness), camera angle,
shadow and background. Item colour belongs to `natural_colour`, judged against the prompt and
the style instruction ("vivid, natural and true to life"), never against the card or the
reference. The style card replaces `saturation` with `colour_rendering` (white balance,
contrast and exposure of the photo as a whole), and the analyst is told never to describe the
objects' colours in any field, the summary included. The inspector is given only the card's
style fields and the style instruction, so colour words cannot reach it even from a card
cached before this change. Tests assert what each prompt says and what the inspector
receives.

**Consequences.** A colourful product is no longer failed for a pale reference, and a dull one
is still failed by `natural_colour`. Cards made before the change are analysed again on the
next run (the analyser prompt is part of the cache key).

### Cost estimates from published prices and stated assumptions

**Context.** OpenAI publishes token prices but no per-image token counts for the 2.6 image
models, nor the input tokens a reference image costs in an edit. The cap must also leave room
for the library's budget holds, which reserve each call's maximum before it is sent.

**Decision.** The assumptions live in the `estimates:` section of `generator.yaml`: output
tokens per quality at 1024×1024 (200, 1,770, 7,040; derived from the earlier model's published
per-image prices at the same output price, scaled by area for other sizes), 4,800 input tokens
per reference (high-fidelity input), 300 prompt tokens, a 35% first-try failure rate, 80% of
attempts reaching the inspector, and the inspector's and analyst's token use. Vision prices
come from the library's catalog and Anthropic image tokens are ⌈w/28⌉×⌈h/28⌉. The recommended
`--max-cost` is expected spending plus `concurrency` in-flight holds, rounded up to $0.50; a
second figure covers every row using every regeneration. `validate` warns when the cap is
lower and states how many rows are expected to fit.

**Consequences.** Estimates are explicit and reviewable, and they are replaced by measured
values: every image's real usage and cost are recorded. Spending not tied to an attempt
(vision calls, an image billed but returned unusable) is recorded as the run's
`other_cost_usd`, so the run total always matches what the providers charged.

### Every cost recorded where it was spent

**Context.** The manifest reports cost per row, and inspections run concurrently on one
router, so a call's cost can't be read from the shared totals.

**Decision.** Each vision agent calls `structured_with_usage()` and returns its result
together with that call's own cost (`Inspection`, `StyleAnalysis`), so the agent trace shows
the cost too. An image's cost is saved on its attempt as soon as it is paid for, and an
inspection's cost with that attempt's verdict. A style analysis is paid once per reference
and saved on its folder; the manifest splits it evenly over the folder's rows in the run. A
cached style card costs nothing. Anything the router paid that has no other home (in
practice, an image billed but returned unusable) is kept as the run's `other_cost_usd`, so
the run total always equals what the providers charged.

**Consequences.** Per-row costs in the manifest sum to the run total, less any
`other_cost_usd`. A concurrency test checks that eight simultaneous inspections each report
their own cost.

### Estimates switch to measured costs

**Context.** The first estimate rests on stated assumptions; real runs show what images and
inspections actually cost.

**Decision.** Before a run, the estimate reads the state of earlier runs in the output folder
made with the same generator (model and quality), the same inspector and the same image size.
With at least 5 images, their mean image cost replaces the assumed one; likewise 5
inspections for the inspection cost, and 20 judged attempts for the failure rate and the share
of attempts that reach the inspector. With reframing on, failed attempts that could have been
reframed count as inspections rather than failures. The inspection cost is per inspector
call: each attempt counts its calls (a normalized copy inspected again adds one), and for
states saved before calls were counted, the count is inferred from the cost against the
median single call. The estimate says which figures are measured, and from how many samples.

**Consequences.** Estimates get more accurate with every run, and stay on the assumptions
until a measurement is large enough to mean something. A different model, quality or size
starts again from the assumptions.

## Configuration

### Blank environment values fall back to defaults

**Context.** Users copy `.env.example`, whose values are blank. Without care, a blank
`LLM_TIMEOUT_SECONDS=` or `SHOTWRIGHT_PROFILE=` fails validation.

**Decision.** The app's `Settings` subclass sets `env_ignore_empty=True`.

**Consequences.** A freshly copied `.env.example` loads cleanly; a test proves it.

## Inputs and validation

### Validate everything before the first billed call, and report it all at once

**Context.** A batch of hundreds of rows that fails on row 212, because of a duplicate file name
or a missing reference, has already paid for 211 images. Fixing one problem per attempt is
slow.

**Decision.** `validate_job` checks the CSV's structure, every row, uniqueness, names,
references and the output format before anything is generated, and returns every problem with
its CSV line number. Warnings (unused references, unknown `done` values) don't block a run.
`shotwright validate` adds the output-folder check, and creates nothing.

**Consequences.** One validation pass lists everything to fix. The run command (and the app)
refuse to start while errors remain.

### File-name collisions are compared case-insensitively

**Context.** macOS and Windows file systems ignore case by default, so `Apples.jpg` and
`apples.jpg` would overwrite each other there but not on Linux.

**Decision.** `(folder, file_name)` pairs must be unique after case folding, on every platform.

**Consequences.** A CSV that is valid on one machine is valid on all of them.

### Safe names: one path component each

**Context.** `folder` and `file_name` come from a spreadsheet and become paths on disk.

**Decision.** Each must be a single component: not empty, no `/` or `\`, no `..`, no leading dot,
no control characters, no leading or trailing spaces, at most 255 bytes. File names need a
`.jpg`, `.jpeg`, `.png` or `.webp` extension and a name before it.

**Consequences.** Some legitimate names (for example `a..b.jpg`) are refused. This is the
simplest rule that is obviously safe.

### The `done` column skips rows

**Context.** The exporter fills in `done` on a copy of the CSV, and users re-run the same CSV
after adding rows.

**Decision.** `yes`, `y`, `x`, `1`, `true` and `done` (any case) mark a row done; done rows are
left out of a run unless explicitly included. An unrecognised value is a warning and counts
as not done.

**Consequences.** Re-running a partly finished CSV pays only for new rows.

### Output format follows the file name unless fixed

**Context.** The CSV names each file, extension included, and the app expects exactly those
names.

**Decision.** `output.format: auto` (the default) writes each image in the format its extension
names. A fixed format (`jpeg`, `png`, `webp`) requires every file name to match it, and
validation reports any that don't. File names are never changed.

**Consequences.** A file called `apples.jpg` is always a JPEG.

### A default cost cap

**Context.** A run without a cap can spend without limit if prompts keep failing checks.

**Decision.** `generation.max_cost_usd` defaults to 10.00 and must be positive. There is no
"unlimited" setting.

**Consequences.** Large catalogs need an explicit, higher cap in `job.yaml` or `--max-cost`.
`validate` states the cap a batch needs (see "Cost estimates").

## Output files

### One write guard for every file

**Context.** Paths come from user input, and the output folder may contain symlinks.

**Decision.** Every target is built by `safe_target(root, folder, file_name)`. It checks both
names and then requires the resolved path, with symlinks followed, to be inside the resolved
output folder. `atomic_write` repeats that check before and after creating parent folders. It
writes to a temporary file in the same folder, fsyncs it and renames it into place.

**Consequences.** A symlinked folder or file that points outside the output folder is refused.
A crash never leaves a partial image or a partial `state.json`.

### Overwrite policy: ask, skip, overwrite, keep both

**Context.** Exports into an existing app folder may meet files with the same names.

**Decision.** `plan_write` takes a policy. `ask` raises `OverwriteDecisionNeeded` for an
existing file. `find_conflicts` lists every clash up front, so the interface can ask once per
batch. `keep_both` uses the first free `name-N.ext`, starting at 2.

**Consequences.** Nothing is overwritten without an explicit choice.

### Run folders are timestamped and never reused

**Decision.** `<output>/<YYYYMMDD-HHMMSS>-<job-slug>/`, created exclusively; a clash in the same
second gets `-2`, `-3`, ...

## Run state

### Self-contained run folders, saved after every change

**Context.** Generation is paid per image. A crash, a pause or a deliberate stop must not cost
the same image twice. Edits to the source CSV mid-run must not change what the run is doing.

**Decision.** A run folder holds its own copy of the CSV (byte for byte), the references and
the job settings, plus `state.json`. The store rewrites `state.json` atomically after every
change, under a lock shared by worker threads. It records each paid image, and its cost,
*before* checking it. On resume, an attempt with an image but no verdict is checked again, not
regenerated. Every paid attempt, including failed calls that cost money, counts toward the
attempt limit and the cost cap. Row status changes follow a fixed table, and only a reviewed
image (`needs_review`) can become `approved`. A run whose CSV copy no longer matches the hash
recorded at the start refuses to load.

**Consequences.** Resuming needs only the run folder (`shotwright resume <run>`).

### The attempt is saved before its image

**Context.** Saving an image and recording it are two writes. If the process stops between
them, either the image exists without a record (paid again on resume, and missing from the
cap) or the record exists without the image.

**Decision.** The attempt, with its cost and image hash, is saved first and the image second.
When a session starts, still holding the run's lock, any attempt whose image never reached
disk is marked "image lost": its cost stays counted and the row continues with its next
attempt. Loading a run never writes, so `status` and `resume`'s preview can't disturb a run
another process is writing.

**Consequences.** A crash can lose at most one image, never its cost. The remaining window,
between the provider's response arriving and the first write, is unavoidable: no record of a
response can be saved before the response exists.

### One process per run

**Context.** Two processes resuming the same run would generate the same rows twice and
overwrite each other's state.

**Decision.** `run`, `resume`, `review` and `export` hold an exclusive OS file lock on
`<run>/run.lock`, taken without waiting (`flock` on Linux and macOS, `msvcrt` on Windows).
The file names the holder (process id and host) for the error message. `status` takes no lock
and only reads.

**Consequences.** A second process is refused at once with "in use by pid ... on ...". The
operating system releases the lock when its process ends, however it ends, so a crashed run
never leaves a stale lock and nothing needs cleaning up.

## Orchestration

### Rows in order, a few at a time

**Context.** Concurrency speeds a batch up, but the run log, progress and review must read in
CSV order, and a cost cap must stop cleanly.

**Decision.** Worker threads (default 3) take unfinished rows in ascending `no`. Progress lines
are emitted in row order: a finished row waits for the rows before it. When the budget cap
refuses a call, no new row starts and rows in flight stop before their next paid call; the
run ends as `cost_capped`. `stop()` and Ctrl-C behave the same way and end it as `stopped`.
Each session's cap is the run's cap minus everything earlier sessions spent. `run.log` is
rewritten from the state at the end of every session, so it is always complete and ordered.

**Consequences.** Output order never depends on timing. A capped or stopped run continues with
`shotwright resume`, optionally with a higher `--max-cost`.

### Rate limits and outages don't use up attempts

**Context.** The SDKs retry transient errors a few times within seconds. A longer rate limit
or an outage would otherwise turn into failed attempts and skipped rows.

**Decision.** An error is transient if its cause (kept by the library) has status 408, 409,
429, 5xx or 529, or is a rate-limit, connection, timeout or overloaded error, judged by class
name so no SDK is imported. Transient errors are waited out (10, 30, 60 and 120 seconds) and
the row is tried again without counting an attempt. If it still fails, the row is left for the
next session and the run ends as `paused`. Any other generation failure uses an attempt.

**Consequences.** Outages cost time, not attempts. A content-policy refusal or an unusable
image still counts, so a row can't retry forever.

### A person reviews from the command line until the app

**Context.** Only approved images are exported, and no agent may approve.

**Decision.** `shotwright review <run>` lists the images awaiting review and takes
`--approve`, `--skip` and `--regenerate` with row numbers (`1,3-5`, or `all` for approve).
`--regenerate` sends a row back to `pending` and gives it a fresh round of attempts; earlier
attempts are kept.

**Consequences.** The full flow (run, review, export) works without the app. The app offers
the same actions on the same state.

## Export

### Approved images, a manifest, the CSV with `done`, and a zip

**Context.** The point of a batch is a folder of correctly named files to drop into an app,
and a record of how each came to be.

**Decision.** `shotwright export <run>` writes each approved row's chosen image to
`<target>/<folder>/<file_name>` through the write guard, re-encoded in the format its
extension names (or the fixed format), JPEG flattened onto white. The target defaults to the
run folder. Existing files follow the overwrite policy, asked once for the whole export.
`manifest.csv` lists every row: status, attempts, a check summary, the skip reason, image,
inspection and analysis cost, the total, the exported file's SHA-256 and its path.
`prompts-done.csv` is the run's CSV with `done` set to `yes` for exported rows, with every
other value, the BOM and the line endings kept; a missing `done` column is added. The zip
holds the images, the manifest and that CSV, with fixed timestamps.

**Consequences.** The source CSV changes only with `--update-source`, and only if it is
still byte for byte the CSV the run started from; otherwise the export refuses and points to
`prompts-done.csv`.

### Pure white backgrounds on export, by a smooth tone curve

**Context.** Generated "white" backgrounds are usually 245–254 and slightly tinted, which
shows as a grey box on a white web page.

**Decision.** With `output.whiten_background` (default off), each exported copy goes through
a per-channel tone curve: unchanged up to 16 levels below the measured background colour,
then a monotone cubic that leaves that knee with slope 1 and reaches 255 with slope 0 at
the border's 0.5th percentile, so the grain around the background turns white too, with no
hard clip or kink. Only the background is changed: the subject is the subject mask widened
to the filled convex outline of each item or touching group (gaps under 1.5% of the side
closed first), because clear glass, milk or a white plate can be as bright as the background.
The curve fades in over 1% of the side away from that outline. A background that isn't
near-white is left alone. Stored attempts are never changed. Outline handling uses OpenCV
(`opencv-python-headless`), already installed for OCR and now declared directly.

**Consequences.** The background of the border is pure white (on real images, 99.7–100% of
it). The shadow's body is below the knee and keeps its depth; only its faintest fringe is
lifted. Background enclosed by a group's outline (between a bottle and a wedge of cheese)
keeps its original level, about 2 levels below white: invisible at normal contrast.

## Quality checks

### Offline OCR with RapidOCR on ONNX Runtime

**Context.** The text check needs OCR that is maintained, works offline, installs with pip
alone (for Docker and CI), and is fast enough to run on every image.

**Decision.** Use [RapidOCR](https://github.com/RapidAI/RapidOCR) 3.x (`rapidocr`) with
`onnxruntime`. Its default detection and recognition models ship inside the wheel, so nothing
is downloaded at run time; a test runs OCR with network connections refused. Tesseract was
ruled out because it needs a system binary. EasyOCR, docTR and PaddleOCR were ruled out as
much heavier (PyTorch or Paddle) for the same job. The detector loads once per process,
lazily, and is shared between threads behind a lock.

**Consequences.** About 30 MB of models and OpenCV (headless) in the install. OCR takes roughly
0.1–0.5 s per 1024×1024 image on a laptop CPU. The detector sits behind a small protocol, so
another engine can replace it.

### What counts as text, and how OCR looks for it

**Context.** Image models rarely add big labels; they slip in small print, faint grey text,
text bent around a curved surface and short codes near an edge. At full-frame resolution,
OCR misses much of this. On real produce it also half-reads texture: speckled pear skin as
`01212`, walnut ridges as `2P` or `The`, a round fruit as `●` or `O`, two round items as `00`.
A grocery catalog is full of such textures (dal, spices, seeds, nuts, greens).

**Decision.**
- **Two passes:** OCR runs on the whole image, then on the subject's bounding box enlarged so
  its longer side is 1280 px (`checks.ocr_zoom_side`; 0 turns the second pass off). Each hit
  is judged in the pixels it was found in, then its box is mapped back to the full image.
- **Box threshold:** RapidOCR's detection box threshold is lowered from 0.5 to 0.3, which
  keeps short codes such as "A1".
- **Ignored:** fewer than two letters or digits, confidence under 0.5, or only round glyphs
  (`0 O o Q D C c 6 8 9`). Real print ("500g", "A1") always has another character.
- **Fail (strong):** confidence at least 0.9 (`ocr_fail_confidence`), at least three letters
  or digits (`ocr_fail_chars`), and a box shaped like a line of print: its short side at least
  16 px, its opposite edges within 30% of each other, and between 0.1 and 1.2 box-heights of
  width per character. Texture hits are slivers a few pixels across or boxes spanning a whole
  item; printed lines are not.
- **Suspect (weak):** anything else that isn't ignored. It passes the code check and goes to
  the inspector (next decision).

All thresholds are in `job.yaml` under `checks:`.

**Consequences.** Measured with the shipped check on 111 real text-free views (the two
example references, a live-generated lemon, and 108 crops of them enlarged to 1024 px) and on
312 planted-text images (six variants on three real and 40 synthetic images):

| | Old rule (fail at 0.6, two characters) | Two levels: fail | Two levels: suspect |
|---|---|---|---|
| Real text-free views, both passes | 1 / 111 fail | 0 / 111 | 4 / 111 |
| Real text-free views, full frame only | 1 / 111 fail | 0 / 111 | 2 / 111 |
| Synthetic good images | 0 / 40 | 0 / 40 | 0 / 40 |

Planted text caught, as fail + suspect out of 52 per variant, with the zoomed pass (full frame
only in brackets):

| Variant | Old rule | Fail | Suspect | Caught |
|---|---|---|---|---|
| `text` | 52 (41) | 52 (41) | 0 (0) | 52 (41) |
| `text_small` | 51 (35) | 51 (35) | 0 (0) | 51 (35) |
| `text_low_contrast` | 50 (46) | 50 (46) | 0 (0) | 50 (46) |
| `text_angled` | 51 (44) | 51 (42) | 0 (2) | 51 (44) |
| `text_curved` | 38 (23) | 22 (8) | 22 (16) | 44 (24) |
| `text_edge_code` | 35 (28) | 31 (26) | 5 (4) | 36 (30) |

No planted image that the old rule caught is missed by the two-level check. The zoomed pass
raises the catch rate on every variant and costs two extra suspects on texture in 111 views.
It also takes roughly twice the OCR time (about 0.5 s per image). Short edge codes remain the
hardest case for OCR, and the inspector checks for them on every image regardless. A single
printed letter, a code made only of round glyphs, and letterless logos are left to the
inspector.

### Weak OCR hits go to the inspector

**Context.** A pass/fail text check either fails good photos of textured produce or lets
faint real print through. Each false failure costs a regeneration, and on a textured item
every regeneration may fail the same way, so the row is skipped. This decision softens "code
checks always win" for this one check.

**Decision.** Suspects (at most six, strongest first: `ocr_max_suspects`) don't fail the code
check. The inspector receives each one's OCR text, confidence and box, plus an enlarged
close-up of the region, and must return a ruling for every suspect id: `is_text` with a
reason. The pipeline turns the rulings into a `text_suspects` check result (source
`inspector`) that stores every suspect with its ruling. Any `text` ruling fails the attempt.
A suspect with no ruling counts as text: weak evidence is cleared only by an explicit "not
text". The inspector runs only after every code check passes, as before. Strong text never
reaches it.

**Consequences.** On the measured real text-free views, no image fails on texture; about one
in 30 sends a suspect to the inspector, adding one close-up image to that inspection.
Planted print that OCR reads only weakly (curved, edge codes) is now caught by the
inspector's ruling rather than code alone, so the inspector's accuracy on suspects matters
and is part of the evaluation. Tests break each rule on purpose (no line-shape test, every
suspect failing, zoomed hits judged after mapping, round-glyph rule dropped, a missing ruling
treated as "not text", a `text` ruling not failing, suspects not sent) and the suite fails.

### Background colour is read from the prompt

**Context.** The background check needs the colour the prompt asked for, without changing the
prompt.

**Decision.** A pattern finds "<colour> [modifiers] background|backdrop" in the prompt (white,
light grey, grey, black; "off-white" names no exact colour and is not checked). The border
band (2% of the side) must be at least 97% within 20 levels of that colour on every channel.
Its standard deviation must stay at or below 8, and each corner's median must be within
tolerance. `checks.background` fixes the colour or turns the check off. If no colour is named,
the check is reported as not applicable.

**Consequences.** Grey tints, linen and paper textures, gradients and dark corners fail.
Prompts that describe the background in other words aren't checked for colour.

### The subject is segmented against the border, not the expected colour

**Context.** If the background is the wrong colour, segmenting against the *expected* colour
would make the whole frame "subject", and margin and fill would fail for the wrong reason.

**Decision.** The subject is every pixel more than 32 levels (on any channel) from the border's
median colour. A row or column joins the bounding box only when at least 0.5% of its pixels
are subject, so dust and noise don't stretch it. The background check leaves subject pixels
out of the border, so an item cut off at the edge is a margin failure, not a background one.
Soft shadows (a few tens of levels darker) are not subject.

**Consequences.** Each defect is reported by the check that owns it. Very pale items on white
(a glass of water) can segment weakly; the inspector covers them.

### Fill is the subject's longer side, not its area

**Context.** Prompts say "fills about 70% of the frame". That describes extent, not area. The
pixel area of a 70%-wide round item is under 40% of the frame, which would sit below the
45–85% range meant to accept it.

**Decision.** Fill is the longer side of the subject's bounding box divided by the frame side.
Allowed range 45–85% by default. The pixel coverage is reported alongside for information.

**Consequences.** "Fills about 70%" prompts land in the middle of the range, and the margin
check (4% per side, so at most 92%) and the upper fill bound don't contradict each other.

### Exposure uses brightness, not luminance

**Context.** Luminance weights red and blue lightly, so a vivid red apple measures as dark and
flat even when it is well exposed.

**Decision.** On subject pixels, brightness is the HSV value (the largest channel). The
subject fails if its median brightness is below 40 (too dark), if the 5th–95th percentile
brightness range is below 30 (flat or muddy), or if more than 25% of its pixels have a channel
at 255 (blown out).

**Consequences.** Vivid colours pass. Genuinely very dark products (black olives, dark
chocolate) can trip "too dark" and need a lower `dark_value_max`.

### Planted defects with labelled side effects

**Context.** Measuring the checks needs exact ground truth, and some defects legitimately
trigger a second check: an enlarged item's shadow reaches the border.

**Decision.** Defects are deterministic changes to good images. Each label lists the checks that
must fail, the ones that may also fail, and whether the inspector should reject the image.
Synthetic good images (seeded, rendered with NumPy) stand in for real ones in tests and in
the default set.

**Consequences.** The checker accuracy evaluation is free and repeatable. The synthetic images
are cleaner than real photos, so the evaluation is also run on real approved images
(`--source`).

## Evaluation

### The inspector is evaluated on planted defects in real approved images

**Context.** The synthetic studio shots prove the code checks, but they are shaded shapes, not
products: an inspector shown them under a generic prompt fails them for missing items or
realism, which says nothing about how it judges real photos.

**Decision.** `eval defects --run` plants the same defects on a finished run's approved images,
each keeping its row's prompt and folder; the set records the run's references and style
instruction. The inspector judges every image of such a set, whatever the code checks said,
with the same inputs a run would give it (including the weak text hits the code checks
found). Code checks and inspector are scored separately, per defect, against the untouched
images of the same set. `eval inspector` refuses a set with no source run.

**Consequences.** The inspector's recall per defect is measured on realistic images and is
comparable with the code checks'. Precision rests on few untouched images (one per source),
so false alarms are also counted on real batches (`eval batch`).

### The inspector at 1024 and 768 pixels

**Context.** An inspection's image tokens grow with the square of its side. A smaller image
would cost less, if it loses no accuracy.

**Decision.** The inspector evaluation runs at both sizes on the same images: a Lanczos-resized
copy, suspect boxes scaled with it, nothing else different. Runs keep inspecting at full size
until the comparison says otherwise.

**Consequences.** The report puts should-fail images caught, untouched images failed and the
measured cost per inspection side by side for each size and profile.

### A pairwise judge, asked twice with the positions swapped

**Context.** "Does the reference help?" needs a judgement of style that code can't make, and
vision models tend to prefer whichever option comes first.

**Decision.** A `judge` agent, on a different model from the inspector, compares two options
at a time on lighting, camera angle, shadow and background only, never objects or item colour.
*Fidelity* shows the reference and one row's image from two arms; *consistency* shows two rows
from the same folder as a pair from each arm. Every comparison is asked in both orders, and an
arm wins only when the judge picks it both times; anything else is a tie. Opposite picks and
the share of first-position picks are reported.

**Consequences.** Position bias can turn a win into a tie but never into a win for the wrong
arm, and its size is visible. Judgements cost two calls each.

### A no-reference arm, for evaluation only

**Context.** Measuring what the reference adds needs images made without it. Runs must always
use the reference, as an image or as its style card.

**Decision.** The generator accepts a third mode, `none` (the prompt and the style instruction
only). Only the reference comparison uses it; the run settings (`reference_mode`) accept only
`image` and `card`.

**Consequences.** The comparison has a true baseline, and a run can't be configured without its
reference.

### Leaks: labelled by a person, with the inspector as a second measure

**Context.** Whether the reference's own objects leak into the images is the question behind
the `card` reference mode. The inspector's `no_extra_objects` finding flags extra objects, but
not whether they came from the reference, and it has not been measured as a leak detector.

**Decision.** The reference comparison inspects every image and writes `leak-labels.csv`, one
line per image with the inspector's note and an empty `leaked` column. A person's labels are
the ground truth; once they are filled in, the report counts leaks per arm and scores the
inspector against them.

**Consequences.** The leak rate per mode doesn't depend on the inspector being right, and the
inspector's accuracy at spotting leaks is measured as a by-product. Labelling takes a person a
few minutes per batch.

### Batch metrics from saved state, with "passed in time"

**Context.** A run's state records every attempt, but recovery and review change it after the
pipeline finished: reframing a skipped row's saved images passes old attempts, and a person can
send a passed row back.

**Decision.** An attempt passed *in time* if it passed before the next attempt was made (a
repair's own timestamp counts). A row's first round ends at its first pass in time or at the
regeneration limit. First-try pass rate, regenerations and pipeline skips come from the first
round; recoveries and later approvals are counted separately. A passed image a person rejected
is one followed by a newer attempt, or the pass on a row they skipped. Active time leaves out
gaps over ten minutes.

**Consequences.** The metrics describe what the pipeline did, not what was repaired afterwards,
and they can be computed for any finished run without calling a model.

### Billed evaluations are journaled and capped

**Context.** An evaluation makes dozens to hundreds of billed calls; an interruption must not
pay for them twice, and a mistake must not run away.

**Decision.** Each billed evaluation shows a line-by-line estimate and asks first, then runs on
one router capped at the confirmed amount, a few calls at a time; the cap stops new calls. Each
finished call is appended to a JSON-lines journal (a torn last line is skipped, and the next
record starts on a new line), and running the command again does only what is missing. A
generated image is saved with its cost before it is checked. An output folder holding an
evaluation with other settings is refused.

**Consequences.** Evaluations resume for free, and the cost of each one is known before it
starts.

## Code structure

### Layering enforced by a test

**Context.** Agent apps tangle quickly: an agent calls another agent, a utility starts calling a
model, and costs and failures become hard to trace.

**Decision.** Packages are layered `interfaces` → `orchestrator` / `evals` → `agents` → `llm` /
`tools` → `schemas` / `config` / `observability`, with downward-only imports. Same-rank
packages don't import each other, except within the foundation rank. Agents import only the
shared agent base. Tools never import a model client. Imports of `agentkit` count at the layer
they serve. Prompts are package files, and modules stay under 300 lines.

**Consequences.** `tests/test_architecture.py` fails on any violation, so the rules can't drift.

## Tooling

### uv, hatchling, ruff, pytest; CI on Python 3.11 and 3.12

**Decision.** Build with hatchling and install with uv. Lint and format with ruff, test with
pytest. Tests never call a real API; opt-in live tests are marked `live`. GitHub Actions runs
lint and tests on 3.11 and 3.12. No lock file is committed: the only pinned dependency that
matters for behaviour is mg-agentkit's tag, and the others use lower bounds.

**Consequences.** A fresh clone installs with one command. A third-party release can still
change behaviour between runs; CI catches that.
