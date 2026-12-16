# Architecture

ShotwrightAI is a layered Python package on top of
[mg-agentkit](https://github.com/maheshgadi-ai/mg-agentkit). Models are reached only through
the library's role router and image client; everything else is plain, tested code.

## Layers

```mermaid
flowchart TD
    subgraph L4[interfaces]
        cli[CLI · Typer]
        ui[Streamlit app]
    end
    subgraph L3[orchestration]
        orch[orchestrator]
        evals[evals]
    end
    subgraph L2[agents]
        sa[style_analyst]
        gen[generator]
        insp[inspector]
        judge[judge]
    end
    subgraph L1[capabilities]
        llm[llm · router, image provider]
        tools[tools · checks, CSV, files]
    end
    subgraph L0[foundation]
        schemas[schemas]
        config[config]
        obs[observability]
    end
    L4 --> L3 --> L2 --> L1 --> L0
```

| Layer | Packages | May import |
|---|---|---|
| 4 | `interfaces` | everything below |
| 3 | `orchestrator`, `evals` | agents, llm, tools, foundation |
| 2 | `agents` | llm, tools, foundation; within `agents`, only `agents.base` |
| 1 | `llm`, `tools` | foundation; `tools` never imports a model client |
| 0 | `schemas`, `config`, `observability`, `prompts` | each other, and nothing above |

`agentkit` imports count at the layer they serve: `agentkit.config` and
`agentkit.observability` at 0, `agentkit.llm` and `agentkit.tools` at 1, `agentkit.agents` at
2. Only those public packages may be imported. `tests/test_architecture.py` enforces every
rule in this table.

## Roles and routing

```mermaid
flowchart LR
    env[Environment<br/>MODEL__ROLE, IMAGE_MODEL,<br/>SHOTWRIGHT_PROFILE] --> resolve
    prof[profiles/budget.yaml<br/>profiles/default.yaml] --> resolve
    gen[profiles/generator.yaml] --> resolve
    resolve[resolve_roles<br/>+ routing rules] --> router[agentkit ModelRouter<br/>style_analyst, inspector, judge]
    resolve --> images[agentkit ImageClient<br/>generator]
```

- **Vision roles** (`style_analyst`, `inspector`, `judge`) are routed by mg-agentkit's
  `ModelRouter` from the profile file. The library validates each model against its catalog and
  deprecation list.
- **The generator** is an image model, named per profile in `generator.yaml` and checked
  against the library's image model file. It is served by the library's `ImageClient`, which
  shares the router's budget cap, usage totals and tracer.
- **Routing rules**, checked after environment overrides: the inspector's provider differs from
  the generator's, and the judge's model differs from the inspector's.

## Observability

`build_app_tracer` wraps the library's Langfuse tracer with the app name `shotwright`, so every
trace carries the `app:shotwright` tag. Without Langfuse keys, tracing is a no-op. The router
records tokens, input images, generated images and cost per role and per run. `setup_logging`
sends the app's and the library's logs through one JSON-lines handler.

## Inputs, files and run state

```mermaid
flowchart LR
    job[job.yaml] --> load[load_job<br/>paths resolved]
    load --> val[validate_job<br/>every problem at once]
    csv[prompt CSV] --> val
    refs[reference images] --> val
    val -- ok --> store[RunStore.create<br/>self-contained run folder]
    store --> state[(state.json<br/>saved after every change)]
    state --> resume[RunStore.load<br/>next unfinished row]
```

| Module | Layer | Responsibility |
|---|---|---|
| `schemas/job.py` | schemas | `job.yaml` model and defaults, including the style instruction from `prompts/style_instruction.txt` |
| `schemas/catalog.py` | schemas | CSV rows, validation issues and the report |
| `schemas/run_state.py` | schemas | Run, row and attempt state; allowed row status changes |
| `tools/jobs.py` | tools | Load `job.yaml` and resolve its relative paths |
| `tools/csv_io.py` | tools | Read the CSV (BOM-aware), keeping every column and prompt verbatim; select rows |
| `tools/names.py` | tools | Rules for safe folder and file names |
| `tools/validation.py` | tools | All pre-run checks, including decoding the references |
| `tools/paths.py` | tools | Output folder checks, the write guard, overwrite policy, atomic writes |
| `tools/run_store.py` | tools | Run folder creation, thread-safe state changes, resume |

None of these modules call a model; they are plain code with their own tests.

## Checks and evaluation tooling

```mermaid
flowchart LR
    img[image bytes] --> dec[decode<br/>+ size]
    dec --> seg[find_subject<br/>vs border colour]
    prompt[prompt] --> bgspec[expected_background]
    bgspec --> bg[background]
    seg --> bg
    seg --> mar[margin]
    seg --> fill[fill]
    seg --> exp[exposure]
    dec --> ocr[text · RapidOCR<br/>full frame + zoomed subject]
    seg --> ocr
    ocr -->|strong| fail[fail]
    ocr -->|weak| sus[suspects + close-ups<br/>to the inspector]
```

| Module | Layer | Responsibility |
|---|---|---|
| `tools/checks/imaging.py` | tools | Decode (with a pixel limit), size check, pixel helpers |
| `tools/checks/background.py` | tools | Background colour from the prompt; the background check |
| `tools/checks/subject.py` | tools | Subject segmentation, margin and fill |
| `tools/checks/text.py` | tools | OCR detector protocol, RapidOCR detector, the two-level text check, suspect close-ups |
| `tools/checks/exposure.py` | tools | Dark, flat and blown-out subjects |
| `tools/checks/__init__.py` | tools | `run_checks`: every check, in a fixed order |
| `evals/synthetic.py` | evals | Seeded synthetic good images |
| `evals/defects.py` | evals | Planted defects and their labels |
| `evals/defect_set.py` | evals | The labelled image set and `labels.csv` |

## Generation and inspection

```mermaid
sequenceDiagram
    participant P as RowPipeline
    participant G as Generator
    participant S as RunStore
    participant C as Code checks
    participant I as Inspector
    P->>G: prompt (verbatim) + reference image, or + style card text (card mode)
    G-->>P: image, cost
    P->>S: record_image (saved before any check)
    P->>C: run_checks
    opt only margin / fill too large, intact, plain border
        P->>S: reframe (original kept)
        P->>C: run_checks on the reframed image
    end
    opt passed, but above the target size (normalize_fill)
        P->>S: shrink to the target (kept only if it still passes)
    end
    alt every code check passes
        P->>I: prompt, style card, image
        I-->>P: six findings + verdict
    end
    P->>S: record_verdict
    alt passed
        P->>S: needs_review
    else attempts left
        P->>G: same prompt, same reference
    else none left
        P->>S: skipped (last reasons)
    end
```

| Module | Layer | Responsibility |
|---|---|---|
| `llm/image_provider.py` | llm | `ImageProvider` interface; OpenAI Images API edits (with a reference) or generations (without) through the library's image client |
| `llm/cost.py` | llm | Pre-run estimate and the recommended `--max-cost` |
| `agents/generator.py` | agents | Request text (prompt, style instruction, and the style card in card mode) and one image per call |
| `agents/style_analyst.py` | agents | Style card for a reference, cached by image hash |
| `agents/inspector.py` | agents | Six findings and a verdict for one image |
| `agents/judge.py` | agents | Evaluations only: which of two options matches a style better |
| `evals/sources.py` | evals | Labelled sets built from a run's approved images, with its references |
| `evals/checker_accuracy.py`, `scoring.py` | evals | Code checks over a set; precision and recall per check and per defect |
| `evals/inspector_eval.py` | evals | The inspector over a set at each size, journaled |
| `evals/batch_metrics.py` | evals | Batch metrics from a run's saved state |
| `evals/reference_eval.py`, `judging.py` | evals | The reference comparison's images, checks, inspections and pairwise judgements |
| `evals/estimates.py`, `report.py`, `reference_report.py` | evals | Cost estimates and Markdown reports |
| `tools/style_cache.py` | tools | Style cards on disk, keyed by image and analyser |
| `orchestrator/row_pipeline.py` | orchestrator | One row: generate, check, reframe if that is all it needs, inspect, regenerate or skip; resume-safe |
| `orchestrator/recover.py` | orchestrator | `shotwright reframe`: reframe and inspect the saved images of skipped rows |
| `orchestrator/normalize.py` | orchestrator | `shotwright reframe --normalize`: shrink earlier passing images to the target size |
| `tools/verdicts.py` | tools | The inspector's verdict as check results; counts judged against the tolerance |
| `tools/review.py` | tools | A person's override of the inspector (never of code) |
| `tools/whiten.py` | tools | Pure white background on exported copies, by a smooth tone curve |
| `tools/reframe.py` | tools | Whether an image can be reframed; shrink, centre and feather it; save it beside the original |
| `orchestrator/costs.py` | orchestrator | Keeps saved spending in step with the router's totals; the cap left for a session |
| `prompts/style_analyst.md`, `prompts/inspector.md` | prompts | The vision agents' instructions |

The generator wraps an image provider and has no prompt of its own beyond the job's style
instruction. The style analyst and inspector are `BaseAgent`s that attach their image to the
user message; every call goes through the router, so the cost cap, usage and tracing are
shared.

## Sessions, export and costs

```mermaid
flowchart LR
    cli[run / resume] --> lock[RunLock<br/>one process per run]
    lock --> load[RunStore.load<br/>+ repair lost images]
    load --> budget[session budget<br/>cap minus spent]
    budget --> comps[components<br/>one router, capped]
    comps --> batch[BatchRunner<br/>rows in order, N workers]
    batch --> rp[RowPipeline per row]
    rp --> state[(state.json)]
    batch --> log[run.log<br/>row order]
    review[review<br/>approve / skip / regenerate] --> state
    state --> export[export<br/>files, manifest, done CSV, zip]
```

| Module | Layer | Responsibility |
|---|---|---|
| `orchestrator/session.py` | orchestrator | Create a run; run a session under the run lock with the remaining budget |
| `orchestrator/batch.py` | orchestrator | Workers over unfinished rows in order; backoff; cap and stop; ordered progress |
| `orchestrator/retry.py` | orchestrator | Which provider errors are transient; the backoff schedule |
| `orchestrator/costs.py` | orchestrator | Unattributed spending kept in step with the router; the session budget |
| `tools/run_lock.py` | tools | Exclusive OS lock on `run.lock`, released by the OS if the process dies |
| `tools/run_log.py` | tools | `run.log` from the state: additions to every prompt, one line per row |
| `tools/export.py` | tools | Approved images, `manifest.csv`, `prompts-done.csv`, zip, optional source update |
| `tools/encode.py` | tools | Re-encode an image in the format its file name asks for |
| `tools/measured.py` | tools | Mean costs and rates from earlier runs, for the estimate |
| `interfaces/run_cli.py` | interfaces | `run`, `resume`, `status`, `review`, `export` |

Costs are recorded where they are spent: an image on its attempt, an inspection with the
attempt's verdict, a style analysis on its folder. The vision agents get each call's own
cost from `structured_with_usage()`, so concurrent rows never mix. `other_cost_usd` holds the
rest (images billed but unusable), so the run's total always equals the providers' charges.
