"""The inspector evaluation and the reference comparison, end to end on stub models."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval_fakes import RecordingInspector, StubProvider, stub_models
from fakes import NoText, StubGenerator, StubInspector, stub_components
from shotwright.agents.generator import CARD_HEADING
from shotwright.config import Settings
from shotwright.evals.checker_accuracy import CODE_RESULTS, load_code_results, run_code_checks
from shotwright.evals.defect_set import build_defect_set, read_labels
from shotwright.evals.inspector_eval import EvalSetError, inspect_set, latest, require_source
from shotwright.evals.judging import judge_journal, run_judging, summarize
from shotwright.evals.reference_eval import latest_arms, run_arms
from shotwright.evals.reference_report import (
    read_leak_labels,
    reference_report,
    write_leak_template,
)
from shotwright.evals.sources import SetSource, sources_from_run, write_set_source
from shotwright.orchestrator.batch import BatchRunner
from shotwright.orchestrator.session import create_run
from shotwright.schemas import TextSuspect
from shotwright.schemas.evals import CodeOutcome
from shotwright.tools import RunStore, load_job, read_prompt_csv, select_rows

APPLES = "Three red apples on a pure white background."
MILK = "A bottle of milk on a pure white background."
FRUIT = "A bowl of fruit on a pure white background."
CSV = (
    "no,folder,file_name,prompt\n"
    f'1,products,apples.png,"{APPLES}"\n'
    f'2,products,milk.png,"{MILK}"\n'
    f'3,categories,fruit.png,"{FRUIT}"\n'
)
REFS = {"products": "ref-products.png", "categories": "ref-cat.png"}


def finished_run(make_job, root: Path, inspector=None) -> RunStore:
    job = load_job(make_job(CSV, references=REFS))
    parsed, _ = read_prompt_csv(job.csv, job.columns)
    store = create_run(
        job, parsed, select_rows(parsed.rows), output_root=root, profile="budget",
        settings=Settings(_env_file=None),
    )  # fmt: skip
    parts = stub_components(StubGenerator(), inspector or StubInspector())
    BatchRunner(store, parts, cache_dir=root / ".style-cards").run()
    return RunStore.load(store.run_dir)


def real_set(make_job, tmp_path: Path) -> Path:
    store = finished_run(make_job, tmp_path / "runs", StubInspector(fail_prompts={MILK}))
    out = tmp_path / "set"
    sources = sources_from_run(store.run_dir)
    build_defect_set(sources, out, defects=["crop", "desaturated"])
    write_set_source(store.run_dir, out)
    run_code_checks(out, detector=NoText())
    return out


def test_a_run_gives_its_approved_images_with_their_own_prompts(make_job, tmp_path) -> None:
    store = finished_run(make_job, tmp_path / "runs", StubInspector(fail_prompts={MILK}))
    sources = sources_from_run(store.run_dir)
    assert [(s.name, s.folder, s.prompt) for s in sources] == [
        ("row-001", "products", APPLES),  # row 2 was skipped: not a good image
        ("row-003", "categories", FRUIT),
    ]
    assert [s.name for s in sources_from_run(store.run_dir, [3])] == ["row-003"]
    out = tmp_path / "set"
    build_defect_set(sources, out, defects=["crop"])
    source = write_set_source(store.run_dir, out)
    assert SetSource.load(out) == source and source.run_id == store.state.run_id
    assert sorted(p.name for p in (out / "references").iterdir()) == [
        "categories.png", "products.png"]  # fmt: skip
    assert {lab.folder for lab in read_labels(out)} == {"products", "categories"}


def test_the_inspector_needs_a_run_sourced_checked_set(make_job, tmp_path) -> None:
    from shotwright.evals import synthetic_sources

    synthetic = tmp_path / "synthetic"
    build_defect_set(synthetic_sources(1, size=256), synthetic, defects=["crop"])
    with pytest.raises(EvalSetError, match="no source run"):
        require_source(synthetic)
    out = real_set(make_job, tmp_path)
    (out / CODE_RESULTS).unlink()
    with pytest.raises(EvalSetError, match="eval checks"):
        require_source(out)


def test_each_image_is_inspected_like_a_run_at_each_size(make_job, tmp_path) -> None:
    out = real_set(make_job, tmp_path)
    file = "images/row-001__good.png"
    outcomes = load_code_results(out)
    outcomes[file] = CodeOutcome(
        file=file, suspects=[TextSuspect(id=1, text="Ab", confidence=0.6, box=(100, 200, 300, 400))]
    )
    (out / CODE_RESULTS).write_text("\n".join(o.model_dump_json() for o in outcomes.values()))
    inspector = RecordingInspector(extra_in="desaturated")
    models = stub_models(inspector=inspector)
    result = inspect_set(
        out, models=models, profile="budget", sizes=[1024, 768], concurrency=2,
        cache_dir=tmp_path / "cards",
    )  # fmt: skip
    assert result.done == 6 * 2 and result.stopped is None
    sent = {(Path(d.image_path).name, Path(d.image_path).parent.name): d for d in inspector.inputs}
    full = sent[("row-001__good.png", "images")]
    small = sent[("row-001__good.png", "768")]
    assert full.prompt == APPLES and full.style_instruction
    assert full.text_suspects[0].box == (100, 200, 300, 400)
    assert small.text_suspects[0].box == (75, 150, 225, 300)  # scaled with the image
    assert (out / "resized/768/row-001__good.png").is_file()
    records = latest(out, "budget")
    assert records[("images/row-003__desaturated.png", 768)].failed == ["no_extra_objects"]
    assert records[("images/row-003__good.png", 1024)].passed
    again = inspect_set(
        out, models=models, profile="budget", sizes=[1024, 768], concurrency=2,
        cache_dir=tmp_path / "cards",
    )  # fmt: skip
    assert again.done == 0 and len(inspector.inputs) == 12  # resumed: nothing repeated


def test_the_cost_cap_stops_the_inspector_and_a_rerun_finishes(make_job, tmp_path) -> None:
    out = real_set(make_job, tmp_path)
    capped = RecordingInspector(cap_after=4)
    first = inspect_set(
        out, models=stub_models(inspector=capped), profile="budget", sizes=[1024],
        concurrency=1, cache_dir=tmp_path / "cards",
    )  # fmt: skip
    assert first.done == 4 and "cost cap" in (first.stopped or "")
    rest = RecordingInspector()
    inspect_set(
        out, models=stub_models(inspector=rest), profile="budget", sizes=[1024],
        concurrency=1, cache_dir=tmp_path / "cards",
    )  # fmt: skip
    assert len(rest.inputs) == 2 and len(latest(out, "budget")) == 6


# ---- the reference comparison ---------------------------------------------------------


def compare(make_job, tmp_path: Path, **kw):
    job = load_job(make_job(CSV, references=REFS))
    parsed, _ = read_prompt_csv(job.csv, job.columns)
    out = tmp_path / "compare"
    models = kw.pop("models", None) or stub_models(inspector=RecordingInspector("/image/"))
    result = run_arms(
        out, job, parsed.rows, models=models, arms=["image", "card", "none"], repeats=1,
        concurrency=2, detector=NoText(),
    )  # fmt: skip
    return job, out, models, result


def test_each_arm_sends_the_reference_its_own_way(make_job, tmp_path) -> None:
    _job, out, models, result = compare(make_job, tmp_path)
    assert result.done == 9
    sent = {}
    for text, refs in models.provider.calls:
        sent.setdefault(refs, []).append(text)
    assert len(sent[1]) == 3  # image arm: the reference photo, no card text
    assert all(CARD_HEADING not in t for t in sent[1])
    with_card = [t for t in sent[0] if CARD_HEADING in t]
    assert len(with_card) == 3 and len(sent[0]) == 6  # card arm has it; none arm doesn't
    records = latest_arms(out)
    assert records[("image", 1, 1)].extra_objects == "a milk pouch behind the cup"
    assert records[("card", 1, 1)].passed and records[("none", 1, 3)].inspected
    assert records[("image", 1, 2)].fill == pytest.approx(0.74, abs=0.02)
    assert min(records[("none", 1, 2)].background_rgb or (0,)) >= 250  # near-white


def test_a_rerun_after_a_crash_never_pays_for_an_image_twice(make_job, tmp_path) -> None:
    _, out, _, _ = compare(make_job, tmp_path)
    (out / "arms.jsonl").unlink()  # as if it crashed after saving the images
    provider = StubProvider()
    rerun = stub_models(provider=provider)
    _, _, _, result = compare(make_job, tmp_path, models=rerun)
    assert result.done == 9 and provider.calls == []
    assert latest_arms(out)[("image", 1, 1)].image_cost_usd == 0.05  # cost kept from the file


def test_judging_and_the_report(make_job, tmp_path) -> None:
    job, out, models, _ = compare(make_job, tmp_path)
    records = latest_arms(out)
    judging = run_judging(
        out, job, records, models=models, arms=["image", "card", "none"], repeats=1,
        concurrency=2,
    )  # fmt: skip
    # 3 rows x 3 pairs x 2 orders (fidelity) + 1 product pair x 3 pairs x 2 (consistency)
    assert judging.done == 18 + 6
    for asked in models.judge.inputs:
        paths = [Path(p) for p in asked.image_paths]
        if asked.question == "fidelity":  # the reference, then one row from two arms
            assert len(paths) == 3 and paths[0].name.startswith("ref-")
            assert paths[1].name == paths[2].name and paths[1] != paths[2]
        else:  # rows i and j from one arm, then i and j from the other
            assert len(paths) == 4 and paths[0].parent == paths[1].parent
            assert (paths[0].name, paths[1].name) == (paths[2].name, paths[3].name)
    results = {(r.question, r.a, r.b): r for r in summarize(judge_journal(out).load())}
    image_vs_card = results[("fidelity", "image", "card")]
    assert (image_vs_card.a_wins, image_vs_card.b_wins, image_vs_card.ties) == (3, 0, 0)
    card_vs_none = results[("fidelity", "card", "none")]
    assert card_vs_none.ties == 3 and card_vs_none.opposite == 3  # always "first"
    assert results[("consistency", "image", "none")].a_wins == 1

    path = write_leak_template(out, list(records.values()))
    text = path.read_text()
    assert text.splitlines()[0] == "arm,repeat,no,folder,file,inspector_extra_objects,leaked"
    filled = text.replace(",a milk pouch behind the cup,", ",a milk pouch behind the cup,yes")
    path.write_text(filled.replace("images/r1/card/001.png,,", "images/r1/card/001.png,,no"))
    assert len(read_leak_labels(out)) == 4
    write_leak_template(out, list(records.values()))  # keeps what was filled in
    assert len(read_leak_labels(out)) == 4
    meta = {"job_name": job.name, "rows": [1, 2, 3], "repeats": 1, "profile": "budget"}
    lines, data = reference_report(
        out, list(records.values()), list(results.values()), ["image", "card", "none"], meta
    )
    report = "\n".join(lines)
    assert data["arms"]["image"]["extra_objects"] == 3
    assert data["arms"]["image"]["leaks"] == 3 and data["arms"]["card"]["leaks"] == 0
    assert "precision 100%, recall 100%" in report
    assert data["cost_usd"] == pytest.approx(9 * 0.05 + 9 * 0.01)
    assert json.dumps(data)  # serialisable
