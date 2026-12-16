"""Opt-in live smoke test: one real image and one inspection (billed; about $0.13).

Runs only with `pytest -m live`; never part of the normal suite. The conftest restores the
API keys for live tests only, and skips them when a key is missing. The image, its check
results and the inspector's findings are copied to `outputs/live-smoke/` for a look.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

pytestmark = pytest.mark.live

ROOT = Path(__file__).resolve().parents[1]
SMOKE_DIR = ROOT / "outputs" / "live-smoke"


def test_one_real_row(make_job, tmp_path: Path) -> None:  # pragma: no cover
    from shotwright.config import Settings
    from shotwright.evals import render_good
    from shotwright.orchestrator.session import STYLE_CARDS_DIR, create_run, run_session
    from shotwright.tools import RunStore, load_job, read_prompt_csv, select_rows

    prompt = (
        "One lemon on a pure white background, soft light, filling about 60% of the frame. No text."
    )
    job_path = make_job(
        f'no,folder,file_name,prompt\n1,products,lemon.png,"{prompt}"\n',
        references={"products": "ref.png"},
    )
    render_good(0).image.save(job_path.parent / "ref.png")  # a real product-style reference
    job = load_job(job_path)
    parsed, _ = read_prompt_csv(job.csv, job.columns)
    settings = Settings()
    out = tmp_path / "out"
    store = create_run(
        job,
        parsed,
        select_rows(parsed.rows),
        output_root=out,
        profile="budget",
        settings=settings,
        max_cost_usd=1.0,
    )
    result = run_session(store.run_dir, settings=settings)
    state = RunStore.load(store.run_dir).state
    card = next((out / STYLE_CARDS_DIR).glob("*.json")).read_text("utf-8")
    keep_for_review(store.run_dir, state, json.loads(card))
    assert result.status == "completed"
    assert state.row(1).status in {"needs_review", "skipped"}
    assert state.spent_usd > 0
    assert state.row(1).inspection_cost_usd > 0 or not state.row(1).chosen
    assert sum(state.analysis_cost_usd.values()) > 0


def keep_for_review(run_dir: Path, state, card: dict) -> None:  # pragma: no cover
    """Copy every attempt's image and a results.json to outputs/live-smoke/ (replaced each run)."""
    shutil.rmtree(SMOKE_DIR, ignore_errors=True)
    SMOKE_DIR.mkdir(parents=True)
    row = state.row(1)
    attempts = []
    for attempt in row.attempts:
        if attempt.image_file:
            shutil.copyfile(run_dir / attempt.image_file, SMOKE_DIR / Path(attempt.image_file).name)
        attempts.append(
            {
                "image": Path(attempt.image_file).name if attempt.image_file else None,
                "passed": attempt.passed,
                "image_cost_usd": attempt.cost_usd,
                "inspection_cost_usd": attempt.inspection_cost_usd,
                "error": attempt.error,
                "code_checks": [
                    c.model_dump(mode="json") for c in attempt.checks if c.source == "code"
                ],
                "inspector_findings": [
                    c.model_dump(mode="json") for c in attempt.checks if c.source == "inspector"
                ],
            }
        )
    report = {
        "status": row.status,
        "skip_reason": row.skip_reason,
        "spent_usd": state.spent_usd,
        "analysis_cost_usd": state.analysis_cost_usd,
        "style_card": card,
        "attempts": attempts,
    }
    shutil.copyfile(run_dir / "run.log", SMOKE_DIR / "run.log")
    (SMOKE_DIR / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
