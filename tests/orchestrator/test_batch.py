"""A batch session: row order, concurrency, the cost cap, backoff, stop, resume, lock."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from agentkit.llm import BudgetExceeded, LLMError

from fakes import StubGenerator, StubInspector, Transient, stub_components
from shotwright.config import Settings
from shotwright.orchestrator.batch import BatchRunner
from shotwright.orchestrator.retry import Backoff, is_transient
from shotwright.orchestrator.session import create_run, run_session
from shotwright.tools import RunStore, load_job, read_prompt_csv, select_rows
from shotwright.tools.run_lock import RunLock, RunLocked

PROMPT = "Item {n} on a pure white background."


def csv_text(count: int) -> str:
    lines = ["no,folder,file_name,prompt"]
    lines += [f'{n},products,item-{n}.jpg,"{PROMPT.format(n=n)}"' for n in range(count, 0, -1)]
    return "\n".join(lines) + "\n"


@pytest.fixture
def new_run(make_job, tmp_path: Path):
    def build(count: int = 5, extra_yaml: str = "") -> RunStore:
        job = load_job(
            make_job(csv_text(count), references={"products": "ref.png"}, extra_yaml=extra_yaml)
        )
        parsed, _ = read_prompt_csv(job.csv, job.columns)
        return create_run(
            job,
            parsed,
            select_rows(parsed.rows),
            output_root=tmp_path / "out",
            profile="budget",
            settings=Settings(_env_file=None),
        )

    return build


def transient() -> LLMError:
    error = LLMError("rate limited")
    error.__cause__ = Transient()
    return error


def runner(store: RunStore, parts, lines: list[str], **kw) -> BatchRunner:
    return BatchRunner(
        store, parts, cache_dir=store.run_dir.parent / ".cards", on_line=lines.append, **kw
    )


def test_rows_run_in_order_and_the_log_stays_in_order(new_run) -> None:
    store = new_run(6)
    # Row 1 is slowest: rows finish out of order, but lines must come out 1..6.
    delays = {PROMPT.format(n=1): 0.3, PROMPT.format(n=2): 0.15}
    gen = StubGenerator(delays=delays)
    lines: list[str] = []
    result = runner(store, stub_components(generator=gen), lines).run()
    assert result.status == "completed"
    assert lines == [f"{n} — products/item-{n}.jpg" for n in range(1, 7)]
    assert set(gen.calls[:3]) == {PROMPT.format(n=n) for n in (1, 2, 3)}  # taken in order
    log = (store.run_dir / "run.log").read_text()
    assert "style instruction: Match the reference photo" in log
    assert "reference for products: products.png" in log
    assert log.index("1 — products") < log.index("6 — products")
    state = RunStore.load(store.run_dir).state
    assert {r.status for r in state.rows} == {"needs_review"}


def test_costs_land_on_rows_and_folders(new_run) -> None:
    store = new_run(2)
    runner(store, stub_components(), []).run()
    state = RunStore.load(store.run_dir).state
    row = state.row(1)
    assert row.image_cost_usd == pytest.approx(0.05)
    assert row.inspection_cost_usd == pytest.approx(0.01)
    assert state.analysis_cost_usd == {"products": pytest.approx(0.02)}
    assert state.analysis_share(row) == pytest.approx(0.01)
    assert state.spent_usd == pytest.approx(2 * 0.06 + 0.02)


def test_skipped_rows_log_their_reason(new_run) -> None:
    store = new_run(2)
    inspector = StubInspector(fail_prompts={PROMPT.format(n=2)})
    lines: list[str] = []
    runner(store, stub_components(inspector=inspector), lines).run()
    assert lines[0] == "1 — products/item-1.jpg"
    assert lines[1].startswith("2 — SKIPPED (3 attempt(s) failed; last: items_present: missing")


def test_cost_cap_stops_new_rows_and_resume_continues(new_run) -> None:
    store = new_run(5, "generation:\n  concurrency: 1\n")
    gen = StubGenerator(fail={3: BudgetExceeded("cap")})
    result = runner(store, stub_components(generator=gen), []).run()
    assert result.status == "cost_capped"
    state = RunStore.load(store.run_dir).state
    assert [r.status for r in state.rows] == ["needs_review"] * 2 + [
        "in_progress",
        "pending",
        "pending",
    ]
    assert state.row(3).attempts == []  # refused before anything was paid
    again = runner(RunStore.load(store.run_dir), stub_components(), []).run()
    assert again.status == "completed"


def test_transient_errors_are_waited_out_without_using_an_attempt(new_run) -> None:
    store = new_run(1)
    waits: list[float] = []
    gen = StubGenerator(fail={1: transient(), 2: transient()})
    result = runner(
        store, stub_components(generator=gen), [], backoff=Backoff((1, 2, 3), sleep=waits.append)
    ).run()
    assert result.status == "completed"
    assert waits == [1, 2]
    assert len(RunStore.load(store.run_dir).state.row(1).attempts) == 1


def test_persistent_transient_errors_leave_the_row_for_later(new_run) -> None:
    store = new_run(2, "generation:\n  concurrency: 1\n")
    gen = StubGenerator(fail={n: transient() for n in range(1, 4)})
    result = runner(
        store, stub_components(generator=gen), [], backoff=Backoff((0, 0), sleep=lambda _s: None)
    ).run()
    assert result.status == "paused"
    state = RunStore.load(store.run_dir).state
    assert state.row(1).status == "in_progress" and state.row(1).attempts == []
    assert state.row(2).status == "needs_review"
    assert any("row 1 left for the next session" in p for p in result.problems)


def test_a_failed_generation_for_good_uses_an_attempt(new_run) -> None:
    store = new_run(1)
    gen = StubGenerator(fail={1: LLMError("content policy")})
    runner(store, stub_components(generator=gen), []).run()
    row = RunStore.load(store.run_dir).state.row(1)
    assert row.status == "needs_review" and len(row.attempts) == 2
    assert row.attempts[0].error == "generation failed: content policy"
    assert not is_transient(LLMError("content policy"))


def test_stop_finishes_nothing_new(new_run) -> None:
    store = new_run(4, "generation:\n  concurrency: 1\n")
    lines: list[str] = []
    batch = runner(store, stub_components(), lines)
    original = batch.on_line

    def stop_after_first(line: str) -> None:
        original(line)
        batch.stop()

    batch.on_line = stop_after_first
    assert batch.run().status == "stopped"
    state = RunStore.load(store.run_dir).state
    assert [r.status for r in state.rows].count("needs_review") == 1


def test_a_locked_run_cannot_be_resumed_twice(new_run) -> None:
    store = new_run(1)
    with RunLock(store.run_dir), pytest.raises(RunLocked, match="in use by pid"):
        run_session(
            store.run_dir,
            settings=Settings(_env_file=None),
            components=lambda *a: stub_components(),
        )


def test_session_respects_the_cap_left_from_earlier_sessions(new_run) -> None:
    store = new_run(1)
    store.set_other_cost(store.state.max_cost_usd)
    result = run_session(
        store.run_dir,
        settings=Settings(_env_file=None),
        components=lambda *a: pytest.fail("no components when nothing is left"),
    )
    assert result.status == "cost_capped"
    budgets: list[float] = []

    def factory(settings, profile, job, budget):
        budgets.append(budget)
        return stub_components()

    run_session(
        store.run_dir, settings=Settings(_env_file=None), max_cost_usd=50.0, components=factory
    )
    assert budgets == [pytest.approx(50.0 - store.state.max_cost_usd)]


def test_concurrency_is_bounded(new_run) -> None:
    store = new_run(8, "generation:\n  concurrency: 3\n")
    active, peak = 0, 0
    guard = threading.Lock()

    class Counting(StubGenerator):
        def generate(self, prompt, reference, **kw):
            nonlocal active, peak
            with guard:
                active += 1
                peak = max(peak, active)
            try:
                import time

                time.sleep(0.02)
                return super().generate(prompt, reference, **kw)
            finally:
                with guard:
                    active -= 1

    runner(store, stub_components(generator=Counting()), []).run()
    assert peak == 3


def test_a_finished_run_needs_no_budget(new_run) -> None:
    store = new_run(1)
    run_session(
        store.run_dir, settings=Settings(_env_file=None), components=lambda *a: stub_components()
    )
    store = RunStore.load(store.run_dir)
    store.set_other_cost(store.state.max_cost_usd)  # cap used up, but nothing is left to do
    result = run_session(
        store.run_dir,
        settings=Settings(_env_file=None),
        components=lambda *a: pytest.fail("nothing to run"),
    )
    assert result.status == "completed"
