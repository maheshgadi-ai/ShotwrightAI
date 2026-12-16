"""Pairwise style judgements between arms, each asked twice with the positions swapped.

`fidelity`: for one row, the reference photo and that row's image from two arms: which is
closer to the reference's lighting, angle, shadow and background? `consistency`: two rows
from the same folder, as a pair from each arm: which pair looks more like one photo shoot?
Consistency compares consecutive rows within a folder (rows 1-2, 2-3, ...).

A comparison counts as a win only when the judge picks the same arm in both orders. A tie
in either order, or opposite picks, count as a tie; opposite picks are also reported, as
evidence of position bias.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations, pairwise
from pathlib import Path

from agentkit.llm import BudgetExceeded, LLMError

from shotwright.evals.calls import CallRun, run_calls
from shotwright.evals.journal import Journal
from shotwright.evals.models import EvalModels
from shotwright.schemas import JobConfig
from shotwright.schemas.evals import Arm, ArmRecord, JudgeInput, JudgeRecord

JUDGE_FILE = "judge.jsonl"


def arm_pairs(arms: list[Arm]) -> list[tuple[Arm, Arm]]:
    return list(combinations(arms, 2))


def judge_journal(out: Path) -> Journal[JudgeRecord]:
    return Journal(out / JUDGE_FILE, JudgeRecord)


def _key(r: JudgeRecord) -> tuple:
    return (r.question, r.repeat, r.a, r.b, r.rows, r.a_first)


def plan_judging(
    records: dict[tuple[str, int, int], ArmRecord], arms: list[Arm], repeats: int
) -> list[JudgeRecord]:
    """Every judge call the finished images allow, in both orders."""
    plan = []
    for repeat in range(1, repeats + 1):
        for a, b in arm_pairs(arms):
            both = sorted(
                no
                for (arm, rep, no), rec in records.items()
                if arm == a
                and rep == repeat
                and rec.file
                and (rb := records.get((b, repeat, no))) is not None
                and rb.file
            )
            comparisons = [("fidelity", (no,)) for no in both]
            by_folder: dict[str, list[int]] = {}
            for no in both:
                by_folder.setdefault(records[(a, repeat, no)].folder, []).append(no)
            for nos in by_folder.values():
                comparisons += [("consistency", pair) for pair in pairwise(nos)]
            for question, rows in comparisons:
                for a_first in (True, False):
                    plan.append(
                        JudgeRecord(
                            question=question, repeat=repeat, a=a, b=b, rows=rows, a_first=a_first
                        )
                    )
    return plan


def images_for(
    out: Path, job: JobConfig, records: dict[tuple[str, int, int], ArmRecord], call: JudgeRecord
) -> list[str]:
    first, second = (call.a, call.b) if call.a_first else (call.b, call.a)

    def path(arm: Arm, no: int) -> str:
        return str(out / str(records[(arm, call.repeat, no)].file))

    if call.question == "fidelity":
        (no,) = call.rows
        folder = records[(call.a, call.repeat, no)].folder
        return [str(job.references[folder]), path(first, no), path(second, no)]
    i, j = call.rows
    return [path(first, i), path(first, j), path(second, i), path(second, j)]


def run_judging(
    out: Path,
    job: JobConfig,
    records: dict[tuple[str, int, int], ArmRecord],
    *,
    models: EvalModels,
    arms: list[Arm],
    repeats: int,
    concurrency: int,
    on_line: Callable[[str], None] = lambda _line: None,
) -> CallRun:
    journal = judge_journal(out)
    done = {_key(r) for r in journal.load() if r.choice is not None}
    todo = [c for c in plan_judging(records, arms, repeats) if _key(c) not in done]

    def call(item: JudgeRecord) -> None:
        try:
            judgement = models.judge.run(
                JudgeInput(question=item.question, image_paths=images_for(out, job, records, item))
            )
        except BudgetExceeded:
            raise
        except LLMError as exc:
            journal.append(item.model_copy(update={"error": str(exc)}))
            return
        result = item.model_copy(
            update={
                "choice": judgement.verdict.choice,
                "reasoning": judgement.verdict.reasoning,
                "cost_usd": judgement.cost.cost_usd,
            }
        )
        journal.append(result)
        on_line(f"{item.question} {item.a} vs {item.b} rows {item.rows}: {result.winner}")

    return run_calls(todo, call, concurrency=concurrency)


@dataclass
class PairResult:
    question: str
    a: Arm
    b: Arm
    comparisons: int = 0
    a_wins: int = 0
    b_wins: int = 0
    ties: int = 0
    opposite: int = 0  # the two orders picked different arms
    first_picks: int = 0  # answers choosing the first position (ties excluded)
    answers: int = 0  # answers that were not ties


def summarize(records: list[JudgeRecord]) -> list[PairResult]:
    """One result per (question, arm pair), from comparisons judged in both orders."""
    latest = {_key(r): r for r in records if r.choice is not None}
    grouped: dict[tuple, dict[bool, JudgeRecord]] = {}
    for r in latest.values():
        grouped.setdefault((r.question, r.repeat, r.a, r.b, r.rows), {})[r.a_first] = r
    results: dict[tuple, PairResult] = {}
    for (question, _rep, a, b, _rows), orders in grouped.items():
        if len(orders) < 2:
            continue
        res = results.setdefault((question, a, b), PairResult(question, a, b))
        res.comparisons += 1
        w1, w2 = orders[True].winner, orders[False].winner
        for r in orders.values():
            if r.choice != "tie":
                res.answers += 1
                res.first_picks += r.choice == "first"
        if w1 == w2 == a:
            res.a_wins += 1
        elif w1 == w2 == b:
            res.b_wins += 1
        else:
            res.ties += 1
            res.opposite += {w1, w2} == {a, b}
    return sorted(results.values(), key=lambda r: (r.question, r.a, r.b))
