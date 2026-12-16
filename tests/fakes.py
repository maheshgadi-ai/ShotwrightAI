"""Shared fakes for model-backed code: routers on recorded SDK clients, verdicts, images."""

from __future__ import annotations

import io
import json
from functools import cache
from typing import Any

import numpy as np
from agentkit.config import load_models_config
from agentkit.llm import ModelRouter
from agentkit.testing import (
    anthropic_response,
    fake_anthropic_client,
    fake_image_client,
    fake_openai_client,
)
from agentkit.testing import image_response as _image_response

from shotwright.config import CHAT_ROLES, Settings, profile_path
from shotwright.evals import plant, render_good
from shotwright.schemas import INSPECTOR_FINDINGS, CheckSettings
from shotwright.tools.checks import TextHit

CARD = {
    "light_direction": "upper left",
    "light_softness": "soft, diffuse",
    "shadow": "soft contact shadow beneath",
    "camera_angle": "slightly above, 30 degrees",
    "background": "pure white",
    "colour_temperature": "neutral",
    "colour_rendering": "neutral white balance, gentle contrast",
    "framing": "centred, about 70% of the frame",
    "summary": "Bright, soft studio product photo on white.",
}


def verdict(**failed: str) -> dict[str, Any]:
    """An inspector verdict; each keyword names a failed finding and its detail."""
    body: dict[str, Any] = {
        name: {"passed": name not in failed, "detail": failed.get(name, "fine")}
        for name in INSPECTOR_FINDINGS
    }
    body["missing_items"] = []
    body["verdict"] = "fail" if failed else "pass"
    return body


def chat(payload: dict[str, Any], output_tokens: int = 500) -> Any:
    return anthropic_response(json.dumps(payload), input_tokens=3000, output_tokens=output_tokens)


@cache
def png(kind: str = "good") -> bytes:
    """A 1024px synthetic product photo that passes the code checks, or with a defect.
    `fill80`: passes every check, but its subject spans 80% of the frame."""
    image = render_good(0).image
    if kind == "fill80":
        from shotwright.evals.defects import _rescale
        from shotwright.tools.checks import find_subject

        pixels = np.asarray(image.convert("RGB"))
        subject = find_subject(pixels, CheckSettings())
        bg = np.array(subject.background, dtype=np.float32)
        image = _rescale(pixels, bg, subject.bbox, 0.80)
    elif kind != "good":
        image = plant(image, kind, seed=0)
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def image(kind: str = "good") -> Any:
    return _image_response(png(kind), text_tokens=300, image_tokens=4800, output_tokens=1770)


class NoText:
    def detect(self, pixels: np.ndarray) -> list[TextHit]:
        return []


def make_router(
    *,
    images: tuple[Any, ...] = (),
    chats: tuple[Any, ...] = (),
    generated: tuple[Any, ...] = (),
    judged: tuple[Any, ...] = (),
    max_cost_usd: float | None = None,
) -> tuple[ModelRouter, Any, Any]:
    """A budget-profile router whose OpenAI and Anthropic clients are recording fakes.
    `images` answer reference edits; `generated` answer text-only generations; `judged`
    answer the judge's OpenAI chat calls."""
    openai_client = fake_image_client(generate=generated, edit=images)
    openai_client.responses = fake_openai_client(*judged).responses
    anthropic_client = fake_anthropic_client(*chats)
    clients = {"openai": openai_client, "anthropic": anthropic_client}
    settings = Settings(_env_file=None)
    router = ModelRouter(
        settings,
        load_models_config(profile_path("budget"), roles=CHAT_ROLES),
        roles=CHAT_ROLES,
        client_factory=lambda provider: clients[provider],
        max_cost_usd=max_cost_usd,
    )
    return router, openai_client, anthropic_client


# ---- stubs for batch tests: no SDK at all, behaviour chosen per prompt ------------------


class StubGenerator:
    """Returns synthetic images. `plan[prompt]` lists the image kind per attempt ("good",
    "crop", ...); `delays[prompt]` slows a row down; `fail` maps a call number to an error."""

    def __init__(self, plan=None, delays=None, fail=None, cost: float = 0.05) -> None:
        import threading

        self.plan = {k: list(v) for k, v in (plan or {}).items()}
        self.delays = delays or {}
        self.fail = fail or {}
        self.cost = cost
        self.calls: list[str] = []
        self.modes: list[str] = []  # the reference mode of each call
        self._lock = threading.Lock()

    def generate(self, prompt: str, reference, *, mode: str = "image", style_card=None):
        import time

        from shotwright.llm import ImageResult

        with self._lock:
            self.calls.append(prompt)
            self.modes.append(mode)
            call = len(self.calls)
            kinds = self.plan.get(prompt, [])
            kind = kinds.pop(0) if kinds else "good"
        if call in self.fail:
            raise self.fail[call]
        time.sleep(self.delays.get(prompt, 0))
        return ImageResult(png(kind), "stub-image", self.cost, 5000, 1770)


class StubInspector:
    """Passes everything except prompts in `fail_prompts`; `counts[prompt]` is the list of
    counts it reports for that prompt. Records the image paths it was shown."""

    def __init__(self, fail_prompts=(), cost: float = 0.01, counts=None) -> None:
        self.fail_prompts = set(fail_prompts)
        self.cost = cost
        self.counts = counts or {}
        self.calls = 0
        self.paths: list[str] = []

    def run(self, data):
        from shotwright.schemas import CallCost, Inspection, InspectorVerdict

        self.calls += 1
        self.paths.append(data.image_path)
        failed = {"items_present": "missing"} if data.prompt in self.fail_prompts else {}
        body = verdict(**failed)
        body["counts"] = self.counts.get(data.prompt, [])
        return Inspection(
            verdict=InspectorVerdict.model_validate(body),
            cost=CallCost(cost_usd=self.cost, model="stub-vision"),
        )


class StubAnalyst:
    def __init__(self, cost: float = 0.02) -> None:
        self.cost = cost
        self.calls = 0

    def analyse(self, folder, image_path, cache):
        from shotwright.schemas import CallCost, StyleAnalysis, StyleCard

        self.calls += 1
        return StyleAnalysis(card=StyleCard(**CARD), cost=CallCost(cost_usd=self.cost))


def stub_components(generator=None, inspector=None, analyst=None):
    from agentkit.llm import RunUsage

    from shotwright.orchestrator.batch import Components

    return Components(
        generator=generator or StubGenerator(),
        inspector=inspector or StubInspector(),
        analyst=analyst or StubAnalyst(),
        usage=RunUsage(),
        detector=NoText(),
    )


class Transient(Exception):
    """Looks like an SDK rate-limit error (status 429)."""

    status_code = 429
