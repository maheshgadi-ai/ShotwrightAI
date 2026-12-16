"""Generate the example's two reference photos from reference-prompts.yaml (billed).

    python examples/grocery-sample/make_references.py [--yes]

Uses the default profile's image model through the same router and budget cap as a run,
shows the estimate first, and asks before spending anything. Existing files are kept.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import typer
import yaml
from agentkit.config import IMAGE_CONFIG_PATH, load_image_config

from shotwright.config import load_cost_assumptions, load_generator_spec
from shotwright.config.settings import Settings
from shotwright.llm import build_router
from shotwright.tools.checks import run_checks
from shotwright.tools.encode import encode

HERE = Path(__file__).resolve().parent
PROFILE = "default"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--yes", action="store_true", help="generate without asking")
    args = parser.parse_args()
    spec_file = yaml.safe_load((HERE / "reference-prompts.yaml").read_text("utf-8"))
    quality, size = spec_file["quality"], spec_file["size"]
    todo = {
        name: text for name, text in spec_file["references"].items() if not (HERE / name).exists()
    }
    if not todo:
        typer.echo("Both references exist; nothing to do.")
        return
    settings = Settings()
    spec = load_generator_spec(PROFILE, settings)
    prices = load_image_config(spec.model, path=IMAGE_CONFIG_PATH).pricing
    pixels = int(size.split("x")[0])
    out_tokens = load_cost_assumptions().output_tokens(quality, pixels)
    each = (out_tokens * prices.image_output_per_mtok + 120 * prices.text_input_per_mtok) / 1e6
    typer.echo(
        f"{len(todo)} image(s) with {spec.model}, quality {quality}, {size}: "
        f"about ${each * len(todo):.2f}"
    )
    if not args.yes and input("Generate? [y/N] ").strip().lower() != "y":
        typer.echo("Nothing generated.")
        return
    router = build_router(
        settings, profile=PROFILE, max_cost_usd=round(each * len(todo) * 2 + 1, 2)
    )
    client = router.image_client(spec.model)
    for name, prompt in todo.items():
        image = client.generate(prompt, size=size, quality=quality, trace_name="example.reference")
        failed = [c for c in run_checks(image.data, prompt=prompt, size=pixels) if not c.passed]
        (HERE / name).write_bytes(encode(image.data, "jpeg", 92))
        status = (
            "passes every code check"
            if not failed
            else "fails: " + "; ".join(f"{c.name} ({c.detail})" for c in failed)
        )
        typer.echo(f"{name}: ${image.cost_usd:.3f}, {status}")
    typer.echo(f"spent ${router.usage.cost_usd:.3f}")


if __name__ == "__main__":
    main()
