"""Command-line entry points.

Every operation in this project is reachable only through this CLI: there is one
implementation of each operation and no notebook path. Make targets delegate here
rather than reimplementing anything.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Any

import typer

from . import __version__

app = typer.Typer(add_completion=False, help="Virtual interoception research CLI.")
data_app = typer.Typer(help="Stimulus generation and validation.")
app.add_typer(data_app, name="data")

REPO = Path(__file__).resolve().parents[2]
TEMPLATES = REPO / "data" / "templates"
SCHEMA = REPO / "data" / "schema" / "stimulus.schema.json"
BANNED = TEMPLATES / "banned_words.yaml"
GENERATED = REPO / "data" / "generated"
SPLITS_DIR = REPO / "data" / "splits"


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@data_app.command("generate")
def data_generate(
    out: Annotated[Path, typer.Option(help="Output JSONL")] = GENERATED / "stimuli.jsonl",
    salt: Annotated[str, typer.Option(help="Registered split salt")] = "vi-m2-v1",
) -> None:
    """Render the factorial corpus from templates, validate it, and split it."""
    from .hashing import sha256_file
    from .stimuli.generate import Templates, generate
    from .stimuli.splits import assert_disjoint, split_corpus, split_summary
    from .stimuli.validate import validate_all

    templates = Templates.load(TEMPLATES)
    stimuli = generate(templates)
    typer.echo(f"generated {len(stimuli)} stimuli from {len(templates.scenarios)} scenarios")

    issues = validate_all(stimuli, schema_path=SCHEMA, banned_path=BANNED)
    if issues:
        typer.echo(f"VALIDATION FAILED with {len(issues)} issues:", err=True)
        for issue in issues[:40]:
            typer.echo(f"  {issue}", err=True)
        if len(issues) > 40:
            typer.echo(f"  ... and {len(issues) - 40} more", err=True)
        raise typer.Exit(code=1)
    typer.echo("validation passed")

    _write_jsonl(out, stimuli)
    typer.echo(f"wrote {out}  sha256={sha256_file(out)}")

    splits = split_corpus(stimuli, salt=salt)
    assert_disjoint(splits)
    for name, items in splits.items():
        path = SPLITS_DIR / f"{name}.jsonl"
        _write_jsonl(path, items)
        typer.echo(f"  {name}: {len(items)} stimuli  sha256={sha256_file(path)}")
    typer.echo(json.dumps(split_summary(splits), indent=2))


@data_app.command("validate")
def data_validate(
    path: Annotated[Path, typer.Argument()] = GENERATED / "stimuli.jsonl",
) -> None:
    """Re-validate a generated corpus without regenerating it."""
    from .stimuli.validate import validate_all

    stimuli = _read_jsonl(path)
    issues = validate_all(stimuli, schema_path=SCHEMA, banned_path=BANNED)
    for issue in issues:
        typer.echo(str(issue), err=True)
    typer.echo(f"{len(stimuli)} stimuli, {len(issues)} issues")
    raise typer.Exit(code=1 if issues else 0)


@data_app.command("stats")
def data_stats(path: Annotated[Path, typer.Argument()] = GENERATED / "stimuli.jsonl") -> None:
    """Report corpus composition and the prompt-length balance check."""
    from collections import Counter

    from .scoring.baselines import length_balance

    stimuli = _read_jsonl(path)
    typer.echo(f"stimuli: {len(stimuli)}")
    for field in ("condition", "body_channel", "paraphrase_family", "attribution_class"):
        counts = Counter(s[field] for s in stimuli)
        typer.echo(f"{field}: {dict(sorted(counts.items()))}")
    typer.echo(f"keyword_free: {Counter(s['keyword_free'] for s in stimuli)}")
    typer.echo("mean prompt words by condition:")
    for condition, mean in length_balance(stimuli).items():
        typer.echo(f"  {condition}: {mean:.1f}")


@app.command("smoke")
def smoke(
    model: Annotated[str, typer.Option(help="Model config name")] = "tiny-fixture",
    gate_eligible: Annotated[bool, typer.Option()] = False,
) -> None:
    """EXP-001: end-to-end tooling smoke test (Gate G01).

    Loads a pinned model, captures one activation, scores one continuation, and
    writes a complete run manifest.
    """
    import yaml

    from .activations.capture import CaptureSpec, capture_for_text
    from .config import ModelConfig
    from .determinism import resolve_device, seed_everything
    from .hashing import sha256_obj
    from .manifests import RunManifest, code_sha256, git_commit, require_clean_worktree
    from .models.adapter import load_hf_model
    from .scoring.sequence import score_continuation

    config_path = REPO / "configs" / "models" / f"{model}.yaml"
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_config = ModelConfig.model_validate(raw)

    dirty = require_clean_worktree(gate_eligible, REPO)
    determinism = seed_everything(1729)
    device = resolve_device(model_config.device, gate_eligible=gate_eligible)

    loaded = load_hf_model(model_config, device=device)
    prompt = "She heard footsteps behind her in the empty garage."
    store, _ = capture_for_text(loaded, prompt, CaptureSpec(layers=[0], positions=[-1]))
    scored = score_continuation(loaded, prompt, "She was in danger.")

    from .hashing import run_id as make_run_id

    manifest = RunManifest(
        run_id=make_run_id(
            code_sha256=code_sha256(REPO / "src" / "virtual_interoception"),
            config_sha256=sha256_obj(raw),
            dataset_sha256="none",
            model_revision=model_config.model_revision,
            seed=1729,
        ),
        protocol_id="EXP-001-v1",
        protocol_commit=git_commit(REPO),
        config_sha256=sha256_obj(raw),
        dataset_sha256="none",
        model_id=model_config.model_id,
        model_revision=model_config.model_revision,
        tokenizer_revision=model_config.tokenizer_revision,
        device=device,
        dtype=model_config.dtype,
        seed=1729,
        git_commit=git_commit(REPO),
        git_dirty=dirty,
        gate_eligible=gate_eligible,
        determinism=determinism.to_dict(),
        extra={
            "n_layers": loaded.n_layers,
            "d_model": loaded.d_model,
            "captured_bytes": store.nbytes(),
            "logprob_sum": scored.logprob_sum,
        },
    )
    out_dir = REPO / "results" / "manifests" / "EXP-001"
    manifest._path = out_dir / "run.json"
    with manifest:
        pass

    typer.echo(f"model={loaded.model_id} layers={loaded.n_layers} d_model={loaded.d_model}")
    typer.echo(f"captured {store.nbytes()} bytes; logprob_sum={scored.logprob_sum:.4f}")
    typer.echo(f"manifest: {out_dir / 'run.json'}")
    missing = manifest.missing_fields()
    if missing:
        typer.echo(f"INCOMPLETE MANIFEST: missing {missing}", err=True)
        raise typer.Exit(code=1)


@app.command("experiment")
def run_experiment(
    exp: Annotated[str, typer.Option(help="Experiment id, e.g. EXP-002")],
    split: Annotated[str, typer.Option(help="Which split to score")] = "test",
    limit: Annotated[int, typer.Option(help="Score only the first N stimuli (0 = all)")] = 0,
    gate_eligible: Annotated[bool, typer.Option()] = True,
) -> None:
    """Score a split and evaluate the preregistered Gate G02 criteria."""
    from .config import load_experiment_config
    from .determinism import resolve_device, seed_everything
    from .experiment import (
        ExperimentResult,
        evaluate_gate_g02,
        load_thresholds,
        score_split,
        write_scores_csv,
        write_summary,
    )
    from .hashing import run_id as make_run_id
    from .hashing import sha256_file
    from .manifests import RunManifest, code_sha256, file_commit, git_commit, require_clean_worktree
    from .models.adapter import load_hf_model

    directory = next((REPO / "experiments").glob(f"{exp}-*"), None)
    if directory is None:
        typer.echo(f"no experiment directory for {exp}", err=True)
        raise typer.Exit(code=1)

    config, config_hash = load_experiment_config(directory / "experiment.yaml")
    thresholds = load_thresholds(REPO / "configs" / "gates" / "G02.yaml")

    dataset = SPLITS_DIR / f"{split}.jsonl"
    stimuli = _read_jsonl(dataset)
    if limit:
        # Stratified by condition. A flat head-slice of a file sorted by
        # stimulus id can drop whole conditions — it silently removed every
        # efferent pair on the first attempt — which makes a quick check
        # meaningless rather than merely small.
        from collections import defaultdict

        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for stim in stimuli:
            buckets[stim["condition"]].append(stim)
        per = max(1, limit // max(1, len(buckets)))
        stimuli = sorted(
            (s for items in buckets.values() for s in items[:per]),
            key=lambda s: s["stimulus_id"],
        )

    dirty = require_clean_worktree(gate_eligible, REPO)
    determinism = seed_everything(config.seed)
    device = resolve_device(config.model.device, gate_eligible=gate_eligible)

    typer.echo(f"{config.protocol_id}: scoring {len(stimuli)} stimuli from {dataset.name}")
    loaded = load_hf_model(config.model, device=device)

    manifest = RunManifest(
        run_id=make_run_id(
            code_sha256=code_sha256(REPO / "src" / "virtual_interoception"),
            config_sha256=config_hash,
            dataset_sha256=sha256_file(dataset),
            model_revision=config.model.model_revision,
            seed=config.seed,
        ),
        protocol_id=config.protocol_id,
        protocol_commit=file_commit(directory / "PROTOCOL.md", REPO),
        config_sha256=config_hash,
        dataset_sha256=sha256_file(dataset),
        model_id=config.model.model_id,
        model_revision=config.model.model_revision,
        tokenizer_revision=config.model.tokenizer_revision,
        device=device,
        dtype=config.model.dtype,
        seed=config.seed,
        git_commit=git_commit(REPO),
        git_dirty=dirty,
        gate_eligible=gate_eligible,
        determinism=determinism.to_dict(),
        extra={"split": split, "n_stimuli": len(stimuli)},
    )
    # Split in the path: a development run must never overwrite the held-out
    # result a gate decision cites.
    out_dir = REPO / "results" / "summaries" / config.protocol_id / split
    manifest._path = REPO / "results" / "manifests" / config.protocol_id / split / "run.json"

    with manifest:
        scores = score_split(
            loaded,
            stimuli,
            length_normalize=config.scoring.length_normalize,
            log=lambda m: typer.echo(m),
        )
        criteria, diagnostics = evaluate_gate_g02(
            scores,
            stimuli,
            thresholds,
            resamples=config.bootstrap_resamples,
            seed=config.seed,
        )
        result = ExperimentResult(
            protocol_id=config.protocol_id,
            model_id=config.model.model_id,
            split=split,
            n_stimuli=len(stimuli),
            scores=scores,
            criteria=criteria,
            diagnostics=diagnostics,
        )
        summary_path = write_summary(out_dir / "summary.json", result)
        scores_path = write_scores_csv(out_dir / "scores.csv", scores)
        manifest.add_output(summary_path)
        manifest.add_output(scores_path)

    typer.echo("")
    typer.echo(f"=== {config.protocol_id} on {config.model.model_id} / {split} ===")
    for criterion in criteria:
        mark = "PASS" if criterion.passed else "FAIL"
        typer.echo(f"[{mark}] {criterion.key}")
    typer.echo("")
    typer.echo(f"GATE G02: {'PASS' if result.passed else 'FAIL'}")
    typer.echo(f"summary: {summary_path}")


@app.command("report")
def report(
    gate: Annotated[str, typer.Option(help="Gate id, e.g. G02")] = "G02",
    out: Annotated[Path, typer.Option()] = REPO / "results" / "reports" / "G02.md",
) -> None:
    """Rebuild a gate report from committed summaries and manifests only.

    Reads nothing but files already in Git, so the report is reproducible from a
    clean clone without re-running any model (Gate G01).
    """
    from .manifests import is_complete, load_manifest

    summaries = sorted((REPO / "results" / "summaries").glob("*/*/summary.json"))
    if not summaries:
        typer.echo("no committed summaries found", err=True)
        raise typer.Exit(code=1)

    lines = [f"# Gate {gate} report", ""]
    lines.append("Rebuilt from committed summaries and manifests. No model was run.")
    lines.append("")

    for path in summaries:
        data = json.loads(path.read_text(encoding="utf-8"))
        protocol = data["protocol_id"]
        manifest_path = REPO / "results" / "manifests" / protocol / data["split"] / "run.json"
        manifest = load_manifest(manifest_path) if manifest_path.exists() else {}
        usable = is_complete(manifest) and not manifest.get("git_dirty", True)

        lines.append(f"## {protocol} — {data['model_id']} — split `{data['split']}`")
        lines.append("")
        lines.append(f"- stimuli scored: {data['n_stimuli']}")
        lines.append(f"- run id: `{manifest.get('run_id', 'n/a')}`")
        lines.append(f"- git commit: `{manifest.get('git_commit', 'n/a')}`")
        lines.append(f"- manifest status: {manifest.get('status', 'MISSING')}")
        lines.append(
            f"- **gate-eligible evidence: {'yes' if usable else 'NO'}**"
            + ("" if usable else " (incomplete manifest or dirty worktree)")
        )
        lines.append("")
        lines.append("| Criterion | Verdict |")
        lines.append("|---|---|")
        for criterion in data["criteria"]:
            lines.append(f"| {criterion['key']} | {'PASS' if criterion['passed'] else 'FAIL'} |")
        lines.append("")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    typer.echo(f"wrote {out} from {len(summaries)} committed summaries")


def main() -> None:  # pragma: no cover
    sys.exit(app())


if __name__ == "__main__":  # pragma: no cover
    main()
