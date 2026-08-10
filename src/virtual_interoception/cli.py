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
calibrate_app = typer.Typer(help="Train-split design calibrations. Never gate evidence.")
app.add_typer(calibrate_app, name="calibrate")

REPO = Path(__file__).resolve().parents[2]
TRACK_A = REPO / "trackA"
TRACK_B = REPO / "trackB"
TRACKS = (TRACK_A, TRACK_B)
TEMPLATES = REPO / "data" / "templates"
SCHEMA = REPO / "data" / "schema" / "stimulus.schema.json"
BANNED = TEMPLATES / "banned_words.yaml"
GENERATED = REPO / "data" / "generated"
SPLITS_DIR = REPO / "data" / "splits"
# Root configs/ holds shared machinery only (CI fixture, parity tolerances);
# science configs live under each track root.
SHARED_MODEL_CONFIGS = REPO / "configs" / "models"


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _experiment_dir(exp: str) -> Path:
    """Resolve an experiment id to its directory, refusing an ambiguous match.

    Once an experiment has two versions on disk, a bare id like ``EXP-003``
    matches both, and silently taking the first would run one protocol while
    reporting the other's identity.
    """
    matches = sorted(m for track in TRACKS for m in (track / "experiments").glob(f"{exp}-*"))
    if not matches:
        typer.echo(f"no experiment directory for {exp}", err=True)
        raise typer.Exit(code=1)
    if len(matches) > 1:
        names = ", ".join(p.name for p in matches)
        typer.echo(f"{exp} is ambiguous; be more specific. Candidates: {names}", err=True)
        raise typer.Exit(code=1)
    return matches[0]


def _track_root(experiment_dir: Path) -> Path:
    """The track root is the parent of the experiments/ folder."""
    return experiment_dir.parent.parent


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

    config_path = SHARED_MODEL_CONFIGS / f"{model}.yaml"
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
    out_dir = TRACK_A / "results" / "manifests" / "EXP-001"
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
    model: Annotated[
        str | None, typer.Option(help="Registered model config name, for multi-model protocols")
    ] = None,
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
    from .hashing import sha256_file, sha256_obj
    from .manifests import RunManifest, code_sha256, file_commit, git_commit, require_clean_worktree
    from .models.adapter import load_hf_model

    directory = _experiment_dir(exp)
    track = _track_root(directory)

    config, config_hash = load_experiment_config(directory / "experiment.yaml")
    try:
        model_config, model_raw, model_key = config.resolve_model(
            model, track / "configs" / "models"
        )
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(code=1) from error
    if model_raw is not None:
        # Two models under one protocol must not collide on a run id.
        config_hash = sha256_obj({"experiment": config_hash, "model": model_raw})
    thresholds = load_thresholds(track / config.gate_thresholds)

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
    device = resolve_device(model_config.device, gate_eligible=gate_eligible)

    typer.echo(f"{config.protocol_id}: scoring {len(stimuli)} stimuli from {dataset.name}")
    loaded = load_hf_model(model_config, device=device)

    manifest = RunManifest(
        run_id=make_run_id(
            code_sha256=code_sha256(REPO / "src" / "virtual_interoception"),
            config_sha256=config_hash,
            dataset_sha256=sha256_file(dataset),
            model_revision=model_config.model_revision,
            seed=config.seed,
        ),
        protocol_id=config.protocol_id,
        protocol_commit=file_commit(directory / "PROTOCOL.md", REPO),
        config_sha256=config_hash,
        dataset_sha256=sha256_file(dataset),
        model_id=model_config.model_id,
        model_revision=model_config.model_revision,
        tokenizer_revision=model_config.tokenizer_revision,
        device=device,
        dtype=model_config.dtype,
        seed=config.seed,
        git_commit=git_commit(REPO),
        git_dirty=dirty,
        gate_eligible=gate_eligible,
        determinism=determinism.to_dict(),
        extra={"split": split, "n_stimuli": len(stimuli), "model_key": model_key},
    )
    # Model key and split in the path: a scale point must never overwrite
    # another, and a development run must never overwrite the held-out result a
    # gate decision cites.
    relative = Path(config.protocol_id, *([model_key] if config.models else []), split)
    out_dir = track / "results" / "summaries" / relative
    manifest._path = track / "results" / "manifests" / relative / "run.json"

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
            model_id=model_config.model_id,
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
    typer.echo(f"=== {config.protocol_id} on {model_config.model_id} / {split} ===")
    for criterion in criteria:
        typer.echo(f"[{criterion.to_dict()['verdict'].upper():4s}] {criterion.key}")
    typer.echo("")
    typer.echo(f"GATE G02: {'PASS' if result.passed else 'FAIL'}")
    typer.echo(f"summary: {summary_path}")


@calibrate_app.command("filler")
def calibrate_filler(
    model: Annotated[str, typer.Option(help="Model config name")],
    exp: Annotated[str, typer.Option(help="Experiment id owning the calibration")] = "EXP-003-v2",
    split: Annotated[str, typer.Option(help="Split to calibrate on")] = "train",
) -> None:
    """Measure each candidate S2F filler clause on the train split.

    A design step, never gate evidence: the run is recorded with
    ``gate_eligible: false`` and no G02 criterion is evaluated. Refuses any split
    but train, because the whole point is to choose the clause without looking
    at data a gate decision will cite.
    """
    import yaml

    from .calibration import score_prompts, summarize, write_json
    from .config import ModelConfig, load_experiment_config
    from .determinism import resolve_device, seed_everything
    from .hashing import run_id as make_run_id
    from .hashing import sha256_file, sha256_obj
    from .manifests import RunManifest, code_sha256, file_commit, git_commit, git_dirty
    from .models.adapter import load_hf_model
    from .stimuli.filler import candidate_ids, render
    from .stimuli.generate import Templates

    if split != "train":
        typer.echo(f"calibration runs on train only, not {split!r}", err=True)
        raise typer.Exit(code=1)

    directory = _experiment_dir(exp)
    track = _track_root(directory)
    config, _ = load_experiment_config(directory / "experiment.yaml")

    raw = yaml.safe_load(
        (track / "configs" / "models" / f"{model}.yaml").read_text(encoding="utf-8")
    )
    model_config = ModelConfig.model_validate(raw)

    dataset = SPLITS_DIR / f"{split}.jsonl"
    scenario_ids = {row["base_scenario"] for row in _read_jsonl(dataset)}
    templates = Templates.load(TEMPLATES)
    candidates = candidate_ids(templates)
    stimuli = render(templates, scenario_ids)
    typer.echo(
        f"{len(candidates)} candidates x {len(scenario_ids)} train scenarios -> {len(stimuli)} arms"
    )

    determinism = seed_everything(config.seed)
    device = resolve_device(model_config.device, gate_eligible=False)
    loaded = load_hf_model(model_config, device=device)

    manifest = RunManifest(
        run_id=make_run_id(
            code_sha256=code_sha256(REPO / "src" / "virtual_interoception"),
            config_sha256=sha256_obj({"calibration": raw, "candidates": candidates}),
            dataset_sha256=sha256_file(dataset),
            model_revision=model_config.model_revision,
            seed=config.seed,
        ),
        protocol_id=f"{config.protocol_id}-filler-calibration",
        protocol_commit=file_commit(directory / "PROTOCOL.md", REPO),
        config_sha256=sha256_obj({"calibration": raw, "candidates": candidates}),
        dataset_sha256=sha256_file(dataset),
        model_id=model_config.model_id,
        model_revision=model_config.model_revision,
        tokenizer_revision=model_config.tokenizer_revision,
        device=device,
        dtype=model_config.dtype,
        seed=config.seed,
        git_commit=git_commit(REPO),
        git_dirty=git_dirty(REPO),
        gate_eligible=False,
        determinism=determinism.to_dict(),
        extra={"split": split, "n_arms": len(stimuli), "candidates": candidates},
    )
    relative = Path(f"{config.protocol_id}-filler-calibration", model)
    manifest._path = track / "results" / "manifests" / relative / "run.json"

    with manifest:
        scored = score_prompts(
            loaded,
            stimuli,
            length_normalize=config.scoring.length_normalize,
            log=lambda m: typer.echo(m),
        )
        summary = summarize(
            scored, candidates, resamples=config.bootstrap_resamples, seed=config.seed
        )
        summary["model_id"] = model_config.model_id
        summary["split"] = split
        out = write_json(track / "results" / "calibration" / relative / "filler.json", summary)
        manifest.add_output(out)

    typer.echo("")
    typer.echo(f"=== filler calibration: {model} / {split} ===")
    typer.echo(f"arousal effect: {summary['arousal_effect']['value']:+.4f}")
    for candidate in candidates:
        stats = summary["candidates"][candidate]
        typer.echo(
            f"  {candidate:<16} filler {stats['filler_effect']['value']:+.4f}  "
            f"ratio {stats['ratio']:.3f}"
        )
    typer.echo(f"wrote {out}")


@calibrate_app.command("select")
def calibrate_select(
    exp: Annotated[str, typer.Option(help="Experiment id owning the calibration")] = "EXP-003-v2",
) -> None:
    """Apply the registered selection rule to the committed calibration results."""
    from .calibration import select, write_json
    from .config import load_experiment_config
    from .experiment import load_thresholds

    directory = _experiment_dir(exp)
    track = _track_root(directory)
    config, _ = load_experiment_config(directory / "experiment.yaml")
    thresholds = load_thresholds(track / config.gate_thresholds)

    root = track / "results" / "calibration" / f"{config.protocol_id}-filler-calibration"
    per_model = {}
    for name in config.models:
        path = root / name / "filler.json"
        if not path.exists():
            typer.echo(f"missing calibration for {name}: {path}", err=True)
            raise typer.Exit(code=1)
        per_model[name] = json.loads(path.read_text(encoding="utf-8"))

    decision = select(
        per_model, max_neutrality_ratio=float(thresholds["max_filler_neutrality_ratio"])
    )
    out = write_json(root / "selection.json", decision)

    typer.echo("=== filler selection (train split) ===")
    for entry in decision["ranking"]:
        typer.echo(
            f"  {entry['candidate']:<16} max|filler| {entry['max_abs_filler_effect']:.4f}  "
            f"discovery ratio {entry['discovery_ratio']:.3f}"
        )
    typer.echo("")
    typer.echo(f"selected: {decision['selected'] or 'NONE — S2F baseline retired'}")
    typer.echo(f"wrote {out}")


@app.command("report")
def report(
    gate: Annotated[str, typer.Option(help="Gate id, e.g. G02")] = "G02",
    out: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Rebuild a gate report from committed summaries and manifests only.

    Reads nothing but files already in Git, so the report is reproducible from a
    clean clone without re-running any model (Gate G01).
    """
    from .manifests import is_complete, load_manifest

    # GB-prefixed gates belong to Track B; everything else is Track A.
    track = TRACK_B if gate.upper().startswith("GB") else TRACK_A
    if out is None:
        out = track / "results" / "reports" / f"{gate}.md"

    summaries_root = track / "results" / "summaries"
    summaries = sorted(summaries_root.rglob("summary.json"))
    if not summaries:
        typer.echo("no committed summaries found", err=True)
        raise typer.Exit(code=1)

    lines = [f"# Gate {gate} report", ""]
    lines.append("Rebuilt from committed summaries and manifests. No model was run.")
    lines.append("")

    for path in summaries:
        data = json.loads(path.read_text(encoding="utf-8"))
        protocol = data["protocol_id"]
        # The manifest tree mirrors the summary tree, so a multi-model protocol
        # resolves without the report needing to know the path shape.
        manifest_path = (
            track / "results" / "manifests" / path.parent.relative_to(summaries_root) / "run.json"
        )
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
            verdict = criterion.get("verdict") or ("pass" if criterion["passed"] else "fail")
            lines.append(f"| {criterion['key']} | {verdict.upper()} |")
        lines.append("")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    typer.echo(f"wrote {out} from {len(summaries)} committed summaries")


def main() -> None:  # pragma: no cover
    sys.exit(app())


if __name__ == "__main__":  # pragma: no cover
    main()
