from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import create_autospec

import pytest
from typer.testing import CliRunner

from tests.support import tree_bytes
from vctx.artifact.manifest import Manifest
from vctx.artifact.publish import PackPublisher
from vctx.cli import app
from vctx.errors import NoTranscriptError, OperationCancelledError, ProviderError
from vctx.source.local import LocalFileSession
from vctx.source.session import SubtitlePermit
from vctx.transcript import TranscriptPayload

runner = CliRunner()


def subtitle(path: Path, text: str = "Stable.") -> Path:
    path.parent.mkdir(exist_ok=True)
    path.write_text(f"1\n00:00:00,000 --> 00:00:01,000\n{text}\n", encoding="utf-8")
    return path


def prepared_pack(root: Path) -> tuple[Path, Path]:
    source = subtitle(root / "source.srt")
    out = root / "pack"
    assert runner.invoke(app, ["prepare", str(source), "--out", str(out)]).exit_code == 0
    return source, out


def test_local_subtitle_is_bounded_before_decode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "large.srt"
    source.write_bytes(b"xxx")
    monkeypatch.setattr("vctx.source.local.MAX_SUBTITLE_BYTES", 2)
    monkeypatch.setattr("vctx.transcript.MAX_SUBTITLE_BYTES", 2)

    result = runner.invoke(app, ["prepare", str(source), "--out", str(tmp_path / "out")])

    assert result.exit_code == 4 and "8 MiB encoded-size limit" in result.output


def test_prepare_local_srt_writes_context_pack(tmp_path: Path) -> None:
    source = tmp_path / "lecture.srt"
    source.write_text(
        "1\n00:00:00,000 --> 00:00:02,000\nHello <b>world</b>.\n\n"
        "2\n00:00:02,000 --> 00:00:05,000\nThis is a second caption.\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"

    result = runner.invoke(app, ["prepare", str(source), "--out", str(out_dir)])

    assert result.exit_code == 0, result.output
    manifest = json.loads((out_dir / "manifest.json").read_bytes())
    source_entry = manifest["sources"][0]
    lane = out_dir / source_entry["path"]
    transcript = json.loads((lane / "transcript.json").read_text(encoding="utf-8"))
    assert transcript["segments"][0]["text"] == "Hello world."
    assert (lane / "subtitle.und.srt").read_bytes() == source.read_bytes()
    outcomes = {item["product"]: item for item in source_entry["outcomes"]}
    assert outcomes["transcript"]["artifacts"] == ["transcript.json", "chunks.json"]
    assert outcomes.keys().isdisjoint({"evidence", "summary"})

    context = (lane / "context.md").read_text(encoding="utf-8")
    assert "# Agent Context Pack" in context and "Hello world." in context
    assert '<chunk id="chunk_0001" start="00:00:00" end="00:00:05">' in context
    args = ["prepare", str(source), "--out", str(out_dir), "--chunk-max-seconds", "2"]
    assert runner.invoke(app, args).exit_code == 0
    assert len(json.loads((lane / "chunks.json").read_bytes())["chunks"]) == 2
    assert "chunk_0002" in (lane / "context.md").read_text(encoding="utf-8")
    assert "Reused" in runner.invoke(app, args).output


def test_projection_selection_cannot_suppress_canonical_products(tmp_path: Path) -> None:
    source = subtitle(tmp_path / "lecture.srt", "Canonical.")
    config = tmp_path / "vctx.toml"
    config.write_text(
        '[output]\ndirectory = "pack"\nsource_assets = "omitted"\nprojections = ["context"]\n',
        encoding="utf-8",
    )
    out = tmp_path / "pack"
    args = ["prepare", str(source), "--config", str(config)]
    result = runner.invoke(app, args)

    assert result.exit_code == 0, result.output
    manifest = json.loads((out / "manifest.json").read_bytes())
    lane = out / manifest["sources"][0]["path"]
    names = {path.name for path in lane.iterdir()}
    assert names == {"metadata.json", "transcript.json", "chunks.json", "context.md"}
    assert manifest["sources"][0]["asset_scope"] == "omitted"
    assert str(tmp_path) not in (lane / "context.md").read_text(encoding="utf-8")
    assert runner.invoke(app, ["verify", str(out)]).exit_code == 0
    other = tmp_path / "other"
    assert runner.invoke(app, [*args, "--out", str(other)]).exit_code == 0
    assert (other / "manifest.json").is_file()


def test_relocated_project_keeps_source_identity(tmp_path: Path) -> None:
    root = tmp_path / "old"
    source = subtitle(root / "lecture.srt")
    out = root / "pack"
    assert runner.invoke(app, ["prepare", str(source), "--out", str(out)]).exit_code == 0
    before = tree_bytes(out)
    moved = root.rename(tmp_path / "new")
    args = ["prepare", str(moved / source.name), "--out", str(moved / out.name)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0 and tree_bytes(moved / out.name) == before
    subtitle(moved / source.name, "Changed.")
    assert runner.invoke(app, args).exit_code == 3


def test_prepare_multiple_inputs_writes_independent_source_lanes(tmp_path: Path) -> None:
    first = subtitle(tmp_path / "a" / "video.srt", "First source.")
    second = subtitle(tmp_path / "b" / "video.srt", "Second source.")
    out = tmp_path / "pack"

    result = runner.invoke(app, ["prepare", str(first), str(second), "--out", str(out)])

    assert result.exit_code == 0, result.output
    manifest = json.loads((out / "manifest.json").read_bytes())
    assert manifest["schema_version"] == "5"
    assert {path.name for path in out.iterdir()} == {
        "manifest.json",
        *(source["key"] for source in manifest["sources"]),
    }
    assert len(manifest["sources"]) == 2
    for source in manifest["sources"]:
        lane = out / source["path"]
        assert lane.is_dir()
        assert (lane / "metadata.json").is_file()
        assert (lane / "context.md").is_file() and not (lane / "manifest.json").exists()
        for artifact in source["artifacts"]:
            body = (lane / artifact["path"]).read_bytes()
            assert artifact["bytes"] == len(body)
            assert artifact["sha256"] == hashlib.sha256(body).hexdigest()


def test_prepare_adds_to_valid_pack_without_rewriting_existing_lane(tmp_path: Path) -> None:
    first = subtitle(tmp_path / "first.srt", "First.")
    second = subtitle(tmp_path / "second.srt", "Second.")
    out = tmp_path / "pack"
    assert runner.invoke(app, ["prepare", str(first), "--out", str(out)]).exit_code == 0
    before_manifest = json.loads((out / "manifest.json").read_bytes())
    first_lane = out / before_manifest["sources"][0]["path"]
    before = tree_bytes(first_lane)
    identity = (first_lane / "context.md").stat().st_ino

    result = runner.invoke(app, ["prepare", str(second), "--out", str(out)])

    assert result.exit_code == 0, result.output
    after_manifest = json.loads((out / "manifest.json").read_bytes())
    assert after_manifest["pack_id"] == before_manifest["pack_id"]
    assert len(after_manifest["sources"]) == 2
    assert tree_bytes(first_lane) == before
    assert (first_lane / "context.md").stat().st_ino == identity


def test_prepare_replaces_changed_source_and_preserves_its_sibling(tmp_path: Path) -> None:
    first = subtitle(tmp_path / "first.srt", "Old.")
    second = subtitle(tmp_path / "second.srt", "Stable.")
    out = tmp_path / "pack"
    initial = runner.invoke(app, ["prepare", str(first), str(second), "--out", str(out)])
    assert initial.exit_code == 0, initial.output
    before = json.loads((out / "manifest.json").read_bytes())
    stable = next(source for source in before["sources"] if source["title"] == "second")
    stable_bytes = tree_bytes(out / stable["path"])
    subtitle(first, "New.")

    refused = runner.invoke(app, ["prepare", str(first), "--out", str(out)])
    assert refused.exit_code == 3 and tree_bytes(out / stable["path"]) == stable_bytes
    result = runner.invoke(app, ["prepare", str(first), "--out", str(out), "--overwrite"])

    assert result.exit_code == 0, result.output
    after = json.loads((out / "manifest.json").read_bytes())
    changed = next(source for source in after["sources"] if source["title"] == "first")
    assert "New." in (out / changed["path"] / "context.md").read_text(encoding="utf-8")
    assert tree_bytes(out / stable["path"]) == stable_bytes


def test_prepare_reuses_matching_revision_unless_overwrite_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = subtitle(tmp_path / "source.srt")
    config = tmp_path / "vctx.toml"
    config.write_text('[output]\nprojections = ["context"]\n', encoding="utf-8")
    out = tmp_path / "pack"
    base = ["prepare", str(source), "--out", str(out), "--config", str(config)]
    assert runner.invoke(app, base).exit_code == 0
    tracked = create_autospec(LocalFileSession.transcript, side_effect=LocalFileSession.transcript)
    monkeypatch.setattr(LocalFileSession, "transcript", tracked)
    before = tree_bytes(out)
    assert runner.invoke(app, base).exit_code == 0
    assert tracked.call_count == 0 and tree_bytes(out) == before
    config.write_text('[output]\nprojections = ["context", "read"]\n')
    assert runner.invoke(app, base).exit_code == 0
    assert tracked.call_count == 0 and list(out.glob("*/read.md"))
    upgraded = runner.invoke(app, ["prepare", str(source), "--out", str(out), "--to", "evidence"])
    assert upgraded.exit_code in {0, 7}, upgraded.output
    manifest = json.loads((out / "manifest.json").read_bytes())
    lane = out / manifest["sources"][0]["path"]
    assert (lane / "read.md").is_file()
    assert "evidence" in {item["product"] for item in manifest["sources"][0]["outcomes"]}
    assert runner.invoke(app, [*base, "--overwrite"]).exit_code == 0
    tracked.assert_called_once()


def test_complete_extension_swap_failure_preserves_verified_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, out = prepared_pack(tmp_path)
    before = tree_bytes(out)
    from vctx.artifact import publish

    replace = publish.os.replace

    def fail_stage_swap(source: Path | str, target: Path | str) -> None:
        if Path(source).name.endswith(".stage") and Path(target) == out.resolve():
            raise OSError("injected publication failure")
        replace(source, target)

    monkeypatch.setattr(publish.os, "replace", fail_stage_swap)
    result = runner.invoke(
        app, ["prepare", str(source), "--out", str(out), "--source-assets", "complete"]
    )

    assert result.exit_code == 1
    assert tree_bytes(out) == before
    assert not any(".vctx-" in path.name for path in tmp_path.iterdir())


def test_prepare_refuses_corrupt_pack_even_with_overwrite(tmp_path: Path) -> None:
    source, out = prepared_pack(tmp_path)
    manifest = json.loads((out / "manifest.json").read_bytes())
    context = out / manifest["sources"][0]["path"] / "context.md"
    context.write_text("corrupt", encoding="utf-8")

    result = runner.invoke(app, ["prepare", str(source), "--out", str(out), "--overwrite"])

    assert result.exit_code == 5
    assert "not a verified vctx schema-3/4/5 pack" in result.output
    assert context.read_text(encoding="utf-8") == "corrupt"


def test_prepare_recovers_old_pack_after_interrupted_backup_rename(tmp_path: Path) -> None:
    source, out = prepared_pack(tmp_path)
    old = Manifest.model_validate_json((out / "manifest.json").read_bytes())
    publisher = PackPublisher(out)
    marker = {
        "target": str(publisher.target),
        "state": "ready",
        "pack_id": str(old.pack_id),
        "old_run_id": str(old.run.id),
        "new_run_id": "interrupted",
    }
    publisher.marker.write_text(json.dumps(marker), encoding="utf-8")
    out.replace(publisher.backup)
    publisher.stage.mkdir()
    (publisher.stage / "sources").mkdir()
    (publisher.backup / old.sources[0].path).replace(publisher.stage / old.sources[0].path)
    sentinel = tmp_path / "unrelated.txt"
    sentinel.write_text("keep", encoding="utf-8")

    result = runner.invoke(app, ["prepare", str(source), "--out", str(out)])

    assert result.exit_code == 0, result.output
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert not publisher.stage.exists() and not publisher.backup.exists()


@pytest.mark.parametrize(
    ("failure", "code"),
    [(OperationCancelledError, 130), (ProviderError, 7), (NoTranscriptError, 4)],
)
def test_failed_refresh_preserves_prior_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: type[Exception], code: int
) -> None:
    source, out = prepared_pack(tmp_path)
    before = tree_bytes(out)

    original = LocalFileSession.transcript

    def fail(session: LocalFileSession, *, permit: SubtitlePermit) -> TranscriptPayload:
        if session.path == source:
            raise failure("refresh failed")
        return original(session, permit=permit)

    monkeypatch.setattr(LocalFileSession, "transcript", fail)
    args = ["prepare", str(source), "--out", str(out), "--overwrite", "--asr", "none"]
    assert runner.invoke(app, args).exit_code == code
    assert tree_bytes(out) == before
    if code == 7:
        args.insert(2, str(subtitle(tmp_path / "other.srt", "New.")))
        batch = runner.invoke(app, args)
        assert batch.exit_code == code and "Failed input positions: 1" in batch.output
        saved = Manifest.model_validate_json((out / "manifest.json").read_bytes())
        assert len(saved.sources) == 2 and len(saved.run.failures) == 1
        assert all(
            (out / p).read_bytes() == data for p, data in before.items() if p.parent != Path(".")
        )


def test_prepare_deduplicates_input_and_isolates_rejected_sibling(tmp_path: Path) -> None:
    source = subtitle(tmp_path / "video.srt", "Usable.")
    out = tmp_path / "pack"

    result = runner.invoke(
        app, ["prepare", str(source), str(source), str(tmp_path / "missing"), "--out", str(out)]
    )

    assert result.exit_code == 3 and "Failed input positions: 3" in result.output
    manifest = json.loads((out / "manifest.json").read_bytes())
    assert manifest["status"] == "partial"
    assert len(manifest["sources"]) == 1
    assert len(manifest["run"]["failures"]) == 1
    assert str(tmp_path / "missing") not in json.dumps(manifest["run"]["failures"])
    assert (out / manifest["sources"][0]["path"] / "context.md").is_file()


def test_existing_pack_publishes_valid_addition_beside_rejected_input(tmp_path: Path) -> None:
    first = subtitle(tmp_path / "first.srt", "First.")
    second = subtitle(tmp_path / "second.srt", "Second.")
    out = tmp_path / "pack"
    assert runner.invoke(app, ["prepare", str(first), "--out", str(out)]).exit_code == 0

    result = runner.invoke(
        app, ["prepare", str(second), str(tmp_path / "missing"), "--out", str(out)]
    )

    assert result.exit_code == 3
    manifest = json.loads((out / "manifest.json").read_bytes())
    assert manifest["status"] == "partial"
    assert {source["title"] for source in manifest["sources"]} == {"first", "second"}
    assert runner.invoke(app, ["prepare", str(second), "--out", str(out)]).exit_code == 0
    assert json.loads((out / "manifest.json").read_bytes())["status"] == "ok"


def test_prepare_log_file_writes_logs_without_secret_value(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "super-secret-token")
    source = subtitle(tmp_path / "lecture.srt", "hello")
    out_dir = tmp_path / "out"
    log_file = tmp_path / "run.log"

    result = runner.invoke(
        app,
        ["prepare", str(source), "--out", str(out_dir), "--log-file", str(log_file)],
    )

    assert result.exit_code == 0, result.output
    assert "INFO vctx.app.prepare" not in result.output
    log_text = log_file.read_text(encoding="utf-8")
    assert log_text
    assert "prepare.finish status=ok" in log_text
    assert "super-secret-token" not in log_text
    assert "super-secret-token" not in result.output
