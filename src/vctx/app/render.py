from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from vctx.artifact.manifest import ManifestSource
from vctx.artifact.publish import load_required, open_pack
from vctx.errors import VctxError
from vctx.projection import Renderer
from vctx.transcript import ChunkSet
from vctx.visual.evidence import Evidence

type RenderFormat = Literal["context", "read", "transcript"]


class RenderInputError(VctxError):
    exit_code = 4


class RenderWriteError(VctxError):
    exit_code = 1


@dataclass(frozen=True)
class RenderResult:
    content: str | None
    path: Path | None = None


def render_pack(
    pack: Path,
    *,
    source_key: str | None,
    format: RenderFormat,
    out: Path | None,
) -> RenderResult:
    root = pack.resolve()
    manifest = open_pack(root)
    source = _select_source(manifest.sources, source_key)
    renderer = load_renderer(root, source, text_only=format == "transcript")
    if renderer.evidence:
        renderer = replace(renderer, links=_frame_links(root / source.path, renderer.evidence, out))
    content = {
        "context": renderer.context,
        "read": renderer.read,
        "transcript": renderer.transcript_text,
    }[format]()
    if out is None:
        return RenderResult(content)
    target = out.resolve()
    if target == root or target.is_relative_to(root):
        raise RenderWriteError("render output must be outside the source pack")
    temporary = target.with_name(f".{target.name}.tmp")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(target)
    except OSError as exc:
        raise RenderWriteError(f"failed to write render: {target}: {exc}") from exc
    finally:
        temporary.unlink(missing_ok=True)
    return RenderResult(None, target)


def _select_source(sources: list[ManifestSource], source_key: str | None) -> ManifestSource:
    if source_key is not None:
        selected = next((source for source in sources if source.key == source_key), None)
        if selected is None:
            raise RenderInputError(f"source is not present in pack: {source_key}")
        return selected
    if len(sources) != 1:
        choices = ", ".join(source.key for source in sources)
        raise RenderInputError(f"multiple sources require --source; choose one of: {choices}")
    return sources[0]


def load_renderer(root: Path, source: ManifestSource, *, text_only: bool = False) -> Renderer:
    kinds = {"metadata", "transcript"}
    if not text_only:
        kinds.add("chunks")
        kinds.update({"evidence", "summary"} & {a.kind for a in source.artifacts})
    data = load_required(root, source, kinds)
    return Renderer(
        data["metadata"],
        data["transcript"],
        data.get("chunks") or ChunkSet(source_id=source.id, strategy="none", chunks=[]),
        data.get("evidence"),
        data.get("summary"),
    )


def _frame_links(lane: Path, evidence: Evidence, out: Path | None) -> dict[str, str]:
    base = out.resolve().parent if out is not None else Path.cwd().resolve()
    return {
        capture.artifact_path: _relative_link(
            lane / capture.artifact_path, base, allow_absolute=out is None
        )
        for capture in evidence.captures
    }


def _relative_link(target: Path, base: Path, *, allow_absolute: bool = False) -> str:
    try:
        relative = os.path.relpath(target.resolve(), start=base)
    except ValueError as exc:
        if allow_absolute:
            return quote(target.resolve().as_posix(), safe="/-._~:")
        raise RenderWriteError(
            "render destination cannot express pack assets as relative links"
        ) from exc
    return quote(Path(relative).as_posix(), safe="/-._~")
