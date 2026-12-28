from __future__ import annotations

import logging
from contextlib import suppress
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Self

from vctx.ai import (
    AiBinding,
    AiClient,
    AiRoute,
    AiRuntimePool,
    AiTask,
    Keyring,
    admit_ai_binding,
)
from vctx.app.auth import AuthError, system_keyring
from vctx.app.models import select_asr_model_id
from vctx.artifact.bundle import retain_source_files
from vctx.artifact.manifest import (
    ArtifactRef,
    ManifestBuilder,
    ManifestSource,
    ProductOutcome,
    retained_capabilities,
    source_key,
)
from vctx.asr import AsrEnvironment, AsrRuntimePool
from vctx.config import AsrInstanceConfig, CapabilityPolicy, PrepareRequest, ResolvedConfig
from vctx.errors import CacheError, NoTranscriptError, ProviderError, SourceAssetsError
from vctx.model.store import ModelLifecycleError, ModelStore
from vctx.net import HttpxNetRuntime, NetRuntime
from vctx.source.admission import open_source, select_source
from vctx.source.local import local_id
from vctx.source.session import (
    AsrAudioRequest,
    MediaAsset,
    MediaPermit,
    MediaRegistry,
    ObservePermit,
    SourceSession,
    SubtitlePermit,
    VideoMetadata,
    VisualVideoRequest,
)
from vctx.source.store import SourceStore
from vctx.transcript import TranscriptPayload
from vctx.visual.processors import OcrAdmission, OcrRuntimePool

logger = logging.getLogger(__name__)


@dataclass
class RunRuntimes:
    net: NetRuntime = field(default_factory=lambda: HttpxNetRuntime())
    asr: AsrRuntimePool = field(default_factory=AsrRuntimePool)
    ai: AiRuntimePool = field(default_factory=AiRuntimePool)
    ocr: OcrRuntimePool = field(default_factory=OcrRuntimePool)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.asr.close()
        close = getattr(self.net, "close", None)
        if close is not None:
            close()


@dataclass
class PrepareRun:
    request: PrepareRequest
    out_dir: Path
    resolved: ResolvedConfig
    manifest: ManifestBuilder
    source_cache: SourceStore
    source: SourceSession
    metadata: VideoMetadata
    subtitle_permit: SubtitlePermit
    media_permit: MediaPermit
    runtimes: RunRuntimes
    ai_bindings: dict[AiTask, AiBinding] = field(default_factory=dict)
    ocr_runtime: OcrAdmission | None = None
    media: MediaRegistry = field(default_factory=MediaRegistry)
    subtitle: TranscriptPayload | None = None
    artifacts: list[ArtifactRef] = field(default_factory=list)

    def visual_ai_routes(self) -> list[AiRoute]:
        binding = self.ai_bindings.get("vision_description")
        return [binding.route] if binding is not None else []

    def planner_ai_route(self) -> AiRoute | None:
        binding = self.ai_bindings.get("evidence_plan")
        return binding.route if binding is not None else None

    def summary_ai_route(self) -> AiRoute | None:
        binding = self.ai_bindings.get("summary")
        return binding.route if binding is not None else None

    def ai_client(self, route: AiRoute) -> AiClient:
        return AiClient(
            self.ai_bindings[route.task],
            net=self.runtimes.net,
            runtimes=self.runtimes.ai,
        )

    def visual_media_request(self) -> VisualVideoRequest:
        return VisualVideoRequest(
            temp_dir=self.source_cache.root / "tmp" / "yt-dlp",
            profile=self.resolved.source.media_quality.value,
            refresh=self.request.overwrite,
        )

    def ensure_media(self, request: AsrAudioRequest | VisualVideoRequest) -> MediaAsset:
        cached = self.media.find(request)
        if cached is not None:
            return cached
        asset = self.source.media(request=request, permit=self.media_permit)
        required = "audio" if request.kind == "asr_audio" else "video"
        if required not in asset.capabilities:
            raise NoTranscriptError(f"source media lacks required {required} capability")
        return self.media.adopt(asset)

    @cached_property
    def asr_instance(self) -> AsrInstanceConfig | None:
        policy = self.resolved.asr
        if policy.disabled():
            return None
        if name := policy.instance_name():
            return self.resolved.instances.asr[name]
        return AsrInstanceConfig(
            type="local-faster-whisper", model=select_asr_model_id(self.resolved)
        )

    def asr_environment(self) -> AsrEnvironment:
        if not self.asr_instance:
            return AsrEnvironment()
        model = self.asr_instance.model or "small"
        if not self.resolved.asr.instance_name():
            try:
                ModelStore(self.resolved.cache.model_dir).require("asr", asr_model_id=model)
            except ModelLifecycleError, OSError:
                return AsrEnvironment()
        return AsrEnvironment(installed=True, model_id=model)

    def finish(
        self, artifacts: list[ArtifactRef], outcomes: list[ProductOutcome]
    ) -> ManifestSource:
        for outcome in outcomes:
            self.manifest.add_outcome(outcome)
        status = "ok" if all(o.status == "ready" for o in outcomes) else "partial"
        return self.manifest.finish(status, artifacts, self.source.receipts)

    def retain(self, artifacts: list[ArtifactRef]) -> None:
        complete = self.resolved.output.source_assets == "complete"
        retained_roles = retained_capabilities(artifacts)
        if complete:
            try:
                assert self.source.record.source_capabilities is not None
                capabilities = self.source.record.source_capabilities - retained_roles
                if "subtitle" in capabilities and self.subtitle is None:
                    self.subtitle = self.source.transcript(permit=self.subtitle_permit)
                if "audio" in capabilities:
                    self.ensure_media(
                        AsrAudioRequest(temp_dir=self.source_cache.path_for("tmp/retention"))
                    )
                if "video" in capabilities:
                    self.ensure_media(self.visual_media_request())
            except (CacheError, ProviderError) as exc:
                raise SourceAssetsError(exc) from exc
        if (
            not retained_roles
            and not self.media.assets
            and self.subtitle is None
            and self.resolved.output.source_assets == "consumed"
            and Path(self.request.inputs[0]).is_file()
        ):
            with suppress(NoTranscriptError):
                self.ensure_media(
                    request=AsrAudioRequest(temp_dir=self.source_cache.path_for("tmp/retention"))
                )
        try:
            retained, omissions = retain_source_files(
                [m for m in self.media.assets.values() if not m.capabilities <= retained_roles],
                self.subtitle,
                self.out_dir,
                retain=self.resolved.output.source_assets != "omitted",
            )
        except CacheError as exc:
            self.manifest.add_step("source.asset_retention", "error", "integrity or copy failure")
            if complete:
                raise SourceAssetsError(exc) from exc
            raise
        artifacts.extend(retained)
        if retained:
            detail = ", ".join(artifact.path for artifact in retained)
            self.manifest.add_step("source.asset_retention", "ok", detail)
        elif omissions:
            self.manifest.add_step("source.asset_retention", "skipped", omissions[0])


def open_prepare_run(
    request: PrepareRequest,
    resolved: ResolvedConfig,
    occupied: dict[str, str],
    runtimes: RunRuntimes,
    stage: Path,
) -> PrepareRun:
    network = "denied" if resolved.runtime.offline else "allowed"
    permit = ObservePermit(operation="prepare", network=network)
    cache = SourceStore(resolved.cache.source_dir)
    selection = select_source(request.inputs[0])
    source = open_source(
        selection,
        request.inputs[0],
        permit=permit,
        options=resolved.source.yt_dlp,
        net=runtimes.net,
        store=cache,
    )
    record = source.record
    if record.lifecycle != "finite":
        raise NoTranscriptError(
            f"source is {record.lifecycle}; prepare requires finite or archived media"
        )
    if selection == "local-file" and record.source_id not in occupied.values():
        # Bind files in the collection to their relative paths. Existing absolute IDs win.
        path = Path(request.inputs[0]).resolve()
        base = stage.parent.resolve()
        if path.anchor == base.anchor:
            record.source_id = record.metadata.id = local_id(path.relative_to(base, walk_up=True))
    key = source_key(record.source_id, occupied)
    occupied[key] = record.source_id
    manifest = ManifestBuilder(
        record,
        key,
        offline=resolved.runtime.offline,
        asset_scope=resolved.output.source_assets,
    )
    logger.info(
        "prepare.config target=%s cache=%s config=%s offline=%s",
        resolved.target,
        cache.root,
        resolved.config_file.path or "built-in defaults + CLI",
        resolved.runtime.offline,
    )
    manifest.add_step("source.detect", "ok", source.name)
    metadata = record.metadata
    if metadata.source.kind == "file" and resolved.output.source_assets == "omitted":
        ref = metadata.source.model_copy(update={"value": Path(metadata.source.value).name})
        metadata = metadata.model_copy(update={"source": ref})
    manifest.add_step("metadata.extract", "ok")
    return PrepareRun(
        request=request,
        out_dir=stage / key,
        resolved=resolved,
        manifest=manifest,
        source_cache=cache,
        source=source,
        metadata=metadata,
        subtitle_permit=SubtitlePermit(network=permit.network),
        media_permit=MediaPermit(network=permit.network),
        runtimes=runtimes,
        ai_bindings=_ai_bindings(resolved),
        ocr_runtime=(
            runtimes.ocr.load_rapid(resolved.cache.model_dir)
            if resolved.evidence.ocr.enabled and resolved.evidence.ocr.auto()
            else None
        ),
    )


def _ai_bindings(resolved: ResolvedConfig) -> dict[AiTask, AiBinding]:
    if resolved.runtime.offline or resolved.target == "transcript":
        return {}
    try:
        keyring: Keyring | None = system_keyring()
    except AuthError:
        keyring = None
    bindings: dict[AiTask, AiBinding] = {}
    selections: tuple[tuple[AiTask, CapabilityPolicy], ...] = (
        ("evidence_plan", resolved.evidence.planner),
        ("vision_description", resolved.evidence.vision),
        ("summary", resolved.summary.policy),
    )
    for task, policy in selections:
        binding = admit_ai_binding(
            task=task,
            instance_name=policy.instance_name(),
            auto=policy.auto(),
            instances=resolved.instances.ai,
            offline=resolved.runtime.offline,
            env_files=resolved.runtime.env_files,
            keyring=keyring,
        )
        if binding is not None:
            bindings[task] = binding
    return bindings
