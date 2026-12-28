from __future__ import annotations

import logging
from dataclasses import dataclass, replace

from vctx.app.evidence import EvidenceOutcome, EvidencePipeline
from vctx.app.progress import phase
from vctx.app.render import load_renderer
from vctx.app.run import PrepareRun
from vctx.artifact.bundle import (
    Artifact,
    markdown_bundle,
    product_bundle,
    write_artifact,
    write_bundle,
)
from vctx.artifact.manifest import (
    ArtifactRef,
    ManifestSource,
    ProductOutcome,
    retained_capabilities,
)
from vctx.artifact.publish import PackPublisher
from vctx.asr import AsrEnvironment, plan_asr
from vctx.asr.cache import AsrTransformStore
from vctx.config import PrepareTarget
from vctx.errors import (
    CacheError,
    NoTranscriptError,
    ProviderError,
    SourceAssetsError,
    SourceConflictError,
    VctxError,
)
from vctx.source.session import (
    AsrAudioRequest,
    MediaAsset,
    Revision,
)
from vctx.summary import SummaryOutcome, SummaryPacket, SummaryWriter
from vctx.transcript import (
    ChunkOptions,
    ChunkSet,
    Transcript,
    chunk_transcript,
    normalize_transcript,
    parse_transcript_payload,
)

logger = logging.getLogger(__name__)
_ASR_MISSING_HINT = "Prepare the small ASR model with: vctx models pull asr"


@dataclass(frozen=True)
class SourcePrepared:
    source: ManifestSource
    input_value: str
    error: VctxError | None = None


def _product_outcome(
    product: str, outcome: EvidenceOutcome | SummaryOutcome, artifacts: list[ArtifactRef]
) -> ProductOutcome:
    kinds = {"evidence", "evidence_plan", "visual_frame"} if product == "evidence" else {"summary"}
    return ProductOutcome(
        product=product,
        status=outcome.status,
        artifacts=[item.path for item in artifacts if item.kind in kinds],
        omissions=list(outcome.omissions),
    )


class PreparePipeline:
    def __init__(self, run: PrepareRun) -> None:
        self.run = run

    def prepare(
        self,
        completed: dict[str, Revision | None],
        previous: dict[str, ManifestSource],
        publisher: PackPublisher,
    ) -> SourcePrepared | None:
        run = self.run
        record = run.source.record
        identity, revision = record.source_id, record.revision
        if run.resolved.output.source_assets == "complete" and record.source_capabilities is None:
            raise SourceAssetsError(ProviderError("source capabilities are unknown"))
        if identity in completed:
            if completed[identity] == revision:
                return None
            completed[identity] = None
            raise SourceConflictError(identity, run.manifest.key)
        completed[identity] = revision
        prior = previous.get(identity)
        try:
            source = None
            if prior and not run.request.overwrite:
                if prior.revision != revision:
                    raise SourceConflictError(identity, run.manifest.key)
                if "transcript" in prior.ready:
                    source = self._resume(prior, publisher)
            if source is None:
                transcript = self._transcript()
                if transcript is None:
                    if prior and "transcript" in prior.ready:
                        raise NoTranscriptError("refresh unavailable; previous transcript retained")
                    return self._incomplete()
                source = self._produce(transcript)
            if prior and source.status != "ok" and (prior.ready - source.ready) - {"source-assets"}:
                raise ProviderError("refresh incomplete; previous products retained")
            return SourcePrepared(source, run.request.inputs[0])
        except VctxError as exc:
            if prior is None and isinstance(exc, (CacheError, ProviderError)):
                return self._incomplete(exc)
            publisher.reset_lane(run.manifest.key)
            raise

    def _resume(self, prior: ManifestSource, publisher: PackPublisher) -> ManifestSource | None:
        run = self.run
        output = run.resolved.output
        scope = prior.effective_asset_scope()
        if scope == "omitted" and output.source_assets == "consumed":
            return None
        view = load_renderer(publisher.target, prior)
        if not self._matches(view.transcript, prior):
            return None
        chunks = self._chunks(view.transcript, view.chunks)
        existing = {a.kind for a in prior.artifacts if a.kind in {"read", "context"}}
        rechunk = chunks is not view.chunks
        projections = output.projections | existing if rechunk else output.projections - existing
        complete = output.source_assets == "complete" and scope != "complete"
        upgrade = run.resolved.target not in prior.ready
        if not (upgrade or complete or projections or rechunk):
            return prior

        run.manifest.asset_scope = "complete" if complete else scope
        refreshed = {"observe", "source.detect", "metadata.extract", "render"}
        if rechunk or upgrade:
            refreshed.add("chunk")
        run.manifest.effects.extend(e for e in prior.effects if e.operation not in refreshed)
        if upgrade:
            assets = [a for a in prior.artifacts if retained_capabilities([a])]
            saved = prior.model_copy(update={"artifacts": assets, "outcomes": []})
            run.artifacts = publisher.hydrate_lane(saved).artifacts
            return self._produce(view.transcript, chunks)

        projected = publisher.hydrate_lane(prior)
        refs = {ref.path: ref for ref in projected.artifacts}
        if rechunk:
            refs["chunks.json"] = write_artifact(
                run.out_dir, Artifact.json("chunks.json", "chunks", chunks)
            )
            run.manifest.add_step("chunk", "ok", f"{len(chunks.chunks)} chunks")
        if projections:
            bundle = markdown_bundle(replace(view, chunks=chunks), projections)
            refs.update((a.path, a) for a in write_bundle(run.out_dir, bundle))
            run.manifest.add_step("render", "ok", ", ".join(sorted(projections)))
        for outcome in projected.outcomes:
            run.manifest.add_outcome(outcome)
        artifacts = list(refs.values())
        if complete:
            run.retain(artifacts)
        return run.manifest.finish(prior.status, artifacts, run.source.receipts)

    def _matches(self, transcript: Transcript, prior: ManifestSource) -> bool:
        provenance = transcript.provenance
        if provenance.method != "asr":
            languages = self.run.resolved.source.yt_dlp.subtitle_languages
            return prior.kind == "file" or not languages or provenance.language == languages[0]
        instance = self.run.asr_instance
        receipt = provenance.asr
        if instance is None:
            return False
        model = (
            receipt.model
            if receipt
            else next((e.model for e in prior.effects if e.operation == "asr"), None)
        )
        if model != (instance.model or "small"):
            return False
        interval = self.run.request.interval
        if not interval:
            return receipt is None or receipt.interval_start is None
        start, end = interval
        return bool(
            receipt
            and receipt.interval_start == start
            and receipt.interval_end == (end or receipt.source_duration)
        )

    def _transcript(self) -> Transcript | None:
        run = self.run
        with phase(logger, "transcript.extract"):
            try:
                payload = run.source.transcript(permit=run.subtitle_permit)
            except NoTranscriptError as exc:
                raw = self._asr_transcript(exc)
                if raw is None:
                    return None
            else:
                run.subtitle = payload
                run.manifest.add_step("transcript.extract", "ok", payload.provenance_label())
                plan = plan_asr(
                    run.resolved.asr, AsrEnvironment(), has_transcript=True, has_media=False
                )
                run.manifest.add_effect(plan.effect_seed)
                run.manifest.add_step("transform.asr", "skipped", plan.reason)
                raw = parse_transcript_payload(payload, source_id=run.metadata.id)
        run.manifest.add_step("transcript.parse", "ok", raw.provenance.format)
        clean = normalize_transcript(raw)
        run.manifest.add_step("transcript.normalize", "ok", f"{len(clean.segments)} segments")
        return clean

    def _asr_transcript(self, error: NoTranscriptError) -> Transcript | None:
        run = self.run
        message = str(error)
        run.manifest.add_step("transcript.extract", "warning", message)
        environment = run.asr_environment()
        plan = plan_asr(run.resolved.asr, environment, has_transcript=False, has_media=True)
        media = None
        if plan.selected == "local":
            try:
                media = run.ensure_media(
                    AsrAudioRequest(
                        temp_dir=run.source_cache.root / "tmp" / "yt-dlp",
                        refresh=run.request.overwrite,
                    )
                )
            except NoTranscriptError as exc:
                run.manifest.add_step("source.media", "warning", str(exc))
                plan = plan_asr(
                    run.resolved.asr, environment, has_transcript=False, has_media=False
                )
        else:
            run.manifest.add_step("source.media", "skipped", "no executable ASR route selected")
        run.manifest.add_effect(plan.effect_seed)
        if media is None:
            run.manifest.add_step("transform.asr", "warning", plan.reason)
            run.manifest.warn(message[:1].upper() + message[1:])
            run.manifest.warn(_ASR_MISSING_HINT)
            return None

        run.manifest.add_step("source.media", "ok", _media_detail(media))
        instance = run.asr_instance
        assert instance is not None
        transforms = AsrTransformStore(run.source_cache.root / "transforms")
        key = transforms.key(
            media,
            instance,
            model_root=run.resolved.cache.model_dir,
            model_id=plan.model_id or instance.model or "small",
            interval=run.request.interval,
        )
        outcome = transforms.get(key) if key and not run.request.overwrite else None
        if outcome is None:
            with phase(logger, "asr.execute"):
                outcome = run.runtimes.asr.run(
                    plan,
                    media,
                    instance=instance,
                    cache_root=run.resolved.cache.model_dir,
                    progress=logger.isEnabledFor(logging.INFO),
                    interval=run.request.interval,
                    temp_root=run.source_cache.root / "tmp" / "asr",
                )
            if outcome.kind == "ready" and key is not None:
                try:
                    transforms.put(key, outcome)
                except OSError:
                    logger.warning("asr.cache status=write-failed")
        receipt = outcome.receipt
        if outcome.kind == "ready":
            detail = f"{receipt.provider}:{receipt.model}"
            run.manifest.add_step(
                "transform.asr", "ok", f"cache-hit {detail}" if receipt.cache_hit else detail
            )
            # Identical audio bytes can be cached under different source records.
            return outcome.transcript.model_copy(update={"source_id": media.id})
        detail = f"{receipt.failure}: {outcome.reason}" if receipt.failure else outcome.reason
        run.manifest.add_step("transform.asr", "warning", detail)
        run.manifest.warn(detail)
        return None

    def _chunks(self, transcript: Transcript, prior: ChunkSet | None = None) -> ChunkSet:
        output = self.run.resolved.output
        options = ChunkOptions(
            max_chars=output.chunk_max_chars, max_seconds=output.chunk_max_seconds
        )
        if prior and prior.options == options:
            return prior
        chunks = chunk_transcript(transcript, options)
        # Older packs did not record the limits. Keep their verified bytes if cuts match.
        if prior and prior.options is None and prior.chunks == chunks.chunks:
            return prior
        return chunks

    def _summary_products(
        self, transcript: Transcript, evidence: EvidenceOutcome | None
    ) -> SummaryOutcome | None:
        if self.run.resolved.target != PrepareTarget.SUMMARY:
            return None
        if evidence is None or evidence.status == "unavailable":
            return SummaryOutcome(
                status="unavailable", omissions=["evidence stage did not complete"]
            )
        route = self.run.summary_ai_route()
        if route is None:
            detail = "summary model unavailable; publishing earlier products"
            self.run.manifest.warn(detail)
            return SummaryOutcome(status="unavailable", omissions=[detail])
        self.run.manifest.add_effect(route.effect("summary"))
        packet = SummaryPacket.from_products(transcript, evidence.evidence_plan, evidence.evidence)
        return SummaryWriter(self.run.ai_client(route)).write(
            packet, language=self.run.resolved.summary.language
        )

    def _produce(self, transcript: Transcript, chunks: ChunkSet | None = None) -> ManifestSource:
        run = self.run
        chunks = chunks or self._chunks(transcript)
        run.manifest.add_step("chunk", "ok", f"{len(chunks.chunks)} chunks")
        evidence = (
            EvidencePipeline(run).produce(transcript)
            if run.resolved.target != PrepareTarget.TRANSCRIPT
            else None
        )
        summary = self._summary_products(transcript, evidence)
        with phase(logger, "prepare.finish"):
            bundle = product_bundle(
                metadata=run.metadata,
                transcript=transcript,
                chunks=chunks,
                projections=run.resolved.output.projections,
                evidence=evidence.evidence if evidence else None,
                evidence_plan=evidence.evidence_plan if evidence else None,
                summary=summary.summary if summary else None,
            )
            artifact_refs = write_bundle(run.out_dir, bundle) + run.artifacts
            if evidence:
                artifact_refs.extend(evidence.frames)
            outcomes = [
                ProductOutcome(
                    product="transcript",
                    status="ready",
                    artifacts=["transcript.json", "chunks.json"],
                )
            ]
            if evidence:
                outcomes.append(_product_outcome("evidence", evidence, artifact_refs))
            if summary:
                outcomes.append(_product_outcome("summary", summary, artifact_refs))
            run.artifacts = artifact_refs
            run.retain(artifact_refs)
            final_manifest = run.finish(artifact_refs, outcomes)
        logger.info(
            "prepare.finish status=%s artifacts=%s", final_manifest.status, len(artifact_refs)
        )
        return final_manifest

    def _incomplete(self, error: VctxError | None = None) -> SourcePrepared:
        run = self.run
        artifacts = run.artifacts or write_bundle(
            run.out_dir, (Artifact.json("metadata.json", "metadata", run.metadata),)
        )
        if error:
            reason = "provider failure" if isinstance(error, ProviderError) else "storage failure"
            run.manifest.add_step("source.failure", "error", reason)
        else:
            run.retain(artifacts)
            run.manifest.add_outcome(
                ProductOutcome(
                    product=run.resolved.target,
                    status="unavailable",
                    omissions=["transcript unavailable; later products were not started"],
                )
            )
        source = run.manifest.finish(
            "error" if error else "partial", artifacts, run.source.receipts
        )
        return SourcePrepared(source, run.request.inputs[0], error)


def _media_detail(media: MediaAsset) -> str:
    origin = "local" if media.source.kind == "file" else "source"
    return f"{origin} media: {'+'.join(sorted(media.capabilities))}"
