from __future__ import annotations


class VctxError(Exception):
    exit_code = 1


class BatchError(VctxError):
    def __init__(self, cause: VctxError, inputs: list[int]) -> None:
        self.exit_code = cause.exit_code
        super().__init__(f"{cause}\nFailed input positions: {', '.join(map(str, inputs))}")


class ConfigError(VctxError):
    exit_code = 2


class UnsupportedSourceError(VctxError):
    exit_code = 3


class SourceConflictError(VctxError):
    exit_code = 3

    def __init__(self, source_id: str, key: str) -> None:
        super().__init__("conflicting revisions were admitted for one source identity")
        self.source_id = source_id
        self.key = key


class NoTranscriptError(VctxError):
    exit_code = 4


class InvalidTranscriptError(VctxError):
    exit_code = 4


class OutputExistsError(VctxError):
    exit_code = 5


class CacheError(VctxError):
    exit_code = 5


class OfflineSourceError(VctxError):
    exit_code = 6


class ProviderError(VctxError):
    exit_code = 7


class SourceAssetsError(VctxError):
    def __init__(self, cause: VctxError) -> None:
        super().__init__(f"complete source assets unavailable: {cause}")
        self.exit_code = cause.exit_code


class OperationCancelledError(VctxError):
    exit_code = 130


class DeadlineExceededError(VctxError):
    exit_code = 124


class EmptyChunksError(VctxError):
    exit_code = 1
