"""Errors the command line reports as a one-line message instead of a traceback."""


class St2MlxError(Exception):
    """Base class for expected, user-facing failures."""


class CheckpointError(St2MlxError):
    """The source checkpoint is missing, unreadable or malformed."""


class PresetError(St2MlxError):
    """An unknown preset, or an override the preset does not allow."""


class UnsupportedModelError(St2MlxError):
    """Neither mlx-lm nor mlx-vlm can build this model type."""


class RemoteCodeError(St2MlxError):
    """The checkpoint wants to run its own Python code and that was not allowed."""


class OutputExistsError(St2MlxError):
    """The output directory exists and may not be replaced."""


class InsufficientDiskError(St2MlxError):
    """Not enough free disk space for the converted model."""


class ConversionError(St2MlxError):
    """mlx-lm or mlx-vlm rejected the model or the options."""


class EvaluationError(St2MlxError):
    """A converted model could not be measured."""
