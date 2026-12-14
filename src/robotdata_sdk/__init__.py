"""robotdata_sdk: record, validate and version robot learning datasets locally.

    from robotdata_sdk import Recorder, Dataset

Stage 1 implements local recording, the Gymnasium wrapper, archive reading and verification.
Snapshots, quality rules, importers and the PyTorch loader come next (see the spec, §10–§14).
"""

from robotdata_sdk._version import __version__
from robotdata_sdk.dataset import Dataset, Episode, EpisodeCheck
from robotdata_sdk.recorder import Recorder, RecorderStatus
from robotdata_sdk.schema import FieldSpec, SchemaError, SourceSchema

__all__ = [
    "Dataset",
    "Episode",
    "EpisodeCheck",
    "FieldSpec",
    "Recorder",
    "RecorderStatus",
    "SchemaError",
    "SourceSchema",
    "__version__",
]
