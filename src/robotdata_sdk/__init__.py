"""robotdata_sdk: record, validate and version robot learning datasets locally.

    from robotdata_sdk import Recorder, Dataset

Local recording, Gymnasium wrapper, importers (LeRobot v3, HDF5, RLDS), admission rules,
snapshots and a journaled PyTorch loader. See docs/ROADMAP.md.
"""

from robotdata_sdk._version import __version__
from robotdata_sdk.dataset import Dataset, Episode, EpisodeCheck
from robotdata_sdk.quality import Admission, Rule
from robotdata_sdk.recorder import Recorder, RecorderStatus
from robotdata_sdk.schema import FieldSpec, SchemaError, SourceSchema
from robotdata_sdk.snapshots import PublishError, Snapshot, SnapshotUnavailable
from robotdata_sdk.training import Batch, RunError, TrainingRun
from robotdata_sdk.video import Camera

__all__ = [
    "Admission",
    "Batch",
    "Camera",
    "Dataset",
    "Episode",
    "EpisodeCheck",
    "FieldSpec",
    "PublishError",
    "Recorder",
    "RecorderStatus",
    "Rule",
    "RunError",
    "SchemaError",
    "Snapshot",
    "SnapshotUnavailable",
    "SourceSchema",
    "TrainingRun",
    "__version__",
]
