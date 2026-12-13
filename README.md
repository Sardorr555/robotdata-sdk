# robotdata-sdk

Open-source Python SDK for robot learning data (Community edition).

Connect a robot application or a Gymnasium environment once. The SDK then records every attempt automatically, validates finished episodes and keeps a versioned local dataset that a PyTorch training loop can follow. It works fully offline, with no account.

> Status: stage 1, early skeleton. Nothing is usable yet.

## Planned features (stage 1)

- Automatic recording from app events or a motion profile, plus a Gymnasium wrapper
- Crash-safe local storage: Parquet and MP4 parts, SHA-256 per part, SQLite queue
- Import of LeRobotDataset v3, HDF5 and RLDS, export to LeRobot v3
- Quality rules with reason codes and operator-intervention masks
- Immutable snapshots, diff, `fixed` and `follow_latest` reading modes
- PyTorch loader and a training journal (included → read → used on a confirmed optimizer step)
- CLI: `doctor`, `scan`, `watch`, `verify`, `sync`, `export`

## Layout

| Path | Contents |
|---|---|
| `src/robotdata_sdk/` | Library core |
| `src/robotdata_sdk/cli/` | Command line interface |
| `src/robotdata_sdk/adapters/` | LeRobot, HDF5, RLDS, Gymnasium adapters |
| `schemas/` | JSON schemas (data contract v1) |
| `examples/` | Simulator, LeRobot archive and PyTorch examples |
| `fixtures/` | Small test datasets |
| `docs/` | Documentation |
| `tests/` | Tests |

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Supported: Python 3.10–3.12, Linux x86-64.

## License

Apache-2.0. See [LICENSE](LICENSE).
