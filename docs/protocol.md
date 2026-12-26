# Network protocol (API v1)

What the open SDK's sync client (`robotdata sync`, `robotdata_sdk.sync.SyncClient`) needs from a
Team or Enterprise server. The server's own rules (who may publish, review, see what) are not
part of this document; the private server decides them.

Base path `/api/v1`. JSON for metadata, raw bytes for parts. Every request carries
`Authorization: Bearer <key>`. Outside the local machine only HTTPS is used.

## Keys

A **source key** belongs to one project and one source. It can register episodes of that
source, upload their parts, read the confirmations of its own parts and send heartbeats.
It cannot read other data. The organization and project come from the key on the server;
nothing the client sends widens that scope.

## Calls used by the sync client

| Call | Body | Answers |
|---|---|---|
| `GET /me` | – | `{"kind": "key", "source_id": ...}` |
| `PUT /datasets/{d}/episodes/{e}` | `{"meta": <episode.json>, "schema": <source schema>}` | `201` new, `200` same content again, `409 EPISODE_CONFLICT` other content under this id, `422 SCHEMA_MISMATCH` |
| `PUT /episodes/{e}/streams/{s}/parts/{n}` | part bytes; headers `X-Content-SHA256`, `Content-Length` | `201` stored, `200` same hash already stored, `409 HASH_CONFLICT` another hash on this number, `422 HASH_MISMATCH` (retryable: the transfer was damaged), `409 EPISODE_COMPLETE` |
| `PUT /episodes/{e}/manifest` | `{"manifest": <manifest.json>, "episode": <final episode.json>}` | `202` accepted, `409 MISSING_PARTS` with `details.missing = [{stream_id, part_no}]` |
| `GET /episodes/{e}` | – | status and `parts: [{stream_id, part_no, sha256, bytes}]` the server has |
| `PUT /sources/{id}/heartbeat` | counters (never observation data) | `200`; sent every 5 s |

Episode ids are the client's UUIDs. Part paths inside an episode are the archive's own:
`episodes/{e}/parts/{stream}-{n:06d}.parquet`, so the server copy of a dataset is itself a valid
local archive. A camera is two streams: `cam.<name>` (`.mp4`, H.264, each part starts with a key
frame) and `cam.<name>.idx` (Parquet: frame number, `t_ns` on the clock of the steps, part, position,
device time). The manifest describes them under `cameras`.

## Looking at cameras

| Call | Answers |
|---|---|
| `GET /episodes/{e}/cameras` | cameras with frame times, holes, lost frames, synchronisation |
| `GET /episodes/{e}/cameras/{c}/video` | one MP4 of the attempt, with Range |
| `GET /episodes/{e}/frames?t_ns=&camera=&width=` | JPEG of the frames nearest to that moment |

## Errors

```json
{"code": "HASH_CONFLICT", "message": "...", "request_id": "...", "retryable": false,
 "details": {}}
```

`401/403` access, `404` missing object, `409` conflict, `422` schema, `429` quota, `503`
unavailable. `429`, `5xx` and network errors are retried after a random 1–60 s (exponential,
at least `Retry-After`).

## Delivery rules

1. A part is marked synced locally only after the server confirmed it (`200` or `201`).
2. Sending the same part again is harmless: the server answers `200` (one logical delivery).
3. Another hash for the same `(episode, stream, part_no)` stops that episode with
   `HASH_CONFLICT`; the operator is told, other episodes continue.
4. After a restart the client asks `GET /episodes/{e}` what the server has and sends only the
   missing parts.
5. The manifest goes last; a server never shows a partial manifest. If it answers
   `MISSING_PARTS`, those parts are sent again.
6. Local data is never deleted to make room for new data.

7. `202` means the upload is complete. The server then checks the files (`validating`) and the
   episode becomes `ready` or `quarantined`; the client does not need to wait for that.

## Calls used by a trainer

A **trainer key** reads published versions and writes to the runs it opened.
`Dataset.connect` (`robotdata_sdk.remote`) uses:

| Call | Body | Answers |
|---|---|---|
| `GET /datasets/{d}/snapshots/latest`, `GET /snapshots/{s}` | – | id, status, `manifest_sha256`; `404 NO_LATEST` |
| `GET /snapshots/{s}/manifest` | – | the manifest's exact bytes; `410 SNAPSHOT_UNAVAILABLE` after a revocation |
| `GET /snapshots/{s}/episodes?cursor=` | – | `items: [{episode_id, meta, manifest, manifest_sha256}]`, `schemas: {"source/hash": schema}`, `next_cursor` |
| `GET /episodes/{e}/streams/{s}/parts/{n}` | – | part bytes |
| `GET /episodes/{e}/media/{sha256}` | – | a camera file of an imported episode, with Range |
| `POST /datasets/{d}/runs` | name, mode, seed, snapshot_id, policy_id, code_ref, config | `201` with the run id |
| `PUT /runs/{r}/epochs/{k}` | `{}`, `{"accept_snapshot_id"}` or `{"offline_snapshot_id"}` | the version fixed for the epoch and its status; repeating returns the same one |
| `POST /runs/{r}/confirmations` | `items: [{kind: read or step, number, epoch, attempt, samples, status, metrics}]` | all or nothing; an item seen before is accepted if it is identical, else `409` |
| `PUT /runs/{r}/epochs/{k}/result` | metrics, checkpoint, checkpoint_sha256 | `409 RESULT_CONFLICT` for another result |
| `POST /runs/{r}/resume` | after_step, after_read, epoch, attempt | opens that attempt; later confirmations no longer count |

`offline_snapshot_id` states which version was really read when the server was out of reach at the
epoch boundary; it must be one the run had already used. Step and read numbers come from the run's
journal, so delivering the journal again repeats the same calls.

## Importing an existing dataset

`robotdata upload` (`robotdata_sdk.upload`) needs a researcher key or an owner's token:

1. `POST /datasets/{d}/uploads` `{name}` gives the upload's id, or `{hub, revision}` lets the
   server fetch a public Hugging Face dataset.
2. `PUT /uploads/{u}/files/{path}?offset=N` appends a block and answers with the file's size;
   `409 OFFSET_MISMATCH` says in `details.bytes` where to go on.
3. `POST /uploads/{u}/scan` answers `202` with a job; `GET /jobs/{id}` until it is `done`: format,
   signals with their proposed meaning, first steps, licence, `fits_dataset`.
4. `POST /datasets/{d}/imports` `{upload_id, field_map, fps, task, mode, ...}` answers `202` with a
   job whose result has `counts` and `issues`.

`robotdata sync` sends only recordings of the SDK. Imported episodes go up with
`robotdata upload <archive>`, together with the camera files the archive refers to.
