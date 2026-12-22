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
local archive.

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

Not yet synced: external media streams referenced in place (imported videos); those episodes
are skipped with `STREAMS_NOT_SYNCED`.
