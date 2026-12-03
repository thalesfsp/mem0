# update() rebuilds a memory's labels from the metadata it is given (fork, on v2.2.1)

The Memory Stack's mem0-server tags a memory with `person` once a reviewer approves that the
text is about that person, beside labels such as `scope` and `audience`. Its PATCH merges the
caller's change over the stored labels itself (dropping `person` when the text changes, and any
key the caller sets to null), then passes the result to `update()` and relies on `update()`
writing exactly that.

## Diagnosis

1. Fork `4e55f28c` (the live install) `_update_memory` builds the payload from `deepcopy(metadata)` or `{}`, then re-adds only `user_id`/`agent_id`/`run_id`/`role` (when the metadata leaves them out), `actor_id` (always from the stored row) and `created_at`. Every other stored key is gone unless the caller sent it.
2. v2.2.1 (#5480, `4d949022`) starts from `deepcopy(existing_memory.payload)` and merges the given metadata over it, so every stored key survives any update.
3. mem0-server's drops are therefore no-ops on v2.2.1: T19b-real and T19c fail, and a PATCH of `{"audience": null}` leaves `audience` on the row.
4. The fork owner chose on 3 Dec 2026 to keep the live rule for every key ("Keep today's behaviour"), over keeping upstream's merge. An earlier commit on this branch restored it for `person` alone; this replaces that special case.

## Rule (`_rebuild_update_payload`)

The stored row after an update is: the given metadata (identity keys stripped, as v2.2.1 does),
plus `user_id`, `agent_id`, `run_id`, `actor_id`, `role` and `expiration_date` from the stored
row when the metadata does not set them, plus `data`, `hash`, `text_lemmatized`, `updated_at`
computed and `created_at` from the stored row. Sync and async.

`expiration_date` is not a label (parent's contract, 3 Dec 2026): it changes only when the call
names it, through the `expiration_date=` parameter (which wins) or a metadata key of that exact
name. `update(expiration_date=X)` with no text and no metadata changes only the date: the text
and every label stay as stored.

| Call | Stored labels afterwards |
|---|---|
| new or same text, no metadata | none (only the carried keys) |
| any text, `metadata={}` | none, same as no metadata (live: `deepcopy({})`) |
| any text, metadata with some labels | exactly those labels, as given (null and `""` included) |
| `expiration_date=` only (no text, no metadata) | all of them, unchanged; only the date changes (`None` clears it) |
| any of the above without the date | the stored `expiration_date` stays |

Differences from the live build, both kept from v2.2.1 on purpose:

- `user_id`/`agent_id`/`run_id`/`actor_id` in the given metadata are ignored (#4490, #6277); live lets the first three re-scope a memory. mem0-server rejects those keys with 422 before it calls `update()`.
- `expiration_date` exists only on v2.2.1; it carries over like the scope ids, so no update loses it by leaving it out. An invalid date raises `ValueError` before anything is written.

Upstream's `tests/test_memory.py::TestPreserveCustomMetadata` pins the merge; its three tests
that assert a left-out key survives are rewritten to assert the fork's rule. The near-duplicate
insert gate is untouched.

## Files

- `mem0/memory/main.py`
- `tests/memory/test_update_person_tag.py`
- `tests/test_memory.py`
- `docs/plans/mem0-person-tag/PLAN.md`
