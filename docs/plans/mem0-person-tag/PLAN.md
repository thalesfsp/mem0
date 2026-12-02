# An update that changes a memory's text drops its `person` tag (fork, on v2.2.1)

The Memory Stack's mem0-server tags a memory with `person` once a reviewer approves that the
text is about that person. Its PATCH drops the tag from the metadata it passes to `update()`
when the text changes, and relies on `update()` writing what it is given.

## Diagnosis

1. Fork `4e55f28c` `_update_memory` rebuilt the payload from the metadata `update()` was given (`deepcopy(metadata)` or `{}`), re-adding only session keys, so a `person` the caller left out was gone.
2. v2.2.1 (#5480, `4d949022`) starts from `deepcopy(existing_memory.payload)` and merges the given metadata over it, so every stored key, `person` included, survives any update.
3. mem0-server's drop is therefore a no-op on v2.2.1: that is why T19b-real and T19c fail (the previous lane's diagnosis holds).
4. The rebuild cannot return for every key: `tests/test_memory.py::TestPreserveCustomMetadata::test_update_with_new_metadata_overrides_existing` pins the merge for the same call shape (text changed, partial metadata, omitted key kept), and `update()` is `_update_memory`'s only caller.
5. So the fork restores the old rule for `person` alone, in `_update_memory` (sync and async).

## Rule (`_keeps_stored_person`)

The stored `person` survives an update only when the call re-supplies `person` (its value is
written as given), or when the call neither changes the text nor restates custom metadata (no
metadata, or only the `{"expiration_date": ...}` that `update()` builds for that argument).

| Call | Stored `person` |
|---|---|
| new text, no metadata | dropped |
| new text, metadata with `person` | the caller's value |
| new text, metadata without `person` | dropped |
| same or no text, metadata without `person` | dropped (old fork rebuilt from it) |
| same text, no metadata; expiration date only | kept |

Every other key keeps v2.2.1's merge. The near-duplicate insert gate is untouched.

## Files

- `mem0/memory/main.py`
- `tests/memory/test_update_person_tag.py`
- `docs/plans/mem0-person-tag/PLAN.md`
