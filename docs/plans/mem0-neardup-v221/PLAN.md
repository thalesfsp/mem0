# Near-duplicate rejection on upstream v2.2.1

Replays the fork's one functional change, "reject near-duplicate facts at insert time"
(fork commit `bd4a442d`), onto upstream tag `v2.2.1` (`94c3fe9f`). The fork's lint
reformat commit is not carried.

## Contract kept

- `MemoryConfig.near_duplicate_threshold: Optional[float] = None` (same name, same default).
- `mem0.memory.main.NEAR_DUPLICATE_THRESHOLD = 0.92`, used when the field is unset (`None` or `0`).
- A fact extracted by `add(infer=True)` is skipped when the closest stored memory in the same
  scope (`user_id` / `agent_id` / `run_id`), found with the fact's own embedding, scores
  `>= threshold`. Sync and async.

## Changes beyond the replay

- A fact is also skipped when it repeats a fact kept earlier in the same `add()` batch
  (cosine `>= threshold`), because batch members are not in the store until the batch is
  persisted.
- A fact that differs from the closest stored memory, or from an earlier batch member, only
  in letter case or spacing is skipped whatever the embedder scores it.
- The lookup never runs wider than the exact scope the fact is stored under (parent's
  contract, 3 Dec 2026). Its filters are that scope; when a scope id is `"*"` (Qdrant,
  pgvector, Chroma, Milvus, OpenSearch and OracleDB then match any value, so `user_id="*"`
  would compare against every user) or the filters differ from the stored scope (an id
  dropped, missing, added or different), the gate is skipped for that `add()`, in-batch
  check included, and the facts are inserted as upstream would.
- A hit with no usable score (missing, `None`, NaN, infinite, a string, a bool) counts as
  unscored: only the case-and-spacing rule can make it a duplicate, and nothing raises. A
  dict hit is read by key (`score`, `payload`).

## Not gated, on purpose

- `add(infer=False)`: stores each message verbatim and never searches. The installed
  mem0-server relies on this for reviewed writes.
- Procedural memories (`memory_type="procedural_memory"`): a summary of an agent run, not a fact.
- `update()`: changes an existing memory, inserts nothing.

## Files

- `mem0/configs/base.py`
- `mem0/memory/main.py`
- `tests/memory/test_main.py`
- `docs/plans/mem0-neardup-v221/PLAN.md`
