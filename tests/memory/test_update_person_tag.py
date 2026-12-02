"""Fork contract: an update that changes a memory's text drops its `person` tag.

The Memory Stack tags a memory with `person` once a reviewer approves that the text is
about that person. The fork before v2.2.1 rebuilt an updated payload from the metadata
`update()` was given, so a tag the caller did not re-supply was gone; upstream v2.2.1 merges
the given metadata over the stored payload instead. These tests pin the old contract for
`person` on v2.2.1, sync and async, through the public `update()` and `get()` over a
dict-backed vector store (only providers are faked, never the code under test).
"""

import asyncio
from copy import deepcopy

import pytest

from mem0.memory.main import AsyncMemory, Memory

ROW_ID = "mem-alice-1"
TAGGED_TEXT = "Alice takes 5 mg amlodipine every morning"
OTHER_TEXT = "Alice's son takes 300 mg lithium"
TAGGED_PAYLOAD = {
    "data": TAGGED_TEXT,
    "hash": "h1",
    "text_lemmatized": TAGGED_TEXT,
    "user_id": "default",
    "actor_id": "reviewer",
    "created_at": "2026-10-01T00:00:00+00:00",
    "updated_at": "2026-10-01T00:00:00+00:00",
    "scope": "health",
    "audience": "private",
    "person": "alice",
}


class _Row:
    def __init__(self, row_id, payload):
        self.id, self.payload, self.score = row_id, payload, 1.0


class _DictStore:
    """Vector store fake: keeps payloads by id and records every write."""

    def __init__(self, rows):
        self.rows = deepcopy(rows)
        self.writes = []

    def get(self, vector_id):
        payload = self.rows.get(vector_id)
        return _Row(vector_id, deepcopy(payload)) if payload is not None else None

    def update(self, vector_id, vector=None, payload=None):
        self.writes.append(("update", vector_id))
        self.rows[vector_id] = deepcopy(payload)

    def insert(self, vectors, ids, payloads):
        self.writes.append(("insert", list(ids)))
        for row_id, payload in zip(ids, payloads):
            self.rows[row_id] = deepcopy(payload)


class _Embedder:
    def embed(self, text, memory_action=None):
        return [0.1, 0.2, 0.3]


@pytest.fixture(params=[Memory, AsyncMemory], ids=["sync", "async"])
def env(request, mocker):
    """A real Memory / AsyncMemory holding one tagged row; `call` runs a method either way."""
    store = _DictStore({ROW_ID: TAGGED_PAYLOAD})
    mocker.patch("mem0.utils.factory.EmbedderFactory.create", return_value=_Embedder())
    mocker.patch("mem0.utils.factory.VectorStoreFactory.create", side_effect=[store, mocker.MagicMock()])
    mocker.patch("mem0.utils.factory.LlmFactory.create", mocker.MagicMock())
    mocker.patch("mem0.memory.main.SQLiteManager", mocker.MagicMock())
    mocker.patch("mem0.memory.main.capture_event")
    mocker.patch("mem0.memory.main.lemmatize_for_bm25", side_effect=lambda text: text)
    mocker.patch("mem0.memory.main.extract_entities", return_value=[])
    mocker.patch("mem0.memory.telemetry.MEM0_TELEMETRY", False)
    memory = request.param()

    def call(method, *args, **kwargs):
        result = getattr(memory, method)(*args, **kwargs)
        return asyncio.run(result) if asyncio.iscoroutine(result) else result

    return memory, store, call


def _row(store):
    return store.rows[ROW_ID]


# ---- the contract ------------------------------------------------------------


def test_text_only_update_drops_person(env):
    _, store, call = env
    call("update", ROW_ID, text=OTHER_TEXT)
    row = _row(store)
    assert row["data"] == OTHER_TEXT
    assert "person" not in row
    # Everything else v2.2.1 carries over stays: other custom keys, scope, creation time.
    assert (row["scope"], row["audience"]) == ("health", "private")
    assert (row["user_id"], row["actor_id"]) == ("default", "reviewer")
    assert row["created_at"] == TAGGED_PAYLOAD["created_at"]


def test_text_only_update_drops_person_from_what_get_returns(env):
    _, _, call = env
    call("update", ROW_ID, text=OTHER_TEXT)
    assert call("get", ROW_ID)["metadata"] == {"scope": "health", "audience": "private"}


@pytest.mark.parametrize("person", ["alice", "carol"])
def test_text_update_with_metadata_naming_a_person_keeps_exactly_that(env, person):
    _, store, call = env
    call("update", ROW_ID, text=OTHER_TEXT, metadata={"scope": "health", "audience": "private", "person": person})
    assert _row(store)["person"] == person
    assert call("get", ROW_ID)["metadata"] == {"scope": "health", "audience": "private", "person": person}


def test_text_update_with_metadata_and_no_person_drops_it(env):
    """The exact call mem0-server's text PATCH makes (tests/test_e14_person_rules.py T19c)."""
    _, store, call = env
    call("update", ROW_ID, text=OTHER_TEXT, metadata={"scope": "health", "audience": "private"})
    row = _row(store)
    assert "person" not in row
    assert row["user_id"] == "default"


def test_other_custom_keys_keep_v2_2_1_merge(env):
    """Only `person` follows the old rebuild: a key the caller leaves out is still carried
    over (upstream's TestPreserveCustomMetadata pins that) and a key it sends is written."""
    _, store, call = env
    call("update", ROW_ID, text=OTHER_TEXT, metadata={"audience": "family", "reviewed": "yes"})
    row = _row(store)
    assert (row["scope"], row["audience"], row["reviewed"]) == ("health", "family", "yes")
    assert "person" not in row


def test_metadata_only_update_without_person_drops_it(env):
    """Old fork: update() rebuilt the payload from the metadata it was given, text unchanged or
    not. mem0-server relies on it to un-tag: a PATCH of {"person": null} passes its merged
    metadata without `person` and the same text."""
    _, store, call = env
    call("update", ROW_ID, metadata={"scope": "health", "audience": "private"})
    row = _row(store)
    assert row["data"] == TAGGED_TEXT
    assert "person" not in row


def test_metadata_only_update_with_person_keeps_it(env):
    _, store, call = env
    call("update", ROW_ID, metadata={"scope": "health", "audience": "private", "person": "alice", "reviewed": "e14"})
    row = _row(store)
    assert (row["person"], row["reviewed"]) == ("alice", "e14")


def test_same_text_with_metadata_without_person_drops_it(env):
    """The old fork's only metadata-only form: the stored text passed back with metadata."""
    _, store, call = env
    call("update", ROW_ID, text=TAGGED_TEXT, metadata={"scope": "health"})
    assert "person" not in _row(store)


def test_same_text_and_no_metadata_keeps_person(env):
    _, store, call = env
    call("update", ROW_ID, text=TAGGED_TEXT)
    assert _row(store)["person"] == "alice"


def test_expiration_only_update_keeps_person(env):
    _, store, call = env
    call("update", ROW_ID, expiration_date="2999-01-01")
    row = _row(store)
    assert (row["person"], row["expiration_date"], row["data"]) == ("alice", "2999-01-01", TAGGED_TEXT)


def test_expiration_with_metadata_without_person_drops_it(env):
    _, store, call = env
    call("update", ROW_ID, metadata={"scope": "health"}, expiration_date="2999-01-01")
    row = _row(store)
    assert "person" not in row
    assert row["expiration_date"] == "2999-01-01"


def test_row_without_person_gets_none_added(env):
    _, store, call = env
    store.rows[ROW_ID].pop("person")
    call("update", ROW_ID, text=OTHER_TEXT, metadata={"scope": "health"})
    assert "person" not in _row(store)


def test_caller_metadata_is_not_mutated(env):
    _, _, call = env
    metadata = {"scope": "health", "audience": "private"}
    call("update", ROW_ID, text=OTHER_TEXT, metadata=metadata)
    assert metadata == {"scope": "health", "audience": "private"}


# ---- inputs built to slip the stored tag through --------------------------------


@pytest.mark.parametrize("key", ["Person", " person ", "person ", "PERSON"])
def test_lookalike_key_is_not_a_reapproval(env, key):
    """A key that only looks like `person` is a different custom key: the stored tag still
    drops, and the look-alike is stored as the caller wrote it."""
    _, store, call = env
    call("update", ROW_ID, text=OTHER_TEXT, metadata={"scope": "health", key: "alice"})
    row = _row(store)
    assert "person" not in row
    assert row[key] == "alice"


@pytest.mark.parametrize("value", ["", None])
def test_empty_or_null_person_replaces_the_stored_tag(env, value):
    """The caller's own `person` value is written as given (the old fork did the same); the
    stored "alice" never survives the text change."""
    _, store, call = env
    call("update", ROW_ID, text=OTHER_TEXT, metadata={"scope": "health", "person": value})
    assert _row(store)["person"] == value


def test_deprecated_data_alias_drops_person(env):
    _, store, call = env
    call("update", ROW_ID, data=OTHER_TEXT)
    assert "person" not in _row(store)


def test_whitespace_only_text_change_drops_person(env):
    _, store, call = env
    call("update", ROW_ID, text=TAGGED_TEXT + " ")
    assert "person" not in _row(store)


def test_update_writes_one_payload_and_inserts_nothing(env):
    """No second write could put the tag back after it is dropped."""
    _, store, call = env
    call("update", ROW_ID, text=OTHER_TEXT)
    assert store.writes == [("update", ROW_ID)]
