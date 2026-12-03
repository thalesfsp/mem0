"""Fork contract: update() rebuilds a memory's labels from the metadata it is given.

The Memory Stack tags a memory with `person` once a reviewer approves that the text is
about that person, and keeps other labels (`scope`, `audience`) beside it. The fork's live
build (4e55f28c) rebuilds an updated payload from the metadata `update()` is given, so any
label the caller leaves out is gone; only the memory's scope ids, `actor_id`, `role` and
`created_at` carry over. Upstream v2.2.1 merges the given metadata over the stored payload
instead (#5480). These tests pin the fork's rule on v2.2.1 for every label, `person`
included, sync and async, through the public `update()` and `get()` over a dict-backed
vector store (only providers are faked, never the code under test). `expiration_date` (v2.2.1
only) is not a label: it changes only when the call names it.
"""

import asyncio
import hashlib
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
# Every key the fork carries over from the stored row when the given metadata leaves it out.
CARRIED = {
    "user_id": "default",
    "agent_id": "agent-1",
    "run_id": "run-1",
    "actor_id": "reviewer",
    "role": "user",
    "created_at": "2026-10-01T00:00:00+00:00",
}
# Keys update() computes itself on every call.
COMPUTED = {"data", "hash", "text_lemmatized", "updated_at"}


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


def _labels(row):
    """The row's keys other than the carried and computed ones."""
    return {k: v for k, v in row.items() if k not in CARRIED and k not in COMPUTED}


@pytest.fixture
def full_row(env):
    """The tagged row with every carried key set, plus keys that must not be carried."""
    _, store, _ = env
    store.rows[ROW_ID].update(CARRIED)
    store.rows[ROW_ID].update({"attributed_to": "user", "expiration_date": "2999-01-01", "tags": ["a", "b"]})
    return env


# ---- the contract: person ------------------------------------------------------------


def test_text_only_update_drops_person(env):
    _, store, call = env
    call("update", ROW_ID, text=OTHER_TEXT)
    row = _row(store)
    assert row["data"] == OTHER_TEXT
    assert "person" not in row
    # Fork rule: no metadata given means no labels kept; scope, actor and creation time stay.
    assert "scope" not in row and "audience" not in row
    assert (row["user_id"], row["actor_id"]) == ("default", "reviewer")
    assert row["created_at"] == TAGGED_PAYLOAD["created_at"]


def test_text_only_update_drops_person_from_what_get_returns(env):
    _, _, call = env
    call("update", ROW_ID, text=OTHER_TEXT)
    assert call("get", ROW_ID).get("metadata") is None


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


def test_other_custom_keys_follow_the_same_rebuild(env):
    """No key is special: one the caller leaves out (`scope`) is dropped like `person`, and
    one it sends is written as given."""
    _, store, call = env
    call("update", ROW_ID, text=OTHER_TEXT, metadata={"audience": "family", "reviewed": "yes"})
    row = _row(store)
    assert _labels(row) == {"audience": "family", "reviewed": "yes"}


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


def test_same_text_and_no_metadata_drops_person(env):
    """The live fork rebuilds from `metadata or {}` whether or not the text changed."""
    _, store, call = env
    call("update", ROW_ID, text=TAGGED_TEXT)
    row = _row(store)
    assert row["data"] == TAGGED_TEXT
    assert _labels(row) == {}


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
    metadata = {"scope": "health", "audience": "private", "tags": ["a"]}
    call("update", ROW_ID, text=OTHER_TEXT, metadata=metadata)
    assert metadata == {"scope": "health", "audience": "private", "tags": ["a"]}


# ---- the contract: every label -----------------------------------------------------------


@pytest.mark.parametrize("text", [OTHER_TEXT, None], ids=["new-text", "no-text"])
def test_label_left_out_of_metadata_is_dropped(env, text):
    _, store, call = env
    call("update", ROW_ID, text=text, metadata={"scope": "health", "person": "alice"})
    row = _row(store)
    assert "audience" not in row
    assert _labels(row) == {"scope": "health", "person": "alice"}
    assert call("get", ROW_ID)["metadata"] == {"scope": "health", "person": "alice"}


def test_label_given_is_kept_exactly(env):
    _, store, call = env
    given = {"scope": "work", "audience": "family", "person": "carol", "tags": ["x", "y"], "extra": {"k": 1}}
    call("update", ROW_ID, text=OTHER_TEXT, metadata=deepcopy(given))
    row = _row(store)
    assert _labels(row) == given
    assert call("get", ROW_ID)["metadata"] == given


@pytest.mark.parametrize("text", [OTHER_TEXT, TAGGED_TEXT], ids=["new-text", "same-text"])
def test_text_only_update_keeps_only_the_carried_keys(full_row, text):
    """No metadata: the row keeps exactly the scope ids, actor, role, creation time and the
    stored expiration date (not a label), plus the keys update() computes. `attributed_to` is a
    label like any other."""
    _, store, call = full_row
    call("update", ROW_ID, text=text)
    row = _row(store)
    assert set(row) == set(CARRIED) | COMPUTED | {"expiration_date"}
    assert {k: row[k] for k in CARRIED} == CARRIED
    assert row["expiration_date"] == "2999-01-01"
    assert row["data"] == text


@pytest.mark.parametrize(
    "text, metadata",
    [(OTHER_TEXT, None), (OTHER_TEXT, {}), (TAGGED_TEXT, None), (TAGGED_TEXT, {}), (None, {})],
    ids=["new-text-none", "new-text-empty", "same-text-none", "same-text-empty", "no-text-empty"],
)
def test_empty_metadata_behaves_like_no_metadata(full_row, text, metadata):
    """The live fork builds the payload from `deepcopy(metadata) if metadata is not None else {}`:
    `None` and `{}` give the same row, with every label dropped and the carried keys and stored
    expiration date kept. (`None` with no text is not an update: it raises.)"""
    _, store, call = full_row
    call("update", ROW_ID, text=text, metadata=metadata)
    row = _row(store)
    assert set(row) == set(CARRIED) | COMPUTED | {"expiration_date"}
    assert {k: row[k] for k in CARRIED} == CARRIED
    assert row["expiration_date"] == "2999-01-01"
    assert row["data"] == (text or TAGGED_TEXT)


def test_given_role_replaces_the_stored_one(full_row):
    """`role` carries over only when the metadata leaves it out (live fork: `if "role" not in`)."""
    _, store, call = full_row
    call("update", ROW_ID, text=OTHER_TEXT, metadata={"role": "assistant"})
    assert _row(store)["role"] == "assistant"


def test_given_created_at_is_ignored(full_row):
    _, store, call = full_row
    call("update", ROW_ID, text=OTHER_TEXT, metadata={"created_at": "1999-01-01T00:00:00+00:00"})
    assert _row(store)["created_at"] == CARRIED["created_at"]


def test_given_identity_keys_are_ignored(full_row):
    """v2.2.1 strips scope ids and actor_id from update() metadata (#4490); the stored ones stay."""
    _, store, call = full_row
    call("update", ROW_ID, text=OTHER_TEXT, metadata={"user_id": "x", "agent_id": "x", "run_id": "x", "actor_id": "x"})
    row = _row(store)
    assert {k: row[k] for k in CARRIED} == CARRIED
    assert _labels(row) == {"expiration_date": "2999-01-01"}  # not a label: the stored date stays


# ---- inputs built to slip a stored label through --------------------------------------------


@pytest.mark.parametrize("key", ["Person", " person ", "person ", "PERSON"])
def test_lookalike_key_is_not_a_reapproval(env, key):
    """A key that only looks like `person` is a different custom key: the stored tag still
    drops, and the look-alike is stored as the caller wrote it."""
    _, store, call = env
    call("update", ROW_ID, text=OTHER_TEXT, metadata={"scope": "health", key: "alice"})
    row = _row(store)
    assert "person" not in row
    assert row[key] == "alice"


@pytest.mark.parametrize("key", ["Audience", "AUDIENCE", " audience", "audience "])
def test_lookalike_label_key_does_not_keep_the_stored_label(env, key):
    _, store, call = env
    call("update", ROW_ID, metadata={key: "private"})
    row = _row(store)
    assert "audience" not in row
    assert _labels(row) == {key: "private"}


@pytest.mark.parametrize("value", ["", None])
def test_empty_or_null_person_replaces_the_stored_tag(env, value):
    """The caller's own `person` value is written as given (the old fork did the same); the
    stored "alice" never survives the text change."""
    _, store, call = env
    call("update", ROW_ID, text=OTHER_TEXT, metadata={"scope": "health", "person": value})
    assert _row(store)["person"] == value


@pytest.mark.parametrize("value", ["", None])
def test_empty_or_null_label_is_written_as_given(env, value):
    """The live fork deep-copies the given metadata as is: a null or empty label is stored as
    that value, never as the stored "private"."""
    _, store, call = env
    call("update", ROW_ID, metadata={"audience": value})
    assert _labels(_row(store)) == {"audience": value}


def test_deprecated_data_alias_drops_person(env):
    """The alias stores the text it was given (and its hash), and that text change drops `person`."""
    _, store, call = env
    call("update", ROW_ID, data=OTHER_TEXT)
    row = _row(store)
    assert row["data"] == OTHER_TEXT
    assert row["hash"] == hashlib.md5(OTHER_TEXT.encode()).hexdigest()
    assert "person" not in row
    assert call("get", ROW_ID)["memory"] == OTHER_TEXT


def test_whitespace_only_text_change_drops_person(env):
    _, store, call = env
    call("update", ROW_ID, text=TAGGED_TEXT + " ")
    assert "person" not in _row(store)


def test_update_writes_one_payload_and_inserts_nothing(env):
    """No second write could put a label back after it is dropped."""
    _, store, call = env
    call("update", ROW_ID, text=OTHER_TEXT)
    assert store.writes == [("update", ROW_ID)]


# ---- the contract: the expiration date is not a label -------------------------------------
#
# A text-only update keeps a stored expiration date; `update(expiration_date=X)` alone changes
# only the date and leaves text and every label as they were; `update(expiration_date=None)`
# clears only the date; a metadata update that does not mention the date keeps it.

STORED_DATE = "2027-01-01"
NEW_DATE = "2028-01-01"
STORED_LABELS = {"scope": "health", "audience": "private", "person": "alice"}


@pytest.fixture
def dated_row(env):
    """The tagged row (person, scope, audience) with an expiration date."""
    _, store, _ = env
    store.rows[ROW_ID]["expiration_date"] = STORED_DATE
    return env


def _without(row, *keys):
    return {k: v for k, v in row.items() if k not in keys}


@pytest.mark.parametrize("text", [OTHER_TEXT, TAGGED_TEXT], ids=["new-text", "same-text"])
def test_text_only_update_keeps_the_stored_expiration_date(dated_row, text):
    _, store, call = dated_row
    call("update", ROW_ID, text=text)
    row = _row(store)
    assert row["data"] == text
    assert _labels(row) == {"expiration_date": STORED_DATE}
    assert call("get", ROW_ID)["expiration_date"] == STORED_DATE


def test_text_only_update_adds_no_expiration_date_to_a_row_without_one(env):
    _, store, call = env
    call("update", ROW_ID, text=OTHER_TEXT)
    assert "expiration_date" not in _row(store)


def test_expiration_only_update_changes_only_the_date(dated_row):
    _, store, call = dated_row
    before = deepcopy(_row(store))
    call("update", ROW_ID, expiration_date=NEW_DATE)
    row = _row(store)
    assert row["expiration_date"] == NEW_DATE
    assert row["data"] == TAGGED_TEXT
    assert _labels(row) == {**STORED_LABELS, "expiration_date": NEW_DATE}
    # Everything but the date and the keys update() recomputes is byte-for-byte the stored row.
    assert _without(row, "expiration_date", "hash", "updated_at") == _without(
        before, "expiration_date", "hash", "updated_at"
    )
    assert call("get", ROW_ID)["metadata"] == STORED_LABELS


def test_expiration_none_clears_only_the_date(dated_row):
    _, store, call = dated_row
    call("update", ROW_ID, expiration_date=None)
    row = _row(store)
    assert row["expiration_date"] is None
    assert row["data"] == TAGGED_TEXT
    assert _without(_labels(row), "expiration_date") == STORED_LABELS


@pytest.mark.parametrize("text", [OTHER_TEXT, TAGGED_TEXT, None], ids=["new-text", "same-text", "no-text"])
def test_metadata_update_without_the_date_keeps_it(dated_row, text):
    _, store, call = dated_row
    call("update", ROW_ID, text=text, metadata={"scope": "work"})
    assert _labels(_row(store)) == {"scope": "work", "expiration_date": STORED_DATE}


def test_text_and_date_update_drops_the_labels_and_sets_the_date(dated_row):
    """The date is set; the labels follow the text-only rule (no metadata, none kept)."""
    _, store, call = dated_row
    call("update", ROW_ID, text=OTHER_TEXT, expiration_date=NEW_DATE)
    assert _labels(_row(store)) == {"expiration_date": NEW_DATE}


# ---- inputs built to lose or wrongly keep the date ------------------------------------------


@pytest.mark.parametrize("value", [NEW_DATE, None])
def test_date_given_inside_metadata_replaces_the_stored_one(dated_row, value):
    """Metadata that names the date sets it (null clears it), like any key it names."""
    _, store, call = dated_row
    call("update", ROW_ID, metadata={"scope": "health", "expiration_date": value})
    assert _labels(_row(store)) == {"scope": "health", "expiration_date": value}


def test_date_parameter_wins_over_the_metadata_key(dated_row):
    _, store, call = dated_row
    call("update", ROW_ID, metadata={"expiration_date": "2030-01-01"}, expiration_date=NEW_DATE)
    assert _row(store)["expiration_date"] == NEW_DATE


@pytest.mark.parametrize("key", ["Expiration_Date", "expiration_date ", "expirationDate"])
def test_lookalike_date_key_keeps_the_stored_date(dated_row, key):
    _, store, call = dated_row
    call("update", ROW_ID, metadata={key: NEW_DATE})
    assert _labels(_row(store)) == {key: NEW_DATE, "expiration_date": STORED_DATE}


@pytest.mark.parametrize("bad", ["2028-13-45", "tomorrow", "", 20280101])
@pytest.mark.parametrize("text", [None, OTHER_TEXT], ids=["date-only", "with-text"])
def test_invalid_date_writes_nothing(dated_row, bad, text):
    _, store, call = dated_row
    before = deepcopy(_row(store))
    with pytest.raises(ValueError, match="expiration_date"):
        call("update", ROW_ID, text=text, expiration_date=bad)
    assert store.writes == []
    assert _row(store) == before
