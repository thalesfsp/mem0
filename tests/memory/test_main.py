import hashlib
import json
import logging
import math
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from mem0.configs.base import MemoryConfig
from mem0.exceptions import LLMError, VectorStoreError
from mem0.memory.main import NEAR_DUPLICATE_THRESHOLD, AsyncMemory, Memory


def _setup_mocks(mocker):
    """Helper to setup common mocks for both sync and async fixtures"""
    mock_embedder = mocker.MagicMock()
    mock_embedder.return_value.embed.return_value = [0.1, 0.2, 0.3]
    mocker.patch("mem0.utils.factory.EmbedderFactory.create", mock_embedder)

    mock_vector_store = mocker.MagicMock()
    mock_vector_store.return_value.search.return_value = []
    mocker.patch(
        "mem0.utils.factory.VectorStoreFactory.create", side_effect=[mock_vector_store.return_value, mocker.MagicMock()]
    )

    mock_llm = mocker.MagicMock()
    mocker.patch("mem0.utils.factory.LlmFactory.create", mock_llm)

    mocker.patch("mem0.memory.storage.SQLiteManager", mocker.MagicMock())

    return mock_llm, mock_vector_store


class TestAddToVectorStoreErrors:
    @pytest.fixture
    def mock_memory(self, mocker):
        """Fixture that returns a Memory instance with mocker-based mocks"""
        mock_llm, _ = _setup_mocks(mocker)

        memory = Memory()
        memory.config = mocker.MagicMock()
        memory.config.custom_instructions = None
        memory.config.custom_update_memory_prompt = None
        memory.custom_instructions = None
        memory.api_version = "v1.1"
        # v3 pipeline needs db.get_last_messages to return a list
        memory.db.get_last_messages = MagicMock(return_value=[])
        memory.db.save_messages = MagicMock()

        return memory

    def test_empty_llm_response_fact_extraction(self, mocker, mock_memory, caplog):
        """Test invalid JSON response from LLM during extraction"""
        # Setup
        mock_memory.llm.generate_response.return_value = "invalid json"
        mocker.patch("mem0.memory.main.capture_event")

        # Execute
        with caplog.at_level(logging.ERROR):
            result = mock_memory._add_to_vector_store(
                messages=[{"role": "user", "content": "test"}], metadata={}, filters={}, infer=True
            )

        # Verify — v3 single-pass pipeline makes 1 LLM call, returns [] on parse error
        assert mock_memory.llm.generate_response.call_count == 1
        assert result == []
        assert any("Error parsing extraction response" in record.message for record in caplog.records), "Expected error message not found in logs"

    def test_empty_llm_response_memory_actions(self, mock_memory, caplog):
        """Test empty response from LLM during memory actions (v3: single-pass, 1 LLM call)"""
        # Setup — v3 pipeline does a single LLM call that returns empty/invalid response
        mock_memory.llm.generate_response.return_value = ""

        # Execute
        with caplog.at_level(logging.WARNING):
            result = mock_memory._add_to_vector_store(
                messages=[{"role": "user", "content": "test"}], metadata={}, filters={}, infer=True
            )

        # Verify — v3 only makes 1 LLM call (no separate merge step)
        assert mock_memory.llm.generate_response.call_count == 1
        assert result == []  # Should return empty list when no memories processed

    def test_llm_extraction_exception_is_reraised(self, mocker, mock_memory):
        """A provider error during fact extraction must propagate, not be swallowed.

        Regression guard for the silent ``return []`` that made it impossible for
        callers to tell "LLM unavailable" (429/5xx/timeout) from "no facts found".
        Without the fix this raises AssertionError because the call returns [].
        """

        class _ProviderError(Exception):
            pass

        mock_memory.llm.generate_response.side_effect = _ProviderError("429 rate limit")
        mocker.patch("mem0.memory.main.capture_event")

        with pytest.raises(LLMError) as exc_info:
            mock_memory._add_to_vector_store(
                messages=[{"role": "user", "content": "test"}], metadata={}, filters={}, infer=True
            )
        # The documented LLMError contract is honoured, and the original
        # provider exception is preserved as the cause for debugging.
        assert isinstance(exc_info.value.__cause__, _ProviderError)


class TestPromptOverridesCustomInstructions:
    @pytest.fixture
    def mock_memory(self, mocker):
        mock_llm, _ = _setup_mocks(mocker)
        mock_llm.return_value.generate_response.return_value = '{"memory": []}'

        memory = Memory()
        memory.custom_instructions = "config-level instructions"
        memory.db.get_last_messages = MagicMock(return_value=[])
        memory.db.save_messages = MagicMock()
        return memory

    def test_prompt_overrides_custom_instructions(self, mock_memory):
        mock_memory._add_to_vector_store(
            messages=[{"role": "user", "content": "hello"}],
            metadata={},
            filters={},
            infer=True,
            prompt="per-call override",
        )

        user_prompt = mock_memory.llm.generate_response.call_args[1]["messages"][1]["content"]
        assert "per-call override" in user_prompt
        assert "config-level instructions" not in user_prompt

    def test_falls_back_to_custom_instructions_when_no_prompt(self, mock_memory):
        mock_memory._add_to_vector_store(
            messages=[{"role": "user", "content": "hello"}],
            metadata={},
            filters={},
            infer=True,
        )

        user_prompt = mock_memory.llm.generate_response.call_args[1]["messages"][1]["content"]
        assert "config-level instructions" in user_prompt


class TestAsyncUpdate:
    @pytest.fixture
    def mock_async_memory(self, mocker):
        """Fixture for AsyncMemory with mocker-based mocks"""
        _setup_mocks(mocker)
        memory = AsyncMemory()
        return memory

    @pytest.mark.asyncio
    async def test_async_update_without_metadata(self, mock_async_memory, mocker):
        """Test async update passes None metadata by default"""
        mock_async_memory.embedding_model = Mock()
        mock_async_memory.embedding_model.embed = Mock(return_value=[0.1, 0.2, 0.3])
        mock_async_memory._update_memory = mocker.AsyncMock()

        result = await mock_async_memory.update("test_id", "Updated memory")

        mock_async_memory._update_memory.assert_called_once_with(
            "test_id", "Updated memory", {"Updated memory": [0.1, 0.2, 0.3]}, None
        )
        assert result["message"] == "Memory updated successfully!"

    @pytest.mark.asyncio
    async def test_async_update_with_metadata(self, mock_async_memory, mocker):
        """Test async update correctly forwards metadata"""
        mock_async_memory.embedding_model = Mock()
        mock_async_memory.embedding_model.embed = Mock(return_value=[0.1, 0.2, 0.3])
        mock_async_memory._update_memory = mocker.AsyncMock()
        metadata = {"category": "sports", "priority": "high"}

        result = await mock_async_memory.update("test_id", "Updated memory", metadata=metadata)

        mock_async_memory._update_memory.assert_called_once_with(
            "test_id", "Updated memory", {"Updated memory": [0.1, 0.2, 0.3]}, metadata
        )
        assert result["message"] == "Memory updated successfully!"

    @pytest.mark.asyncio
    async def test_async_update_with_empty_metadata(self, mock_async_memory, mocker):
        """Test async update with empty metadata dict"""
        mock_async_memory.embedding_model = Mock()
        mock_async_memory.embedding_model.embed = Mock(return_value=[0.1, 0.2, 0.3])
        mock_async_memory._update_memory = mocker.AsyncMock()

        await mock_async_memory.update("test_id", "Updated memory", metadata={})

        mock_async_memory._update_memory.assert_called_once_with(
            "test_id", "Updated memory", {"Updated memory": [0.1, 0.2, 0.3]}, {}
        )

    @pytest.mark.asyncio
    async def test_async_update_data_is_deprecated_alias_for_text(self, mock_async_memory, mocker, caplog):
        mock_async_memory.embedding_model = Mock()
        mock_async_memory.embedding_model.embed = Mock(return_value=[0.1, 0.2, 0.3])
        mock_async_memory._update_memory = mocker.AsyncMock()

        # `data=` still works but emits a deprecation warning
        with caplog.at_level(logging.WARNING):
            await mock_async_memory.update("test_id", data="via data")

        assert any("deprecated" in record.message for record in caplog.records)
        mock_async_memory._update_memory.assert_called_once_with(
            "test_id", "via data", {"via data": [0.1, 0.2, 0.3]}, None
        )

        # `text` takes precedence when both are passed
        mock_async_memory._update_memory.reset_mock()
        await mock_async_memory.update("test_id", text="preferred", data="ignored")
        mock_async_memory._update_memory.assert_called_once_with(
            "test_id", "preferred", {"preferred": [0.1, 0.2, 0.3]}, None
        )

    @pytest.mark.asyncio
    async def test_async_update_can_change_expiration_date_without_changing_text(self, mock_async_memory, mocker):
        mock_async_memory.embedding_model.embed = Mock(return_value=[0.1, 0.2, 0.3])
        mock_async_memory.vector_store.get = Mock(
            return_value=Mock(
                payload={
                    "data": "Existing memory",
                    "user_id": "test_user",
                    "created_at": "2026-01-01T00:00:00+00:00",
                    "expiration_date": "2026-12-31",
                }
            )
        )
        mock_async_memory.vector_store.update = Mock()
        mock_async_memory.db.add_history = Mock()
        mock_async_memory._remove_memory_from_entity_store = mocker.AsyncMock()
        mock_async_memory._link_entities_for_memory = mocker.AsyncMock()

        result = await mock_async_memory.update("test_id", expiration_date="2999-01-01")

        assert result["message"] == "Memory updated successfully!"
        payload = mock_async_memory.vector_store.update.call_args.kwargs["payload"]
        assert payload["data"] == "Existing memory"
        assert payload["expiration_date"] == "2999-01-01"
        mock_async_memory._remove_memory_from_entity_store.assert_not_called()
        mock_async_memory._link_entities_for_memory.assert_not_called()


@pytest.mark.asyncio
class TestAsyncAddToVectorStoreErrors:
    @pytest.fixture
    def mock_async_memory(self, mocker):
        """Fixture for AsyncMemory with mocker-based mocks"""
        mock_llm, _ = _setup_mocks(mocker)

        memory = AsyncMemory()
        memory.config = mocker.MagicMock()
        memory.config.custom_instructions = None
        memory.config.custom_update_memory_prompt = None
        memory.custom_instructions = None
        memory.api_version = "v1.1"
        # v3 pipeline needs db.get_last_messages to return a list
        memory.db.get_last_messages = MagicMock(return_value=[])
        memory.db.save_messages = MagicMock()

        return memory

    @pytest.mark.asyncio
    async def test_async_empty_llm_response_fact_extraction(self, mock_async_memory, caplog, mocker):
        """Test invalid JSON response from LLM during extraction (async)"""
        mocker.patch("mem0.utils.factory.EmbedderFactory.create", return_value=MagicMock())
        mock_async_memory.llm.generate_response.return_value = "invalid json"
        mocker.patch("mem0.memory.main.capture_event")

        with caplog.at_level(logging.ERROR):
            result = await mock_async_memory._add_to_vector_store(
                messages=[{"role": "user", "content": "test"}], metadata={}, effective_filters={}, infer=True
            )
        assert mock_async_memory.llm.generate_response.call_count == 1
        assert result == []
        assert any("Error parsing extraction response" in record.message for record in caplog.records), "Expected error message not found in logs"

    @pytest.mark.asyncio
    async def test_async_empty_llm_response_memory_actions(self, mock_async_memory, caplog, mocker):
        """Test empty response in AsyncMemory._add_to_vector_store (v3: single-pass, 1 LLM call)"""
        mocker.patch("mem0.utils.factory.EmbedderFactory.create", return_value=MagicMock())
        mock_async_memory.llm.generate_response.return_value = ""
        mock_capture_event = mocker.MagicMock()
        mocker.patch("mem0.memory.main.capture_event", mock_capture_event)

        with caplog.at_level(logging.WARNING):
            result = await mock_async_memory._add_to_vector_store(
                messages=[{"role": "user", "content": "test"}], metadata={}, effective_filters={}, infer=True
            )

        assert result == []
        assert mock_async_memory.llm.generate_response.call_count == 1

    @pytest.mark.asyncio
    async def test_async_llm_extraction_exception_is_reraised(self, mock_async_memory, mocker):
        """Async counterpart of the sync re-raise guard.

        A provider error during fact extraction must propagate as ``LLMError``
        (with the original exception preserved as the cause), not be swallowed
        into ``return []``. Without the fix a future revert of the async
        ``raise`` back to ``return []`` would pass the suite silently.
        """
        mocker.patch("mem0.utils.factory.EmbedderFactory.create", return_value=MagicMock())

        class _ProviderError(Exception):
            pass

        mock_async_memory.llm.generate_response.side_effect = _ProviderError("429 rate limit")
        mocker.patch("mem0.memory.main.capture_event")

        with pytest.raises(LLMError) as exc_info:
            await mock_async_memory._add_to_vector_store(
                messages=[{"role": "user", "content": "test"}], metadata={}, effective_filters={}, infer=True
            )
        assert isinstance(exc_info.value.__cause__, _ProviderError)


def _distinct_embeddings(texts, dim=None):
    """One unit vector per text, pairwise orthogonal: distinct facts must not embed to the
    same vector, or the near-duplicate gate rightly collapses them into one."""
    dim = dim or len(texts)
    return [[1.0 if j == i else 0.0 for j in range(dim)] for i in range(len(texts))]


def _build_memory_instance(mocker, memory_cls):
    _setup_mocks(mocker)
    mocker.patch("mem0.memory.main.SQLiteManager", mocker.MagicMock())
    mocker.patch("mem0.memory.main.MEM0_TELEMETRY", False)
    memory = memory_cls()
    memory.config = mocker.MagicMock()
    memory.config.custom_instructions = None
    memory.config.custom_update_memory_prompt = None
    memory.api_version = "v1.1"
    memory.vector_store = mocker.MagicMock()
    memory.db = mocker.MagicMock()
    return memory


def _assert_utc_timestamp(timestamp: str):
    parsed = datetime.fromisoformat(timestamp)
    assert parsed.tzinfo == timezone.utc
    assert parsed.utcoffset().total_seconds() == 0


def test_create_memory_uses_utc_timestamps(mocker):
    memory = _build_memory_instance(mocker, Memory)
    memory._create_memory("new memory", {"new memory": [0.1, 0.2, 0.3]}, metadata={})
    payload = memory.vector_store.insert.call_args.kwargs["payloads"][0]
    _assert_utc_timestamp(payload["created_at"])


def test_create_memory_sets_updated_at(mocker):
    memory = _build_memory_instance(mocker, Memory)
    memory._create_memory("new memory", {"new memory": [0.1, 0.2, 0.3]}, metadata={})
    payload = memory.vector_store.insert.call_args.kwargs["payloads"][0]
    assert "updated_at" in payload
    assert payload["updated_at"] == payload["created_at"]
    _assert_utc_timestamp(payload["updated_at"])

    # History should also receive updated_at
    history_kwargs = memory.db.add_history.call_args
    assert history_kwargs.kwargs["updated_at"] == payload["updated_at"]


def test_create_memory_preserves_existing_created_at(mocker):
    memory = _build_memory_instance(mocker, Memory)
    custom_ts = "2023-05-06T09:19:20+00:00"
    memory._create_memory("new memory", {"new memory": [0.1, 0.2, 0.3]}, metadata={"created_at": custom_ts})
    payload = memory.vector_store.insert.call_args.kwargs["payloads"][0]
    assert payload["created_at"] == custom_ts
    assert payload["updated_at"] == custom_ts


def test_update_memory_uses_utc_timestamps(mocker):
    memory = _build_memory_instance(mocker, Memory)
    memory.vector_store.get.return_value = MagicMock(
        payload={"data": "old memory", "created_at": "2026-03-17T17:00:00-07:00"}
    )
    memory._update_memory("memory-id", "new memory", {"new memory": [0.1, 0.2, 0.3]}, metadata={})
    payload = memory.vector_store.update.call_args.kwargs["payload"]
    assert payload["created_at"] == "2026-03-17T17:00:00-07:00"
    assert payload["updated_at"] is not None


@pytest.mark.asyncio
async def test_async_create_memory_uses_utc_timestamps(mocker):
    memory = _build_memory_instance(mocker, AsyncMemory)
    await memory._create_memory("new memory", {"new memory": [0.1, 0.2, 0.3]}, metadata={})
    payload = memory.vector_store.insert.call_args.kwargs["payloads"][0]
    _assert_utc_timestamp(payload["created_at"])


@pytest.mark.asyncio
async def test_async_create_memory_sets_updated_at(mocker):
    memory = _build_memory_instance(mocker, AsyncMemory)
    await memory._create_memory("new memory", {"new memory": [0.1, 0.2, 0.3]}, metadata={})
    payload = memory.vector_store.insert.call_args.kwargs["payloads"][0]
    assert "updated_at" in payload
    assert payload["updated_at"] == payload["created_at"]
    _assert_utc_timestamp(payload["updated_at"])

    # History should also receive updated_at
    history_kwargs = memory.db.add_history.call_args
    assert history_kwargs.kwargs["updated_at"] == payload["updated_at"]


@pytest.mark.asyncio
async def test_async_create_memory_preserves_existing_created_at(mocker):
    memory = _build_memory_instance(mocker, AsyncMemory)
    custom_ts = "2023-05-06T09:19:20+00:00"
    await memory._create_memory("new memory", {"new memory": [0.1, 0.2, 0.3]}, metadata={"created_at": custom_ts})
    payload = memory.vector_store.insert.call_args.kwargs["payloads"][0]
    assert payload["created_at"] == custom_ts
    assert payload["updated_at"] == custom_ts


@pytest.mark.asyncio
async def test_async_update_memory_uses_utc_timestamps(mocker):
    memory = _build_memory_instance(mocker, AsyncMemory)
    memory.vector_store.get.return_value = MagicMock(
        payload={"data": "old memory", "created_at": "2026-03-17T17:00:00-07:00"}
    )
    await memory._update_memory("memory-id", "new memory", {"new memory": [0.1, 0.2, 0.3]}, metadata={})
    payload = memory.vector_store.update.call_args.kwargs["payload"]
    assert payload["created_at"] == "2026-03-17T17:00:00-07:00"
    assert payload["updated_at"] is not None


_ATTACKER_UPDATE_METADATA = {
    "user_id": "attacker_tenant",
    "agent_id": "attacker_agent",
    "run_id": "attacker_run",
    "actor_id": "attacker_actor",
    "category": "sports",
}

# Omits agent_id on purpose, so one payload covers both overwriting and injecting an identity field.
_EXISTING_UPDATE_PAYLOAD = {
    "data": "old memory",
    "user_id": "tenant_a",
    "run_id": "run_a",
    "actor_id": "actor_a",
}


def test_update_memory_metadata_cannot_change_identity_fields(mocker, caplog):
    """Regression (issues #4490, #6277): update() metadata must not overwrite or inject identity fields."""
    memory = _build_memory_instance(mocker, Memory)
    memory.vector_store.get.return_value = MagicMock(payload=dict(_EXISTING_UPDATE_PAYLOAD))

    with caplog.at_level(logging.WARNING, logger="mem0.memory.main"):
        memory._update_memory("memory-id", "new memory", {}, metadata=dict(_ATTACKER_UPDATE_METADATA))

    payload = memory.vector_store.update.call_args.kwargs["payload"]
    assert payload["user_id"] == "tenant_a"
    assert payload["run_id"] == "run_a"
    assert "agent_id" not in payload
    assert payload["actor_id"] == "actor_a"
    assert payload["category"] == "sports"
    assert payload["data"] == "new memory"
    assert "ignoring metadata['user_id']" in caplog.text


_ATTACKER_ADD_METADATA = {
    "agent_id": "victim-agent",
    "run_id": "victim-run",
    "actor_id": "victim-actor",
    "category": "sports",
}


def _captured_add_metadata(memory, mocker, **add_kwargs):
    """Run add() with the pipeline stubbed and return the metadata template it produced."""
    captured = {}

    def _capture(messages, metadata, filters, infer, **kwargs):
        captured.update(metadata)
        return []

    mocker.patch.object(memory, "_add_to_vector_store", side_effect=_capture)
    memory.add("I like coffee", infer=False, **add_kwargs)
    return captured


def test_add_metadata_cannot_set_identity_fields(mocker, caplog):
    """Regression (issue #6655): add() metadata must not inject identity scope.

    The caller scopes by user_id only, so the agent_id/run_id re-pins in
    _build_filters_and_metadata never fire and cannot defend the payload.
    """
    memory = _build_memory_instance(mocker, Memory)

    with caplog.at_level(logging.WARNING, logger="mem0.memory.main"):
        metadata = _captured_add_metadata(
            memory, mocker, user_id="attacker", metadata=dict(_ATTACKER_ADD_METADATA)
        )

    assert metadata["user_id"] == "attacker"
    for key in ("agent_id", "run_id", "actor_id"):
        assert key not in metadata, f"{key} was injected through add() metadata"
    # Non-identity metadata is untouched.
    assert metadata["category"] == "sports"
    assert "ignoring metadata['agent_id']" in caplog.text


@pytest.mark.asyncio
async def test_async_add_metadata_cannot_set_identity_fields(mocker):
    """Async counterpart of test_add_metadata_cannot_set_identity_fields."""
    memory = _build_memory_instance(mocker, AsyncMemory)
    captured = {}

    async def _capture(messages, metadata, filters, infer, **kwargs):
        captured.update(metadata)
        return []

    mocker.patch.object(memory, "_add_to_vector_store", side_effect=_capture)
    await memory.add(
        "I like coffee",
        user_id="attacker",
        metadata=dict(_ATTACKER_ADD_METADATA),
        infer=False,
    )

    assert captured["user_id"] == "attacker"
    for key in ("agent_id", "run_id", "actor_id"):
        assert key not in captured, f"{key} was injected through async add() metadata"
    assert captured["category"] == "sports"


def test_add_entity_params_still_set_scope(mocker):
    """The documented top-level params remain the only way to set scope."""
    memory = _build_memory_instance(mocker, Memory)

    metadata = _captured_add_metadata(
        memory, mocker, user_id="u1", agent_id="a1", run_id="r1", metadata={"category": "sports"}
    )

    assert metadata["user_id"] == "u1"
    assert metadata["agent_id"] == "a1"
    assert metadata["run_id"] == "r1"
    assert metadata["category"] == "sports"


def test_add_without_metadata_is_unaffected(mocker):
    """No metadata argument means no stripping and no behaviour change."""
    memory = _build_memory_instance(mocker, Memory)

    metadata = _captured_add_metadata(memory, mocker, user_id="u1")

    assert metadata == {"user_id": "u1"}


@pytest.mark.asyncio
async def test_async_update_memory_metadata_cannot_change_identity_fields(mocker):
    """Async counterpart of test_update_memory_metadata_cannot_change_identity_fields."""
    memory = _build_memory_instance(mocker, AsyncMemory)
    memory.vector_store.get.return_value = MagicMock(payload=dict(_EXISTING_UPDATE_PAYLOAD))

    await memory._update_memory("memory-id", "new memory", {}, metadata=dict(_ATTACKER_UPDATE_METADATA))

    payload = memory.vector_store.update.call_args.kwargs["payload"]
    assert payload["user_id"] == "tenant_a"
    assert payload["run_id"] == "run_a"
    assert "agent_id" not in payload
    assert payload["actor_id"] == "actor_a"
    assert payload["category"] == "sports"
    assert payload["data"] == "new memory"


def test_create_then_search_and_get_all_return_same_timestamps(mocker):
    """Reproduces issue #3720: created_at must be identical in search() and get_all()."""
    memory = _build_memory_instance(mocker, Memory)

    # Step 1: Create a memory — capture the payload stored in the vector store
    memory._create_memory("Likes pizza", {"Likes pizza": [0.1, 0.2, 0.3]}, metadata={"user_id": "alice"})
    stored_payload = memory.vector_store.insert.call_args.kwargs["payloads"][0]
    stored_id = memory.vector_store.insert.call_args.kwargs["ids"][0]

    # Verify both timestamps were stored
    assert stored_payload["created_at"] is not None
    assert stored_payload["updated_at"] is not None
    assert stored_payload["updated_at"] == stored_payload["created_at"]

    # Step 2: Simulate the vector store returning this memory for both search and get_all
    mem_result = MagicMock()
    mem_result.id = stored_id
    mem_result.payload = stored_payload
    mem_result.score = 0.95

    memory.vector_store.search.return_value = [mem_result]
    memory.vector_store.list.return_value = [[mem_result]]

    # Step 3: Call search and get_all, compare timestamps
    search_results = memory._search_vector_store("pizza", filters={"user_id": "alice"}, limit=10)
    get_all_results = memory._get_all_from_vector_store(filters={"user_id": "alice"}, limit=100)

    search_item = search_results[0]
    get_all_item = get_all_results[0]

    # The core assertion from issue #3720: created_at must be the same
    assert search_item["created_at"] == get_all_item["created_at"], (
        f"created_at mismatch: search={search_item['created_at']}, get_all={get_all_item['created_at']}"
    )
    assert search_item["updated_at"] == get_all_item["updated_at"], (
        f"updated_at mismatch: search={search_item['updated_at']}, get_all={get_all_item['updated_at']}"
    )

    # Neither should be None
    assert search_item["created_at"] is not None
    assert search_item["updated_at"] is not None
    assert get_all_item["created_at"] is not None
    assert get_all_item["updated_at"] is not None


def test_update_preserves_created_at_and_updates_updated_at(mocker):
    """After an update, created_at must stay the same and updated_at must change."""
    memory = _build_memory_instance(mocker, Memory)

    # Create a memory
    memory._create_memory("Likes pizza", {"Likes pizza": [0.1, 0.2, 0.3]}, metadata={"user_id": "alice"})
    created_payload = memory.vector_store.insert.call_args.kwargs["payloads"][0]
    created_id = memory.vector_store.insert.call_args.kwargs["ids"][0]
    original_created_at = created_payload["created_at"]

    # Update the memory — simulate existing memory in vector store
    memory.vector_store.get.return_value = MagicMock(
        id=created_id,
        payload=created_payload,
    )
    memory._update_memory(created_id, "Loves pizza", {"Loves pizza": [0.2, 0.3, 0.4]}, metadata={})
    updated_payload = memory.vector_store.update.call_args.kwargs["payload"]

    # created_at must be preserved
    assert updated_payload["created_at"] == original_created_at
    # updated_at must be set and different from creation time (or at least present)
    assert updated_payload["updated_at"] is not None
    _assert_utc_timestamp(updated_payload["updated_at"])


def test_search_and_get_all_consistent_after_update(mocker):
    """After update, search and get_all must still return the same timestamps."""
    memory = _build_memory_instance(mocker, Memory)

    # Simulate a memory that was created then updated
    updated_payload = {
        "data": "Loves pizza",
        "hash": "abc123",
        "user_id": "alice",
        "created_at": "2023-05-06T09:19:20+00:00",
        "updated_at": "2026-03-23T10:00:00+00:00",
    }

    mem_result = MagicMock()
    mem_result.id = "mem-1"
    mem_result.payload = updated_payload
    mem_result.score = 0.9

    memory.vector_store.search.return_value = [mem_result]
    memory.vector_store.list.return_value = [[mem_result]]

    search_results = memory._search_vector_store("pizza", filters={"user_id": "alice"}, limit=10)
    get_all_results = memory._get_all_from_vector_store(filters={"user_id": "alice"}, limit=100)

    assert search_results[0]["created_at"] == get_all_results[0]["created_at"]
    assert search_results[0]["updated_at"] == get_all_results[0]["updated_at"]
    # created_at should be the original, not the updated time
    assert search_results[0]["created_at"] == "2023-05-06T09:19:20+00:00"
    assert search_results[0]["updated_at"] == "2026-03-23T10:00:00+00:00"


class TestMetadataNotMutated:
    """Tests that metadata dicts passed to memory methods are not mutated in-place (issue #2648)."""

    def test_create_memory_does_not_mutate_metadata(self, mocker):
        memory = _build_memory_instance(mocker, Memory)
        original_metadata = {"user_id": "test_user", "category": "sports"}
        metadata_copy = original_metadata.copy()

        memory._create_memory("test data", {"test data": [0.1, 0.2, 0.3]}, metadata=original_metadata)

        assert original_metadata == metadata_copy, (
            f"_create_memory mutated the caller's metadata dict: {original_metadata} != {metadata_copy}"
        )

    def test_create_memory_stores_correct_payload(self, mocker):
        memory = _build_memory_instance(mocker, Memory)
        metadata = {"user_id": "test_user", "category": "sports"}

        memory._create_memory("test data", {"test data": [0.1, 0.2, 0.3]}, metadata=metadata)

        payload = memory.vector_store.insert.call_args.kwargs["payloads"][0]
        assert payload["data"] == "test data"
        assert payload["user_id"] == "test_user"
        assert payload["category"] == "sports"
        assert "hash" in payload
        assert "created_at" in payload

    def test_create_memory_with_none_metadata(self, mocker):
        memory = _build_memory_instance(mocker, Memory)

        memory._create_memory("test data", {"test data": [0.1, 0.2, 0.3]}, metadata=None)

        payload = memory.vector_store.insert.call_args.kwargs["payloads"][0]
        assert payload["data"] == "test data"
        assert "hash" in payload

    def test_create_memory_shared_metadata_across_calls(self, mocker):
        """Verify that sharing a metadata dict between multiple _create_memory calls is safe."""
        memory = _build_memory_instance(mocker, Memory)
        shared_metadata = {"user_id": "test_user"}

        memory._create_memory("first memory", {"first memory": [0.1, 0.2, 0.3]}, metadata=shared_metadata)
        memory._create_memory("second memory", {"second memory": [0.4, 0.5, 0.6]}, metadata=shared_metadata)

        assert shared_metadata == {"user_id": "test_user"}, "shared metadata was mutated across calls"

        # Verify each call got the correct data
        first_payload = memory.vector_store.insert.call_args_list[0].kwargs["payloads"][0]
        second_payload = memory.vector_store.insert.call_args_list[1].kwargs["payloads"][0]
        assert first_payload["data"] == "first memory"
        assert second_payload["data"] == "second memory"

    def test_create_memory_preserves_role_and_actor_id_in_history(self, mocker):
        """Verify that role and actor_id from metadata flow through to add_history after deepcopy."""
        memory = _build_memory_instance(mocker, Memory)
        metadata = {"user_id": "test_user", "role": "assistant", "actor_id": "bot-1"}

        memory._create_memory("test data", {"test data": [0.1, 0.2, 0.3]}, metadata=metadata)

        # Verify the payload stored in vector store has all fields
        payload = memory.vector_store.insert.call_args.kwargs["payloads"][0]
        assert payload["role"] == "assistant"
        assert payload["actor_id"] == "bot-1"
        assert payload["user_id"] == "test_user"
        assert payload["data"] == "test data"

        # Verify add_history received the correct role and actor_id
        history_call = memory.db.add_history.call_args
        assert history_call.kwargs["role"] == "assistant"
        assert history_call.kwargs["actor_id"] == "bot-1"

        # And the original metadata is still untouched
        assert metadata == {"user_id": "test_user", "role": "assistant", "actor_id": "bot-1"}

    def test_create_memory_with_nested_metadata_not_mutated(self, mocker):
        """Verify deepcopy protects nested structures in metadata."""
        memory = _build_memory_instance(mocker, Memory)
        metadata = {"user_id": "test_user", "tags": ["important", "urgent"], "config": {"key": "val"}}
        import copy
        metadata_snapshot = copy.deepcopy(metadata)

        memory._create_memory("test data", {"test data": [0.1, 0.2, 0.3]}, metadata=metadata)

        assert metadata == metadata_snapshot, "Nested metadata structures were mutated"

    def test_update_memory_does_not_mutate_metadata(self, mocker):
        memory = _build_memory_instance(mocker, Memory)
        memory.vector_store.get.return_value = MagicMock(
            payload={"data": "old data", "user_id": "test_user", "created_at": "2026-01-01T00:00:00+00:00"}
        )
        original_metadata = {"category": "updated"}
        metadata_copy = original_metadata.copy()

        memory._update_memory("mem-id", "new data", {"new data": [0.1, 0.2, 0.3]}, metadata=original_metadata)

        assert original_metadata == metadata_copy, (
            f"_update_memory mutated the caller's metadata dict: {original_metadata} != {metadata_copy}"
        )

    def test_add_to_vector_store_no_infer_does_not_mutate_metadata(self, mocker):
        """Verify _add_to_vector_store with infer=False doesn't leak metadata between messages."""
        memory = _build_memory_instance(mocker, Memory)
        memory.embedding_model.embed.return_value = [0.1, 0.2, 0.3]

        original_metadata = {"user_id": "test_user"}
        metadata_copy = original_metadata.copy()

        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there", "name": "bot-1"},
        ]

        result = memory._add_to_vector_store(messages, original_metadata, filters={}, infer=False)

        # Metadata should not be mutated
        assert original_metadata == metadata_copy, (
            f"_add_to_vector_store mutated the caller's metadata: {original_metadata}"
        )

        # Should have created 2 memories
        assert len(result) == 2
        assert result[0]["role"] == "user"
        assert result[1]["role"] == "assistant"
        assert result[1]["actor_id"] == "bot-1"

        # Verify each insert got distinct payloads with correct roles
        insert_calls = memory.vector_store.insert.call_args_list
        first_payload = insert_calls[0].kwargs["payloads"][0]
        second_payload = insert_calls[1].kwargs["payloads"][0]
        assert first_payload["role"] == "user"
        assert "actor_id" not in first_payload  # user message has no name
        assert second_payload["role"] == "assistant"
        assert second_payload["actor_id"] == "bot-1"

    @pytest.mark.asyncio
    async def test_async_create_memory_does_not_mutate_metadata(self, mocker):
        memory = _build_memory_instance(mocker, AsyncMemory)
        original_metadata = {"user_id": "test_user", "category": "sports"}
        metadata_copy = original_metadata.copy()

        await memory._create_memory("test data", {"test data": [0.1, 0.2, 0.3]}, metadata=original_metadata)

        assert original_metadata == metadata_copy, (
            f"async _create_memory mutated the caller's metadata dict: {original_metadata} != {metadata_copy}"
        )

    @pytest.mark.asyncio
    async def test_async_create_memory_shared_metadata_across_calls(self, mocker):
        memory = _build_memory_instance(mocker, AsyncMemory)
        shared_metadata = {"user_id": "test_user"}

        await memory._create_memory("first memory", {"first memory": [0.1, 0.2, 0.3]}, metadata=shared_metadata)
        await memory._create_memory("second memory", {"second memory": [0.4, 0.5, 0.6]}, metadata=shared_metadata)

        assert shared_metadata == {"user_id": "test_user"}, "shared metadata was mutated across async calls"

    @pytest.mark.asyncio
    async def test_async_add_to_vector_store_no_infer_does_not_mutate_metadata(self, mocker):
        """Verify async _add_to_vector_store with infer=False doesn't leak metadata between messages."""
        memory = _build_memory_instance(mocker, AsyncMemory)
        memory.embedding_model.embed.return_value = [0.1, 0.2, 0.3]

        original_metadata = {"user_id": "test_user"}
        metadata_copy = original_metadata.copy()

        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there", "name": "bot-1"},
        ]

        result = await memory._add_to_vector_store(messages, original_metadata, effective_filters={}, infer=False)

        assert original_metadata == metadata_copy, (
            f"async _add_to_vector_store mutated the caller's metadata: {original_metadata}"
        )
        assert len(result) == 2
        assert result[0]["role"] == "user"
        assert result[1]["role"] == "assistant"

    @pytest.mark.asyncio
    async def test_async_update_memory_does_not_mutate_metadata(self, mocker):
        memory = _build_memory_instance(mocker, AsyncMemory)
        memory.vector_store.get.return_value = MagicMock(
            payload={"data": "old data", "user_id": "test_user", "created_at": "2026-01-01T00:00:00+00:00"}
        )
        original_metadata = {"category": "updated"}
        metadata_copy = original_metadata.copy()

        await memory._update_memory("mem-id", "new data", {"new data": [0.1, 0.2, 0.3]}, metadata=original_metadata)

        assert original_metadata == metadata_copy, (
            f"async _update_memory mutated the caller's metadata dict: {original_metadata} != {metadata_copy}"
        )


def _make_match(score, linked_memory_ids):
    return SimpleNamespace(score=score, payload={"linked_memory_ids": linked_memory_ids})


class TestEntityBoostParallelism:
    """Tests for parallelized entity boost searches (#5214)."""

    @pytest.fixture
    def mock_memory(self, mocker):
        _setup_mocks(mocker)
        return Memory()

    @pytest.fixture
    def mock_async_memory(self, mocker):
        _setup_mocks(mocker)
        return AsyncMemory()

    def test_sync_boosts_preserve_scoring(self, mock_memory):
        from mem0.utils.scoring import ENTITY_BOOST_WEIGHT

        mock_memory.embedding_model = Mock()
        mock_memory.embedding_model.embed_batch = Mock(return_value=[[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]])

        results_by_query = {
            "alice": [_make_match(0.9, ["mem-1"])],
            "bob": [_make_match(0.6, ["mem-1", "mem-2"])],
        }

        def fake_search(query, vectors, top_k, filters):
            return results_by_query[query]

        mock_memory._entity_store = Mock()
        mock_memory._entity_store.search = Mock(side_effect=fake_search)

        boosts = mock_memory._compute_entity_boosts(
            [("person", "alice"), ("person", "bob")],
            {"user_id": "u1"},
        )

        boost_alice = 0.9 * ENTITY_BOOST_WEIGHT * (1.0 / (1.0 + 0.001 * (0**2)))
        boost_bob = 0.6 * ENTITY_BOOST_WEIGHT * (1.0 / (1.0 + 0.001 * (1**2)))
        assert boosts["mem-1"] == pytest.approx(max(boost_alice, boost_bob))
        assert boosts["mem-2"] == pytest.approx(boost_bob)

    def test_sync_embed_batch_called_once(self, mock_memory):
        mock_memory.embedding_model = Mock()
        mock_memory.embedding_model.embed_batch = Mock(return_value=[[0.1], [0.1], [0.1]])
        mock_memory._entity_store = Mock()
        mock_memory._entity_store.search = Mock(return_value=[_make_match(0.7, ["mem-1"])])

        mock_memory._compute_entity_boosts(
            [("person", "alice"), ("person", "bob"), ("person", "carol")],
            {"user_id": "u1"},
        )

        mock_memory.embedding_model.embed_batch.assert_called_once_with(["alice", "bob", "carol"], "search")

    @pytest.mark.asyncio
    async def test_async_boosts_preserve_scoring(self, mock_async_memory):
        from mem0.utils.scoring import ENTITY_BOOST_WEIGHT

        mock_async_memory.embedding_model = Mock()
        mock_async_memory.embedding_model.embed_batch = Mock(return_value=[[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]])

        results_by_query = {
            "alice": [_make_match(0.9, ["mem-1"])],
            "bob": [_make_match(0.6, ["mem-1", "mem-2"])],
        }

        def fake_search(query, vectors, top_k, filters):
            return results_by_query[query]

        mock_async_memory._entity_store = Mock()
        mock_async_memory._entity_store.search = Mock(side_effect=fake_search)

        boosts = await mock_async_memory._compute_entity_boosts_async(
            [("person", "alice"), ("person", "bob")],
            {"user_id": "u1"},
        )

        boost_alice = 0.9 * ENTITY_BOOST_WEIGHT * (1.0 / (1.0 + 0.001 * (0**2)))
        boost_bob = 0.6 * ENTITY_BOOST_WEIGHT * (1.0 / (1.0 + 0.001 * (1**2)))
        assert boosts["mem-1"] == pytest.approx(max(boost_alice, boost_bob))
        assert boosts["mem-2"] == pytest.approx(boost_bob)

    @pytest.mark.asyncio
    async def test_async_embed_batch_called_once(self, mock_async_memory):
        mock_async_memory.embedding_model = Mock()
        mock_async_memory.embedding_model.embed_batch = Mock(return_value=[[0.1], [0.1], [0.1]])
        mock_async_memory._entity_store = Mock()
        mock_async_memory._entity_store.search = Mock(return_value=[_make_match(0.7, ["mem-1"])])

        await mock_async_memory._compute_entity_boosts_async(
            [("person", "alice"), ("person", "bob"), ("person", "carol")],
            {"user_id": "u1"},
        )

        mock_async_memory.embedding_model.embed_batch.assert_called_once_with(["alice", "bob", "carol"], "search")

    def test_sync_one_entity_failure_does_not_abort_others(self, mock_memory, caplog):
        mock_memory.embedding_model = Mock()
        mock_memory.embedding_model.embed_batch = Mock(return_value=[[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]])

        def fake_search(query, vectors, top_k, filters):
            if query == "boom":
                raise RuntimeError("provider timeout")
            return [_make_match(0.8, ["mem-9"])]

        mock_memory._entity_store = Mock()
        mock_memory._entity_store.search = Mock(side_effect=fake_search)

        with caplog.at_level(logging.WARNING):
            boosts = mock_memory._compute_entity_boosts(
                [("person", "boom"), ("person", "ok")],
                {"user_id": "u1"},
            )

        assert "mem-9" in boosts
        assert any("Entity boost search failed" in r.message for r in caplog.records)

    @pytest.mark.asyncio
    async def test_async_one_entity_failure_does_not_abort_others(self, mock_async_memory, caplog):
        mock_async_memory.embedding_model = Mock()
        mock_async_memory.embedding_model.embed_batch = Mock(return_value=[[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]])

        def fake_search(query, vectors, top_k, filters):
            if query == "boom":
                raise RuntimeError("provider timeout")
            return [_make_match(0.8, ["mem-9"])]

        mock_async_memory._entity_store = Mock()
        mock_async_memory._entity_store.search = Mock(side_effect=fake_search)

        with caplog.at_level(logging.WARNING):
            boosts = await mock_async_memory._compute_entity_boosts_async(
                [("person", "boom"), ("person", "ok")],
                {"user_id": "u1"},
            )

        assert "mem-9" in boosts
        assert any("Entity boost search failed" in r.message for r in caplog.records)

    def test_sync_searches_run_concurrently(self, mock_memory):
        mock_memory.embedding_model = Mock()
        mock_memory.embedding_model.embed_batch = Mock(return_value=[[0.1]] * 4)

        concurrent_count = {"current": 0, "peak": 0}

        def blocking_search(query, vectors, top_k, filters):
            concurrent_count["current"] += 1
            concurrent_count["peak"] = max(concurrent_count["peak"], concurrent_count["current"])
            time.sleep(0.2)
            concurrent_count["current"] -= 1
            return [_make_match(0.7, [f"mem-{query}"])]

        mock_memory._entity_store = Mock()
        mock_memory._entity_store.search = Mock(side_effect=blocking_search)

        entities = [("person", f"e{i}") for i in range(4)]
        start = time.perf_counter()
        boosts = mock_memory._compute_entity_boosts(entities, {"user_id": "u1"})
        elapsed = time.perf_counter() - start

        assert elapsed < 0.75, f"searches did not run concurrently (took {elapsed:.2f}s)"
        assert concurrent_count["peak"] >= 2, "no overlap observed between entity searches"
        assert len(boosts) == 4

    @pytest.mark.asyncio
    async def test_async_searches_run_concurrently(self, mock_async_memory):
        mock_async_memory.embedding_model = Mock()
        mock_async_memory.embedding_model.embed_batch = Mock(return_value=[[0.1]] * 4)

        concurrent_count = {"current": 0, "peak": 0}

        def blocking_search(query, vectors, top_k, filters):
            concurrent_count["current"] += 1
            concurrent_count["peak"] = max(concurrent_count["peak"], concurrent_count["current"])
            time.sleep(0.2)
            concurrent_count["current"] -= 1
            return [_make_match(0.7, [f"mem-{query}"])]

        mock_async_memory._entity_store = Mock()
        mock_async_memory._entity_store.search = Mock(side_effect=blocking_search)

        entities = [("person", f"e{i}") for i in range(4)]
        start = time.perf_counter()
        boosts = await mock_async_memory._compute_entity_boosts_async(entities, {"user_id": "u1"})
        elapsed = time.perf_counter() - start

        assert elapsed < 0.75, f"searches did not run concurrently (took {elapsed:.2f}s)"
        assert concurrent_count["peak"] >= 2, "no overlap observed between entity searches"
        assert len(boosts) == 4


class TestAddPipelineEntityEmbeddingCountGuard:
    """A misbehaving embedder returning fewer (or more) vectors than entity
    texts must not silently drop ALL entity links via a swallowed IndexError.

    Before the fix, `entity_embeddings[i]` (indexed by ordered_keys length) raised
    IndexError on a short return; the outer `except Exception` in the Phase 7
    entity-linking block swallowed it, so no entity was ever searched/inserted and
    no error surfaced. The search path (_compute_entity_boosts) already guarded
    this; the add path did not.
    """

    @pytest.fixture
    def mock_memory(self, mocker):
        mock_llm, _ = _setup_mocks(mocker)
        memory = Memory()
        memory.config = mocker.MagicMock()
        memory.config.custom_instructions = None
        memory.config.custom_update_memory_prompt = None
        memory.custom_instructions = None
        memory.api_version = "v1.1"
        memory.db.get_last_messages = MagicMock(return_value=[])
        memory.db.save_messages = MagicMock()
        memory.db.batch_add_history = MagicMock()
        return memory

    @pytest.fixture
    def mock_async_memory(self, mocker):
        mock_llm, _ = _setup_mocks(mocker)
        memory = AsyncMemory()
        memory.config = mocker.MagicMock()
        memory.config.custom_instructions = None
        memory.config.custom_update_memory_prompt = None
        memory.custom_instructions = None
        memory.api_version = "v1.1"
        memory.db.get_last_messages = MagicMock(return_value=[])
        memory.db.save_messages = MagicMock()
        memory.db.batch_add_history = MagicMock()
        return memory

    @staticmethod
    def _short_entity_embed_batch(texts, memory_action="add"):
        # Memory-text embeddings are well-behaved; entity embeddings come back short.
        if memory_action == "add" and any(t in ("Alice", "Bob") for t in texts):
            return [[0.1] * 10]  # 1 vector for 2 entity texts
        return _distinct_embeddings(texts, dim=10)

    def test_sync_short_entity_embeddings_still_link_valid_entity(self, mock_memory, mocker, caplog):
        mock_memory.llm.generate_response.return_value = (
            '{"memory": [{"text": "Alice met Bob"}, {"text": "Bob called Alice"}]}'
        )
        mock_memory.embedding_model = Mock()
        mock_memory.embedding_model.embed_batch = Mock(side_effect=self._short_entity_embed_batch)
        mock_memory.embedding_model.embed = Mock(return_value=[0.1] * 10)

        mock_memory._entity_store = Mock()
        mock_memory._entity_store.search_batch = Mock(return_value=[[]])
        mock_memory._entity_store.insert = Mock()
        mock_memory._entity_store.update = Mock()

        mocker.patch(
            "mem0.memory.main.extract_entities_batch",
            return_value=[
                [("person", "Alice"), ("person", "Bob")],
                [("person", "Bob"), ("person", "Alice")],
            ],
        )
        mocker.patch("mem0.memory.main.capture_event")

        with caplog.at_level(logging.WARNING):
            result = mock_memory._add_to_vector_store(
                messages=[{"role": "user", "content": "Alice met Bob; Bob called Alice"}],
                metadata={},
                filters={"user_id": "u1"},
                infer=True,
            )

        # Both memories persist regardless.
        assert len(result) == 2
        # The entity block did NOT abort: it searched + inserted the one valid entity
        # instead of swallowing an IndexError and linking nothing.
        assert mock_memory._entity_store.search_batch.call_count == 1
        assert mock_memory._entity_store.insert.call_count == 1
        assert not any("Batch entity linking failed" in r.message for r in caplog.records), (
            "entity linking aborted on a swallowed IndexError"
        )
        assert any("padding/truncating" in r.message for r in caplog.records), (
            "expected count-mismatch warning was not emitted"
        )

    @pytest.mark.asyncio
    async def test_async_short_entity_embeddings_still_link_valid_entity(self, mock_async_memory, mocker, caplog):
        mock_async_memory.llm.generate_response.return_value = (
            '{"memory": [{"text": "Alice met Bob"}, {"text": "Bob called Alice"}]}'
        )
        mock_async_memory.embedding_model = Mock()
        mock_async_memory.embedding_model.embed_batch = Mock(side_effect=self._short_entity_embed_batch)
        mock_async_memory.embedding_model.embed = Mock(return_value=[0.1] * 10)

        mock_async_memory._entity_store = Mock()
        mock_async_memory._entity_store.search_batch = Mock(return_value=[[]])
        mock_async_memory._entity_store.insert = Mock()
        mock_async_memory._entity_store.update = Mock()

        mocker.patch(
            "mem0.memory.main.extract_entities_batch",
            return_value=[
                [("person", "Alice"), ("person", "Bob")],
                [("person", "Bob"), ("person", "Alice")],
            ],
        )
        mocker.patch("mem0.memory.main.capture_event")

        with caplog.at_level(logging.WARNING):
            result = await mock_async_memory._add_to_vector_store(
                messages=[{"role": "user", "content": "Alice met Bob; Bob called Alice"}],
                metadata={},
                effective_filters={"user_id": "u1"},
                infer=True,
            )

        assert len(result) == 2
        assert mock_async_memory._entity_store.search_batch.call_count == 1
        assert mock_async_memory._entity_store.insert.call_count == 1
        assert not any("Batch entity linking failed" in r.message for r in caplog.records), (
            "async entity linking aborted on a swallowed IndexError"
        )
        assert any("padding/truncating" in r.message for r in caplog.records), (
            "expected count-mismatch warning was not emitted"
        )

class TestPartialInsertFailure:
    """Records the vector store rejects must never be reported as successful ADDs (#6911)."""

    LLM_RESPONSE = json.dumps(
        {
            "memory": [
                {"text": "User's name is Aryan"},
                {"text": "User is allergic to penicillin"},
                {"text": "User works as an engineer"},
            ]
        }
    )

    @pytest.fixture
    def mock_memory(self, mocker):
        mock_llm, _ = _setup_mocks(mocker)

        memory = Memory()
        memory.config = mocker.MagicMock()
        memory.config.custom_instructions = None
        memory.config.custom_update_memory_prompt = None
        memory.custom_instructions = None
        memory.api_version = "v1.1"
        memory.db.get_last_messages = MagicMock(return_value=[])
        memory.db.save_messages = MagicMock()
        memory.db.batch_add_history = MagicMock()
        memory.embedding_model.embed_batch = Mock(side_effect=lambda texts, action: _distinct_embeddings(texts))
        mocker.patch("mem0.memory.main.extract_entities_batch", return_value=[])
        mocker.patch("mem0.memory.main.capture_event")

        return memory

    def test_rejected_records_are_not_reported_as_add(self, mock_memory):
        """A record rejected by the vector store must be absent from results and history."""
        poison = "User is allergic to penicillin"
        real_insert = mock_memory.vector_store.insert

        def flaky_insert(vectors, ids, payloads):
            if len(ids) > 1:
                raise RuntimeError("batch insert rejected")
            if payloads[0]["data"] == poison:
                raise RuntimeError("record rejected by vector store")
            return real_insert(vectors=vectors, ids=ids, payloads=payloads)

        mock_memory.vector_store.insert = Mock(side_effect=flaky_insert)
        mock_memory.llm.generate_response.return_value = self.LLM_RESPONSE

        result = mock_memory._add_to_vector_store(
            messages=[{"role": "user", "content": "My name is Aryan. I work as an engineer."}],
            metadata={},
            filters={},
            infer=True,
        )

        assert [r["memory"] for r in result] == [
            "User's name is Aryan",
            "User works as an engineer",
        ]
        assert all(r["event"] == "ADD" for r in result)

        history = mock_memory.db.batch_add_history.call_args.args[0]
        assert {h["new_memory"] for h in history} == {
            "User's name is Aryan",
            "User works as an engineer",
        }

    def test_all_inserts_failed_raises_vector_store_error(self, mock_memory):
        """If nothing persisted, add() must raise VectorStoreError instead of reporting success."""
        mock_memory.vector_store.insert = Mock(side_effect=RuntimeError("vector store down"))
        mock_memory.llm.generate_response.return_value = self.LLM_RESPONSE

        with pytest.raises(VectorStoreError, match="Failed to insert any"):
            mock_memory._add_to_vector_store(
                messages=[{"role": "user", "content": "test"}],
                metadata={},
                filters={},
                infer=True,
            )

        # Raw messages are still saved so a later retry can re-extract them.
        mock_memory.db.save_messages.assert_called_once()


@pytest.mark.asyncio
class TestAsyncPartialInsertFailure:
    """Async mirror of TestPartialInsertFailure (#6911)."""

    LLM_RESPONSE = TestPartialInsertFailure.LLM_RESPONSE

    @pytest.fixture
    def mock_async_memory(self, mocker):
        mock_llm, _ = _setup_mocks(mocker)

        memory = AsyncMemory()
        memory.config = mocker.MagicMock()
        memory.config.custom_instructions = None
        memory.config.custom_update_memory_prompt = None
        memory.custom_instructions = None
        memory.api_version = "v1.1"
        memory.db.get_last_messages = MagicMock(return_value=[])
        memory.db.save_messages = MagicMock()
        memory.db.batch_add_history = MagicMock()
        memory.embedding_model.embed_batch = Mock(side_effect=lambda texts, action: _distinct_embeddings(texts))
        mocker.patch("mem0.memory.main.extract_entities_batch", return_value=[])
        mocker.patch("mem0.memory.main.capture_event")

        return memory

    async def test_rejected_records_are_not_reported_as_add(self, mock_async_memory):
        poison = "User is allergic to penicillin"
        real_insert = mock_async_memory.vector_store.insert

        def flaky_insert(vectors, ids, payloads):
            if len(ids) > 1:
                raise RuntimeError("batch insert rejected")
            if payloads[0]["data"] == poison:
                raise RuntimeError("record rejected by vector store")
            return real_insert(vectors=vectors, ids=ids, payloads=payloads)

        mock_async_memory.vector_store.insert = Mock(side_effect=flaky_insert)
        mock_async_memory.llm.generate_response.return_value = self.LLM_RESPONSE

        result = await mock_async_memory._add_to_vector_store(
            messages=[{"role": "user", "content": "My name is Aryan. I work as an engineer."}],
            metadata={},
            effective_filters={},
            infer=True,
        )

        assert [r["memory"] for r in result] == [
            "User's name is Aryan",
            "User works as an engineer",
        ]

        history = mock_async_memory.db.batch_add_history.call_args.args[0]
        assert {h["new_memory"] for h in history} == {
            "User's name is Aryan",
            "User works as an engineer",
        }

    async def test_all_inserts_failed_raises_vector_store_error(self, mock_async_memory):
        mock_async_memory.vector_store.insert = Mock(side_effect=RuntimeError("vector store down"))
        mock_async_memory.llm.generate_response.return_value = self.LLM_RESPONSE

        with pytest.raises(VectorStoreError, match="Failed to insert any"):
            await mock_async_memory._add_to_vector_store(
                messages=[{"role": "user", "content": "test"}],
                metadata={},
                effective_filters={},
                infer=True,
            )

        mock_async_memory.db.save_messages.assert_called_once()


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


class _CosineVectorStore:
    """In-memory fake of a cosine-metric vector store (search score = cosine similarity, as
    with Qdrant's cosine distance). Records every call so a test can see what ran."""

    def __init__(self):
        self.rows = {}
        self.calls = []

    def search(self, query, vectors, top_k=5, filters=None):
        self.calls.append(("search", dict(filters or {})))
        # "*" matches any value, as the Qdrant, pgvector, Chroma, Milvus, OpenSearch and
        # OracleDB stores treat it (e.g. mem0/vector_stores/qdrant.py `_build_field_condition`).
        hits = [
            SimpleNamespace(id=rid, score=_cosine(vectors, vec), payload=dict(payload))
            for rid, (vec, payload) in self.rows.items()
            if all(v == "*" or payload.get(k) == v for k, v in (filters or {}).items())
        ]
        return sorted(hits, key=lambda h: h.score, reverse=True)[:top_k]

    def insert(self, vectors, ids, payloads):
        self.calls.append(("insert", list(ids)))
        for vec, rid, payload in zip(vectors, ids, payloads):
            self.rows[rid] = (vec, dict(payload))

    def stored(self):
        return sorted(payload["data"] for _, payload in self.rows.values())


class _TableEmbedder:
    """Fake embedder with a fixed vector per fact; anything else (the conversation) embeds off-axis."""

    OFF_AXIS = [0.0, 0.0, 0.0, 1.0]

    def __init__(self, table):
        self.table = table

    def embed(self, text, memory_action=None):
        return self.table.get(text, self.OFF_AXIS)

    def embed_batch(self, texts, memory_action=None):
        return [self.embed(t) for t in texts]


COFFEE = "User likes coffee"
COFFEE_REWORDED = "User really enjoys drinking coffee"  # cosine 0.95 with COFFEE: a restatement
COFFEE_SPACED = "  user LIKES   coffee "  # same fact, different case and spacing
TEA = "User likes tea"  # cosine 0.80 with COFFEE: related but distinct
LISBON = "User lives in Lisbon"  # cosine 0.0 with everything else
FACT_VECTORS = {
    COFFEE: [1.0, 0.0, 0.0, 0.0],
    COFFEE_REWORDED: [0.95, 0.3122, 0.0, 0.0],
    # Orthogonal to COFFEE on purpose: only the case/spacing rule can catch it, whatever the embedder says.
    COFFEE_SPACED: [0.0, 1.0, 0.0, 0.0],
    TEA: [0.8, 0.6, 0.0, 0.0],
    LISBON: [0.0, 0.0, 1.0, 0.0],
}


class TestNearDuplicateGate:
    """Unit tests for the near-duplicate gate in _add_to_vector_store(infer=True), with the
    vector store's similarity score stubbed so each edge can be set exactly."""

    NEAR_DUP_FACTS = [
        "user wants Sonnet 5 at 'high' effort used for executing dev workflow tasks",
        "user wants execution done with Sonnet 5 at 'high' effort",
        "user wants task execution to be done with Sonnet 5 at 'high' effort",
    ]

    def _memory_with_llm_facts(self, mocker, facts, memory_cls=Memory, threshold=None):
        memory = _build_memory_instance(mocker, memory_cls)
        memory.config.near_duplicate_threshold = threshold
        memory.db.get_last_messages.return_value = []
        memory.embedding_model.embed.return_value = [0.1, 0.2, 0.3]
        memory.embedding_model.embed_batch.return_value = [[0.1, 0.2, 0.3] for _ in facts]
        memory.llm.generate_response.return_value = json.dumps({"memory": [{"text": f} for f in facts]})
        return memory

    @staticmethod
    def _hit(score, data="an unrelated stored memory"):
        existing = MagicMock()
        existing.id = "existing-1"
        existing.score = score
        existing.payload = {"data": data, "hash": "unrelated-hash"}
        return existing

    def _add(self, memory):
        return memory._add_to_vector_store(
            messages=[{"role": "user", "content": "use sonnet 5 high effort"}], metadata={}, filters={}, infer=True
        )

    def test_new_fact_inserts_when_no_near_duplicate(self, mocker):
        """Happy path: a genuinely new fact with no close match still inserts."""
        memory = self._memory_with_llm_facts(mocker, ["User likes coffee"])
        memory.vector_store.search.side_effect = [
            [],  # Phase 1: no existing memories
            [],  # near-dup lookup for the new fact: no match
        ]

        result = self._add(memory)

        assert [r["memory"] for r in result] == ["User likes coffee"]
        memory.vector_store.insert.assert_called_once()

    def test_near_duplicate_fact_is_rejected(self, mocker):
        """Bad path: a reworded restatement of an existing memory is rejected and nothing is written."""
        memory = self._memory_with_llm_facts(mocker, [self.NEAR_DUP_FACTS[1]])
        memory.vector_store.search.side_effect = [
            [],  # Phase 1 candidates (unused by the gate itself, only the hash set)
            [self._hit(NEAR_DUPLICATE_THRESHOLD + 0.03, self.NEAR_DUP_FACTS[0])],
        ]

        result = self._add(memory)

        assert result == []
        memory.vector_store.insert.assert_not_called()
        memory.db.batch_add_history.assert_not_called()
        memory.db.add_history.assert_not_called()

    def test_exact_duplicate_still_rejected_by_hash_path(self, mocker):
        """Edge case: an exact-text duplicate is still caught by the MD5 hash gate,
        and the near-duplicate gate's search is never reached for it."""
        text = self.NEAR_DUP_FACTS[0]
        memory = self._memory_with_llm_facts(mocker, [text])
        existing = self._hit(0.99, text)
        existing.payload["hash"] = hashlib.md5(text.encode()).hexdigest()
        # Only ONE vector_store.search call is expected (Phase 1): the hash
        # match short-circuits before the near-dup gate's own search call.
        memory.vector_store.search.side_effect = [[existing]]

        result = self._add(memory)

        assert result == []
        memory.vector_store.insert.assert_not_called()
        assert memory.vector_store.search.call_count == 1

    def test_similarity_just_below_threshold_still_inserts(self, mocker):
        """Edge case: a candidate just under the threshold does not block the insert."""
        memory = self._memory_with_llm_facts(mocker, [self.NEAR_DUP_FACTS[2]])
        memory.vector_store.search.side_effect = [[], [self._hit(NEAR_DUPLICATE_THRESHOLD - 0.01)]]

        result = self._add(memory)

        assert len(result) == 1
        memory.vector_store.insert.assert_called_once()

    def test_similarity_exactly_at_threshold_is_rejected(self, mocker):
        """Edge case: the threshold is inclusive (score >= threshold is a duplicate)."""
        memory = self._memory_with_llm_facts(mocker, [self.NEAR_DUP_FACTS[2]])
        memory.vector_store.search.side_effect = [[], [self._hit(NEAR_DUPLICATE_THRESHOLD)]]

        assert self._add(memory) == []
        memory.vector_store.insert.assert_not_called()

    def test_empty_candidate_set_inserts(self, mocker):
        """Edge case: an empty near-dup search result (e.g. first memory ever) inserts."""
        memory = self._memory_with_llm_facts(mocker, ["User lives in Miami"])
        memory.vector_store.search.side_effect = [[], []]

        result = self._add(memory)

        assert len(result) == 1
        memory.vector_store.insert.assert_called_once()

    def test_unscored_candidate_does_not_block(self, mocker):
        """Edge case: a store that returns no score for a different fact cannot block the insert."""
        memory = self._memory_with_llm_facts(mocker, ["User lives in Miami"])
        memory.vector_store.search.side_effect = [[], [self._hit(None)]]

        assert len(self._add(memory)) == 1

    @pytest.mark.parametrize(
        "threshold, score, inserted",
        [
            (None, NEAR_DUPLICATE_THRESHOLD, False),  # unset: the default applies
            (None, NEAR_DUPLICATE_THRESHOLD - 0.001, True),
            (0.80, 0.85, False),  # a lower configured threshold rejects more
            (0.99, 0.95, True),  # a higher configured threshold rejects less
            (0.0, NEAR_DUPLICATE_THRESHOLD, False),  # 0 does not disable the gate: it means "unset"
            (1.01, 1.0, True),  # above 1.0 no cosine score can reach it: the similarity gate is off
        ],
    )
    def test_configured_threshold(self, mocker, threshold, score, inserted):
        memory = self._memory_with_llm_facts(mocker, ["User lives in Miami"], threshold=threshold)
        memory.vector_store.search.side_effect = [[], [self._hit(score)]]

        result = self._add(memory)

        assert (len(result) == 1) is inserted
        assert memory.vector_store.insert.called is inserted

    def test_threshold_is_read_from_a_real_memory_config(self, mocker):
        """The gate reads MemoryConfig.near_duplicate_threshold by that exact name (the field
        the installed mem0-server sets), not only an attribute a mock happens to have."""
        memory = self._memory_with_llm_facts(mocker, ["User lives in Miami"])
        memory.config = MemoryConfig(near_duplicate_threshold=0.80)
        memory.vector_store.search.side_effect = [[], [self._hit(0.85)]]

        assert self._add(memory) == []
        memory.vector_store.insert.assert_not_called()

    def test_lookup_reuses_the_fact_embedding_within_the_same_scope(self, mocker):
        """The lookup searches with the fact's own embedding, top-1, inside the caller's scope,
        and costs no extra embedding call."""
        memory = self._memory_with_llm_facts(mocker, ["User lives in Miami"])
        memory.embedding_model.embed_batch.return_value = [[0.4, 0.5, 0.6]]
        memory.vector_store.search.side_effect = [[], []]

        memory._add_to_vector_store(
            messages=[{"role": "user", "content": "I live in Miami"}],
            metadata={"user_id": "u1", "run_id": "r1"},
            filters={"user_id": "u1", "run_id": "r1"},
            infer=True,
        )

        lookup = memory.vector_store.search.call_args_list[1].kwargs
        assert lookup == {
            "query": "User lives in Miami",
            "vectors": [0.4, 0.5, 0.6],
            "top_k": 1,
            "filters": {"user_id": "u1", "run_id": "r1"},
        }
        assert memory.embedding_model.embed.call_count == 1  # Phase 1 only

    @pytest.mark.asyncio
    async def test_async_near_duplicate_fact_is_rejected(self, mocker):
        """The async _add_to_vector_store() path enforces the same near-dup gate."""
        memory = self._memory_with_llm_facts(mocker, [self.NEAR_DUP_FACTS[2]], memory_cls=AsyncMemory)
        memory.vector_store.search.side_effect = [[], [self._hit(NEAR_DUPLICATE_THRESHOLD + 0.01)]]

        result = await memory._add_to_vector_store(
            messages=[{"role": "user", "content": "use sonnet 5 high effort"}],
            metadata={},
            effective_filters={},
            infer=True,
        )

        assert result == []
        memory.vector_store.insert.assert_not_called()

    @pytest.mark.asyncio
    async def test_async_similarity_exactly_at_threshold_is_rejected(self, mocker):
        memory = self._memory_with_llm_facts(mocker, [self.NEAR_DUP_FACTS[2]], memory_cls=AsyncMemory)
        memory.vector_store.search.side_effect = [[], [self._hit(NEAR_DUPLICATE_THRESHOLD)]]

        result = await memory._add_to_vector_store(
            messages=[{"role": "user", "content": "x"}], metadata={}, effective_filters={}, infer=True
        )

        assert result == []
        memory.vector_store.insert.assert_not_called()


class TestNearDuplicateGateEndToEnd:
    """The gate through the public add() API, over a stateful cosine-metric fake store, so a
    duplicate has to get past everything a real call goes through."""

    def _memory(self, mocker, memory_cls, threshold=None):
        memory = _build_memory_instance(mocker, memory_cls)
        mocker.patch("mem0.memory.telemetry.MEM0_TELEMETRY", False)
        mocker.patch("mem0.memory.main.capture_event")
        mocker.patch("mem0.memory.main.extract_entities_batch", return_value=[])
        memory.config.near_duplicate_threshold = threshold
        memory.config.llm.config = {}
        memory.custom_instructions = None
        memory.db.get_last_messages.return_value = []
        memory.vector_store = _CosineVectorStore()
        memory.embedding_model = _TableEmbedder(FACT_VECTORS)
        return memory

    @staticmethod
    def _extracts(memory, *batches):
        memory.llm.generate_response.side_effect = [
            json.dumps({"memory": [{"text": text} for text in batch]}) for batch in batches
        ]

    def test_reworded_fact_is_rejected(self, mocker):
        memory = self._memory(mocker, Memory)
        self._extracts(memory, [COFFEE], [COFFEE_REWORDED])

        first = memory.add("I like coffee", user_id="u1")
        second = memory.add("I really enjoy drinking coffee", user_id="u1")

        assert [r["memory"] for r in first["results"]] == [COFFEE]
        assert second == {"results": []}
        assert memory.vector_store.stored() == [COFFEE]

    def test_related_but_distinct_fact_is_kept(self, mocker):
        memory = self._memory(mocker, Memory)
        self._extracts(memory, [COFFEE], [TEA])

        memory.add("I like coffee", user_id="u1")
        second = memory.add("I like tea", user_id="u1")

        assert [r["memory"] for r in second["results"]] == [TEA]
        assert memory.vector_store.stored() == sorted([COFFEE, TEA])

    def test_duplicate_in_another_scope_is_kept(self, mocker):
        """The lookup is scoped: the same fact for a different user is not a duplicate."""
        memory = self._memory(mocker, Memory)
        self._extracts(memory, [COFFEE], [COFFEE_REWORDED])

        memory.add("I like coffee", user_id="u1")
        memory.add("I really enjoy drinking coffee", user_id="u2")

        assert memory.vector_store.stored() == sorted([COFFEE, COFFEE_REWORDED])

    def test_near_duplicates_in_one_batch_keep_only_the_first(self, mocker):
        """Facts extracted by one add() are not in the store until the batch is persisted,
        so the store lookup alone would let a restatement in the same batch through."""
        memory = self._memory(mocker, Memory)
        self._extracts(memory, [COFFEE, COFFEE_REWORDED, LISBON])

        result = memory.add("I like coffee, I really enjoy it, and I live in Lisbon", user_id="u1")

        assert [r["memory"] for r in result["results"]] == [COFFEE, LISBON]
        assert memory.vector_store.stored() == sorted([COFFEE, LISBON])

    def test_case_and_spacing_variant_of_a_stored_fact_is_rejected(self, mocker):
        memory = self._memory(mocker, Memory)
        self._extracts(memory, [COFFEE], [COFFEE_SPACED])

        memory.add("I like coffee", user_id="u1")
        second = memory.add("I LIKE coffee", user_id="u1")

        assert second == {"results": []}
        assert memory.vector_store.stored() == [COFFEE]

    def test_case_and_spacing_variant_in_one_batch_is_rejected(self, mocker):
        memory = self._memory(mocker, Memory)
        self._extracts(memory, [COFFEE, COFFEE_SPACED])

        memory.add("I like coffee. I LIKE coffee.", user_id="u1")

        assert memory.vector_store.stored() == [COFFEE]

    def test_per_record_insert_fallback_cannot_store_a_rejected_duplicate(self, mocker):
        """When the batch insert fails, records are retried one by one; a rejected duplicate
        is never among them."""
        memory = self._memory(mocker, Memory)
        self._extracts(memory, [COFFEE], [COFFEE_REWORDED, LISBON, TEA])
        memory.add("I like coffee", user_id="u1")
        real_insert = memory.vector_store.insert

        def batch_rejecting_insert(vectors, ids, payloads):
            if len(ids) > 1:
                raise RuntimeError("batch insert rejected")
            return real_insert(vectors=vectors, ids=ids, payloads=payloads)

        memory.vector_store.insert = batch_rejecting_insert
        result = memory.add("I really enjoy coffee, I live in Lisbon, and I like tea", user_id="u1")

        assert sorted(r["memory"] for r in result["results"]) == sorted([LISBON, TEA])
        assert memory.vector_store.stored() == sorted([COFFEE, LISBON, TEA])

    def test_infer_false_stores_verbatim_without_the_gate(self, mocker):
        """Contract: add(infer=False) stores each message exactly as written and never searches,
        even when it restates a stored fact. The installed mem0-server relies on this for
        reviewed writes (its test_e14_person_rules T19a asserts a lone insert call)."""
        memory = self._memory(mocker, Memory)
        self._extracts(memory, [COFFEE])
        memory.add("I like coffee", user_id="u1")
        memory.vector_store.calls.clear()

        result = memory.add(COFFEE_REWORDED, user_id="u1", infer=False)

        assert [r["memory"] for r in result["results"]] == [COFFEE_REWORDED]
        assert [call[0] for call in memory.vector_store.calls] == ["insert"]
        assert memory.vector_store.stored() == sorted([COFFEE, COFFEE_REWORDED])

    @pytest.mark.asyncio
    async def test_async_reworded_fact_is_rejected(self, mocker):
        memory = self._memory(mocker, AsyncMemory)
        self._extracts(memory, [COFFEE], [COFFEE_REWORDED])

        await memory.add("I like coffee", user_id="u1")
        second = await memory.add("I really enjoy drinking coffee", user_id="u1")

        assert second == {"results": []}
        assert memory.vector_store.stored() == [COFFEE]

    @pytest.mark.asyncio
    async def test_async_related_but_distinct_fact_is_kept(self, mocker):
        memory = self._memory(mocker, AsyncMemory)
        self._extracts(memory, [COFFEE], [TEA])

        await memory.add("I like coffee", user_id="u1")
        await memory.add("I like tea", user_id="u1")

        assert memory.vector_store.stored() == sorted([COFFEE, TEA])

    @pytest.mark.asyncio
    async def test_async_near_duplicates_in_one_batch_keep_only_the_first(self, mocker):
        memory = self._memory(mocker, AsyncMemory)
        self._extracts(memory, [COFFEE, COFFEE_REWORDED, LISBON])

        await memory.add("I like coffee, I really enjoy it, and I live in Lisbon", user_id="u1")

        assert memory.vector_store.stored() == sorted([COFFEE, LISBON])

    @pytest.mark.asyncio
    async def test_async_case_and_spacing_variant_is_rejected(self, mocker):
        memory = self._memory(mocker, AsyncMemory)
        self._extracts(memory, [COFFEE], [COFFEE_SPACED])

        await memory.add("I like coffee", user_id="u1")
        await memory.add("I LIKE coffee", user_id="u1")

        assert memory.vector_store.stored() == [COFFEE]

    @pytest.mark.asyncio
    async def test_async_infer_false_stores_verbatim_without_the_gate(self, mocker):
        memory = self._memory(mocker, AsyncMemory)
        self._extracts(memory, [COFFEE])
        await memory.add("I like coffee", user_id="u1")
        memory.vector_store.calls.clear()

        await memory.add(COFFEE_REWORDED, user_id="u1", infer=False)

        assert [call[0] for call in memory.vector_store.calls] == ["insert"]
        assert memory.vector_store.stored() == sorted([COFFEE, COFFEE_REWORDED])


def test_near_duplicate_config_contract():
    """mem0-server depends on this field name, its unset default and the 0.92 fallback."""
    assert NEAR_DUPLICATE_THRESHOLD == 0.92
    assert MemoryConfig().near_duplicate_threshold is None
    assert MemoryConfig(near_duplicate_threshold=0.85).near_duplicate_threshold == 0.85


class TestNearDuplicateGateScope:
    """The near-duplicate lookup never runs wider than the exact scope the fact is stored under.
    When a scope id is a wildcard, or would be dropped from the lookup's filters, the gate is
    skipped for that add and the fact is inserted as upstream v2.2.1 would."""

    _memory = TestNearDuplicateGateEndToEnd._memory
    _extracts = staticmethod(TestNearDuplicateGateEndToEnd._extracts)

    @staticmethod
    async def _call(result):
        return await result if hasattr(result, "__await__") else result

    @pytest.mark.parametrize("memory_cls", [Memory, AsyncMemory], ids=["sync", "async"])
    @pytest.mark.asyncio
    async def test_wildcard_user_is_not_compared_with_another_users_memory(self, mocker, memory_cls):
        memory = self._memory(mocker, memory_cls)
        self._extracts(memory, [COFFEE], [COFFEE_REWORDED])

        await self._call(memory.add("I like coffee", user_id="u1"))
        second = await self._call(memory.add("I really enjoy drinking coffee", user_id="*"))

        assert [r["memory"] for r in second["results"]] == [COFFEE_REWORDED]
        assert memory.vector_store.stored() == sorted([COFFEE, COFFEE_REWORDED])

    @pytest.mark.parametrize(
        "scope",
        [
            {"user_id": "u1", "agent_id": "*"},
            {"user_id": "u1", "run_id": "*"},
            {"user_id": "u1", "agent_id": "a1", "run_id": "*"},
            {"agent_id": "*"},
            {"run_id": "*"},
        ],
        ids=["agent-wildcard", "run-wildcard", "run-wildcard-full", "agent-wildcard-only", "run-wildcard-only"],
    )
    @pytest.mark.parametrize("memory_cls", [Memory, AsyncMemory], ids=["sync", "async"])
    @pytest.mark.asyncio
    async def test_wildcard_in_any_scope_id_skips_the_gate(self, mocker, memory_cls, scope):
        memory = self._memory(mocker, memory_cls)
        self._extracts(memory, [COFFEE], [COFFEE_REWORDED])

        await self._call(memory.add("I like coffee", user_id="u1", agent_id="a1", run_id="r1"))
        second = await self._call(memory.add("I really enjoy drinking coffee", **scope))

        assert [r["memory"] for r in second["results"]] == [COFFEE_REWORDED]
        assert memory.vector_store.stored() == sorted([COFFEE, COFFEE_REWORDED])

    @pytest.mark.parametrize("memory_cls", [Memory, AsyncMemory], ids=["sync", "async"])
    @pytest.mark.asyncio
    async def test_wildcard_skips_the_in_batch_check_too(self, mocker, memory_cls):
        """Skipped means skipped for the whole add: the batch is inserted as upstream would."""
        memory = self._memory(mocker, memory_cls)
        self._extracts(memory, [COFFEE, COFFEE_REWORDED])

        await self._call(memory.add("I like coffee, I really enjoy it", user_id="*"))

        assert memory.vector_store.stored() == sorted([COFFEE, COFFEE_REWORDED])
        # Phase 1 is the only search: the gate never looked anything up.
        assert [c for c in memory.vector_store.calls if c[0] == "search"] == [("search", {"user_id": "*"})]

    @pytest.mark.parametrize("memory_cls", [Memory, AsyncMemory], ids=["sync", "async"])
    @pytest.mark.asyncio
    async def test_exact_multi_id_scope_is_still_gated(self, mocker, memory_cls):
        """Control: with every id concrete the gate runs, on exactly the fact's own scope."""
        memory = self._memory(mocker, memory_cls)
        self._extracts(memory, [COFFEE], [COFFEE_REWORDED])

        await self._call(memory.add("I like coffee", user_id="u1", agent_id="a1", run_id="r1"))
        second = await self._call(
            memory.add("I really enjoy drinking coffee", user_id="u1", agent_id="a1", run_id="r1")
        )

        assert second == {"results": []}
        assert memory.vector_store.stored() == [COFFEE]
        lookups = [c[1] for c in memory.vector_store.calls if c[0] == "search"]
        assert lookups[-1] == {"user_id": "u1", "agent_id": "a1", "run_id": "r1"}

    @pytest.mark.parametrize("memory_cls", [Memory, AsyncMemory], ids=["sync", "async"])
    @pytest.mark.asyncio
    async def test_none_scope_id_is_left_out_and_the_gate_runs_on_the_ids_given(self, mocker, memory_cls):
        memory = self._memory(mocker, memory_cls)
        self._extracts(memory, [COFFEE], [COFFEE_REWORDED])

        await self._call(memory.add("I like coffee", user_id="u1"))
        second = await self._call(memory.add("I really enjoy drinking coffee", user_id="u1", agent_id=None))

        assert second == {"results": []}
        assert memory.vector_store.stored() == [COFFEE]

    @pytest.mark.parametrize("empty", ["", "   "])
    @pytest.mark.parametrize("memory_cls", [Memory, AsyncMemory], ids=["sync", "async"])
    @pytest.mark.asyncio
    async def test_empty_scope_id_is_rejected_before_any_lookup(self, mocker, memory_cls, empty):
        memory = self._memory(mocker, memory_cls)
        self._extracts(memory, [COFFEE], [COFFEE_REWORDED])
        await self._call(memory.add("I like coffee", user_id="u1"))
        memory.vector_store.calls.clear()

        with pytest.raises(ValueError, match="agent_id"):
            await self._call(memory.add("I really enjoy drinking coffee", user_id="u1", agent_id=empty))

        assert memory.vector_store.calls == []
        assert memory.vector_store.stored() == [COFFEE]

    @pytest.mark.parametrize(
        "metadata, filters",
        [
            ({"user_id": "u1", "agent_id": ""}, {"user_id": "u1", "agent_id": ""}),  # "" dropped from the lookup
            ({"user_id": "u1", "agent_id": None}, {"user_id": "u1"}),  # a None id the lookup cannot express
            ({"user_id": "u1", "agent_id": "a1"}, {"user_id": "u1"}),  # stored id missing from the filters
            ({"user_id": "u1"}, {"user_id": "u1", "agent_id": "a2"}),  # filters wider than the stored scope
            ({"user_id": "u2"}, {"user_id": "u1"}),  # filters built for another scope
        ],
        ids=["empty-dropped", "none-dropped", "id-missing-from-filters", "extra-filter-id", "other-user"],
    )
    @pytest.mark.parametrize("memory_cls", [Memory, AsyncMemory], ids=["sync", "async"])
    @pytest.mark.asyncio
    async def test_filters_that_differ_from_the_stored_scope_skip_the_gate(
        self, mocker, memory_cls, metadata, filters
    ):
        """A caller of _add_to_vector_store whose filters do not equal the scope the fact is
        stored under (an id dropped, missing, added or different) gets no gate."""
        memory = self._memory(mocker, memory_cls)
        self._extracts(memory, [COFFEE], [COFFEE_REWORDED])
        await self._call(memory.add("I like coffee", user_id="u1"))
        memory.vector_store.rows["seed-a2"] = (FACT_VECTORS[COFFEE], {"data": "x", "user_id": "u1", "agent_id": "a2"})

        added = await self._call(
            memory._add_to_vector_store(
                [{"role": "user", "content": "I really enjoy drinking coffee"}], metadata, filters, True
            )
        )

        assert [r["memory"] for r in added] == [COFFEE_REWORDED]
        assert COFFEE_REWORDED in memory.vector_store.stored()


@pytest.mark.parametrize("memory_cls", [Memory, AsyncMemory], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_wildcard_user_on_a_real_qdrant_is_not_compared_with_another_users_memory(mocker, memory_cls):
    """The reviewer's case on the real Qdrant wrapper (in-memory client): `user_id="*"` turns
    into no user condition at mem0/vector_stores/qdrant.py `_build_field_condition`."""
    qdrant_client = pytest.importorskip("qdrant_client")
    from mem0.vector_stores.qdrant import Qdrant

    memory = TestNearDuplicateGateEndToEnd()._memory(mocker, memory_cls)
    store = Qdrant(
        collection_name="neardup_scope", embedding_model_dims=4, client=qdrant_client.QdrantClient(location=":memory:")
    )
    store._bm25_encoder = False  # BM25 off: the fastembed model would be downloaded otherwise
    memory.vector_store = store
    TestNearDuplicateGateEndToEnd._extracts(memory, [COFFEE], [COFFEE_REWORDED])

    first = memory.add("I like coffee", user_id="u1")
    first = await first if hasattr(first, "__await__") else first
    second = memory.add("I really enjoy drinking coffee", user_id="*")
    second = await second if hasattr(second, "__await__") else second

    assert [r["memory"] for r in second["results"]] == [COFFEE_REWORDED]
    stored = sorted(p.payload["data"] for p in store.client.scroll("neardup_scope", limit=10)[0])
    assert stored == sorted([COFFEE, COFFEE_REWORDED])


_MIAMI = "User lives in Miami"
_MIAMI_SPACED = "  user LIVES in   miami "
_UNRELATED = "an unrelated stored memory"
# case id -> (top hit the store returns for the lookup, whether the fact is inserted)
_UNUSABLE_SCORE_HITS = {
    "no-score-attr-other": (SimpleNamespace(id="e", payload={"data": _UNRELATED}), True),
    "no-score-attr-same": (SimpleNamespace(id="e", payload={"data": _MIAMI_SPACED}), False),
    "dict-score": ({"id": "e", "score": 0.99, "payload": {"data": _UNRELATED}}, False),
    "dict-no-score-other": ({"id": "e", "payload": {"data": _UNRELATED}}, True),
    "dict-no-score-same": ({"id": "e", "payload": {"data": _MIAMI_SPACED}}, False),
    "nan-other": (SimpleNamespace(id="e", score=float("nan"), payload={"data": _UNRELATED}), True),
    "nan-same": (SimpleNamespace(id="e", score=float("nan"), payload={"data": _MIAMI_SPACED}), False),
    "string-other": (SimpleNamespace(id="e", score="0.99", payload={"data": _UNRELATED}), True),
    "string-same": (SimpleNamespace(id="e", score="0.99", payload={"data": _MIAMI_SPACED}), False),
    "bool-other": (SimpleNamespace(id="e", score=True, payload={"data": _UNRELATED}), True),
    "inf-other": (SimpleNamespace(id="e", score=float("inf"), payload={"data": _UNRELATED}), True),
    "payload-none": (SimpleNamespace(id="e", score=None, payload=None), True),
}


class TestNearDuplicateUnusableScore:
    """A top hit with no usable score is treated as having no score: only the case-and-spacing
    text match can make it a duplicate, and nothing raises."""

    _memory_with_llm_facts = TestNearDuplicateGate._memory_with_llm_facts

    @pytest.mark.parametrize("case", list(_UNUSABLE_SCORE_HITS))
    @pytest.mark.parametrize("memory_cls", [Memory, AsyncMemory], ids=["sync", "async"])
    @pytest.mark.asyncio
    async def test_unusable_score(self, mocker, memory_cls, case):
        hit, inserted = _UNUSABLE_SCORE_HITS[case]
        memory = self._memory_with_llm_facts(mocker, [_MIAMI], memory_cls=memory_cls)
        memory.vector_store.search.side_effect = [[], [hit]]

        result = memory._add_to_vector_store(
            [{"role": "user", "content": "I live in Miami"}], {"user_id": "u1"}, {"user_id": "u1"}, True
        )
        result = await result if hasattr(result, "__await__") else result

        assert (len(result) == 1) is inserted
        assert memory.vector_store.insert.called is inserted

    def test_numpy_float_score_is_usable(self, mocker):
        """Stores that return numpy scalars (e.g. FAISS) keep working: 0.99 as float32 is a duplicate."""
        np = pytest.importorskip("numpy")
        memory = self._memory_with_llm_facts(mocker, [_MIAMI])
        memory.vector_store.search.side_effect = [[], [SimpleNamespace(id="e", score=np.float32(0.99), payload={})]]

        result = memory._add_to_vector_store(
            [{"role": "user", "content": "I live in Miami"}], {"user_id": "u1"}, {"user_id": "u1"}, True
        )

        assert result == []
        memory.vector_store.insert.assert_not_called()
