# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import SearchR1NativeToolParser
from verl.workers.rollout.replica import TokenOutput


class Tokenizer:
    def __init__(self, pieces):
        self.pieces = pieces

    def decode(self, token_ids, **kwargs):
        return "".join(self.pieces[i] for i in token_ids)


@pytest.mark.parametrize(
    "truncate,pieces,expected_length,expected_queries",
    [
        (False, ["<search>Paris</search>", "<search>France</search>"], 2, ["Paris", "France"]),
        (True, ["<search>Paris</search>", "<search>France</search>"], 1, ["Paris"]),
        (True, ["<search>Paris</", "search", ">\n", "<information>invented</information>"], 3, ["Paris"]),
        (True, ["<search>Paris</search><search>France</search>"], 1, ["Paris"]),
        (True, ["<search>Paris"], 1, []),
        (True, ["<answer>Paris</answer>", " explanation"], 2, []),
    ],
)
def test_truncate_search_before_appending_assistant_tokens(truncate, pieces, expected_length, expected_queries):
    token_ids = list(range(len(pieces)))
    log_probs = [-0.1 * (i + 1) for i in token_ids]
    prompt_ids = [100, 101]
    routed_experts = list(range(len(prompt_ids) + len(token_ids)))
    result = TokenOutput(token_ids=token_ids, log_probs=log_probs, routed_experts=routed_experts)
    tokenizer = Tokenizer(pieces)
    agent = object.__new__(ToolAgentLoop)
    agent.tokenizer = tokenizer
    agent.tool_parser = SearchR1NativeToolParser(tokenizer)
    agent.truncate_after_search = truncate
    agent.server_manager = SimpleNamespace(generate=AsyncMock(return_value=result))
    agent.max_assistant_turns = 4
    agent.max_user_turns = 4
    agent.response_length = len(token_ids) if truncate and expected_length < len(token_ids) else 32
    agent.tools = {}

    data = AgentData(
        messages=[],
        image_data=None,
        video_data=None,
        audio_data=None,
        mm_processor_kwargs=None,
        metrics={"tool_call_turns": 0},
        request_id="search-truncation",
        tools_kwargs={},
    )
    data.prompt_ids = prompt_ids.copy()

    state = asyncio.run(agent._handle_generating_state(data, {}))

    assert data.response_ids == token_ids[:expected_length]
    assert data.prompt_ids == prompt_ids + token_ids[:expected_length]
    assert data.response_mask == [1] * expected_length
    assert data.response_logprobs == log_probs[:expected_length]
    assert data.routed_experts == routed_experts[: len(prompt_ids) + expected_length]
    assert [json.loads(call.arguments)["query"] for call in data.tool_calls] == expected_queries
    assert state == (AgentState.PROCESSING_TOOLS if expected_queries else AgentState.TERMINATED)
