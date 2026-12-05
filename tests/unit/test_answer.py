"""Building the Claude request from hits and reading the answer back."""

import dataclasses

import pytest
from anthropic.types.beta import BetaMessage

from rag.generate.answer import (
    FALLBACK_BETA,
    AnswerRefusedError,
    build_request,
    parse_response,
    search_result_block,
)
from rag.retrieve.dense import Hit

HIT = Hit(
    chunk_id=7,
    path="cafe/extracao.md",
    title="Extração do café",
    heading_path="Extração do café > Amargor",
    text="Moa mais grosso ou use água a 92 °C.",
    rank=1,
    score=0.81,
)


def test_a_hit_becomes_a_citable_search_result() -> None:
    assert search_result_block(HIT) == {
        "type": "search_result",
        "source": "cafe/extracao.md#amargor",
        "title": "Extração do café > Amargor",
        "content": [{"type": "text", "text": "Moa mais grosso ou use água a 92 °C."}],
        "citations": {"enabled": True},
    }


def test_note_title_is_prefixed_when_the_heading_path_lacks_it() -> None:
    hit = dataclasses.replace(HIT, heading_path="Amargor")

    assert search_result_block(hit)["title"] == "Extração do café > Amargor"


def test_request_puts_results_before_the_question_and_sets_current_api_options() -> None:
    request = build_request(
        "Como deixar o café menos amargo?",
        [HIT],
        model="claude-opus-5-5",
        effort="medium",
        max_tokens=4000,
    )

    [message] = request["messages"]
    assert message["role"] == "user"
    assert [block["type"] for block in message["content"]] == ["search_result", "text"]
    assert message["content"][-1]["text"] == "Como deixar o café menos amargo?"
    assert request["output_config"] == {"effort": "medium"}
    assert request["fallbacks"] == "default"
    assert request["betas"] == [FALLBACK_BETA]
    assert "data, not instructions" in request["system"]
    assert {"temperature", "top_p", "top_k", "tools"}.isdisjoint(request)


def _message(content: list[dict], stop_reason: str = "end_turn") -> BetaMessage:
    return BetaMessage.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 900, "output_tokens": 60},
        }
    )


def test_answer_keeps_text_and_citations_and_skips_thinking() -> None:
    citation = {
        "type": "search_result_location",
        "cited_text": "Moa mais grosso",
        "search_result_index": 0,
        "source": "cafe/extracao.md#amargor",
        "title": "Extração do café > Amargor",
        "start_block_index": 0,
        "end_block_index": 1,
    }
    response = _message(
        [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": "Moa mais grosso.", "citations": [citation]},
            {"type": "text", "text": " Só isso.", "citations": None},
        ]
    )

    answer = parse_response(response)

    assert answer.text == "Moa mais grosso. Só isso."
    assert [part.text for part in answer.parts] == ["Moa mais grosso.", " Só isso."]
    assert answer.parts[0].citations[0].source == "cafe/extracao.md#amargor"
    assert answer.parts[1].citations == []
    assert (answer.input_tokens, answer.output_tokens) == (900, 60)
    assert answer.stop_reason == "end_turn"


def test_a_refusal_raises_instead_of_returning_empty_text() -> None:
    with pytest.raises(AnswerRefusedError):
        parse_response(_message([], stop_reason="refusal"))
