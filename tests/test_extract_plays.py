"""The Claude extractor, with a fake client. No API calls."""

from types import SimpleNamespace

import pytest

from ingestion import extract_plays as ex


class FakeClient:
    def __init__(self, stop_reason="end_turn", parsed=None):
        self.sent = None
        self.reply = SimpleNamespace(
            stop_reason=stop_reason, parsed_output=parsed,
            usage=SimpleNamespace(input_tokens=1000, output_tokens=100,
                                  cache_creation_input_tokens=0, cache_read_input_tokens=5000),
        )
        self.messages = self

    def parse(self, **kwargs):
        self.sent = kwargs
        return self.reply


def test_request_names_the_season_and_caches_the_prompt():
    client = FakeClient(parsed=ex.ExtractedPage(plays=[]))
    page, usage = ex.extract_one_page(client, "aW1n", 7, "2022-23")
    assert page.plays == []
    assert client.sent["model"] == "claude-opus-5-6"
    assert client.sent["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "2022-23" in client.sent["messages"][0]["content"][1]["text"]
    assert ex.estimate_cost(usage) == pytest.approx(0.004 + 0.001 + 0.002)


@pytest.mark.parametrize("reason", ["max_tokens", "refusal", "schema_enforcement_failed"])
def test_incomplete_answers_are_rejected(reason):
    with pytest.raises(ex.ExtractionStopped, match=reason):
        ex.extract_one_page(FakeClient(stop_reason=reason), "aW1n", 7, "2018-19")
