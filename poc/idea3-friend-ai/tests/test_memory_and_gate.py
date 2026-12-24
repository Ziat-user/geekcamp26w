"""Unit tests for 3-layer memory, Knowledge Gate, and chat pacing (no GPU required)."""

from __future__ import annotations

import math
import pytest

from src.agent import FriendChatAgent
from src.knowledge_gate import (
    analyze_turn,
    auto_extract_memories,
    build_system_prompt,
    extract_candidate_terms,
)
from src.llm import GenerationResult
from src.memory import ThreeLayerMemory
from src.pacing import inspect_and_clean_response, split_into_bubbles


class DummyLLM:
    def __init__(self, reply: str = "え、なにそれｗ 光あつめてビームでも出すの？") -> None:
        self.reply = reply
        self.last_messages: list[dict[str, str]] = []

    def generate(self, messages, **kwargs) -> GenerationResult:
        self.last_messages = messages
        return GenerationResult(
            text=self.reply,
            latency_sec=0.05,
            prompt_tokens=50,
            generated_tokens=20,
            vram_allocated_mb=0.0,
            vram_reserved_mb=0.0,
        )


def test_forgetting_curve_tiers() -> None:
    mem = ThreeLayerMemory(":memory:")
    mem.upsert_core("ユーザーの名前", "ケンタ", category="profile")
    mem.add_or_update_fact(
        topic="激辛ラーメン",
        detail="昨日の昼に超激辛の赤いラーメン食べた",
        fuzzy_summary="なんか辛い系の赤い食べ物の話",
        tau_hours=24.0,
    )

    # Immediately clear
    facts_now = mem.get_all_facts()
    assert len(facts_now) == 1
    assert facts_now[0].status == "clear"

    # After 30h: exp(-30/24) = 0.286 -> fuzzy!
    mem.advance_time(30.0)
    facts_fuzzy = mem.get_all_facts()
    assert len(facts_fuzzy) == 1
    assert facts_fuzzy[0].status == "fuzzy"

    # After +60h (total 90h): exp(-90/24) = 0.023 -> forgotten!
    mem.advance_time(60.0)
    assert mem.get_all_facts(include_forgotten=False) == []
    # Core memory still completely intact
    assert mem.get_all_core()[0].value == "ケンタ"
    mem.close()


def test_unknown_word_extraction_and_gate() -> None:
    mem = ThreeLayerMemory(":memory:")
    terms = extract_candidate_terms("ねえ、光合成って何？")
    assert "光合成" in terms

    analysis = analyze_turn("ねえ、光合成って何？", mem)
    assert "光合成" in analysis.unknown_terms
    prompt = build_system_prompt(analysis, use_knowledge_gate=True)
    assert "知識境界ゲート" in prompt
    assert "光合成" in prompt
    mem.close()


def test_inside_joke_registration_and_callback() -> None:
    mem = ThreeLayerMemory(":memory:")
    res = auto_extract_memories(
        user_text="そうそう目からビーム出るんだよｗ",
        last_assistant_text="え、なにそれｗ 光あつめてビームでも出すの？",
        last_unknown_terms=["光合成"],
        memory=mem,
    )
    assert any("内輪ネタ" in n for n in res.notes)
    jokes = mem.get_all_jokes()
    assert len(jokes) == 1
    assert jokes[0].trigger_word == "光合成"

    # Next day callback should match inside joke and NOT treat 光合成 or 日差 as fresh unknown
    mem.advance_time(24.0)
    analysis = analyze_turn("今日めっちゃ日差し強くて光合成しそうだわｗ", mem)
    assert analysis.vibe == "playful"
    assert len(analysis.matched_jokes) == 1
    assert "光合成" not in analysis.unknown_terms
    assert "日差" not in analysis.unknown_terms
    mem.close()


def test_questions_do_not_overwrite_memories() -> None:
    mem = ThreeLayerMemory(":memory:")
    auto_extract_memories("そういえば昨日の昼に超激辛の赤いラーメン食べたんだよね", "", [], mem)
    auto_extract_memories("あ、俺の名前はケンタな！週末に一緒にゲームやるって絶対約束ね！", "", [], mem)

    assert mem.get_all_core()[0].value  # name & promise stored
    names = {c.key: c.value for c in mem.get_all_core()}
    assert names["ユーザーの名前"] == "ケンタ"
    assert "ゲーム" in names["大事な約束"]
    assert mem.get_all_facts()[0].topic == "超激辛の赤いラーメン"

    # Recall questions (with or without ？) must NOT overwrite existing memories or create fake facts
    mem.advance_time(36.0)
    res_q1 = auto_extract_memories("俺がこの前昼に食べたやつなんだっけ？", "", [], mem)
    res_q2 = auto_extract_memories("久しぶり！俺の名前と週末の約束、ちゃんと覚えてる？", "", [], mem)
    res_q3 = auto_extract_memories("週末の約束覚えてた", "", [], mem)
    assert res_q1.notes == []
    assert res_q2.notes == []
    assert res_q3.notes == []
    facts_36h = mem.get_all_facts()
    assert len(facts_36h) == 1
    assert facts_36h[0].status == "fuzzy"
    recall_analysis = analyze_turn("俺がこの前昼に食べたやつなんだっけ？", mem)
    assert recall_analysis.is_recall_question is True
    assert recall_analysis.unknown_terms == []
    assert len(recall_analysis.matched_facts) == 1
    assert recall_analysis.matched_facts[0].status == "fuzzy"
    assert "ゲーム" in {c.key: c.value for c in mem.get_all_core()}["大事な約束"]
    mem.close()


def test_hiragana_name_and_agent_no_self_reinforce_and_bounds() -> None:
    mem = ThreeLayerMemory(":memory:")
    # Hiragana name containing 'な' must not be truncated
    auto_extract_memories("私の名前はひなたです。", "", [], mem)
    assert {c.key: c.value for c in mem.get_all_core()}["ユーザーの名前"] == "ひなた"

    # Agent must NOT reinforce a fact in the same turn it was created (tau stays 24h)
    llm = DummyLLM("へー辛そう！")
    agent = FriendChatAgent(llm=llm, memory=mem, use_knowledge_gate=True, max_history_turns=0)
    agent.respond("昨日の昼に超激辛ラーメン食べた")
    fact = mem.get_all_facts()[0]
    assert math.isclose(fact.tau_hours, 24.0)
    assert fact.recall_count == 1
    # max_history_turns=0 must not keep prior history
    assert agent.history == []

    # Disabling gate must keep memory strictly read-only (no reinforcement)
    agent_off = FriendChatAgent(llm=llm, memory=mem, use_knowledge_gate=False)
    agent_off.respond("超激辛ラーメンどうだった？")
    fact_after = mem.get_all_facts()[0]
    assert math.isclose(fact_after.tau_hours, 24.0)
    assert fact_after.recall_count == 1

    # Invalid decay values rejected cleanly
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            mem.advance_time(bad)
    mem.close()


def test_pacing_and_agent_turn() -> None:
    raw = "<think>内省</think>\n**えっ** マジ？\n- うそでしょｗ"
    clean, report = inspect_and_clean_response(raw)
    assert report.had_think_tag is True
    assert report.had_markdown is True
    assert "<think>" not in clean
    assert "**" not in clean
    bubbles = split_into_bubbles(clean)
    assert 1 <= len(bubbles) <= 3

    mem = ThreeLayerMemory(":memory:")
    llm = DummyLLM("え、なにそれｗ ビームでも出すの？")
    agent = FriendChatAgent(llm=llm, memory=mem, use_knowledge_gate=True)
    res = agent.respond("光合成って何？")
    assert res.bubbles
    assert "光合成" in res.analysis.unknown_terms
    mem.close()
