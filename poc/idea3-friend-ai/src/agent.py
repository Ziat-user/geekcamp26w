"""FriendChatAgent: ties together 3-layer memory, Knowledge Gate, Local LLM, and pacing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from .knowledge_gate import (
    GateAnalysis,
    analyze_turn,
    auto_extract_memories,
    build_system_prompt,
)
from .llm import GenerationResult
from .memory import ThreeLayerMemory
from .pacing import ChatStyleReport, inspect_and_clean_response, split_into_bubbles


class LLMBackend(Protocol):
    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 120,
        temperature: float = 0.85,
        top_p: float = 0.92,
        repetition_penalty: float = 1.08,
        seed: int | None = None,
    ) -> GenerationResult: ...


@dataclass
class AgentTurnResult:
    raw_text: str
    clean_text: str
    bubbles: list[str]
    analysis: GateAnalysis
    style_report: ChatStyleReport
    gen_result: GenerationResult
    memory_updates: list[str] = field(default_factory=list)
    system_prompt: str = ""


class FriendChatAgent:
    """Conversational friend agent with bounded knowledge and 3-layer memory."""

    def __init__(
        self,
        llm: LLMBackend,
        memory: ThreeLayerMemory,
        use_knowledge_gate: bool = True,
        max_history_turns: int = 6,
    ) -> None:
        self.llm = llm
        self.memory = memory
        self.use_knowledge_gate = use_knowledge_gate
        self.max_history_turns = max_history_turns
        self.history: list[dict[str, str]] = []
        self._last_assistant_text: str = ""
        self._last_unknown_terms: list[str] = []

    def clear_history(self) -> None:
        """Reset short-term chat window while keeping persistent 3-layer SQLite memory."""
        self.history.clear()
        self._last_assistant_text = ""
        self._last_unknown_terms = []

    def respond(
        self,
        user_text: str,
        max_new_tokens: int = 110,
        temperature: float = 0.85,
        seed: int | None = None,
    ) -> AgentTurnResult:
        # 1. Update persistent memory from incoming user utterance (core / facts / jokes)
        memory_updates: list[str] = []
        created_fact_ids: set[int] = set()
        if self.use_knowledge_gate:
            extraction = auto_extract_memories(
                user_text=user_text,
                last_assistant_text=self._last_assistant_text,
                last_unknown_terms=self._last_unknown_terms,
                memory=self.memory,
            )
            memory_updates = extraction.notes
            created_fact_ids = extraction.created_fact_ids

        # 2. Analyze vibe, unknown words, and retrieve 3-layer memory
        #    When gate is disabled, keep retrieval strictly read-only.
        #    Never reinforce facts that were just created in this exact turn.
        analysis = analyze_turn(
            user_text,
            self.memory,
            reinforce=self.use_knowledge_gate,
            exclude_reinforce_ids=created_fact_ids,
        )
        system_prompt = build_system_prompt(
            analysis, use_knowledge_gate=self.use_knowledge_gate
        )

        # 3. Assemble bounded conversation window
        recent = (
            self.history[-(self.max_history_turns * 2) :]
            if self.max_history_turns > 0
            else []
        )
        messages = (
            [{"role": "system", "content": system_prompt}]
            + recent
            + [{"role": "user", "content": user_text}]
        )

        # 4. Generate reply
        gen_result = self.llm.generate(
            messages=messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            seed=seed,
        )

        clean_text, style_report = inspect_and_clean_response(gen_result.text)
        bubbles = split_into_bubbles(clean_text, max_bubbles=3)

        # 5. Mark used inside jokes and update bounded short-term state
        if self.use_knowledge_gate:
            for j in analysis.matched_jokes:
                if j.trigger_word in user_text or j.trigger_word in clean_text:
                    self.memory.mark_joke_used(j.id)

        if self.max_history_turns > 0:
            self.history.append({"role": "user", "content": user_text})
            self.history.append({"role": "assistant", "content": clean_text})
            max_entries = self.max_history_turns * 2
            if len(self.history) > max_entries:
                self.history = self.history[-max_entries:]
        self._last_assistant_text = clean_text
        self._last_unknown_terms = list(analysis.unknown_terms)

        return AgentTurnResult(
            raw_text=gen_result.text,
            clean_text=clean_text,
            bubbles=bubbles,
            analysis=analysis,
            style_report=style_report,
            gen_result=gen_result,
            memory_updates=memory_updates,
            system_prompt=system_prompt,
        )
