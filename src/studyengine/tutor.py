"""Tutor chat backends (design doc §5.6).

``AgentSDKTutor`` runs the Claude Agent SDK in this repository with read-only tools.
It needs ANTHROPIC_API_KEY (or a cloud provider configured via CLAUDE_CODE_USE_BEDROCK /
CLAUDE_CODE_USE_VERTEX / CLAUDE_CODE_USE_FOUNDRY): Anthropic does not permit Agent SDK
apps to use a claude.ai subscription login. Without one, ``UnavailableTutor`` tells the
learner how to continue the same conversation in Claude Code in the terminal.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

PROVIDER_ENV = ("ANTHROPIC_API_KEY", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY")
DEFAULT_MODEL = "claude-opus-5-5"
MAX_MESSAGE_CHARS = 8000


@dataclass(frozen=True)
class TutorContext:
    """Built server-side from the database; never trusted from the browser."""

    book: str
    book_title: str
    topic: str | None = None
    topic_title: str | None = None
    step_id: str | None = None
    question_id: str | None = None
    question_prompt: str | None = None
    attempted: bool | None = None
    pages: tuple[int, int] | None = None

    def render(self) -> str:
        lines = [f"book: {self.book} ({self.book_title})"]
        if self.topic:
            lines.append(f"topic: {self.topic} ({self.topic_title})")
        if self.pages:
            lines.append(f"textbook pages: {self.pages[0]}-{self.pages[1]}")
        if self.step_id:
            lines.append(f"lesson step: {self.step_id}")
        if self.question_id:
            lines.append(f"current question: {self.question_id}")
            if self.question_prompt:
                lines.append(f"question prompt: {self.question_prompt}")
            lines.append(f"attempted: {'yes' if self.attempted else 'no'}")
        return "\n".join(lines)


def chat_prompt(rules: str, ctx: TutorContext, message: str) -> str:
    """Prompt to paste into any Claude chat: the tutor rules travel with the question.
    Must match chatPrompt() in web/static/engine/engine.js (the static site builds the same text)."""
    return (f"You are my tutor for a textbook study session. Follow these rules exactly:\n\n{rules.strip()}\n\n"
            f"[context]\n{ctx.render()}\n[/context]\n\n{message}")


def terminal_prompt(ctx: TutorContext, message: str) -> str:
    """Prompt the learner can paste into Claude Code to continue in the terminal."""
    return f"/study tutor\n\n[context]\n{ctx.render()}\n[/context]\n\n{message}"


class TutorBackend(Protocol):
    name: str
    available: bool

    def stream(self, conversation_id: str, message: str, ctx: TutorContext) -> AsyncIterator[str]: ...


class UnavailableTutor:
    name = "unavailable"
    available = False

    async def stream(self, conversation_id: str, message: str, ctx: TutorContext) -> AsyncIterator[str]:
        yield (
            "The in-browser tutor needs an API key (`ANTHROPIC_API_KEY`), which is billed per use.\n\n"
            "**Continue in the terminal instead:** click *Copy for terminal* and paste it into Claude Code "
            "in this repo, which uses your Claude Code session."
        )


class AgentSDKTutor:
    """One Claude Agent SDK client per conversation, kept alive for follow-ups."""

    name = "agent-sdk"
    available = True

    def __init__(self, repo_root: Path, rules_path: Path, model: str | None = None,
                 max_budget_usd: float = 0.50, max_conversations: int = 8):
        self.repo_root = repo_root
        self.rules = rules_path.read_text(encoding="utf-8")
        self.model = model or os.environ.get("STUDY_TUTOR_MODEL", DEFAULT_MODEL)
        self.max_budget_usd = max_budget_usd
        self.max_conversations = max_conversations
        self._clients: dict[str, object] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def _options(self):
        from claude_agent_sdk import ClaudeAgentOptions

        return ClaudeAgentOptions(
            cwd=str(self.repo_root),
            system_prompt=self.rules,
            model=self.model,
            tools=["Read", "Glob", "Grep"],          # read-only: the tutor can't change progress
            allowed_tools=["Read", "Glob", "Grep"],
            setting_sources=[],                       # predictable: no user hooks/settings
            include_partial_messages=True,
            max_turns=8,
            max_budget_usd=self.max_budget_usd,       # per-conversation spending cap
        )

    async def _client(self, conversation_id: str):
        from claude_agent_sdk import ClaudeSDKClient

        if conversation_id not in self._clients:
            if len(self._clients) >= self.max_conversations:  # drop the oldest conversation
                old_id = next(iter(self._clients))
                old = self._clients.pop(old_id)
                self._locks.pop(old_id, None)
                await old.disconnect()
            client = ClaudeSDKClient(options=self._options())
            await client.connect()
            self._clients[conversation_id] = client
        return self._clients[conversation_id]

    async def stream(self, conversation_id: str, message: str, ctx: TutorContext) -> AsyncIterator[str]:
        from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock
        from claude_agent_sdk.types import StreamEvent

        message = message[:MAX_MESSAGE_CHARS]
        lock = self._locks.setdefault(conversation_id, asyncio.Lock())
        async with lock:
            client = await self._client(conversation_id)
            await client.query(f"[context]\n{ctx.render()}\n[/context]\n\n{message}")
            streamed = False
            async for msg in client.receive_response():
                if isinstance(msg, StreamEvent):
                    ev = msg.event or {}
                    delta = ev.get("delta") or {}
                    if ev.get("type") == "content_block_delta" and delta.get("type") == "text_delta":
                        streamed = True
                        yield delta.get("text", "")
                elif isinstance(msg, AssistantMessage) and not streamed:
                    for block in msg.content:
                        if isinstance(block, TextBlock):
                            yield block.text
                elif isinstance(msg, ResultMessage) and msg.is_error:
                    yield f"\n\n_(tutor error: {msg.subtype})_"

    async def aclose(self) -> None:
        for client in self._clients.values():
            await client.disconnect()
        self._clients.clear()


def make_tutor(repo_root: Path) -> TutorBackend:
    rules = repo_root / "tutor" / "TUTOR_RULES.md"
    if any(os.environ.get(k) for k in PROVIDER_ENV) and rules.is_file():
        return AgentSDKTutor(repo_root, rules)
    return UnavailableTutor()
