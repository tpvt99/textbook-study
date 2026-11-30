"""Build the daily review queue (design doc §5.2): prioritise, cap, interleave."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from .store import CardRow


def interleave(cards: Sequence[CardRow]) -> list[CardRow]:
    """Greedy reorder so consecutive cards differ in topic whenever possible.

    Picks, at each position, the highest-priority remaining card whose topic differs from the
    previous one, preferring the topic with the most remaining cards when needed to avoid
    being left with a run of one topic at the end.
    """
    remaining = list(cards)
    out: list[CardRow] = []
    while remaining:
        prev = out[-1].topic if out else None
        counts: dict[str, int] = {}
        for c in remaining:
            counts[c.topic] = counts.get(c.topic, 0) + 1
        max_count = max(counts.values())
        others = len(remaining) - max_count
        candidates = [c for c in remaining if c.topic != prev]
        if not candidates:
            pick = remaining[0]
        elif max_count > others + 1 and any(c.topic != prev and counts[c.topic] == max_count for c in remaining):
            # the dominant topic must be placed now or it will end up adjacent to itself later
            pick = next(c for c in remaining if c.topic != prev and counts[c.topic] == max_count)
        else:
            pick = candidates[0]
        remaining.remove(pick)
        out.append(pick)
    return out


def build_queue(due: Iterable[CardRow], *, limit: int = 40, deprioritised_topics: frozenset[str] = frozenset()) -> list[CardRow]:
    """Priority: flagged (confident errors) first, then most overdue; recently-exercised
    prerequisite topics last (implicit review, P2b). Capped at ``limit``, then interleaved."""
    if limit < 1:
        raise ValueError("limit must be >= 1")
    ranked = sorted(
        due,
        key=lambda c: (c.flag != "hypercorrect", c.topic in deprioritised_topics, c.due, c.card_uid),
    )
    return interleave(ranked[:limit])
