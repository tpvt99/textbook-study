"""Prerequisite-graph utilities. Graphs are ``{node: [prerequisites...]}`` mappings."""

from __future__ import annotations

from collections.abc import Iterable, Mapping


def find_cycle(requires: Mapping[str, Iterable[str]]) -> list[str] | None:
    """Return one cycle as a path ``[a, b, ..., a]`` or None if the graph is a DAG."""
    WHITE, GREY, BLACK = 0, 1, 2
    color = {n: WHITE for n in requires}
    stack: list[str] = []

    def visit(n: str) -> list[str] | None:
        color[n] = GREY
        stack.append(n)
        for m in requires.get(n, ()):
            if color.get(m, BLACK) == GREY:
                return stack[stack.index(m):] + [m]
            if color.get(m) == WHITE:
                found = visit(m)
                if found:
                    return found
        stack.pop()
        color[n] = BLACK
        return None

    for n in sorted(requires):
        if color[n] == WHITE:
            found = visit(n)
            if found:
                return found
    return None


def topo_order(requires: Mapping[str, Iterable[str]]) -> list[str]:
    """Prerequisites first; ties broken by the mapping's insertion order (= curriculum order)."""
    order: list[str] = []
    done: set[str] = set()

    def visit(n: str) -> None:
        if n in done:
            return
        done.add(n)
        for m in requires.get(n, ()):
            visit(m)
        order.append(n)

    for n in requires:
        visit(n)
    return order


def ancestors(requires: Mapping[str, Iterable[str]], node: str) -> set[str]:
    """All transitive prerequisites of ``node`` (excluding itself)."""
    seen: set[str] = set()
    todo = list(requires.get(node, ()))
    while todo:
        n = todo.pop()
        if n not in seen:
            seen.add(n)
            todo.extend(requires.get(n, ()))
    return seen


def depth(requires: Mapping[str, Iterable[str]]) -> dict[str, int]:
    """Longest-path depth from a root (roots have depth 0). Used for the topic-map layout."""
    memo: dict[str, int] = {}

    def d(n: str) -> int:
        if n not in memo:
            prereqs = list(requires.get(n, ()))
            memo[n] = 0 if not prereqs else 1 + max(d(m) for m in prereqs)
        return memo[n]

    return {n: d(n) for n in requires}
