from studyengine.graph import ancestors, depth, find_cycle, topo_order

G = {"a": [], "b": ["a"], "c": ["a"], "d": ["b", "c"]}


def test_no_cycle():
    assert find_cycle(G) is None


def test_cycle_found_and_closed():
    cyc = find_cycle({"a": ["c"], "b": ["a"], "c": ["b"]})
    assert cyc is not None and cyc[0] == cyc[-1] and set(cyc) == {"a", "b", "c"}


def test_self_loop():
    assert find_cycle({"a": ["a"]}) == ["a", "a"]


def test_topo_order_prereqs_first():
    order = topo_order(G)
    for n, reqs in G.items():
        for r in reqs:
            assert order.index(r) < order.index(n)


def test_ancestors_and_depth():
    assert ancestors(G, "d") == {"a", "b", "c"}
    assert ancestors(G, "a") == set()
    assert depth(G) == {"a": 0, "b": 1, "c": 1, "d": 2}
