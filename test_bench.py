import numpy as np
import torch

import neural_view
import track_versions as tv
import tune


def card(method, rank, scores, retention):
    s = np.array(scores, float)
    return {"method": method, "rank": rank, "task": s.mean(), "_task": s, "retention": retention}


def test_forgetful_version_cannot_win():
    good, forgot = card("lora", 8, [80, 90, 70], .95), card("lora", 32, [100, 100, 100], .4)
    assert tune.choose([good, forgot], .9)[0] is good
    assert tune.choose([forgot], .9)[0] is None


def test_tie_goes_to_smaller_then_simpler():
    a, b, c = (card(m, r, [100, 90, 95, 100], 1) for m, r in (("lora", 16), ("dora", 8), ("lora", 8)))
    assert tune.choose([a, b, c], .9)[0] is c


def test_near_copies_of_tests_are_dropped():
    ask = lambda q: {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": "x"}]}
    test = {"messages": [{"role": "user", "content": "How do I reset my password today?"}]}
    other = [ask(f"{a} {b} {i}") for i, (a, b) in enumerate(zip(
        ["What colour is the", "When does the shop", "Why did my order"] * 40, ["sky", "door open", "arrive late", "boat"] * 30))]
    copies = [ask("how do I reset my password today"), ask("How do I reset my password, please, today?")]
    keep, leaks = tune.drop_leaks(copies + other, [test], .8)
    assert leaks == copies and keep == other


def test_weight_measures_match_full_matrices():
    torch.manual_seed(0)
    make = lambda: {f"m.layers.{l}.{p}": (torch.randn(3, 8).double(), torch.randn(8, 3).double())
                    for l in range(2) for p in ("self_attn.q_proj", "self_attn.o_proj", "mlp.up_proj", "mlp.down_proj")}
    x, y = make(), make()
    full = lambda ad: torch.cat([(b @ a).flatten() for a, b in ad.values()])
    size, step, cosine, _, _ = tv.weight_metrics([x, y], [0])
    assert np.isclose(size[0], full(x).norm()) and np.isclose(step[1], (full(y) - full(x)).norm())
    assert np.isclose(cosine[0, 1], torch.cosine_similarity(full(x), full(y), dim=0))
    m = neural_view.measure([x])
    name = lambda i: f"m.layers.{m['nodes'][i][0]}.{m['parts'][m['nodes'][i][1]]}"
    for i, j, v in m["links"]:
        (a1, b1), (a2, b2) = x[name(i)], x[name(j)]
        assert np.isclose(((b2 @ a2) @ (b1 @ a1)).norm(), v, rtol=.01)


def test_split_separates_direction_from_magnitude():
    import decompose
    old = torch.tensor([[3.0, 0.0], [0.0, 2.0]])
    new = torch.tensor([[0.0, 6.0], [0.0, 3.0]])  # row 1 turns 90 degrees and doubles, row 2 only grows by half
    turn, scale, direction, magnitude = decompose.split(old, new)
    assert torch.allclose(turn, torch.tensor([90.0, 0.0]), atol=.1)
    assert torch.allclose(scale, torch.tensor([100.0, 50.0]))
    assert torch.allclose(direction, torch.tensor([[0.0, 3.0], [0.0, 2.0]]))
    assert torch.allclose(magnitude, torch.tensor([[6.0, 0.0], [0.0, 3.0]]))
