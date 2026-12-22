import numpy as np
import pytest

torch = pytest.importorskip("torch")

from engram_glimmer.adapter import GraftAdapter, TableModule, readout_map, runtime_tensors


def make_module(seed=0, d_rec=24, d_donor=16, d_in=32, rank=4):
    gen = torch.Generator().manual_seed(seed)
    module = TableModule(torch.randn(d_donor, d_in, generator=gen), torch.randn(d_rec, d_donor, generator=gen), rank, "q")
    return module, gen


def test_untrained_adapter_changes_nothing():
    module, gen = make_module()
    x, e = torch.randn(5, 24, generator=gen), torch.randn(5, 32, generator=gen)
    out = GraftAdapter({"14": module})(x, {"14": e}, torch.ones(5))
    assert torch.equal(out, x)


def test_masked_positions_are_untouched():
    module, gen = make_module()
    with torch.no_grad():
        module.alpha.fill_(0.7)
    x, e = torch.randn(6, 24, generator=gen), torch.randn(6, 32, generator=gen)
    keep = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 1.0])
    out = GraftAdapter({"1": module})(x, {"1": e}, keep)
    assert torch.equal(out[keep == 0], x[keep == 0])
    assert not torch.equal(out[keep == 1], x[keep == 1])


def test_centered_value_averages_to_zero():
    module, gen = make_module()
    e = torch.randn(200, 32, generator=gen)
    with torch.no_grad():
        module.u_mean.copy_(module.unit_value(e).mean(0))
    assert float(module.value(e).mean(0).abs().max()) < 1e-5


def test_runtime_tensors_reproduce_the_module():
    """The folded tensors, used the way the llama.cpp graph uses them, give the module's output."""
    module, gen = make_module(seed=3)
    with torch.no_grad():
        module.alpha.fill_(0.4)
        module.s.fill_(1.7)
        module.b.fill_(-0.3)
        module.u_mean.copy_(torch.randn(16, generator=gen) * 0.1)
    x, e = torch.randn(7, 24, generator=gen), torch.randn(7, 32, generator=gen)
    keep = torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0])
    want = GraftAdapter({"14": module})(x, {"14": e}, keep).detach().numpy()

    t = runtime_tensors(module)
    rms_norm = lambda a: a / np.sqrt((a**2).mean(-1, keepdims=True) + 1e-6)
    xn, en = x.numpy(), e.numpy()
    v = rms_norm(en @ t["value.weight"].T) @ t["readout.weight"].T + t["readout.bias"]
    dot = ((rms_norm(xn) @ t["gate_h.weight"].T) * (rms_norm(en) @ t["gate_e.weight"].T)).sum(-1) + t["gate_b.weight"]
    gate = 1.0 / (1.0 + np.exp(-dot))
    got = xn + (gate * keep.numpy())[:, None] * v
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)


def test_readout_map_recovers_a_linear_relation():
    rng = np.random.default_rng(0)
    e_r = rng.standard_normal((300, 12))
    q_true = rng.standard_normal((12, 8))
    e_d = e_r @ q_true
    pairs = np.stack([np.arange(300), np.arange(300)], axis=1)
    q = readout_map(e_r.astype(np.float32), e_d.astype(np.float32), pairs, ridge=1e-8)
    np.testing.assert_allclose(q, q_true, rtol=1e-2, atol=1e-2)
