"""Tests of the v4 networks: no future, same start as the network they extend, sensor finds a period."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))  # -> src/training

import torch

from gen.pattern.common import SL_GRID
from gen.pattern.lag_model import MIN_LAG, BothWaysNet, DuoNet, LagFeatures, LagNet
from gen.pattern.pattern_model import build_pattern


def _lagnet() -> tuple:
    """A PatternNet and a LagNet started from its weights."""
    torch.manual_seed(0)
    base = build_pattern("tiny").eval()
    net = LagNet(base.cfg).eval()
    net.load_state_dict(base.state_dict(), strict=False)
    return base, net


def test_starts_equal_to_the_extended_network():
    base, net = _lagnet()
    x = torch.rand(1, 1200, 80) * 4
    with torch.no_grad():
        assert torch.equal(base(x), net(x))


def test_no_future():
    """Changing the input after frame n never changes outputs up to n (over a comparison-chunk border too)."""
    _, net = _lagnet()
    torch.nn.init.normal_(net.extra_out.weight)
    torch.nn.init.normal_(net.lag_to_slow.weight)
    x = torch.rand(1, 1400, 80) * 4
    for n in (501, 1024, 1100):
        y = x.clone()
        y[:, n:] = torch.rand(1, 1400 - n, 80) * 4
        with torch.no_grad():
            a, b = net(x), net(y)
        assert torch.allclose(a[:, :, :n], b[:, :, :n], atol=1e-4)
        assert not torch.allclose(a[:, :, n + 16 :], b[:, :, n + 16 :], atol=1e-2)


def test_sensor_peaks_at_the_period():
    s = LagFeatures()((torch.rand(1, 43, 80) * 4).repeat(1, 20, 1))[0, :, -1]
    assert ((s.argmax(1) + MIN_LAG) % 43 == 0).all() and (s.amax(1) > 0.99).all()


def test_duo_takes_the_grid_from_its_own_network():
    base, _ = _lagnet()
    duo = DuoNet(base.cfg, base.cfg).eval()
    x = torch.rand(1, 640, 80)
    with torch.no_grad():
        out = duo(x)
        assert torch.equal(out[:, SL_GRID], duo.grid(x)[:, SL_GRID])
        assert torch.equal(out[:, SL_GRID.stop :], duo.pattern(x)[:, SL_GRID.stop :])


def test_both_ways_sees_the_future_and_lines_up():
    """The teacher reacts to later input; a click changes its outputs around the same moment, not mirrored."""
    torch.manual_seed(1)
    net = BothWaysNet(build_pattern("tiny").cfg, suspense=True).eval()
    x = torch.rand(1, 800, 80)
    y = x.clone()
    y[:, 600:604] += 3
    with torch.no_grad():
        d = (net(x) - net(y)).abs().sum(1)[0]
    assert d[300:590].max() > 1e-4 and 560 < int(d.argmax()) < 640
