import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

from data import make_graph_pair
from geometry import sample_so
from metrics import orthogonality_error
from models import DoubleBracketFM
from pipeline import flow_matching_loss, sample

N, BATCH = 4, 8
CONFIG = {"device": "cpu", "integration_steps": 10}


def setup():
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    pairs = [make_graph_pair(N, 0.5, generator) for _ in range(BATCH)]
    batch = {key: torch.stack([s[key] for s in pairs]) for key in ("A", "B", "P")}
    return DoubleBracketFM(N), batch


def test_output_shape_and_skew_symmetry():
    model, batch = setup()
    Q = sample_so(N, BATCH).float()
    omega = model(Q, batch["A"], batch["B"], torch.rand(BATCH, 1))
    assert omega.shape == (BATCH, N, N)
    assert torch.allclose(omega, -omega.transpose(1, 2), atol=1e-6)


def test_loss_and_gradients_are_finite():
    model, batch = setup()
    loss = flow_matching_loss(model, batch, CONFIG)
    loss.backward()
    assert torch.isfinite(loss)
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_sampling_preserves_structure():
    model, batch = setup()
    Q0 = sample_so(N, BATCH)
    Q, P = sample(model, batch["A"], batch["B"], CONFIG, Q0=Q0)
    assert orthogonality_error(Q).max() < 1e-6
    assert (P.sum(dim=1) == 1).all() and (P.sum(dim=2) == 1).all()
    # The same start gives the same result.
    assert torch.equal(Q, sample(model, batch["A"], batch["B"], CONFIG, Q0=Q0)[0])
