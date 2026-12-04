import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

import pytest

import data
from features import matching_residual, node_features, structural_cost
from geometry import project_to_permutation, sample_so
from losses import endpoint_losses
from metrics import endpoint_error, signed_permutation_distance
from models import DoubleBracketFM
from pipeline import evaluate, make_eval_set, make_path

SPLIT = {"n": 6, "edge_probability": 0.5, "num_train": 20, "num_val": 10, "num_test": 10,
         "seed_data": 0, "dataset": "general", "split": "structure"}


def random_batch(n=5, size=16):
    generator = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    return data.stack([data.make_graph_pair(n, 0.5, generator) for _ in range(size)])


def test_graph_codes_use_the_permutation_convention():
    A = random_batch()["A"][0]
    perms = data.all_permutations(5)
    codes = data.graph_codes(A, perms)
    for p, code in list(zip(perms, codes))[:30]:
        P = torch.eye(5)[p]
        assert data.graph_codes(P @ A @ P.T, perms[:1])[0] == code


def test_automorphism_counts():
    perms = data.all_permutations(4)
    complete = 1 - torch.eye(4)
    path = torch.diag(torch.ones(3), 1) + torch.diag(torch.ones(3), -1)
    assert data.canonical_code_and_automorphisms(complete, perms)[1] == 24
    assert data.canonical_code_and_automorphisms(path, perms)[1] == 2


@pytest.mark.parametrize("dataset", ["general", "unique"])
def test_splits(dataset):
    n = 7 if dataset == "unique" else 6
    splits = data.make_splits({**SPLIT, "n": n, "dataset": dataset})
    perms = data.all_permutations(n)
    info = [[data.canonical_code_and_automorphisms(s["A"], perms) for s in part]
            for part in splits]
    assert [len(part) for part in splits] == [20, 10, 10]
    structures = [{code for code, _ in part} for part in info]
    assert not (structures[0] & structures[1] or structures[0] & structures[2]
                or structures[1] & structures[2])
    if dataset == "unique":
        assert all(count == 1 for part in info for _, count in part)


def test_relabel_keeps_structures_and_the_convention():
    batch = random_batch()
    new = data.relabel(batch)
    assert torch.equal(new["B"], new["P"] @ new["A"] @ new["P"].transpose(1, 2))
    perms = data.all_permutations(5)
    for old_A, new_A in zip(batch["A"], new["A"]):
        assert (data.canonical_code_and_automorphisms(old_A, perms)
                == data.canonical_code_and_automorphisms(new_A, perms))


def test_features_follow_the_permutation():
    batch = random_batch()
    A, B, P = batch["A"], batch["B"], batch["P"]
    assert torch.equal(node_features(B), P @ node_features(A))
    cost = structural_cost(A, B, torch.ones(3))
    assert (cost[P == 1] == 0).all()  # rows index B, columns index A
    assert (matching_residual(P, A, B) == 0).all()
    generator_signs = torch.sign(torch.randn(len(P), 1, 5))
    assert torch.equal(matching_residual(P * generator_signs, A, B), torch.zeros_like(A))


def test_endpoint_losses_vanish_for_the_true_generator():
    path = make_path(random_batch())
    graph, perm = endpoint_losses(path["omega"], path["Qt"], path["t"], path["A"], path["B"])
    assert graph < 1e-6 and abs(perm) < 1e-5


def test_endpoint_losses_have_finite_gradients():
    path = make_path(random_batch())
    omega = (0.5 * path["omega"]).requires_grad_()
    sum(endpoint_losses(omega, path["Qt"], path["t"], path["A"], path["B"])).backward()
    assert torch.isfinite(omega.grad).all() and omega.grad.abs().sum() > 0


def test_distances():
    Q = sample_so(5, 8)
    P = project_to_permutation(Q)
    S = P * torch.sign(Q)
    assert torch.allclose(signed_permutation_distance(S, P), torch.zeros(8).double())
    assert torch.allclose(endpoint_error(Q, S), signed_permutation_distance(Q, P))


@pytest.mark.parametrize("model_type", ["direct", "double_bracket", "hybrid"])
@pytest.mark.parametrize("conditioning", ["raw", "structural", "structural_and_residual"])
def test_model_variants_are_skew(model_type, conditioning):
    path = make_path(random_batch())
    model = DoubleBracketFM(5, model_type=model_type, conditioning=conditioning)
    omega = model(path["Qt"], path["A"], path["B"], path["t"])
    assert omega.shape == (16, 5, 5)
    assert torch.allclose(omega, -omega.transpose(1, 2), atol=1e-6)


def test_pure_bracket_sign_equivariance():
    # Q and QD share the same X, so Omega(QD) = D^T Omega(Q) D.
    path = make_path(random_batch())
    model = DoubleBracketFM(5, model_type="double_bracket")
    D = torch.diag(torch.tensor([-1.0, 1, -1, 1, 1]))
    args = (path["A"], path["B"], path["t"])
    assert torch.allclose(model(path["Qt"] @ D, *args), D @ model(path["Qt"], *args) @ D,
                          atol=1e-5)


def test_oracle_recovers_the_permutation():
    samples = [dict(zip("ABP", values)) for values in zip(*random_batch().values())]
    eval_set = make_eval_set(samples, seed=0, paths_per_sample=1)
    from geometry import skew_matrix_log, to_signed_permutation
    target = to_signed_permutation(eval_set["P"])
    omega = skew_matrix_log(eval_set["Q0"].transpose(1, 2) @ target)

    class Oracle(torch.nn.Module):
        def forward(self, Q, A, B, t):
            return omega

    result = evaluate(Oracle(), eval_set, {"device": "cpu", "integration_steps": 20})
    assert result["exact_match_accuracy"] == result["valid_solution_rate"] == 1
    assert result["endpoint_error"] < 1e-7
