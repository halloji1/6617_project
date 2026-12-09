"""Training, sampling, and evaluation for any model(Q, A, B, t) -> omega.

Matrices on SO(n) use float64 for accuracy; networks use float32.
"""

import copy
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import metrics
from data import relabel, stack
from geometry import (
    interpolate,
    project_to_permutation,
    sample_so,
    sample_start_and_generator,
    to_signed_permutation,
)
from integrators import exponential_step
from losses import compute_losses


def make_path(batch, device="cpu", generator=None, target_strategy="fixed"):
    """One random path per sample, observed at one random time."""
    P_signed = to_signed_permutation(batch["P"])
    Q0, omega = sample_start_and_generator(
        P_signed, generator=generator, target_strategy=target_strategy)
    t = torch.rand(len(Q0), 1, dtype=Q0.dtype, generator=generator)  # [batch, 1]
    path = {"A": batch["A"], "B": batch["B"], "Qt": interpolate(Q0, omega, t),
            "omega": omega, "t": t}
    return {key: value.float().to(device) for key, value in path.items()}


def predict(model, path):
    return model(path["Qt"], path["A"], path["B"], path["t"])


def flow_matching_loss(model, batch, config):
    path = make_path(batch, config["device"])
    # The mean over batch and matrix entries is the 1/(B n^2) normalization.
    return (predict(model, path) - path["omega"]).square().mean()


def train_one_epoch(model, dataloader, optimizer, config):
    """Run one epoch and return the per-sample mean of every loss component."""
    model.train()
    totals, num_samples = {}, 0
    for batch in dataloader:
        if config.get("relabel", False):
            batch = relabel(batch)  # endless training pairs from the same structures
        path = make_path(batch, config["device"],
                         target_strategy=config.get("target_strategy", "fixed"))
        losses = compute_losses(predict(model, path), path, config)
        optimizer.zero_grad()
        losses["total"].backward()
        optimizer.step()

        batch_size = len(batch["A"])
        for name, loss in losses.items():
            totals[name] = totals.get(name, 0.0) + loss.item() * batch_size
        num_samples += batch_size
    return {name: total / num_samples for name, total in totals.items()}


def fit(model, train_samples, config, val_set=None, run_dir=None):
    """Train a model and return its history.

    With val_set, the parameters with the lowest validation flow matching loss
    are restored at the end. With run_dir, checkpoints are written there, and an
    interrupted run continues exactly where its last checkpoint stopped.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    loader = DataLoader(train_samples, batch_size=config["batch_size"], shuffle=True)
    history, best_loss, best_state, start = [], float("inf"), None, 1

    last_path = Path(run_dir) / "checkpoint_last.pt" if run_dir is not None else None
    if last_path is not None and last_path.exists():
        saved = torch.load(last_path, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history, best_loss = saved["history"], saved["best_val_loss"]
        best_state, start = saved["best_model"], saved["epoch"] + 1
        torch.set_rng_state(saved["torch_rng"])
        print(f"resumed after epoch {start - 1}", flush=True)

    for epoch in range(start, config["epochs"] + 1):
        record = {"epoch": epoch, **train_one_epoch(model, loader, optimizer, config)}
        if val_set is not None and epoch % config.get("val_every", 10) == 0:
            record["val"] = held_out_loss(model, val_set)["flow_matching_loss"]
            if record["val"] < best_loss:
                best_loss = record["val"]
                best_state = copy.deepcopy(model.state_dict())
        history.append(record)
        if last_path is not None and (epoch % 100 == 0 or epoch == config["epochs"]):
            checkpoint = {
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "global_step": epoch * len(loader), "history": history,
                "best_model": best_state, "best_val_loss": best_loss,
                "torch_rng": torch.get_rng_state(), "config": config,
            }
            torch.save(checkpoint, last_path.with_suffix(".tmp"))
            last_path.with_suffix(".tmp").replace(last_path)  # never half-written
            if epoch % 1000 == 0:
                torch.save(checkpoint, last_path.with_name(f"checkpoint_epoch{epoch}.pt"))
            print(f"epoch {epoch} loss {record['total']:.4f} best val {best_loss:.4f}", flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    if run_dir is not None:
        torch.save({"model": model.state_dict(), "best_val_loss": best_loss, "config": config},
                   Path(run_dir) / "checkpoint_best.pt")
    return history


@torch.no_grad()
def integrate_flow(model, A, B, config, Q0=None, step=exponential_step,
                   model_dtype=torch.float32):
    """Integrate the learned flow from t=0 to t=1 on a batch of graph pairs."""
    model.eval()
    device = config["device"]
    A, B = A.to(device), B.to(device)
    if Q0 is None:
        Q0 = sample_so(A.shape[-1], len(A))
    Q = Q0.to(device, torch.float64)

    num_steps = config["integration_steps"]
    dt = 1.0 / num_steps
    for k in range(num_steps):
        t = torch.full((len(A), 1), k * dt, dtype=torch.float64, device=device)
        omega = model(Q.to(model_dtype), A.to(model_dtype), B.to(model_dtype), t.to(model_dtype))
        Q = step(Q, omega.double(), dt)

    return Q


def sample(model, A, B, config, Q0=None, step=exponential_step, model_dtype=torch.float32):
    """Return the integrated state and its Hungarian projection, both [batch, n, n]."""
    Q = integrate_flow(model, A, B, config, Q0, step, model_dtype)
    return Q, project_to_permutation(Q).to(A.dtype)


def make_eval_set(samples, seed, paths_per_sample=4, target_strategy="fixed"):
    """Fixed evaluation data: graph pairs, initial states, and loss paths.

    Sharing it between models means they see identical starts and times.
    """
    generator = torch.Generator().manual_seed(seed)
    batch = stack(samples)
    repeated = {key: M.repeat_interleave(paths_per_sample, dim=0) for key, M in batch.items()}
    return {
        **batch,
        "Q0": sample_so(batch["A"].shape[-1], len(samples), generator),
        "path": make_path(repeated, generator=generator, target_strategy=target_strategy),
    }


@torch.no_grad()
def held_out_loss(model, eval_set, condition=None):
    """Flow matching loss on the fixed paths, overall and by quarter of time.

    condition=(A, B), one graph pair per sample, replaces the true graphs.
    """
    model.eval()
    path = dict(eval_set["path"])
    if condition is not None:
        repeats = len(path["A"]) // len(condition[0])
        path["A"], path["B"] = (M.repeat_interleave(repeats, dim=0) for M in condition)
    device = next(model.parameters(), path["A"]).device
    path = {key: value.to(device) for key, value in path.items()}
    errors = (predict(model, path) - path["omega"]).square().mean(dim=(-2, -1))
    quarter = (path["t"].flatten() * 4).long().clamp(max=3)
    return {
        "flow_matching_loss": errors.mean().item(),
        "loss_by_time_quarter": [errors[quarter == q].mean().item() for q in range(4)],
    }


def evaluate(model, eval_set, config, condition=None):
    """All metrics on a fixed evaluation set. P is used only for scoring."""
    A, B, P_true = eval_set["A"], eval_set["B"], eval_set["P"]
    A_in, B_in = (A, B) if condition is None else condition
    Q_final, P_pred = sample(model, A_in, B_in, config, Q0=eval_set["Q0"])
    Q_final, P_pred = Q_final.cpu(), P_pred.cpu()
    valid = metrics.valid_solution_rate(A, B, P_pred)
    P_signed = to_signed_permutation(P_true)
    return {
        **held_out_loss(model, eval_set, condition),
        "valid_solution_rate": valid,
        "valid_standard_error": (valid * (1 - valid) / len(A)) ** 0.5,
        "exact_match_accuracy": metrics.exact_match_accuracy(P_pred, P_true),
        "node_matching_accuracy": metrics.node_matching_accuracy(P_pred, P_true),
        "graph_matching_error": metrics.graph_matching_error(A, B, P_pred).mean().item(),
        "endpoint_error": metrics.endpoint_error(Q_final, P_signed).mean().item(),
        "signed_permutation_distance":
            metrics.signed_permutation_distance(Q_final, P_pred).mean().item(),
        "max_orthogonality_error": metrics.orthogonality_error(Q_final).max().item(),
        "num_samples": len(A),
    }
