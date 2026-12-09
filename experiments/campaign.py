"""Run management: every run has its own directory, and nothing is ever overwritten.

Layout: results/final_research/<campaign>/<experiment>/<config>/seed_<s>/<run_id>/
"""

import contextlib
import csv
import fcntl
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
FINAL = ROOT / "results" / "final_research"
ARCHIVE = FINAL / "20261203_223307"
FOLLOW_UP = ROOT / "results" / "final_controls"


def now():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def new_campaign(parent=FINAL):
    stamp, suffix = now(), 1
    path = parent / stamp
    while True:
        try:
            path.mkdir(parents=True)
            return path
        except FileExistsError:
            path = parent / f"{stamp}_{suffix:02d}"
            suffix += 1


def current_campaign():
    """The campaign named by CAMPAIGN, or the newest one."""
    if "CAMPAIGN" in os.environ:
        return FINAL / os.environ["CAMPAIGN"]
    return sorted(p for p in FINAL.iterdir() if p.is_dir())[-1]


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_fingerprint():
    digest = hashlib.sha256()
    for path in sorted([*ROOT.glob("*.py"), *(ROOT / "experiments").glob("*.py")]):
        digest.update(path.name.encode() + path.read_bytes())
    return digest.hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def metadata(config):
    return {
        "started": datetime.now().isoformat(), "git_commit": git("rev-parse", "HEAD"),
        "git_status": git("status", "--short"), "source_fingerprint": source_fingerprint(),
        "device": "cpu", "geometry_precision": "float64", "network_precision": "float32",
        "torch_threads": torch.get_num_threads(), "python": platform.python_version(),
        "platform": platform.platform(), "torch": torch.__version__,
        "numpy": np.__version__, "scipy": scipy.__version__,
        "seed": config.get("seed"), "seed_data": config.get("seed_data"),
    }


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=float))
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(Path(path).read_text())


def is_running(status):
    try:
        os.kill(status["pid"], 0)
        return True
    except (ProcessLookupError, KeyError):
        return False


def seed_dir(campaign, experiment, name, seed):
    return campaign / experiment / name / f"seed_{seed}"


def find_runs(campaign, experiment, name, seed, status="completed"):
    """Run directories with this status, oldest first. Dead "running" runs become interrupted."""
    found = []
    for path in sorted(seed_dir(campaign, experiment, name, seed).glob("*/status.json")):
        info = read_json(path)
        if info["status"] == "running" and not is_running(info):
            info["status"] = "interrupted"
            write_json(path, info)
        if info["status"] == status:
            found.append(path.parent)
    return found


def completed(campaign, experiment, name, seed):
    """The finished run directory, or None."""
    runs = find_runs(campaign, experiment, name, seed)
    return runs[-1] if runs else None


def archived_run(experiment, name, seed):
    """Find a completed run without updating the archived status files."""
    statuses = sorted(seed_dir(ARCHIVE, experiment, name, seed).glob("*/status.json"))
    for status in reversed(statuses):
        if read_json(status)["status"] == "completed":
            return status.parent
    raise FileNotFoundError(f"Archived run missing: {experiment}/{name}/seed_{seed}")


def update_manifest(campaign):
    """Rebuild manifest.json from the status files (the pending list is kept)."""
    campaign.mkdir(parents=True, exist_ok=True)
    with open(campaign / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = campaign / "manifest.json"
        manifest = read_json(path) if path.exists() else {}
        runs = []
        for status in sorted(campaign.glob("*/*/seed_*/*/status.json")):
            info = read_json(status)
            runs.append({"run": str(status.parent.relative_to(campaign)), **info})
        started = {"/".join(r["run"].split("/")[:3]) for r in runs}
        pending = [p for p in manifest.get("pending", []) if p not in started]
        manifest.update(campaign=campaign.name, updated=now(), pending=pending, runs=runs)
        write_json(path, manifest)


def add_pending(campaign, keys):
    update_manifest(campaign)
    manifest = read_json(campaign / "manifest.json")
    manifest["pending"] = sorted(set(manifest["pending"]) | set(keys))
    write_json(campaign / "manifest.json", manifest)
    update_manifest(campaign)


@contextlib.contextmanager
def run(campaign, experiment, name, seed, config, resume=False):
    """Create (or resume) a run directory, log its output, and record how it ended."""
    previous = find_runs(campaign, experiment, name, seed, "interrupted") if resume else []
    if previous:
        path = previous[-1]
    else:
        stamp, k = now(), 0
        while True:  # never reuse an existing directory
            path = seed_dir(campaign, experiment, name, seed) / f"{stamp}_{os.getpid()}_{k}"
            try:
                path.mkdir(parents=True)
                break
            except FileExistsError:
                k += 1
        write_json(path / "config.json", config)
        write_json(path / "metadata.json", metadata(config))
    start = time.time()

    def set_status(status, **extra):
        write_json(path / "status.json", {"status": status, "pid": os.getpid(),
                                          "updated": datetime.now().isoformat(), **extra})
        update_manifest(campaign)

    set_status("running")
    with open(path / "stdout.log", "a") as log, contextlib.redirect_stdout(log):
        try:
            yield path
        except BaseException as error:
            traceback.print_exc(file=log)
            kind = "failed" if isinstance(error, Exception) else "interrupted"
            set_status(kind, error=repr(error), seconds=time.time() - start)
            raise
        set_status("completed", seconds=time.time() - start)


def extend_metadata(path, **extra):
    write_json(path / "metadata.json", {**read_json(path / "metadata.json"), **extra})


def data_hash(samples):
    """Fingerprint of a list of graph pairs."""
    digest = hashlib.sha256()
    for s in samples:
        for key in ("A", "B", "P"):
            digest.update(s[key].numpy().astype(np.int8).tobytes())
    return digest.hexdigest()
