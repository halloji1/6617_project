"""E1 and E2: three generators, and a data set whose graphs have one solution."""

from common import LONG, matched, run_all

FULL = "structural_and_residual"
UNIQUE = {**LONG, "dataset": "unique", "split": "pair"}  # only 8 such graphs have 6 nodes


def configs():
    result = {}
    for conditioning in ("raw", FULL):
        for model_type in ("direct", "double_bracket", "hybrid"):
            config = {**LONG, "model_type": model_type, "conditioning": conditioning}
            if model_type != "hybrid":
                config = matched(config)
            result[f"n6_{model_type}_{conditioning}"] = config
    for conditioning in ("raw", FULL):
        result[f"unique6_hybrid_{conditioning}"] = {**UNIQUE, "conditioning": conditioning}
    # Eight nodes: enough structures to keep the splits structure-disjoint.
    result[f"unique8_hybrid_{FULL}"] = {**LONG, "n": 8, "dataset": "unique", "conditioning": FULL}
    return result


if __name__ == "__main__":
    run_all(configs())
