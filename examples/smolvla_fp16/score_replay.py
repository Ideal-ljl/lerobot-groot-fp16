"""Score a saved three-round SmolVLA replay against the same inputs replayed on NX."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from examples.smolvla_fp16.reference import is_orin_nx

ACTION_SHAPE = (1, 50, 6)


def errors(actual: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, float]:
    ref = reference[0].astype(np.float64)
    norm = np.linalg.norm(ref, axis=0)
    if np.any(norm == 0):
        raise ValueError("参考动作存在全零维度，相对误差无定义")
    per_dim = np.linalg.norm(actual[0].astype(np.float64) - ref, axis=0) / norm
    return per_dim, float(np.sqrt(np.mean(per_dim**2)))


def score(
    name: str, reference: np.ndarray | None, outputs: dict[int, np.ndarray], failures: dict[int, str]
) -> dict:
    row = {"case": name, "base_2A": 0, "score_2A": 0, "overall_error_pct": None, "accuracy_note": ""}
    for dim in range(1, 7):
        row[f"dim_{dim}_error_pct"] = None
    first = outputs.get(1)
    if reference is None:
        row.update(base_2A=None, score_2A=None, accuracy_note="待提供同输入的 NX 参考动作")
    elif first is not None:
        per_dim, overall = errors(first, reference)
        bands = ((0.01, 4), (0.03, 3), (0.05, 2))
        base = next((points for limit, points in bands if overall <= limit), 0)
        row.update(overall_error_pct=100 * overall, base_2A=base, score_2A=base)
        for dim, error in enumerate(per_dim, start=1):
            row[f"dim_{dim}_error_pct"] = 100 * error
        if np.any(per_dim > 0.10):
            row.update(score_2A=0, accuracy_note="单维误差超过 10%")
        elif not base:
            row["accuracy_note"] = "综合误差超过 5%"
    else:
        row["accuracy_note"] = "首轮输出无效"
    row["score_3A"] = 0.5 * sum(r in outputs for r in (2, 3))
    repeats = []
    for r in (1, 2, 3):
        row[f"round_{r}_status"] = failures.get(r, "OK")
        if r == 1:
            continue
        repeat = None
        if first is not None and r in outputs:
            try:
                _, repeat = errors(outputs[r], first)
            except ValueError as exc:
                row[f"round_{r}_comparison_note"] = str(exc)
        row.setdefault(f"round_{r}_comparison_note", "")
        row[f"round_{r}_error_pct"] = None if repeat is None else 100 * repeat
        repeats.append(repeat)
    row["score_3B"] = int(all(e is not None and e <= 0.01 for e in repeats))
    return row


def compare(nx: Path, candidate: Path) -> dict:
    baseline, replay = [json.loads((p / "summary.json").read_text()) for p in (nx, candidate)]
    if not is_orin_nx(baseline["test_gpu"], baseline.get("board_model", "")):
        raise ValueError("The reference replay must originate on Jetson Orin NX")
    for key in ("case_hashes", "weight_sha256", "denoising_steps", "action_stats_key", "dtype"):
        if baseline[key] != replay[key]:
            raise ValueError(f"Mismatched {key}")
    names = list(baseline["case_hashes"])
    if len(names) != 10 or (baseline["denoising_steps"], baseline["dtype"]) not in {
        (2, "float16"),
        (10, "float32"),
    }:
        raise ValueError("Unexpected SmolVLA replay protocol")
    dtype = np.dtype(baseline["dtype"])
    rows = []
    with ExitStack() as stack:
        ref = stack.enter_context(np.load(nx / "round_1.npz", allow_pickle=False))
        rounds = [
            stack.enter_context(np.load(candidate / f"round_{r}.npz", allow_pickle=False)) for r in (1, 2, 3)
        ]
        for name in names:
            key = name.removesuffix(".npz")
            target = ref[key]
            if target.dtype != dtype or target.shape != ACTION_SHAPE or not np.isfinite(target).all():
                raise ValueError(f"Invalid NX output for {name}")
            outputs, failures = {}, {}
            for r, data in enumerate(rounds, 1):
                if key in data:
                    action = data[key]
                    if action.shape == ACTION_SHAPE and action.dtype == dtype and np.isfinite(action).all():
                        outputs[r] = action
                        continue
                failures[r] = "Missing or invalid output"
            rows.append(score(name, target, outputs, failures))
    totals = {f"task_{k}": sum(row[f"score_{k}"] for row in rows) for k in ("2A", "3A", "3B")}
    return {
        "reference_run": str(nx),
        "reference_gpu": baseline["test_gpu"],
        "reference_mode": baseline.get("mode", "forcefp16"),
        "test_gpu": replay["test_gpu"],
        "mode": replay.get("mode", "forcefp16"),
        **totals,
        "total_2A_3A_3B": sum(totals.values()),
        "cases": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nx_replay", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = compare(args.nx_replay, args.candidate)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print({k: v for k, v in result.items() if k != "cases"})
