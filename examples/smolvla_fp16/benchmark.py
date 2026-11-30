"""Replay the ten sealed SmolVLA cases and score three rounds against the NX final actions."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zipfile import Path as ZipPath, ZipFile

import numpy as np
import torch
from huggingface_hub import snapshot_download

from examples.smolvla_fp16.reference import board_model, is_orin_nx
from examples.smolvla_fp16.runtime import digest, enable_force_fp16, infer_actions, load_policy
from examples.smolvla_fp16.score_replay import ACTION_SHAPE, score

BACKBONE = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"


@dataclass
class Case:
    name: str
    batch: dict[str, torch.Tensor]
    noise: torch.Tensor
    reference: np.ndarray
    outputs: dict[int, np.ndarray] = field(default_factory=dict)
    failures: dict[int, str] = field(default_factory=dict)


def plain_name(name: str) -> str:
    if Path(name).name != name or name in {"", ".", ".."}:
        raise ValueError(f"Invalid manifest filename: {name!r}")
    return name


def load_cases(path: Path) -> tuple[dict, list[Case]]:
    cases = []
    source = nullcontext(None) if path.is_dir() else ZipFile(path)
    with source as archive:
        root = ZipPath(archive) if archive is not None else path
        metadata = (root / "manifest.json").read_bytes()
        manifest = json.loads(metadata)
        # This historical NX bundle records only "Orin"; its sealed manifest pins every case and asset.
        historical_nx = hashlib.sha256(metadata).hexdigest() == (
            "497a518b52e4a38af8d6b6e0dad6f4b7eab65ccf987fb981e9ebf01f768cdffe"
        )
        if historical_nx:
            manifest["board_model"] = "Jetson Orin NX"
            manifest["action_stats_key"] = None
        elif (
            manifest.get("format_version"),
            manifest.get("denoising_steps"),
            manifest.get("scoring_output"),
        ) != (2, 2, "decoded") or not manifest.get("action_stats_key"):
            raise ValueError("Expected the sealed ten-step NX reference or a two-step SmolVLA v2 bundle")
        if manifest["model"] != "lerobot/smolvla_base":
            raise ValueError("Expected lerobot/smolvla_base")
        dtype = torch.float32 if historical_nx else torch.float16
        reference_dtype = np.float32 if historical_nx else np.float16
        entries = manifest["cases"]
        if len(entries) != 10 or len({entry["file"] for entry in entries}) != 10:
            raise ValueError("Expected ten distinct cases in sealed replay order")
        for entry in entries:
            name = plain_name(entry["file"])
            content = (root / name).read_bytes()
            if hashlib.sha256(content).hexdigest() != entry["sha256"]:
                raise ValueError(f"Case SHA256 mismatch: {name}")
            with np.load(io.BytesIO(content), allow_pickle=False) as data:
                batch = {k[6:]: torch.from_numpy(data[k]) for k in data.files if k.startswith("input/")}
                noise = torch.from_numpy(data["noise"])
                ref = data["decoded"]
            if not batch or any(v.is_floating_point() and v.dtype != dtype for v in batch.values()):
                raise ValueError(f"Invalid sealed policy inputs: {name}")
            if noise.dtype != dtype or tuple(noise.shape) != (1, 50, 32):
                raise ValueError(f"Invalid sealed noise: {name}")
            if ref.shape != ACTION_SHAPE or ref.dtype != reference_dtype or not np.isfinite(ref).all():
                raise ValueError(f"Invalid reference actions: {name}")
            cases.append(Case(name, batch, noise, ref))
    return manifest, cases


def backbone_assets(checkpoint: Path, hashes: dict[str, str]) -> Path:
    if not hashes or "config.json" not in hashes:
        raise ValueError("Missing backbone hashes in the baseline manifest")
    for name in hashes:
        plain_name(name)
    model_name = BACKBONE.split("/")[-1]
    candidates = [
        checkpoint / model_name,
        checkpoint.parent / model_name,
        *sorted(checkpoint.parent.glob("SmolVLM2-500M*")),
    ]
    for candidate in candidates:
        if all(
            (candidate / name).is_file() and digest(candidate / name) == sha for name, sha in hashes.items()
        ):
            return candidate
    # Only the pinned configuration and tokenizer assets are needed. The policy contains the model weights.
    directory = Path(snapshot_download(BACKBONE, revision=REVISION, allow_patterns=list(hashes)))
    for name, sha in hashes.items():
        if digest(directory / name) != sha:
            raise ValueError(f"Backbone SHA256 mismatch: {name}")
    return directory


@torch.inference_mode()
def run(checkpoint: Path, data: Path, mode: str = "forcefp16") -> None:
    if checkpoint.is_file():
        if checkpoint.name != "model.safetensors":
            raise ValueError("模型文件应为 checkpoint 目录中的 model.safetensors")
        checkpoint = checkpoint.parent
    manifest, cases = load_cases(data)
    if not torch.cuda.is_available():
        raise RuntimeError("请在可用的 CUDA 设备上运行测试。")
    for name, expected in {
        "model.safetensors": manifest["weight_sha256"],
        **manifest["checkpoint_metadata_sha256"],
    }.items():
        if digest(checkpoint / plain_name(name)) != expected:
            raise ValueError(f"Checkpoint SHA256 mismatch: {name}")
    backbone = backbone_assets(checkpoint, manifest["backbone_assets_sha256"])
    device = torch.cuda.get_device_name()
    policy, _, post = load_policy(
        checkpoint, backbone, manifest["action_stats_key"], steps=manifest["denoising_steps"]
    )
    norms = enable_force_fp16(policy)
    if norms != manifest["scaled_norms"]:
        raise ValueError("Scaled RMSNorm count differs from the reference")
    has_nx = is_orin_nx(manifest["gpu"], manifest.get("board_model", ""))
    for case in cases:
        if has_nx and np.any(np.all(case.reference == 0, axis=1)):
            raise ValueError(f"Zero reference norm in sealed baseline: {case.name}")
    parent = Path.cwd() / "outputs" / "smolvla_tests"
    output = parent / f"{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    print(f"测试设备 {device}，输入包来源 {manifest['gpu']}，结果目录 {output}", flush=True)
    replacements = Counter()
    for r in (1, 2, 3):
        raw_outputs = {}
        for case in cases:
            try:
                batch = {k: v.cuda() for k, v in case.batch.items()}
                raw, actions, _ = infer_actions(policy, post, batch, case.noise.cuda(), mode, replacements)
                if tuple(actions.shape) != ACTION_SHAPE:
                    raise ValueError(f"Invalid action shape {tuple(actions.shape)}")
                case.outputs[r] = actions.cpu().numpy().copy()
                raw_outputs[case.name.removesuffix(".npz")] = raw.cpu().numpy().copy()
            except Exception as exc:
                # Each failed call counts against the score. Continue with the remaining sealed inputs.
                case.failures[r] = f"{type(exc).__name__}: {exc}"
            print(f"第 {r} 轮 {case.name} {case.failures.get(r, 'OK')}", flush=True)
        np.savez_compressed(output / f"raw_round_{r}.npz", **raw_outputs)
        np.savez_compressed(
            output / f"round_{r}.npz",
            **{c.name.removesuffix(".npz"): c.outputs[r] for c in cases if r in c.outputs},
        )

    rows = [
        score(case.name, case.reference if has_nx else None, case.outputs, case.failures) for case in cases
    ]
    with (output / "cases.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "mode": mode,
        "operator_replacements": dict(replacements),
        "reference_gpu": manifest["gpu"] if has_nx else None,
        "reference_board_model": manifest.get("board_model") if has_nx else None,
        "input_bundle_gpu": manifest["gpu"],
        "board_model": board_model(),
        "test_gpu": device,
        "weight_sha256": manifest["weight_sha256"],
        "action_stats_key": manifest["action_stats_key"],
        "denoising_steps": manifest["denoising_steps"],
        "dtype": str(cases[0].reference.dtype),
        "torch": str(torch.__version__),
        "allow_fp16_accumulation": getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False),
        "allow_fp16_bf16_reduction_math_sdp": torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed(),
        "case_hashes": {e["file"]: e["sha256"] for e in manifest["cases"]},
        "valid_calls": sum(len(c.outputs) for c in cases),
        "expected_calls": 30,
        "bitexact_repeat_cases": sum(
            len(c.outputs) == 3 and all(c.outputs[i].tobytes() == c.outputs[1].tobytes() for i in (2, 3))
            for c in cases
        ),
        "task_2A": sum(row["score_2A"] for row in rows) if has_nx else None,
        "task_3A": sum(row["score_3A"] for row in rows),
        "task_3B": sum(row["score_3B"] for row in rows),
    }
    summary["total_2A_3A_3B"] = sum(summary[k] for k in ("task_2A", "task_3A", "task_3B")) if has_nx else None
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    accuracy = f"{summary['task_2A']}/40" if has_nx else "待 NX 参考"
    total = f"{summary['total_2A_3A_3B']}/60" if has_nx else "待 NX 参考"
    print(
        f"精度 2A {accuracy}，稳定性 3A {summary['task_3A']:g}/10、3B {summary['task_3B']}/10。"
        f"合计 {total}，有效调用 {summary['valid_calls']}/30。\n结果已保存到 {output}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--mode", choices=("forcefp16", "full16"), default="forcefp16")
    args = parser.parse_args()
    run(args.checkpoint.expanduser().absolute(), args.data.expanduser().absolute(), args.mode)


if __name__ == "__main__":
    main()
