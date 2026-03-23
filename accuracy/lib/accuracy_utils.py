# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for lm-evaluation-harness accuracy runs."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from typing import List, Optional

try:
    from vllm.utils import FlexibleArgumentParser
except ImportError:
    from argparse import ArgumentParser as FlexibleArgumentParser


def build_model_args_string(args: argparse.Namespace) -> str:
    """Serialize model_args for lm_eval --model_args (comma-separated key=value)."""
    parts: List[str] = []
    if args.model_type == "hf":
        parts.append(f"pretrained={args.model}")
        if args.dtype:
            parts.append(f"dtype={args.dtype}")
        if args.trust_remote_code:
            parts.append("trust_remote_code=True")
    else:
        parts.append(f"model={args.model}")
        base = args.base_url.rstrip("/")
        parts.append(f"base_url={base}")
        if args.tokenizer:
            parts.append(f"tokenizer={args.tokenizer}")
        if args.max_length:
            parts.append(f"max_length={args.max_length}")
        if args.num_concurrent is not None:
            parts.append(f"num_concurrent={args.num_concurrent}")
        if args.max_gen_toks is not None:
            parts.append(f"max_gen_toks={args.max_gen_toks}")
    extra = (args.extra_model_args or "").strip().strip(",")
    if extra:
        parts.append(extra)
    return ",".join(parts)


def run_lm_eval(args: argparse.Namespace) -> int:
    """Invoke `python -m lm_eval` with the given namespace."""
    model_args = build_model_args_string(args)
    cmd: List[str] = [
        sys.executable,
        "-m",
        "lm_eval",
        "--model",
        args.model_type,
        "--model_args",
        model_args,
        "--tasks",
        args.tasks,
        "--batch_size",
        args.batch_size,
    ]
    if args.limit is not None:
        cmd.extend(["--limit", str(args.limit)])
    if args.num_fewshot is not None:
        cmd.extend(["--num_fewshot", str(args.num_fewshot)])
    if args.apply_chat_template:
        cmd.append("--apply_chat_template")
    if args.gen_kwargs:
        cmd.extend(["--gen_kwargs", args.gen_kwargs])
    if args.output_path:
        cmd.extend(["--output_path", args.output_path])
    if args.log_samples:
        cmd.append("--log_samples")
    if args.predict_only:
        cmd.append("--predict_only")

    print("Running:", " ".join(cmd), flush=True)
    cwd = args.cwd if args.cwd else None
    proc = subprocess.run(cmd, cwd=cwd)
    return proc.returncode


def add_common_args(
    parser: argparse.ArgumentParser,
    *,
    default_task: str,
    default_gen_kwargs: Optional[str] = None,
    default_num_fewshot: Optional[int] = None,
) -> None:
    parser.add_argument(
        "--model-type",
        type=str,
        default="local-completions",
        help="lm_eval model class (e.g. hf, local-completions, local-chat-completions).",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="HF model id or served model name passed to the lm_eval model class.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://127.0.0.1:8009/v1",
        help="OpenAI-compatible API base URL (for local-* models).",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Optional separate tokenizer id for local-completions.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default=None,
        help="HF dtype (e.g. bfloat16); only used with --model-type hf.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True for HF models.",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default=default_task,
        help="lm_eval task name(s), comma-separated (default for this script).",
    )
    parser.add_argument(
        "--batch-size",
        type=str,
        default="auto",
        dest="batch_size",
        help="lm_eval --batch_size (default: auto).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="lm_eval --limit (examples per task); omit for full eval.",
    )
    parser.add_argument(
        "--num-fewshot",
        type=int,
        default=default_num_fewshot,
        dest="num_fewshot",
        help="lm_eval --num_fewshot (default may be task-specific).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=4096,
        dest="max_length",
        help="Context length hint for local-completions model_args.",
    )
    parser.add_argument(
        "--max-gen-toks",
        type=int,
        default=None,
        dest="max_gen_toks",
        help="max_gen_toks in model_args for generative local evals.",
    )
    parser.add_argument(
        "--num-concurrent",
        type=int,
        default=4,
        dest="num_concurrent",
        help="num_concurrent for local-completions model_args.",
    )
    parser.add_argument(
        "--gen-kwargs",
        type=str,
        default=default_gen_kwargs,
        dest="gen_kwargs",
        help="lm_eval --gen_kwargs string, e.g. max_gen_toks=256",
    )
    parser.add_argument(
        "--apply-chat-template",
        action="store_true",
        dest="apply_chat_template",
        help="Forward --apply_chat_template to lm_eval.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=None,
        dest="output_path",
        help="lm_eval --output_path (JSON results).",
    )
    parser.add_argument(
        "--log-samples",
        action="store_true",
        dest="log_samples",
        help="Pass --log_samples to lm_eval.",
    )
    parser.add_argument(
        "--predict-only",
        action="store_true",
        dest="predict_only",
        help="Pass --predict_only to lm_eval.",
    )
    parser.add_argument(
        "--extra-model-args",
        type=str,
        default="",
        dest="extra_model_args",
        help="Extra comma-separated key=value pairs appended to --model_args.",
    )
    parser.add_argument(
        "--cwd",
        type=str,
        default=None,
        help="Working directory for the lm_eval subprocess.",
    )


def ensure_parent_dir(path: str) -> None:
    """Create the parent directory of ``path`` if it is set and missing."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def default_output_path(task: str, model: str) -> str:
    """Build a simple default results filename under $ACCURACY_RESULTS_DIR or cwd."""
    safe_model = model.replace("/", "_")
    base = os.environ.get("ACCURACY_RESULTS_DIR", ".")
    return os.path.join(base, f"lm_eval_{task}_{safe_model}.json")
