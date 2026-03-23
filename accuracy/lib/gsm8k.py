# SPDX-License-Identifier: Apache-2.0
r"""Run EleutherAI lm-eval on GSM8K.

Example (OpenAI-compatible server on port 8009):

    python3 gsm8k.py --model meta-llama/Llama-3.1-8B-Instruct \\
        --base-url http://127.0.0.1:8009/v1 --max-gen-toks 512

HF local:

    python3 gsm8k.py --model-type hf --model meta-llama/Llama-3.1-8B-Instruct
"""
from __future__ import annotations

from accuracy_utils import (
    FlexibleArgumentParser,
    add_common_args,
    default_output_path,
    ensure_parent_dir,
    run_lm_eval,
)


def main() -> None:
    parser = FlexibleArgumentParser(description="lm-eval accuracy: GSM8K")
    add_common_args(
        parser,
        default_task="gsm8k",
        default_gen_kwargs="max_gen_toks=512",
        default_num_fewshot=5,
    )
    args = parser.parse_args()
    if not args.output_path:
        args.output_path = default_output_path("gsm8k", args.model)
    ensure_parent_dir(args.output_path)
    if args.max_gen_toks is None:
        args.max_gen_toks = 512
    raise SystemExit(run_lm_eval(args))


if __name__ == "__main__":
    main()
