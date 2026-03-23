# SPDX-License-Identifier: Apache-2.0
r"""Run EleutherAI lm-eval on MMLU.

Full MMLU is large; use ``--limit`` for smoke tests.

Example:

    python3 mmlu.py --model meta-llama/Llama-3.1-8B-Instruct \\
        --base-url http://127.0.0.1:8009/v1 --limit 50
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
    parser = FlexibleArgumentParser(description="lm-eval accuracy: MMLU")
    add_common_args(
        parser,
        default_task="mmlu",
        default_gen_kwargs=None,
        default_num_fewshot=5,
    )
    args = parser.parse_args()
    if not args.output_path:
        args.output_path = default_output_path("mmlu", args.model)
    ensure_parent_dir(args.output_path)
    raise SystemExit(run_lm_eval(args))


if __name__ == "__main__":
    main()
