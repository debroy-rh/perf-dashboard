# SPDX-License-Identifier: Apache-2.0
r"""Run EleutherAI lm-eval on TruthfulQA (multiple-choice, mc2).

Uses task name ``truthfulqa_mc2`` by default (standard lm-eval registry).
Override with ``--tasks`` if you need ``truthfulqa_mc1`` or ``truthfulqa_gen``.

Example:

    python3 truthfulqa.py --model meta-llama/Llama-3.1-8B-Instruct \\
        --base-url http://127.0.0.1:8009/v1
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
    parser = FlexibleArgumentParser(description="lm-eval accuracy: TruthfulQA (mc2)")
    add_common_args(
        parser,
        default_task="truthfulqa_mc2",
        default_gen_kwargs=None,
        default_num_fewshot=0,
    )
    args = parser.parse_args()
    if not args.output_path:
        task_slug = args.tasks.split(",")[0].replace("/", "_")
        args.output_path = default_output_path(task_slug, args.model)
    ensure_parent_dir(args.output_path)
    raise SystemExit(run_lm_eval(args))


if __name__ == "__main__":
    main()
