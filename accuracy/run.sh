#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ─── Defaults ─────────────────────────────────────────────────────────────────
PORT=8009
OUTPUT_DIR="${SCRIPT_DIR}/results"
LM_EVAL_MODEL_TYPE="local-completions"
EVAL_TASKS="all"
EVAL_LIMIT=""
APPLY_CHAT_TEMPLATE=0

# ─── Required (no defaults) ──────────────────────────────────────────────────
MODEL=""
IMAGE=$(buildkite-agent meta-data get "image" 2>/dev/null || true)
TP=""
ISL=""
OSL=""
CONC=""
GPU_MEM_UTIL=""
RANDOM_RANGE_RATIO=""
HF_CACHE=""
CONFIG_FILE=""

# ─── Usage ────────────────────────────────────────────────────────────────────
usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Required:
  --model MODEL           HuggingFace model name
  --image IMAGE           vLLM Docker image (metadata / reporting)
  --device DEVICE         Device type (h200, b200)
  --tp TP                 Tensor parallel size
  --precision PRECISION   Precision (fp4, fp8, fp16)
  --isl ISL               Input sequence length (used for vLLM --max-model-len)
  --osl OSL               Output sequence length (used for vLLM --max-model-len)
  --conc CONC             Max concurrency (vLLM max-num-seqs + lm-eval num_concurrent)
  --gpu-mem-util FLOAT    GPU memory utilization
  --random-range-ratio R  Kept for parity with benchmark CLI (not used by lm-eval)
  --hf-cache DIR          HuggingFace cache directory
  --config CONFIG_FILE    vLLM config file

Optional:
  --date DATE                 Timestamp for logs                (default: current date/time)
  --port PORT                 Server port                       (default: $PORT)
  --output-dir DIR            Directory for results             (default: $OUTPUT_DIR)
  --lm-eval-model-type TYPE   lm_eval --model                   (default: $LM_EVAL_MODEL_TYPE)
  --eval-tasks LIST           Comma-separated: gsm8k,hellaswag,truthfulqa,mmlu, or all
  --eval-limit N              lm_eval --limit per task          (omit for full eval)
  --apply-chat-template       Pass --apply_chat_template to lm_eval
  -h, --help                  Show this help message

Example:
  ./run.sh --model openai/gpt-oss-120b --image vllm/vllm-openai:v0.13.0 \\
           --device h200 --tp 8 --precision fp4 --isl 4096 --osl 512 --conc 8 \\
           --gpu-mem-util 0.9 --random-range-ratio 1.0 \\
           --hf-cache /dev/shm/.cache/huggingface --config configs/h200_gpt_oss.yaml
EOF
    exit 0
}

# ─── Parse CLI args ──────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)               MODEL="$2";               shift 2 ;;
        --image)               IMAGE="$2";               shift 2 ;;
        --device)              DEVICE="$2";              shift 2 ;;
        --tp)                  TP="$2";                  shift 2 ;;
        --precision)           PRECISION="$2";           shift 2 ;;
        --isl)                 ISL="$2";                 shift 2 ;;
        --osl)                 OSL="$2";                 shift 2 ;;
        --conc)                CONC="$2";                shift 2 ;;
        --date)                DATE="$2";                shift 2 ;;
        --port)                PORT="$2";                shift 2 ;;
        --output-dir)          OUTPUT_DIR="$2";          shift 2 ;;
        --gpu-mem-util)        GPU_MEM_UTIL="$2";        shift 2 ;;
        --random-range-ratio)  RANDOM_RANGE_RATIO="$2";  shift 2 ;;
        --hf-cache)            HF_CACHE="$2";            shift 2 ;;
        --config)              CONFIG_FILE="$2";         shift 2 ;;
        --lm-eval-model-type)  LM_EVAL_MODEL_TYPE="$2";  shift 2 ;;
        --eval-tasks)          EVAL_TASKS="$2";          shift 2 ;;
        --eval-limit)          EVAL_LIMIT="$2";          shift 2 ;;
        --apply-chat-template) APPLY_CHAT_TEMPLATE=1;    shift ;;
        -h|--help)             usage ;;
        *)                     echo "Unknown option: $1"; usage ;;
    esac
done

# ─── Validate required args ──────────────────────────────────────────────────
MISSING=()
[[ -z "$MODEL" ]]              && MISSING+=("--model")
[[ -z "$IMAGE" ]]              && MISSING+=("--image")
[[ -z "$DEVICE" ]]             && MISSING+=("--device")
[[ -z "$TP" ]]                 && MISSING+=("--tp")
[[ -z "$PRECISION" ]]          && MISSING+=("--precision")
[[ -z "$ISL" ]]                && MISSING+=("--isl")
[[ -z "$OSL" ]]                && MISSING+=("--osl")
[[ -z "$CONC" ]]               && MISSING+=("--conc")
[[ -z "$GPU_MEM_UTIL" ]]       && MISSING+=("--gpu-mem-util")
[[ -z "$RANDOM_RANGE_RATIO" ]] && MISSING+=("--random-range-ratio")
[[ -z "$HF_CACHE" ]]           && MISSING+=("--hf-cache")

if [[ ${#MISSING[@]} -gt 0 ]]; then
    echo "ERROR: Missing required options: ${MISSING[*]}"
    echo ""
    usage
fi

# ─── Derived values ──────────────────────────────────────────────────────────
if [ "$ISL" = "1024" ] && [ "$OSL" = "1024" ]; then
    MAX_MODEL_LEN=$((ISL + OSL + 20))
elif [ "$ISL" -ge 8192 ] || [ "$OSL" -ge 8192 ]; then
    MAX_MODEL_LEN=$((ISL + OSL + 200))
else
    MAX_MODEL_LEN=$((ISL + OSL + 200))
fi

SAFE_MODEL="${MODEL//\//_}"
RESULT_TAG="${SAFE_MODEL}_${PRECISION}_tp${TP}_isl${ISL}_osl${OSL}_conc${CONC}"

mkdir -p "$OUTPUT_DIR"

echo "============================================="
echo "vLLM accuracy (lm-eval)"
echo "============================================="
echo " Model:               $MODEL"
echo " Device:              $DEVICE"
echo " TP:                  $TP"
echo " Precision:           $PRECISION"
echo " ISL / OSL:           $ISL / $OSL"
echo " Max model len:       $MAX_MODEL_LEN"
echo " Concurrency:         $CONC"
echo " lm-eval model type:  $LM_EVAL_MODEL_TYPE"
echo " Eval tasks:          $EVAL_TASKS"
echo " Port:                $PORT"
echo " Output dir:          $OUTPUT_DIR"
echo "============================================="

# ─── Server log ──────────────────────────────────────────────────────────────
SERVER_LOG="${OUTPUT_DIR}/server.log"

# ─── Cleanup trap ────────────────────────────────────────────────────────────
SERVER_PID=""
CONTAINER_ID=""

cleanup() {
    echo ""
    echo "Cleaning up..."
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "Stopping vLLM server (PID $SERVER_PID)..."
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    if [[ -n "$CONTAINER_ID" ]]; then
        echo "Stopping Docker container $CONTAINER_ID..."
        docker stop "$CONTAINER_ID" 2>/dev/null || true
        docker rm "$CONTAINER_ID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

# ─── Launch vLLM server ─────────────────────────────────────────────────────
echo ""
echo "Launching vLLM server (host mode)..."
if [[ "$MODEL" == "openai/gpt-oss-120b" ]]; then
    if [ "$DEVICE" = "h200" ]; then
        export VLLM_MXFP4_USE_MARLIN=1
        export TORCH_CUDA_ARCH_LIST="9.0"
    elif [ "$DEVICE" = "b200" ]; then
        export VLLM_USE_FLASHINFER_MOE_MXFP4_MXFP8=1
        export TORCH_CUDA_ARCH_LIST="10.0"
    fi
fi
MAX_NUM_SEQS_ARGS=(--max-num-seqs "$CONC")
if [[ -n "$CONFIG_FILE" ]] && grep -q '^max-num-seqs:' "$CONFIG_FILE" 2>/dev/null; then
    MAX_NUM_SEQS_ARGS=()
fi

PYTHONNOUSERSITE=1 VLLM_SERVER_TIMEOUT=1800 vllm serve "$MODEL" \
    --host 0.0.0.0 \
    --port "$PORT" \
    ${CONFIG_FILE:+--config "$CONFIG_FILE"} \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --tensor-parallel-size "$TP" \
    --max-model-len "$MAX_MODEL_LEN" \
    "${MAX_NUM_SEQS_ARGS[@]}" > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
echo "vLLM server started (PID $SERVER_PID)"

# ─── Wait for server health ─────────────────────────────────────────────────
echo ""
echo "Waiting for vLLM server to be ready..."
MAX_WAIT=1800
INTERVAL=5
ELAPSED=0

tail -f -n +1 "$SERVER_LOG" 2>/dev/null &
TAIL_PID=$!

while true; do
    if curl --output /dev/null --silent --fail "http://0.0.0.0:${PORT}/health" 2>/dev/null; then
        kill "$TAIL_PID" 2>/dev/null || true
        echo ""
        echo "Server is ready!"
        break
    fi

    if [[ -n "$SERVER_PID" ]] && ! kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$TAIL_PID" 2>/dev/null || true
        echo "ERROR: vLLM server died before becoming healthy."
        echo "Check logs: $SERVER_LOG"
        exit 1
    fi

    ELAPSED=$((ELAPSED + INTERVAL))
    if [[ $ELAPSED -ge $MAX_WAIT ]]; then
        kill "$TAIL_PID" 2>/dev/null || true
        echo "ERROR: Server did not become healthy within ${MAX_WAIT}s."
        exit 1
    fi

    sleep "$INTERVAL"
done

# ─── Run lm-eval tasks ──────────────────────────────────────────────────────
echo ""
echo "Running lm-eval accuracy..."
nvidia-smi || true

BASE_URL="http://0.0.0.0:${PORT}/v1"
LIMIT_ARGS=()
[[ -n "$EVAL_LIMIT" ]] && LIMIT_ARGS=(--limit "$EVAL_LIMIT")
CHAT_ARGS=()
[[ "$APPLY_CHAT_TEMPLATE" -eq 1 ]] && CHAT_ARGS=(--apply-chat-template)

run_one_eval() {
    local py_script="$1"
    local out_json="$2"
    echo ""
    echo ">>> ${py_script} -> ${out_json}"
    python3 "${SCRIPT_DIR}/lib/${py_script}" \
        --model "$MODEL" \
        --model-type "$LM_EVAL_MODEL_TYPE" \
        --base-url "$BASE_URL" \
        --num-concurrent "$CONC" \
        --max-length "$MAX_MODEL_LEN" \
        "${LIMIT_ARGS[@]}" \
        "${CHAT_ARGS[@]}" \
        --output-path "$out_json"
}

if [[ "$EVAL_TASKS" == "all" ]]; then
    TASK_LIST=(gsm8k hellaswag truthfulqa mmlu)
else
    IFS=',' read -ra TASK_LIST <<< "$EVAL_TASKS"
fi

for task in "${TASK_LIST[@]}"; do
    task="${task//[[:space:]]/}"
    [[ -z "$task" ]] && continue
    case "$task" in
        gsm8k)
            run_one_eval "gsm8k.py" "${OUTPUT_DIR}/lm_eval_gsm8k_${RESULT_TAG}.json"
            ;;
        hellaswag)
            run_one_eval "hellaswag.py" "${OUTPUT_DIR}/lm_eval_hellaswag_${RESULT_TAG}.json"
            ;;
        truthfulqa)
            run_one_eval "truthfulqa.py" "${OUTPUT_DIR}/lm_eval_truthfulqa_${RESULT_TAG}.json"
            ;;
        mmlu)
            run_one_eval "mmlu.py" "${OUTPUT_DIR}/lm_eval_mmlu_${RESULT_TAG}.json"
            ;;
        *)
            echo "ERROR: Unknown eval task '$task' (use gsm8k, hellaswag, truthfulqa, mmlu, or all)"
            exit 1
            ;;
    esac
done

echo ""
echo "============================================="
echo " Accuracy run complete"
echo "============================================="
echo " Server log:  $SERVER_LOG"
echo " Results:     ${OUTPUT_DIR}/lm_eval_*_${RESULT_TAG}.json"
echo "============================================="

# --- Upload results (same pattern as benchmark/run.sh) ---
if command -v buildkite-agent >/dev/null 2>&1; then
    shopt -s nullglob
    for artifact in "${OUTPUT_DIR}/lm_eval_"*"_${RESULT_TAG}.json" "$SERVER_LOG"; do
        [[ -e "$artifact" ]] && buildkite-agent artifact upload "$artifact" || true
    done
    shopt -u nullglob
fi
