#!/usr/bin/env bash
# Copyright (c) 2026 Relax Authors. All Rights Reserved.

# MiMo Flash AgentSpark GRPO on an existing 128-GPU Ray cluster.
# Set MIMO_SOP_ROOT, HARNESS_CONFIG, HF_CHECKPOINT, DATA_DIR and EXP_NAME.
# Run this script with --dry-run before submitting the same command without it.
set -eo pipefail
: "${MIMO_SOP_ROOT:?Set the directory containing model-runtime.sh and the AgentSpark checkout}"
: "${HARNESS_CONFIG:?Set the business JSON config for this run}"
: "${HF_CHECKPOINT:?Set the shared HF checkpoint directory}"
: "${DATA_DIR:?Set the prepared business data directory}"
: "${EXP_NAME:?Set the experiment name}"
export HARNESS_CONFIG HF_CHECKPOINT DATA_DIR EXP_NAME
RELAX_ROOT="${RELAX_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P)}"
source "$MIMO_SOP_ROOT/model-runtime.sh"
# Enable the transport logs used to diagnose duplicate generation requests.
export RUST_LOG='warn,hyper_util::client::legacy::client=debug,hyper::proto::h1::dispatch=debug'
RUNTIME_ENV_JSON=$(python -c 'import json,os; x=json.loads(os.environ["RUNTIME_ENV_JSON"]); x["env_vars"]["RUST_LOG"]=os.environ["RUST_LOG"]; print(json.dumps(x))')
export RUNTIME_ENV_JSON
RESOURCE_ARGS=(--resource '{"actor":[1,128],"rollout":[1,128]}' --num-gpus-per-node 8 --colocate --num-data-storage-units 16 --max-staleness 0)
ACTOR_PARALLEL_ARGS=(
    --tensor-model-parallel-size 2
    --pipeline-model-parallel-size 8
    --pipeline-model-parallel-layout 'Et*5|t*6|t*6|t*6|t*6|t*7|t*6|t*6L'
    --expert-model-parallel-size 8
    --expert-tensor-parallel-size 1
    --context-parallel-size 4
    --cp-comm-type a2a
    --sequence-parallel
    --seq-length 131072
    --max-tokens-per-gpu 32768
    --qkv-format thd
    --use-dynamic-batch-size
    --attention-backend fused
    --attention-softmax-in-fp32
    --moe-permute-fusion
    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1
    --recompute-loss-function
    --freeze-vision-model
    --freeze-vision-projection
    --optimizer-cpu-offload
    --optimizer-offload-fraction 1.0
    --overlap-cpu-optimizer-d2h-h2d
    --use-precision-aware-optimizer
    --accumulate-allreduce-grads-in-fp32
    --empty-unused-memory-level 1
    --log-probs-chunk-size 4096
)
source "${AGENTSPARK_ROOT:-$MIMO_SOP_ROOT/relax-aim-agentspark-r14}/recipes/agentspark.sh"
export RELAX_ROOT MODEL_CONFIG="$RELAX_ROOT/scripts/models/mimo-v2.6-flash.sh"
export PYTHON_BIN="$PYTHON" ACCEPT_REJECTIONS=1
export CHAT_TEMPLATE_KWARGS='{"thinking_mode":"thinking","enable_thinking":true}' HARNESS_AGENTSPARK_MODEL=MiMo-V2.6-Flash
export AGENTIC_REASONING_PARSER=mimo AGENTIC_TOOL_CALL_PARSER=mimo AGENTIC_CONCURRENCY=32
NUM_ROLLOUT=1 ROLLOUT_BATCH_SIZE=64 N_SAMPLES_PER_PROMPT=4
CONTEXT_PARALLEL_SIZE=4 CONTEXT_LENGTH=131072 MAX_RESPONSE_LEN=8192 GPUS_PER_ENGINE=16

ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-0.8}"
case "${1:-}" in
    --dry-run) DRY_RUN=1 ;;
    "") ;;
    *) echo "Usage: bash $0 [--dry-run]" >&2; exit 2 ;;
esac

agentspark_prepare_run
source "$MODEL_CONFIG"
set +x

CHECKPOINT_DIR="${SAVE_DIR:-$RUN_DIR/checkpoints}/$EXP_NAME"
CKPT_ARGS=(
    --hf-checkpoint "$HF_CHECKPOINT"
    --ref-load "$HF_CHECKPOINT"
    --load "$CHECKPOINT_DIR"
    --save "$CHECKPOINT_DIR"
    --save-interval "${SAVE_INTERVAL:-1}"
    --max-actor-ckpt-to-keep 1
    --megatron-to-hf-mode bridge
)
if [[ -f "$CHECKPOINT_DIR/latest_checkpointed_iteration.txt" ]]; then
    CKPT_ARGS+=(--use-checkpoint-opt-param-scheduler)
fi

ROLLOUT_ARGS=(
    --num-steps-per-rollout 1 --rollout-shuffle --balance-data --rollout-max-prompt-len 122880 --image-max-token-num 1024
    --prompt-data "$PROMPT_SET"
    --input-key messages
    --label-key label
    --metadata-key metadata
    --multimodal-keys '{"image":"images"}'
    --num-rollout "$NUM_ROLLOUT"
    --rollout-batch-size "$ROLLOUT_BATCH_SIZE"
    --n-samples-per-prompt "$N_SAMPLES_PER_PROMPT"
    --global-batch-size "$((ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT))"
    --rollout-temperature "$ROLLOUT_TEMPERATURE"
    --rollout-top-p 1.0
    --rollout-top-k -1
    --rollout-max-context-len "${CONTEXT_LENGTH:-4096}"
    --rollout-max-response-len "${MAX_RESPONSE_LEN:-1024}"
    --rollout-result-dir "$RUN_DIR/diagnostics/rollout-results"
    --dump-agentic-obs "$RUN_DIR/diagnostics/observations"
)

AGENTIC_ARGS=(
    --agent-env HARNESS_RECIPE=native
    --use-agentic-rollout
    --agent-command "$HARNESS_AGENT_COMMAND"
    --agent-cwd "$HARNESS_WORKSPACE"
    --agent-timeout "${AGENT_TIMEOUT:-1800}"
    --agentic-concurrency "$AGENTIC_CONCURRENCY"
    --apply-chat-template-kwargs "$HARNESS_TEMPLATE_KWARGS"
)
if [[ -n "${AGENTIC_REASONING_PARSER:-}" ]]; then
    AGENTIC_ARGS+=(--agentic-reasoning-parser "$AGENTIC_REASONING_PARSER")
fi
if [[ -n "${AGENTIC_TOOL_CALL_PARSER:-}" ]]; then
    AGENTIC_ARGS+=(--agentic-tool-call-parser "$AGENTIC_TOOL_CALL_PARSER")
fi

# Keep the model's own parallelism, optimizer and inference options in these arrays.
RAY_RESOURCE_ARGS=("${RESOURCE_ARGS[@]}")
MEGATRON_ARGS=("${ACTOR_PARALLEL_ARGS[@]}" --bf16 --selective-offload --log-probs-max-tokens-per-gpu 32768)
OPTIMIZER_ARGS=(
    --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 --clip-grad 1
    --optimizer adam
    --lr "${LEARNING_RATE:-1e-6}"
    --lr-decay-style constant
)
LOG_ARGS=()
if [[ ${USE_CLEARML:-0} == 1 ]]; then
    LOG_ARGS+=(
        --use-clearml
        --use-metrics-service
        --tb-project-name "${PROJECT_NAME:-Relax/rl/agentspark}"
        --tb-experiment-name "$EXP_NAME-$(date +%Y%m%d-%H%M%S)"
    )
fi
SGLANG_ARGS=(
    --sglang-router-policy consistent_hashing
    --sglang-router-request-timeout-secs 1800
    --sglang-watchdog-timeout 3600
    --sglang-pipeline-parallel-size 2 --sglang-json-model-override-args '{"moe_router_dtype":"float32","mimo_enable_audio_encoder":false}'
    --sglang-context-length 131072 --sglang-chunked-prefill-size 2048 --sglang-dtype bfloat16
    --sglang-disable-cuda-graph --sglang-mem-fraction-static 0.85 --use-rollout-routing-replay
    --rollout-num-gpus-per-engine "${GPUS_PER_ENGINE:-1}"
    --trust-remote-code
)
TRAIN_ARGS=(
    "${RAY_RESOURCE_ARGS[@]}"
    "${MODEL_ADAPTER_ARGS[@]}"
    "${MODEL_ARGS[@]}"
    "${CKPT_ARGS[@]}"
    "${ROLLOUT_ARGS[@]}"
    "${AGENTIC_ARGS[@]}"
    "${V21_ARGS[@]}"
    "${OPTIMIZER_ARGS[@]}"
    "${LOG_ARGS[@]}"
    "${SGLANG_ARGS[@]}"
    "${MEGATRON_ARGS[@]}"
)
agentspark_prepare_submission "${TRAIN_ARGS[@]}"
if [[ ${DRY_RUN:-0} != 1 ]]; then
    ray job submit ${RAY_NO_WAIT:+--no-wait} \
        --submission-id="$HARNESS_SUBMISSION_ID" \
        --address="$RAY_DASHBOARD_ADDRESS" \
        --runtime-env-json="$RUNTIME_ENV_JSON" \
        ${WORKING_DIR:+--working-dir "$WORKING_DIR"} \
        -- "$PYTHON_BIN" -m relax.entrypoints.train "${TRAIN_ARGS[@]}" \
        2>&1 | tee "$RUN_DIR/logs/train-$(date +%Y%m%d-%H%M%S)-$$.log"
    if [[ -z ${RAY_NO_WAIT:-} ]]; then
        "$PYTHON_BIN" -m harness_rl.direct_launch finish
    fi
fi
