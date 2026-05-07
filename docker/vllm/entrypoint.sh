#!/usr/bin/env bash
set -euo pipefail

: "${HF_TOKEN:?Set HF_TOKEN in .env}"
: "${PROFILE_NAME:=gemma4}"
: "${MODEL_ID:=google/gemma-4-26B-A4B-it}"
: "${SERVED_MODEL_NAME:=gemma4}"
: "${HOST:=0.0.0.0}"
: "${PORT:=8100}"
: "${MAX_MODEL_LEN:=8192}"
: "${MAX_NUM_BATCHED_TOKENS:=8192}"
: "${MAX_NUM_SEQS:=1}"
: "${GPU_MEMORY_UTILIZATION:=0.82}"
: "${KV_CACHE_DTYPE:=fp8}"
: "${ATTENTION_BACKEND:=auto}"
: "${LOAD_FORMAT:=safetensors}"
: "${LANGUAGE_MODEL_ONLY:=1}"
: "${REASONING_PARSER:=gemma4}"
: "${ENABLE_AUTO_TOOL_CHOICE:=1}"
: "${TOOL_CALL_PARSER:=gemma4}"
: "${PRESERVE_THINKING:=0}"
: "${ENABLE_MTP:=0}"

mkdir -p /logs
export HF_TOKEN="${HF_TOKEN}"
export HUGGING_FACE_HUB_TOKEN="${HF_TOKEN}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export VLLM_CPU_OMP_THREADS_BIND="${VLLM_CPU_OMP_THREADS_BIND:-1}"
export TORCHINDUCTOR_MAX_AUTOTUNE="${TORCHINDUCTOR_MAX_AUTOTUNE:-0}"
export TRITON_MAX_AUTOTUNE="${TRITON_MAX_AUTOTUNE:-0}"

python3 - <<'PY' || true
for m in ["vllm", "torch", "transformers", "huggingface_hub"]:
    try:
        mod = __import__(m)
        print(f"[Gemma4] {m}: {getattr(mod, '__version__', 'unknown')}")
    except Exception as e:
        print(f"[Gemma4] {m} import failed: {e!r}")
try:
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    print("[Gemma4] gemma4 in CONFIG_MAPPING:", "gemma4" in CONFIG_MAPPING)
    print("[Gemma4] gemma4_assistant in CONFIG_MAPPING:", "gemma4_assistant" in CONFIG_MAPPING)
except Exception as e:
    print("[Gemma4] CONFIG_MAPPING probe failed:", repr(e))
import importlib.util
print("[Gemma4] vllm gemma4_mtp module:", importlib.util.find_spec("vllm.model_executor.models.gemma4_mtp"))
PY

echo "[${PROFILE_NAME}] Target model: ${MODEL_ID}"
echo "[${PROFILE_NAME}] Served model: ${SERVED_MODEL_NAME}"
echo "[${PROFILE_NAME}] Endpoint: http://${HOST}:${PORT}/v1"
echo "[${PROFILE_NAME}] MTP: ${ENABLE_MTP}"
echo "[${PROFILE_NAME}] max_model_len=${MAX_MODEL_LEN} max_batched=${MAX_NUM_BATCHED_TOKENS} max_seqs=${MAX_NUM_SEQS} gpu_util=${GPU_MEMORY_UTILIZATION}"
echo "[${PROFILE_NAME}] load_format=${LOAD_FORMAT} attention=${ATTENTION_BACKEND}"

ARGS=(
  vllm serve "${MODEL_ID}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --host "${HOST}"
  --port "${PORT}"
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --kv-cache-dtype "${KV_CACHE_DTYPE}"
  --load-format "${LOAD_FORMAT}"
  --reasoning-parser "${REASONING_PARSER}"
  --enable-prefix-caching
  --enable-chunked-prefill
  --disable-custom-all-reduce
  --trust-remote-code
)

if [[ "${ATTENTION_BACKEND}" != "auto" && -n "${ATTENTION_BACKEND}" ]]; then
  ARGS+=(--attention-backend "${ATTENTION_BACKEND}")
fi

if [[ "${LANGUAGE_MODEL_ONLY}" = "1" ]]; then
  ARGS+=(--language-model-only)
fi

if [[ "${ENABLE_AUTO_TOOL_CHOICE}" = "1" ]]; then
  ARGS+=(--enable-auto-tool-choice --tool-call-parser "${TOOL_CALL_PARSER}")
fi

if [[ "${PRESERVE_THINKING}" = "1" ]]; then
  ARGS+=(--default-chat-template-kwargs '{"preserve_thinking": true}')
fi

if [[ "${ENABLE_MTP}" = "1" ]]; then
  : "${ASSISTANT_MODEL:?ASSISTANT_MODEL required when ENABLE_MTP=1}"
  : "${NUM_SPECULATIVE_TOKENS:=4}"
  echo "[${PROFILE_NAME}] Assistant model: ${ASSISTANT_MODEL}"
  echo "[${PROFILE_NAME}] Num speculative tokens: ${NUM_SPECULATIVE_TOKENS}"
  ARGS+=(--speculative-config "{\"model\":\"${ASSISTANT_MODEL}\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS}}")
fi

echo "[${PROFILE_NAME}] Final command:"
printf ' %q' "${ARGS[@]}"
echo

# shellcheck disable=SC2086
exec "${ARGS[@]}" ${EXTRA_ARGS_PROFILE:-} ${VLLM_EXTRA_ARGS:-} 2>&1 | tee "/logs/${PROFILE_NAME}.log"
