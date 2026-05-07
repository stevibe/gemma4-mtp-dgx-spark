ARG VLLM_IMAGE=vllm/vllm-openai:gemma4-0505-arm64-cu130
FROM ${VLLM_IMAGE}

ARG APPLY_VLLM_PR_PATCH=1
ARG VLLM_PR_NUMBER=41745
ARG VLLM_PATCH_REPO=https://github.com/vllm-project/vllm.git
ARG PATCH_TRANSFORMERS_FOR_MTP=1
ARG HF_HUB_VERSION=1.13.0
ARG REGEX_VERSION=2025.10.23
ARG TOKENIZERS_VERSION=0.22.1
ARG TRANSFORMERS_SOURCE=git

USER root

RUN (apt-get update && apt-get install -y --no-install-recommends git ca-certificates curl && rm -rf /var/lib/apt/lists/*) || true

RUN if [ "${PATCH_TRANSFORMERS_FOR_MTP}" = "1" ]; then \
      python3 -m pip install --no-cache-dir --upgrade --no-deps \
        "huggingface-hub==${HF_HUB_VERSION}" \
        "regex==${REGEX_VERSION}" \
        "tokenizers==${TOKENIZERS_VERSION}"; \
      if [ "${TRANSFORMERS_SOURCE}" = "git" ]; then \
        python3 -m pip install --no-cache-dir --upgrade --no-deps \
          "git+https://github.com/huggingface/transformers.git"; \
      else \
        python3 -m pip install --no-cache-dir --upgrade --no-deps --pre \
          "transformers>=5.7.0"; \
      fi; \
    fi

RUN if [ "${APPLY_VLLM_PR_PATCH}" = "1" ]; then \
      rm -rf /tmp/vllm-pr && \
      git clone --depth 1 "${VLLM_PATCH_REPO}" /tmp/vllm-pr && \
      cd /tmp/vllm-pr && \
      git fetch origin "pull/${VLLM_PR_NUMBER}/head:pr-${VLLM_PR_NUMBER}" && \
      git checkout "pr-${VLLM_PR_NUMBER}" && \
      SITE="$(python3 -c 'import site; print(site.getsitepackages()[0])')" && \
      echo "Python site-packages: ${SITE}" && \
      for f in \
        vllm/model_executor/models/gemma4_mtp.py \
        vllm/model_executor/models/gemma4.py \
        vllm/model_executor/models/gemma4_mm.py \
        vllm/model_executor/models/__init__.py \
      ; do \
        if [ -f "/tmp/vllm-pr/${f}" ]; then \
          echo "Patching ${SITE}/${f}" && \
          mkdir -p "$(dirname "${SITE}/${f}")" && \
          cp "/tmp/vllm-pr/${f}" "${SITE}/${f}"; \
        else \
          echo "PR file not found, skipping: ${f}"; \
        fi; \
      done; \
      rm -rf /tmp/vllm-pr; \
    fi

COPY docker/vllm/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
