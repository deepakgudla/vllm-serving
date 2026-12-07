ARG VLLM_VERSION=v0.10.1.1
FROM vllm/vllm-openai:${VLLM_VERSION}

ENV HF_HOME=/cache \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PYTHONUNBUFFERED=1

COPY serve/start.sh /app/start.sh
RUN chmod +x /app/start.sh

EXPOSE 8000
ENTRYPOINT ["/app/start.sh"]
