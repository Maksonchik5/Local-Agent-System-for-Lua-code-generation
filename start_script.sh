#!/usr/bin/env bash

set -euo pipefail

COMPOSE_FILE="compose_nvidia.yaml"
MODEL_NAME="qwen2.5-coder:3b"
GPU_TEST_IMAGE="nvidia/cuda:12.3.1-base-ubuntu22.04"
APP_HEALTH_URL="http://localhost:8080/health"
WAIT_TIMEOUT_SECONDS=900
COMPOSE_CMD=()

log() {
    echo "[start] $1"
}

fail() {
    echo "[start] $1" >&2
    exit 1
}

detect_compose_command() {
    if docker compose version >/dev/null 2>&1; then
        COMPOSE_CMD=(docker compose)
        return 0
    fi

    if command -v docker-compose >/dev/null 2>&1; then
        COMPOSE_CMD=(docker-compose)
        return 0
    fi

    return 1
}

install_compose_plugin() {
    if [[ "${EUID}" -ne 0 ]]; then
        fail "Docker Compose недоступен. Запустите скрипт от root или установите docker-compose-plugin вручную."
    fi

    if ! command -v apt-get >/dev/null 2>&1; then
        fail "Docker Compose недоступен, а автоматическая установка поддерживается только для систем с apt-get."
    fi

    log "Docker Compose не найден. Пытаюсь установить docker-compose-plugin..."
    export DEBIAN_FRONTEND=noninteractive
    apt-get update
    apt-get install -y docker-compose-plugin
}

wait_for_model() {
    local start_ts
    start_ts="$(date +%s)"

    log "Жду, пока модель ${MODEL_NAME} появится в Ollama..."
    while true; do
        if "${COMPOSE_CMD[@]}" exec -T ollama ollama list 2>/dev/null | grep -q "${MODEL_NAME}"; then
            log "Модель ${MODEL_NAME} доступна."
            return 0
        fi

        if (( "$(date +%s)" - start_ts >= WAIT_TIMEOUT_SECONDS )); then
            "${COMPOSE_CMD[@]}" logs --tail=100 ollama ollama-init || true
            fail "Модель ${MODEL_NAME} не стала доступной за ${WAIT_TIMEOUT_SECONDS} секунд."
        fi

        sleep 5
    done
}

wait_for_app_health() {
    local start_ts
    start_ts="$(date +%s)"

    log "Жду, пока API начнет отвечать на ${APP_HEALTH_URL}..."
    while true; do
        if command -v curl >/dev/null 2>&1; then
            if curl -fsS "${APP_HEALTH_URL}" >/dev/null 2>&1; then
                log "API доступен."
                return 0
            fi
        else
            if "${COMPOSE_CMD[@]}" exec -T localscriptlua python - <<'PY'
import urllib.request
urllib.request.urlopen("http://localhost:8080/health", timeout=2)
PY
            then
                log "API доступен."
                return 0
            fi
        fi

        if (( "$(date +%s)" - start_ts >= WAIT_TIMEOUT_SECONDS )); then
            "${COMPOSE_CMD[@]}" logs --tail=100 localscriptlua || true
            fail "API не стал доступен за ${WAIT_TIMEOUT_SECONDS} секунд."
        fi

        sleep 3
    done
}

if ! command -v docker >/dev/null 2>&1; then
    fail "Docker не установлен."
fi

if ! docker info >/dev/null 2>&1; then
    fail "Docker daemon недоступен. Убедитесь, что Docker запущен и текущий пользователь имеет к нему доступ."
fi

if ! detect_compose_command; then
    install_compose_plugin

    if ! detect_compose_command; then
        fail "Не удалось установить Docker Compose plugin."
    fi
fi

if ! docker run --rm --gpus all "${GPU_TEST_IMAGE}" nvidia-smi >/dev/null 2>&1; then
    fail "GPU недоступна для Docker. Проверьте NVIDIA driver, nvidia-smi и nvidia-container-toolkit."
fi

log "Все предварительные проверки пройдены."
log "Поднимаю контейнеры из ${COMPOSE_FILE}..."
"${COMPOSE_CMD[@]}" -f "${COMPOSE_FILE}" up --build -d

wait_for_model
wait_for_app_health

log "Контейнеры подняты, модель загружена, API готов."
