#!/usr/bin/env bash

set -euo pipefail

if ! command -v docker >/dev/null 2>&1; then
    echo "Docker не установлен"
    exit 1
fi

if ! docker info >/dev/null 2>&1; then
    echo "Docker daemon не запущен"
    exit 1
fi

if ! docker compose version >/dev/null 2>&1; then
    echo "Docker compose недоступен"
    exit 1
fi

if ! docker run --rm --gpus all nvidia/cuda:12.3.1-base-ubuntu22.04 nvidia-smi >/dev/null 2>&1; then
    echo "GPU недоступен для Docker"
    echo "Также проверьте Nvidia driver, nvidia-smi, nvidia-container-toolkit"
    exit 1
fi

echo "Все готово к запуску контейнера"
docker compose -f compose_nvidia.yaml up --build -d