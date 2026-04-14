# LocalScript

Локальная агентская система для генерации Lua-кода.

Модель по умолчанию:

```bash
ollama pull qwen2.5-coder:7b
```

## Запуск на NVIDIA GPU

Основной способ:

```bash
chmod +x start_script.sh
./start_script.sh
```

Скрипт:
- проверяет Docker
- проверяет GPU в Docker
- при необходимости пытается установить Docker Compose plugin
- поднимает `compose_nvidia.yaml`

Если нужно вручную:

```bash
docker compose -f compose_nvidia.yaml up --build -d
```

Остановка:

```bash
docker compose -f compose_nvidia.yaml down -v
```

## Запуск на CPU

Если Ollama уже запущена локально на хосте, можно поднять только API:

```bash
docker build -t localscriptlua .
docker run --rm -p 8080:8080 -e OLLAMA_HOST=http://host.docker.internal:11434 localscriptlua
```

## API

Health:

```bash
curl http://localhost:8080/health
```

Generate:

```bash
curl -X POST http://localhost:8080/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Из полученного списка email получи последний\n\n{\"wf\":{\"vars\":{\"emails\":[\"user1@example.com\",\"user2@example.com\",\"user3@example.com\"]}}}"
  }'
```

```bash
curl -X POST http://localhost:8080/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Из полученного списка email получи последний",
    "context_json": {
      "wf": {
        "vars": {
          "emails": [
            "user1@example.com",
            "user2@example.com",
            "user3@example.com"
          ]
        }
      }
    }
  }'
```
