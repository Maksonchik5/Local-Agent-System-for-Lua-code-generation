#!/usr/bin/env bash
set -euo pipefail

API_URL="${API_URL:-http://localhost:8080/generate}"
OUTPUT_FILE="${OUTPUT_FILE:-random_mixed_knowledge_base_test_results.txt}"
TOTAL_TESTS="${TOTAL_TESTS:-50}"
RANDOM_SEED="${RANDOM_SEED:-42}"

RETRIEVER_COUNT=$((TOTAL_TESTS / 2))
SECRET_COUNT=$((TOTAL_TESTS - RETRIEVER_COUNT))

TMP_FILE="$(mktemp)"
trap 'rm -f "$TMP_FILE"' EXIT

: > "$OUTPUT_FILE"

python3 - "$RETRIEVER_COUNT" "$SECRET_COUNT" "$RANDOM_SEED" > "$TMP_FILE" <<'PY'
import random
import sys
from pathlib import Path

retriever_count = int(sys.argv[1])
secret_count = int(sys.argv[2])
seed = int(sys.argv[3])

rng = random.Random(seed)

retriever_files = sorted(str(path) for path in Path("knowledge_base/examples").glob("*.json"))
secret_files = sorted(str(path) for path in Path("secret_knowledge_base/examples").glob("*.json"))

if retriever_count > len(retriever_files):
    raise SystemExit(
        f"Requested {retriever_count} retriever tests, but only {len(retriever_files)} files exist."
    )

if secret_count > len(secret_files):
    raise SystemExit(
        f"Requested {secret_count} secret tests, but only {len(secret_files)} files exist."
    )

selected = rng.sample(retriever_files, retriever_count) + rng.sample(secret_files, secret_count)
rng.shuffle(selected)

for file_path in selected:
    print(file_path)
PY

echo "Selected tests:"
cat "$TMP_FILE"
echo

while IFS= read -r file; do
  echo "Processing $file..."

  payload="$(
    python3 - "$file" <<'PY'
import json
import sys

path = sys.argv[1]
with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)

prompt = data["user_request"] + "\n\n" + json.dumps(data["input_context"], ensure_ascii=False)
print(json.dumps({"prompt": prompt}, ensure_ascii=False))
PY
  )"

  response="$(
    curl -sS -X POST "$API_URL" \
      -H "Content-Type: application/json" \
      -d "$payload"
  )"

  python3 - "$file" "$response" >> "$OUTPUT_FILE" <<'PY'
import json
import sys

path = sys.argv[1]
raw_response = sys.argv[2]

with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)

print("=" * 80)
print(f"FILE: {path}")
print(f"TITLE: {data.get('title', '')}")
print("QUESTION:")
print(data["user_request"])
print()
print("CONTEXT:")
print(json.dumps(data["input_context"], ensure_ascii=False, indent=2))
print()
print("EXPECTED:")
print(json.dumps(data.get("expected_output", {}), ensure_ascii=False, indent=2))
print()
print("API RESPONSE:")
try:
    parsed = json.loads(raw_response)
    print(json.dumps(parsed, ensure_ascii=False, indent=2))
except json.JSONDecodeError:
    print(raw_response)
print()
PY
done < "$TMP_FILE"

echo "Done. Results saved to $OUTPUT_FILE"
