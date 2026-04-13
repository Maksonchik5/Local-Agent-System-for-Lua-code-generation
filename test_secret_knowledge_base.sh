#!/usr/bin/env bash
set -euo pipefail

API_URL="${API_URL:-http://localhost:8080/generate}"
OUTPUT_FILE="${OUTPUT_FILE:-secret_knowledge_base_test_results.txt}"

: > "$OUTPUT_FILE"

for file in $(find secret_knowledge_base/examples -maxdepth 1 -type f -name '*.json' | sort | head -n 20); do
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
done

echo "Done. Results saved to $OUTPUT_FILE"
