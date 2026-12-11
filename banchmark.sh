#!/usr/bin/env bash
set -e

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

revision=609a664e81f46e03731600bd7bd9f1b7a61257c5
default_endpoint=http://127.0.0.1:8001
endpoint=${1:-$default_endpoint}
endpoint=${endpoint%/}
model=${2:-jepa}

# An explicit route wins. Otherwise use Laya's route or Jev's default.
case "$endpoint" in
  */v1/decisions) route=/v1/decisions ;;
  */v1/systemone) route=/v1/systemone ;;
  *)
    if [ "$model" = laya ]; then route=/v1/decisions; else route=/v1/systemone; fi
    ;;
esac
endpoint=${endpoint%"$route"}
key_env=${BENCHMARK_API_KEY:+BENCHMARK_API_KEY}
if [ -z "$key_env" ] && [ "$endpoint" = "$default_endpoint" ] && [ "$model" = jepa ]; then
  key_env=${JEPA_API_KEY:+JEPA_API_KEY}
fi
work=$(mktemp -d "${TMPDIR:-/tmp}/text-jepa-jevbench.XXXXXX")
out="$work/results"
upstream="$work/upstream"
mkdir -p "$out"
printf 'Benchmark: %s at %s%s\n' "$model" "$endpoint" "$route"
printf 'Results directory: %s\n' "$out"

git clone --quiet --depth 1 --filter=blob:none --sparse \
  https://github.com/fstandhartinger/jevbench.git "$upstream"
if [ "$(git -C "$upstream" rev-parse HEAD)" != "$revision" ]; then
  git -C "$upstream" fetch --quiet --depth 1 origin "$revision"
  git -C "$upstream" checkout --quiet --detach "$revision"
fi
git -C "$upstream" sparse-checkout set jevbench datasets/public
cd "$upstream"

# The pinned TypeSafe adapter appends /v1/systemone to its base URL.
# Only change the request path in this temporary checkout; scoring is unchanged.
if [ "$route" = /v1/decisions ]; then
  adapter=jevbench/adapters/typesafe.py
  if ! grep -Fq 'f"{self.endpoint}/v1/systemone"' "$adapter"; then
    printf 'Could not locate the request path in the JevBench adapter.\n' >&2
    exit 1
  fi
  sed 's|f"{self.endpoint}/v1/systemone"|f"{self.endpoint}/v1/decisions"|' \
    "$adapter" > "$adapter.tmp"
  mv "$adapter.tmp" "$adapter"
fi

python3 -m jevbench.cli run \
  --tasks datasets/public/original.jsonl \
  --adapter typesafe \
  --endpoint "$endpoint" \
  --model "$model" --key-env "$key_env" \
  --reserve-usd 0 --delay-s 0 \
  --cost-basis no_billable_account_public_endpoint \
  --results "$out/results.jsonl" \
  --raw-dir "$out/raw" --ledger "$out/ledger.jsonl"

python3 -m jevbench.cli summarize \
  --tasks datasets/public/original.jsonl \
  --results "$out/results.jsonl" \
  --public-export "$out/summary.json"

printf 'Summary: %s\n' "$out/summary.json"
python3 "$script_dir/benchmark_html.py" "$out/summary.json"
