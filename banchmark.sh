#!/usr/bin/env bash
set -e

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

revision=609a664e81f46e03731600bd7bd9f1b7a61257c5
endpoint=${1:-http://127.0.0.1:8001}
work=$(mktemp -d "${TMPDIR:-/tmp}/text-jepa-jevbench.XXXXXX")
out="$work/results"
upstream="$work/upstream"
mkdir -p "$out"
printf 'Results directory: %s\n' "$out"

git clone --quiet --depth 1 --filter=blob:none --sparse \
  https://github.com/fstandhartinger/jevbench.git "$upstream"
if [ "$(git -C "$upstream" rev-parse HEAD)" != "$revision" ]; then
  git -C "$upstream" fetch --quiet --depth 1 origin "$revision"
  git -C "$upstream" checkout --quiet --detach "$revision"
fi
git -C "$upstream" sparse-checkout set jevbench datasets/public
cd "$upstream"

python3 -m jevbench.cli run \
  --tasks datasets/public/original.jsonl \
  --adapter typesafe \
  --endpoint "$endpoint" \
  --model jepa --key-env "${JEPA_API_KEY:+JEPA_API_KEY}" \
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
