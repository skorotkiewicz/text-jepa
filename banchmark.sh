cd /tmp/text-jepa-jevbench.x9yzzw/upstream
out=$(mktemp -d)

python3 -m jevbench.cli run \
  --tasks datasets/public/original.jsonl \
  --adapter typesafe \
  --endpoint http://127.0.0.1:8001 \
  --model jepa --key-env '' \
  --reserve-usd 0 --delay-s 0 \
  --cost-basis no_billable_account_public_endpoint \
  --results "$out/results.jsonl" \
  --raw-dir "$out/raw" --ledger "$out/ledger.jsonl"

python3 -m jevbench.cli summarize \
  --tasks datasets/public/original.jsonl \
  --results "$out/results.jsonl" \
  --public-export "$out/summary.json"

echo "$out
