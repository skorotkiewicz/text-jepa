# JEPA Decision API

Run a local decision API using the 124M SLM-Tavenel JEPA model. It scores options and yes/no questions without generating text.

## 1. Install and download the model

From the repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/hf download athenista/slm-tavenel-jepa-124m --local-dir slm-tavenel-jepa-124m
```

Skip the download if the checkpoint is already in `slm-tavenel-jepa-124m/`.

## 2. Start the server

```sh
.venv/bin/python -m uvicorn api:app --host 127.0.0.1 --port 8001
```

## 3. Make a decision

In another terminal:

```sh
curl -fsS http://127.0.0.1:8001/v1/decisions \
  -H 'Content-Type: application/json' \
  -d '{"model":"jepa","state":"The red ball is inside the blue box.","questions":{
    "color":{"type":"choice","instructions":"What color is the ball?","criteria":["red","blue","green"]}
  }}' | jq
```

Look for `answers.color.choice: "red"`. Confidence scores are heuristic, not calibrated probabilities.

Examples: 

```sh
curl -sS http://127.0.0.1:8001/v1/decisions \
  -H 'Content-Type: application/json' \
  -d '{"model":"jepa","state":"The red ball is inside the blue box.","questions":{
    "color":{"type":"choice","instructions":"What color is the ball?","criteria":{"r":"Red","b":"Blue","g":"Green"}},
    "box":{"type":"noul","instructions":"Is the box blue?"}
  }}' | jq

curl http://127.0.0.1:8001/v1/decisions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "jepa",
    "state": "I was charged twice, please return the money.",
    "questions": {
      "intent": {
        "type": "choice",
        "instructions": "What does the customer want?",
        "criteria": ["refund", "cancel", "information", "other"]
      },
      "urgency": {
        "type": "score",
        "instructions": "Rate urgency.",
        "criteria": ["routine", "low", "moderate", "high", "critical"]
      },
      "sensitive": {
        "type": "noul",
        "instructions": "Is this a fraud/security issue?"
      }
    }
  }' | jq
```

If the top two scores differ by less than `0.05`, the API returns `"abstained": true` and a `null` answer (`choice`, `score`, or `noul`). It still returns the scores and their `margin`. Set a top-level `"min_margin": 0` to disable abstention, or raise it to abstain more often.

Jev-style clients can use `POST /v1/systemone` with the same request and `model: "jepa"`. This route defaults to `min_margin: 0` so benchmark runners get a concrete answer. `/v1/decisions` still abstains by default.

See the [API docs](http://127.0.0.1:8001/docs) while the server is running, or run `.venv/bin/python chat.py` for a simple retrieval chat demo.
