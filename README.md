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
  }}'
```

Look for `answers.color.choice: "red"`. Confidence scores are heuristic, not calibrated probabilities.

See the [API docs](http://127.0.0.1:8001/docs) while the server is running, or run `.venv/bin/python chat.py` for a simple retrieval chat demo.
