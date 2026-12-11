"""Serve typed decision routes and a small OpenAI-compatible API subset."""

import base64
import json
import os
import struct
import time
from contextlib import asynccontextmanager
from secrets import compare_digest
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import Field, StringConstraints, ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from decision import MODEL_ID, DecisionModel, DecisionRequest, Encoder, MinMargin, StrictModel


@asynccontextmanager
async def lifespan(app):
    reranker = None
    if path := os.getenv("JEPA_RERANKER_DIR"):
        from reranker import RelevanceReranker

        reranker = RelevanceReranker(path)
    app.state.scorer = DecisionModel(Encoder(), reranker=reranker)
    app.state.api_key = os.getenv("JEPA_API_KEY")
    yield


def authorize(request: Request, authorization: Annotated[str | None, Header()] = None):
    key = request.app.state.api_key
    scheme, _, supplied = (authorization or "").partition(" ")
    if key and (scheme.lower() != "bearer" or not compare_digest(supplied.encode(), key.encode())):
        raise HTTPException(401, "Invalid or missing bearer token", headers={"WWW-Authenticate": "Bearer"})


app = FastAPI(title="JEPA decision API", lifespan=lifespan, dependencies=[Depends(authorize)])


def error_payload(message, status, code=None, param=None):
    return {"error": {
        "message": message,
        "type": "server_error" if status >= 500 else "invalid_request_error",
        "param": param,
        "code": code,
    }}


@app.exception_handler(StarletteHTTPException)
async def http_error(_request, exc):
    code = {401: "invalid_api_key", 404: "not_found"}.get(exc.status_code)
    return JSONResponse(error_payload(exc.detail, exc.status_code, code), exc.status_code, headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def validation_error(_request, exc):
    return validation_response(exc.errors()[0])


def validation_response(problem):
    location = ".".join(str(i) for i in problem["loc"] if i != "body") or None
    return JSONResponse(error_payload(problem["msg"], 400, param=location), 400)


def require_model(model):
    if model != MODEL_ID:
        raise HTTPException(404, f"Model {model!r} does not exist. Use {MODEL_ID!r}.")


def model_info():
    return {"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "local"}


@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [model_info()]}


@app.get("/v1/models/{model}")
def get_model(model: str):
    require_model(model)
    return model_info()


def run_decision(scorer, payload):
    require_model(payload.model)
    try:
        return scorer.decide(payload)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/v1/decisions")
def create_decision(payload: DecisionRequest, request: Request):
    return run_decision(request.app.state.scorer, payload)


class SystemOneRequest(DecisionRequest):
    # Jev-style clients can expect a concrete answer even when scores nearly tie.
    min_margin: MinMargin = 0.0


@app.post("/v1/systemone")
def create_system_one(payload: SystemOneRequest, request: Request):
    """Score typed decisions, with abstention off unless requested."""
    return run_decision(request.app.state.scorer, payload)


class Message(StrictModel):
    role: Literal["system", "developer", "user", "assistant"]
    content: str = Field(max_length=32_000)


class ResponseFormat(StrictModel):
    type: Literal["text", "json_object"]


class ChatRequest(StrictModel):
    model: str
    messages: list[Message] = Field(min_length=1, max_length=32)
    stream: Literal[False] = False
    response_format: ResponseFormat | None = None


@app.post("/v1/chat/completions")
def chat_completion(payload: ChatRequest, request: Request):
    require_model(payload.model)
    content = next((message.content for message in reversed(payload.messages) if message.role == "user"), None)
    if content is None:
        raise HTTPException(400, "A user message containing decision JSON is required")
    try:
        data = json.loads(content)
    except (ValueError, RecursionError) as exc:
        raise HTTPException(400, "The last user message must contain a decision JSON object") from exc
    if not isinstance(data, dict):
        raise HTTPException(400, "The last user message must contain a decision JSON object")
    data.setdefault("model", payload.model)
    try:
        decision_request = DecisionRequest.model_validate(data)
    except ValidationError as exc:
        return validation_response(exc.errors()[0])
    scorer = request.app.state.scorer
    result = run_decision(scorer, decision_request)
    answer = json.dumps(result, ensure_ascii=False)
    # The JSON is serialized by the server, not generated by the model.
    output_tokens = len(scorer.encoder.tokenizer.tokenize(answer, verbose=False))
    input_tokens = result["usage"]["input_tokens"]
    return {
        "id": f"chatcmpl-{uuid4().hex}", "object": "chat.completion",
        "created": int(time.time()), "model": MODEL_ID,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": input_tokens, "completion_tokens": output_tokens, "total_tokens": input_tokens + output_tokens},
    }


EmbeddingText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class EmbeddingRequest(StrictModel):
    model: str
    input: EmbeddingText | Annotated[list[EmbeddingText], Field(min_length=1, max_length=64)]
    encoding_format: Literal["float", "base64"] = "float"
    dimensions: Literal[576] | None = None
    user: str | None = None


@app.post("/v1/embeddings")
def embeddings(payload: EmbeddingRequest, request: Request):
    require_model(payload.model)
    texts = [payload.input] if isinstance(payload.input, str) else payload.input
    vectors, count = request.app.state.scorer.encoder.encode(texts)
    data = []
    for i, vector in enumerate(vectors.tolist()):
        if payload.encoding_format == "base64":
            vector = base64.b64encode(struct.pack("<576f", *vector)).decode("ascii")
        data.append({"object": "embedding", "index": i, "embedding": vector})
    return {"object": "list", "model": MODEL_ID, "data": data, "usage": {"prompt_tokens": count, "total_tokens": count}}
