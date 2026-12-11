"""Heuristic decision scoring over the frozen local SLM-Tavenel JEPA encoder."""

import json
import re
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, field_validator
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer

MODEL_ID = "jepa"
MODEL_DIR = Path(__file__).resolve().parent / "slm-tavenel-jepa-124m"
MAX_STATE_CHARS = 4_000
DEFAULT_MIN_MARGIN = 0.05
RERANKER_WEIGHT = 0.1
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]
Key = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
MinMargin = Annotated[float, Field(
    ge=0, le=1, strict=True,
    description="Abstain when the top two scores differ by less than this amount. Set to 0 to disable.",
)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Choice(StrictModel):
    type: Literal["choice"]
    instructions: ShortText
    criteria: (
        Annotated[dict[Key, ShortText], Field(min_length=2, max_length=16)]
        | Annotated[list[Key], Field(min_length=2, max_length=16)]
    )

    @field_validator("criteria")
    @classmethod
    def unique_labels(cls, criteria):
        if isinstance(criteria, list) and len(set(criteria)) != len(criteria):
            raise ValueError("choice criteria labels must be unique")
        return criteria

    def labels(self):
        return self.criteria if isinstance(self.criteria, dict) else {label: label for label in self.criteria}


class Noul(StrictModel):
    type: Literal["noul"]
    instructions: ShortText
    criteria: dict[Literal["true", "false"], ShortText] | None = Field(
        default=None, min_length=2, max_length=2,
    )


class Score(StrictModel):
    type: Literal["score"]
    instructions: ShortText
    criteria: list[ShortText] = Field(min_length=2, max_length=16)


Question = Annotated[Choice | Noul | Score, Field(discriminator="type")]


class DecisionRequest(StrictModel):
    model: str
    state: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_STATE_CHARS)] | dict[str, JsonValue]
    questions: dict[Key, Question] = Field(min_length=1, max_length=16)
    min_margin: MinMargin = DEFAULT_MIN_MARGIN

    def state_text(self):
        if isinstance(self.state, str):
            return self.state
        text = json.dumps(self.state, ensure_ascii=False)
        if len(text) > MAX_STATE_CHARS:
            raise ValueError(f"serialized state exceeds {MAX_STATE_CHARS} characters")
        return text


class Encoder:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            MODEL_DIR, trust_remote_code=True, local_files_only=True, dtype=torch.float32,
        ).eval()
        self.max_length = self.model.config.representation_max_length
        self.lock = Lock()

    @torch.inference_mode()
    def encode(self, texts):
        vectors, tokens = [], 0
        with self.lock:
            for i in range(0, len(texts), 16):
                inputs = self.tokenizer(
                    texts[i:i + 16], add_special_tokens=False, padding=True, truncation=True,
                    max_length=self.max_length, return_tensors="pt",
                )
                tokens += inputs.attention_mask.sum().item()
                vectors.append(self.model(**inputs).pooler_output)
        return torch.cat(vectors), tokens


_STOP = set("a an the is are was were be been being am do does did have has had who what when where which how why can could would should will of to on for in at and or it this that some any still".split())
_NEGATION = {"not", "no", "never", "without"}
_ALIASES = {"arrives": "arrive", "arrived": "arrive", "contains": "contain", "closed": "close", "declined": "decline", "rejected": "reject", "accepted": "accept", "agreed": "agree", "agrees": "agree", "shipped": "ship", "delivered": "deliver", "written": "write"}
_OPPOSITES = {"open": {"close"}, "close": {"open"}, "accept": {"decline", "reject"}, "decline": {"accept", "agree"}, "allow": {"ban", "forbid"}, "enable": {"disable"}, "approve": {"deny", "reject"}}
_SYNONYMS = {"accept": {"agree"}}


def words(text):
    text = re.sub(r"n['’]t\b", " not", text.casefold())
    tokens = re.findall(r"[^\W_]+", text)
    return [_ALIASES.get(w, w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w) for w in tokens]


def focus_words(text):
    return set(words(text)) - _STOP - _NEGATION


def occurrences(tokens, phrase):
    return (i for i in range(len(tokens) - len(phrase) + 1) if tokens[i:i + len(phrase)] == phrase)


def negated(tokens, position):
    return bool(_NEGATION.intersection(tokens[max(0, position - 3):position]))


def choice_evidence(clauses, focus, label):
    phrase = words(label)
    if not phrase:
        return 0.0
    best = 0.0
    for tokens in clauses:
        anchors = [i for i, token in enumerate(tokens) if token in focus - set(phrase)]
        for start in occurrences(tokens, phrase):
            end = start + len(phrase) - 1
            if negated(tokens, start):
                continue
            # In a change "from A to B", A is not the resulting value.
            if start and tokens[start - 1] == "from" and "to" in tokens[end + 1:]:
                continue
            distance = min((min(abs(start - i), abs(end - i)) for i in anchors), default=12)
            best = max(best, 0.55 + 1.2 / max(1, distance))
    return best


def polarity_evidence(clauses, question):
    """Find explicit positive or negative evidence; abstain on conflicting matches."""
    focus = focus_words(question)
    if not focus:
        return 0.0
    final_term = next(term for term in reversed(words(question)) if term in focus)
    assessments = []
    for tokens in clauses:
        matches = []
        for term in focus:
            equivalents = {term} | _SYNONYMS.get(term, set())
            matches.extend((term, i, 1) for i, token in enumerate(tokens) if token in equivalents)
            matches.extend((term, i, -1) for i, token in enumerate(tokens) if token in _OPPOSITES.get(term, set()))
        if not matches:
            continue
        matched = {term for term, _, _ in matches}
        coverage = len(matched) / len(focus)
        has_relation = bool(matched.intersection(_OPPOSITES))
        explicit_request = "request" in focus and "please" in tokens and final_term in matched
        if final_term not in matched and not (has_relation and coverage >= 0.5):
            continue
        if coverage < 0.5 and not explicit_request and not any(negated(tokens, i) for _, i, _ in matches):
            continue
        if final_term not in matched:
            coverage *= 0.5
        span = max(i for _, i, _ in matches) - min(i for _, i, _ in matches)
        strength = coverage / (1 + 0.12 * span)
        negative = any(sign < 0 or negated(tokens, i) for _, i, sign in matches)
        assessments.append((strength, -1 if negative else 1))
    positive = max((strength for strength, sign in assessments if sign > 0), default=0.0)
    negative = max((strength for strength, sign in assessments if sign < 0), default=0.0)
    polarity = positive - negative
    return -polarity if _NEGATION.intersection(words(question)) else polarity


def rounded(value):
    return round(float(value), 4)


class DecisionModel:
    def __init__(self, encoder, reranker=None):
        self.encoder = encoder
        self.reranker = reranker

    def decide(self, request):
        state = request.state_text()
        parts = [part.strip() for part in re.split(r"[;!?\n]+|\.(?=\s|$)|,|\band\b", state, flags=re.IGNORECASE) if part.strip()][:8]
        clauses = [words(part) for part in parts]
        evidence = list(dict.fromkeys([state, *parts]))
        plans = []
        for key, question in request.questions.items():
            if isinstance(question, Choice):
                labels = question.labels()
            elif isinstance(question, Score):
                labels = dict(enumerate(question.criteria))
            else:
                labels = question.criteria or {"true": "Yes", "false": "No"}
            prompts = [f"{question.instructions} {label}" for label in labels.values()]
            plans.append((key, question, labels, prompts))
        texts = list(dict.fromkeys(evidence + [prompt for _, _, _, prompts in plans for prompt in prompts]))
        vectors, usage = self.encoder.encode(texts)
        vectors = normalize(vectors, dim=1)
        by_text = dict(zip(texts, vectors))
        sources = torch.stack([by_text[text] for text in evidence])

        relevance = None
        if self.reranker is not None:
            descriptions = list(dict.fromkeys(label for _, _, labels, _ in plans for label in labels.values()))
            relevance_scores, rerank_tokens = self.reranker.score(state, descriptions)
            relevance = dict(zip(descriptions, relevance_scores))
            usage += rerank_tokens

        answers = {}
        for key, question, labels, prompts in plans:
            options = torch.stack([by_text[prompt] for prompt in prompts])
            similarity = sources @ options.T
            semantic = 0.6 * similarity[0] + 0.4 * similarity.max(dim=0).values
            if isinstance(question, Noul):
                # Yes/no labels alone are weak semantic cues; descriptions help.
                weight = 3.0 if question.criteria else 0.5
                polarity = 5 * polarity_evidence(clauses, question.instructions)
                logits = weight * semantic + torch.tensor([polarity if label == "true" else 0 for label in labels])
            else:
                focus = focus_words(question.instructions)
                grounded = [choice_evidence(clauses, focus, text) for text in labels.values()]
                logits = 8 * semantic + 3 * torch.tensor(grounded)
            if relevance is not None:
                scores = torch.stack([relevance[label] for label in labels.values()])
                # Standardize within each question; keep the JEPA and rule scores.
                adjustment = (scores - scores.mean()) / scores.std(unbiased=False).clamp_min(0.1)
                logits = logits + RERANKER_WEIGHT * adjustment
            probabilities = logits.softmax(dim=0)
            top = probabilities.topk(2).values
            margin = float(top[0] - top[1])
            abstained = margin < request.min_margin
            keys = list(labels)
            scores = {key: rounded(p) for key, p in zip(keys, probabilities)}
            answer = {
                "type": question.type,
                "abstained": abstained,
                "margin": rounded(margin),
                "confidence": rounded(margin),
                "answer_confidence": rounded(top[0]),
                "probabilities": scores,
                "action": {"act_probability": 0.0 if abstained else rounded(margin)},
            }
            if isinstance(question, Noul):
                answer["noul"] = None if abstained else scores["true"]
                answer["confidence"] = answer["answer_confidence"]
            else:
                answer[question.type] = None if abstained else keys[probabilities.argmax().item()]
            answers[key] = answer
        return {"model": MODEL_ID, "answers": answers, "usage": {"input_tokens": usage, "output_tokens": 0}}
