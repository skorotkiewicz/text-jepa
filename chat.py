"""A small retrieval chat demo for the local SLM-Tavenel JEPA checkpoint."""

import argparse
from pathlib import Path

import torch
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer

MODEL_DIR = Path(__file__).resolve().parent / "slm-tavenel-jepa-124m"

# Add example messages and the reply they should map to.
REPLIES = [
    (("Hello!", "Hi there!"), "Hi! Ask me about this model or how this demo works."),
    (
        ("What model are you?", "What is SLM-Tavenel JEPA?"),
        "SLM-Tavenel JEPA 124M is an English text embedding model trained on COCO image captions.",
    ),
    (
        ("How does retrieval work?", "How do you choose a reply?"),
        "I embed your message and compare it with example messages using centered cosine similarity, "
        "then return the saved reply for the closest match.",
    ),
    (
        ("Can you generate new answers?", "Can you write a story?"),
        "No. This checkpoint returns embeddings, not generated text. I can only return saved replies.",
    ),
    (
        ("What is the maximum input length?", "How many tokens can I enter?"),
        "This demo truncates each message to 64 tokens, the checkpoint's supported input length.",
    ),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--min-score", type=float, default=0.70,
        help="minimum centered cosine similarity for a reply (default: %(default)s)",
    )
    args = parser.parse_args()
    if not -1 <= args.min_score <= 1:
        parser.error("--min-score must be between -1 and 1")

    print("Loading local model…", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModel.from_pretrained(
        MODEL_DIR, trust_remote_code=True, local_files_only=True, dtype=torch.float32,
    ).eval()

    @torch.inference_mode()
    def embed(texts):
        inputs = tokenizer(
            texts, add_special_tokens=False, padding=True, truncation=True,
            max_length=64, return_tensors="pt",
        )
        return model(**inputs).pooler_output

    examples = [(message, reply) for messages, reply in REPLIES for message in messages]
    embeddings = embed([message for message, _ in examples])
    # Subtract the same example-bank mean from both examples and queries.
    center = embeddings.mean(dim=0)
    bank = normalize(embeddings - center, dim=1)

    print("Retrieval chat: ask about the model (e.g. 'Can you write a story?'). Type /quit to exit.")
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if message.lower() == "/quit":
            break
        if not message:
            continue

        query = normalize(embed([message]) - center, dim=1)[0]
        scores = bank @ query
        index = scores.argmax().item()
        if scores[index].item() >= args.min_score:
            print(f"Bot: {examples[index][1]}")
        else:
            print("Bot: I couldn't find a close match. Try asking about the model or how replies work.")


if __name__ == "__main__":
    main()
