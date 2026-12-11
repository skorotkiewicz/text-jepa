import torch
from transformers import AutoModel, AutoTokenizer

repo = "./slm-tavenel-jepa-124m" # "athenista/slm-tavenel-jepa-124m"
# For a frozen run, add revision="<full Hub commit>" to both calls.
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModel.from_pretrained(
    repo, trust_remote_code=True, dtype=torch.float32
).eval()

inputs = tokenizer(
    ["A dog runs across a grassy field.", "A train is waiting at a station."],
    add_special_tokens=False, padding=True, truncation=True,
    max_length=64, return_tensors="pt",
)
with torch.inference_mode():
    output = model(**inputs)

print(output.pooler_output.shape)  # torch.Size([2, 576])
embeddings = output.pooler_output  # raw masked-mean vectors
