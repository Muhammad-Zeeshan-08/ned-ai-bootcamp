"""
Class 4, Lesson 2: Embeddings from a Pretrained Model
=====================================================
Install once if needed:
  python -m pip install -r week4/requirements-transformers.txt

Run from the repository root (with week4/.venv active):
  python week4/day2/01_transformers_and_inference/02_embeddings.py
"""
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "EleutherAI/pythia-14m"
LOCAL_MODEL_DIR = Path(__file__).resolve().parent / "models" / "pythia-14m"
SOURCE = LOCAL_MODEL_DIR if LOCAL_MODEL_DIR.exists() else MODEL_NAME

# Load from the bundled repo folder when present (no download needed).
try:
    tokenizer = AutoTokenizer.from_pretrained(SOURCE, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        SOURCE, use_safetensors=True, local_files_only=True
    )
except OSError:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, use_safetensors=True)
# Switch from training mode to prediction (inference) mode:
# disables training-only behavior such as Dropout so outputs are consistent.
model.eval()

sentences = [
    "I am interested in machine",
    "I am repairing the machine",
]

# Read the model's built-in embedding lookup table.
# It stores one learned 128-number vector for every token ID in Pythia-14M's vocabulary.
embedding_table = model.get_input_embeddings()

for sentence in sentences:
    # return_tensors="pt" returns PyTorch tensor shape [batch=1, sequence_length].
    input_ids = tokenizer(sentence, return_tensors="pt")["input_ids"]

    # inference_mode() skips gradient tracking because we are only inspecting values
    # (faster and uses less memory than training mode).
    # Shape out: [batch=1, sequence_length=5, embedding_size=128].
    # That means: 1 sentence, 5 tokens, and 128 learned numbers describing each token.
    with torch.inference_mode():
        embeddings = embedding_table(input_ids)

    last_id = int(input_ids[0, -1])
    last_vector = embeddings[0, -1]
    print("\nSentence:", sentence)
    print("Embedding shape:", list(embeddings.shape))
    print("Last token ID:", last_id)
    print("First 4 numbers:", [round(value, 3) for value in last_vector[:4].tolist()])

print("\nTakeaway: ' machine' gets the exact same starting vector in both sentences.")
print("Self-attention uses the earlier words to change its meaning inside the model.")
