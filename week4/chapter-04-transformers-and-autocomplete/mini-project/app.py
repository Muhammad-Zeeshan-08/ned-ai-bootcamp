"""
Week 4, Chapter 4 Mini-project: Ghost-Text Autocomplete
=======================================================
Run from the repository root:
  python week4/chapter-04-transformers-and-autocomplete/mini-project/train.py
  streamlit run week4/chapter-04-transformers-and-autocomplete/mini-project/app.py

Choose the prediction engine while keeping the same text-entry interface:
prefix lookup -> n-gram counts -> tiny GRU -> optional pretrained Transformer.
"""
from pathlib import Path
import html

import streamlit as st
import torch

from model import BLOCK_SIZE, CHARS, CORPUS, ITOS, STOI, TinyCharModel


HERE = Path(__file__).resolve().parent
CHECKPOINT_PATH = HERE / "artifacts" / "tiny_char_model.pt"


def load_neural_model():
    """Restore the trained character model, or return None before training."""
    if not CHECKPOINT_PATH.exists():
        return None

    # Load tensors onto CPU so the classroom app also works without a GPU.
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    # The saved vocabulary and context length must match the model definition.
    if checkpoint["chars"] != CHARS or checkpoint["block_size"] != BLOCK_SIZE:
        raise ValueError(
            "The checkpoint vocabulary or context length does not match model.py. "
            "Delete the old checkpoint and run mini-project/train.py again."
        )

    model = TinyCharModel(vocabulary_size=len(CHARS))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


@st.cache_resource
def cached_neural_model():
    """Cache the model so Streamlit does not reload it on every input change."""
    return load_neural_model()


@st.cache_resource
def cached_pretrained_model():
    """Load the optional pretrained model once, when the user selects it."""
    from pretrained_inference import load_pretrained_model
    return load_pretrained_model()


def prefix_completion(prefix):
    """Return the continuation of the first known sentence with this prefix."""
    matching_sentences = sorted({
        sentence
        for sentence in CORPUS
        if prefix and sentence.startswith(prefix.lower()) and sentence != prefix.lower()
    })
    if not matching_sentences:
        return ""
    return matching_sentences[0][len(prefix):]


def ngram_completion(prefix):
    """Choose the most common next character after the last context character."""
    from collections import Counter

    if not prefix:
        return ""
    next_characters = Counter()
    context = prefix.lower()[-1]
    for sentence in CORPUS:
        for current, following in zip(sentence, sentence[1:]):
            if current == context:
                next_characters[following] += 1
    if not next_characters:
        return ""
    return next_characters.most_common(1)[0][0]


def neural_completion(prefix, model, temperature):
    """Generate a short continuation one character at a time."""
    if not prefix or model is None:
        return ""

    context = [STOI[character] for character in prefix.lower() if character in STOI]
    if not context:
        return ""

    generated_characters = []
    for _ in range(28):
        context_window = context[-BLOCK_SIZE:]
        input_ids = torch.tensor([context_window], dtype=torch.long)

        with torch.no_grad():
            scores = model(input_ids)[0] / max(temperature, 0.05)
            probabilities = torch.softmax(scores, dim=0)
            next_id = int(torch.multinomial(probabilities, num_samples=1).item())

        next_character = ITOS[next_id]
        if next_character == "\n":
            break

        generated_characters.append(next_character)
        context.append(next_id)

    return "".join(generated_characters)


def pretrained_completion(prefix, model_bundle, temperature, max_new_tokens):
    """Run the optional pretrained model and return its inference metadata."""
    from pretrained_inference import generate_completion

    tokenizer, model, device = model_bundle
    return generate_completion(
        prefix,
        tokenizer,
        model,
        device,
        max_new_tokens=max_new_tokens,
    )


st.set_page_config(page_title="Tiny Autocomplete", page_icon="⌨️")
st.title("Tiny Autocomplete Assistant")
st.caption(
    "Type a prefix. Inspect the muted continuation. Accept it only when you want it."
)

typed_text = st.text_input(
    "Start typing",
    placeholder="I am interested in machine",
)
engine = st.selectbox(
    "Prediction engine",
    [
        "Prefix lookup",
        "N-gram counts",
        "Tiny neural model",
        "Pretrained tiny GPT-2 (optional)",
    ],
)
temperature = st.slider("Sampling temperature", 0.2, 1.5, 0.8, 0.1)
max_new_tokens = st.slider("Pretrained model new-token limit", 4, 48, 24, 4)

completion = ""
inference_details = None

if engine == "Prefix lookup":
    completion = prefix_completion(typed_text)

elif engine == "N-gram counts":
    completion = ngram_completion(typed_text)

elif engine == "Tiny neural model":
    neural_model = cached_neural_model()
    if neural_model is None:
        st.info("Train the character model first by running mini-project/train.py.")
    else:
        completion = neural_completion(typed_text, neural_model, temperature)

else:
    if typed_text:
        try:
            pretrained_model = cached_pretrained_model()
            inference_details = pretrained_completion(
                typed_text, pretrained_model, temperature, max_new_tokens
            )
            completion = inference_details["continuation"]
        except (ImportError, RuntimeError, OSError) as error:
            st.warning(
                "The optional pretrained model is not available. Install "
                "week4/requirements-transformers.txt and check internet access "
                "for the first model download."
            )
            st.caption(str(error))

st.markdown("**Ghost-text preview**")
preview = (
    f'<div style="font:1.35rem monospace;padding:14px;border:1px solid #8885;'
    f'border-radius:9px;overflow-wrap:anywhere">'
    f'<span>{html.escape(typed_text)}</span>'
    f'<span style="color:#999">{html.escape(completion)}</span></div>'
)
st.markdown(preview, unsafe_allow_html=True)

accept_column, dismiss_column = st.columns(2)
with accept_column:
    if st.button("Accept suggestion", disabled=not bool(completion)):
        st.session_state["accepted_text"] = typed_text + completion
with dismiss_column:
    if st.button("Dismiss", disabled=not bool(completion)):
        st.session_state["accepted_text"] = ""

if st.session_state.get("accepted_text"):
    st.success("Accepted: " + st.session_state["accepted_text"])

if inference_details:
    st.caption(
        f"Input shape: {inference_details['input_shape']} · "
        f"Output shape: {inference_details['output_shape']} · "
        f"Latency: {inference_details['latency_ms']:.1f} ms"
    )

st.caption(
    "The corpus and character model are classroom examples. Suggestions may be "
    "awkward or incorrect. They are never inserted without user acceptance."
)
