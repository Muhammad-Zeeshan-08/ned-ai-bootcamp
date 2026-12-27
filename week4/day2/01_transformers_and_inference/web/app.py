"""
Problem statement
Can an editor tell the difference between studying a machine and
repairing one? Try both sentences and compare the prediction engines.

For Tiny Transformer, train once from the repository root.
python week4/day2/01_transformers_and_inference/web/train_transformer.py
Prefix lookup and the hand calculation work without training.

Run from the repository root with the Week 4 environment active.
python -m streamlit run week4/day2/01_transformers_and_inference/web/app.py

Open the local address printed by Streamlit, usually http://127.0.0.1:8501.
"""

import html

import streamlit as st

from engines import ARTIFACTS, character_completion, followers, load_local, prefix_completion, word_prediction
from examples import REPAIR, STUDY, TRAIN
from inspectors import hand_calculation, show_embedding, show_prediction, show_tokens
from pretrained_inference import generate_completion, inspect_prompt, load_pretrained_model


@st.cache_resource
def local_model(name, modified):
    """Reload only when a new checkpoint is saved, even during a live lesson."""
    return load_local(name)


@st.cache_resource
def pretrained_model():
    """Load the optional Pythia model only when selected."""
    return load_pretrained_model()


def edit(text):
    """Change the editable widget before Streamlit redraws the page."""
    st.session_state.prefix = text
    st.session_state.dismissed = False


def refresh():
    """Forget the previous dismissal and request a new sample."""
    st.session_state.dismissed = False
    st.session_state.pop("prediction", None)


def dismiss():
    """Hide the current suggestion without editing the student's words."""
    st.session_state.dismissed = True


st.set_page_config(page_title="Autocomplete lab")
st.title("What comes next?")
editor, calculator = st.tabs(["Autocomplete", "Bonus · Q, K and V by hand"])
with calculator:
    hand_calculation()

with editor:
    st.caption("Compare the first two sentences or test the failure-case prompt.")
    st.session_state.setdefault("prefix", STUDY)
    col_a, col_b, col_c = st.columns(3)
    col_a.button(STUDY, on_click=edit, args=(STUDY,))
    col_b.button(REPAIR, on_click=edit, args=(REPAIR,))
    failure_prompt = "The capital of France is"
    col_c.button(failure_prompt, on_click=edit, args=(failure_prompt,))
    text = st.text_input("Your words", key="prefix", max_chars=300, on_change=refresh)
    engine = st.selectbox("Prediction engine", [
        "Pretrained Pythia-14M", "Tiny Transformer", "Prefix lookup",
        "Last word counts", "Last character counts", "Character GRU",
    ], on_change=refresh)
    sample = engine == "Character GRU"
    if engine == "Pretrained Pythia-14M":
        sample = st.checkbox("Use sampling (off = greedy)", value=True, on_change=refresh)
    if engine == "Tiny Transformer":
        # Keep the same input while students explore one step at a time.
        stage = st.radio("Follow your sentence", ["1. Tokens", "2. Embedding", "3. Next word"],
                         horizontal=True, on_change=refresh)
        if stage == "1. Tokens":
            show_tokens(text)
            st.stop()
        if stage == "2. Embedding":
            name = "word_transformer.pt"
            if (ARTIFACTS / name).exists():
                model = local_model(name, (ARTIFACTS / name).stat().st_mtime_ns)
                show_embedding(text, model)
            else:
                st.info("Prepare the model once from the repository root.")
                st.code("python week4/day2/01_transformers_and_inference/web/train_transformer.py")
            st.stop()
        sample = st.checkbox("Sample instead of taking the highest score", on_change=refresh)
    temperature = 1.0
    top_k = 20
    top_p = 0.9
    limit = 4
    if engine == "Pretrained Pythia-14M":
        limit = st.slider("New tokens", 1, 48, 8, on_change=refresh)
        if sample:
            col1, col2, col3 = st.columns(3)
            temperature = col1.slider("Temperature", 0.2, 1.5, 0.8, 0.1, on_change=refresh)
            top_k = col2.slider("Top-k", 1, 50, 20, 1, on_change=refresh)
            top_p = col3.slider("Top-p", 0.1, 1.0, 0.9, 0.05, on_change=refresh)
            st.button("Sample again", on_click=refresh)
    elif sample:
        temperature = st.slider("Temperature", 0.2, 1.5, 0.8, 0.1, on_change=refresh)
        st.button("Sample again", on_click=refresh)

    # Keep the suggestion and the inspector together across unrelated widget changes.
    preview = st.empty()
    accept, ignore = st.columns(2)
    ending = ""
    space = " "
    if text.endswith(" "):
        space = ""
    try:
        if not text.strip():
            st.info("Type a few words to begin.")
        elif engine == "Prefix lookup":
            ending = prefix_completion(text)
            st.caption("Copy the first training sentence that starts with your exact words.")
        elif engine in ["Last word counts", "Last character counts"]:
            characters = engine == "Last character counts"
            counts = followers(text, characters)
            if counts:
                winner, count = counts.most_common(1)[0]
                ending = space + winner
                if characters:
                    ending = winner
                for token, count in counts.most_common():
                    st.progress(count / sum(counts.values()), text=f"{token!r} · {count} of {sum(counts.values())}")
        else:
            version = 0
            if engine in ["Tiny Transformer", "Character GRU"]:
                name = "word_transformer.pt"
                if engine == "Character GRU":
                    name = "tiny_char_model.pt"
                version = (ARTIFACTS / name).stat().st_mtime_ns
                model = local_model(name, version)
            key = (engine, text, sample, temperature, top_k, top_p, limit, version)
            if st.session_state.get("request") != key or "prediction" not in st.session_state:
                if engine == "Tiny Transformer":
                    prediction = word_prediction(text, model, temperature, sample)
                elif engine == "Character GRU":
                    prediction = character_completion(text, model, temperature)
                else:
                    tokenizer, model, device = pretrained_model()
                    generated = generate_completion(
                        text,
                        tokenizer,
                        model,
                        device,
                        max_new_tokens=limit,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        do_sample=sample,
                    )
                    details = inspect_prompt(text, tokenizer, model, device, top_k=5)
                    prediction = {"generated": generated, "details": details}
                st.session_state.request = key
                st.session_state.prediction = prediction
            result = st.session_state.prediction
            if engine == "Tiny Transformer":
                word, probabilities, heads = result
                if word != "<end>":
                    ending = space + word
                else:
                    st.info("The model chose to finish the sentence.")
                show_prediction(text, probabilities, heads)
            elif engine == "Character GRU":
                ending = result
            else:
                generated = result["generated"]
                details = result["details"]
                ending = generated["continuation"]
                st.write("**Top 5 next-token probabilities (after softmax)**")
                for item in details["top_next_tokens"]:
                    st.progress(
                        item["probability"],
                        text=f"{item['token']!r} · {item['probability']:.1%}",
                    )
                st.write("Input → complete sequence", generated["input_shape"], generated["output_shape"])
                st.caption(f"Generation took {generated['latency_ms']} ms, including any early stop.")
                with st.expander("Inspect tokens & embedding (Steps 1 and 2)"):
                    st.write("Tokens:", details["tokens"])
                    st.write("Token IDs:", details["token_ids"])
                    st.write("Embedding shape:", details["embedding_shape"])
                    st.write("Last token first 4 numbers:", details["last_embedding_preview"])
    except FileNotFoundError:
        st.info("Train the selected model first. Run this from the repository root.")
        if engine == "Tiny Transformer":
            st.code("python week4/day2/01_transformers_and_inference/web/train_transformer.py", language="bash")
        else:
            st.code("python week4/day2/01_transformers_and_inference/web/train.py", language="bash")
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        st.warning(str(error))

    if st.session_state.get("dismissed"):
        ending = ""
    preview.markdown(
        '<div style="font-size:1.35rem;white-space:pre-wrap;overflow-wrap:anywhere;padding:12px 0">'
        + html.escape(text) + '<em style="text-decoration:underline dotted">'
        + html.escape(ending) + '</em></div>', unsafe_allow_html=True)
    accept.button("Accept suggestion", disabled=not ending, on_click=edit, args=(text + ending,))
    ignore.button("Dismiss", disabled=not ending, on_click=dismiss)
    if not ending and engine == "Prefix lookup" and not st.session_state.get("dismissed"):
        st.caption("No matching continuation. Try the other engines.")
    if engine != "Pretrained Pythia-14M":
        with st.expander("Read the training sentences"):
            st.text("\n".join(TRAIN))
