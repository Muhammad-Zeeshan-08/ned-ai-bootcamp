"""
Small displays for the real model and the separate hand calculation.

This is a helper file. Python loads it when you run the lesson below.
Run from the repository root with the Week 4 environment active.
python -m streamlit run week4/day2/01_transformers_and_inference/web/app.py
"""

import html
import math

import streamlit as st

from examples import WORDS
from transformer import encode


def show_tokens(text):
    """Show one box per word, using the same vocabulary as lesson 01."""
    tokens = text.lower().split()
    st.subheader("How does the editor split your text?")
    st.caption("Here each word is one token. Its ID is its number in the model’s vocabulary.")
    boxes = []
    for token in tokens:
        # The editor accepts typed text, so display it as text even if it contains HTML.
        label = "Unknown"
        if token in WORDS and token != "<end>":
            label = "ID " + str(WORDS.index(token))
        boxes.append(
            '<div style="border:1px solid currentColor;border-radius:10px;padding:12px 18px;'
            'max-width:100%;overflow-wrap:anywhere;text-align:center">'
            f'<strong>{html.escape(token)}</strong><br><small>{label}</small></div>'
        )
    st.html('<div style="display:flex;gap:9px;flex-wrap:wrap">' + "".join(boxes) + "</div>")
    st.write("Token count:", len(tokens))
    st.caption("Try repeating a word. Does its ID change?")


def show_embedding(text, model):
    """Let students select one token and inspect its actual saved word row."""
    tokens = text.lower().split()
    # Only offer words that the saved model knows. Keep them in sentence order.
    known = [word for word in tokens if word in WORDS and word != "<end>"]
    if not known:
        st.info("Try one of the two example sentences to see a learned row.")
        return
    st.subheader("Which row does the ID select?")
    # Start at the last word in both example sentences.
    choices = list(dict.fromkeys(known))
    word = st.radio("Choose a word", choices, index=len(choices) - 1, horizontal=True)
    token_id = WORDS.index(word)
    # The model stores one row per vocabulary entry. Read it without updating it.
    row = model.words.weight[token_id].detach().tolist()
    st.write(f"**{word} → ID {token_id} → {len(row)} learned numbers**")
    st.code(f"[{row[0]:.2f}, {row[1]:.2f}, …]", language=None)
    st.caption("This list is the word’s embedding. We show the first two numbers. Switch sentences and compare machine.")


def show_prediction(text, probabilities, heads):
    """Separate attention over input positions from predictions over the vocabulary."""
    words = text.lower().split()
    st.subheader("Which word comes next?")
    amounts, indices = probabilities.topk(3)
    for amount, index in zip(amounts, indices):
        st.progress(amount.item(), text=f"{WORDS[index.item()]}  {amount.item():.1%}")
    st.caption("These are the top three choices for one next token. Accept one to see what comes next.")
    if not st.checkbox("Bonus · Inspect attention"):
        return
    st.subheader("Where did the model look?")
    st.caption("Each head shares 100% across visible input positions. These shares mix information inside the model.")
    position = 0
    if len(words) > 1:
        position = st.select_slider("Inspect position, starting at 0", options=list(range(len(words))),
                                value=len(words) - 1, format_func=lambda index: f"{index} · {words[index]}")
    columns = st.columns(2)
    for index, column in enumerate(columns):
        column.markdown(f"**Head {index + 1}**")
        for place, word in enumerate(words):
            share = heads[index, position, place].item()
            label = f"{place} · {word}   {share:.3%}"
            if place > position:
                label = f"{place} · {word}   hidden"
            column.progress(min(1.0, share), text=label)
    st.caption(f"Word IDs {encode(text)[0].tolist()} · two heads · 16 numbers per word")


def hand_calculation():
    """Recreate bonus/02_attention.py with editable query and value inputs."""
    st.subheader("Follow one query from machine")
    st.write("Use three words and invented numbers. Each key gives a match score. Each value supplies information.")
    first = st.slider("First query number", 0, 3, 1)
    second = st.slider("Second query number", 0, 3, 2)
    # Change a key while the query and the carried value stay fixed.
    middle_key = st.slider("First key number for in", 0, 3, 1)
    middle = st.slider("Value carried by in", 0, 40, 30)
    divisor = 1
    if st.checkbox("Scale by the square root of 2"):
        divisor = math.sqrt(2)
    # The key for in is [middle_key, 1]. Compare it with [first, second].
    scores = [first, first * middle_key + second, second]
    amounts = [math.exp(score / divisor) for score in scores]
    rows = []
    total = 0
    for word, key, score, amount, value in zip(
        ["interested", "in", "machine"], ["1, 0", f"{middle_key}, 1", "0, 1"],
        scores, amounts, [10, middle, 20]
    ):
        share = amount / sum(amounts)
        total += share * value
        rows.append({"Word": word, "Key": key, "Match": score, "Share": f"{share:.1%}",
                     "Value": value, "Contribution": round(share * value, 2)})
    st.table(rows)
    st.metric("Combined value", f"{total:.2f}")
    st.caption("Try changing only the value. The match scores and shares stay fixed.")
