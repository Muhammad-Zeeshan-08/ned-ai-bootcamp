"""
Optional bonus

Problem statement
"I am interested in machine" and "I am repairing the machine" both end
with machine. Its word ID and position are identical. How can the last
word use clues from earlier words?

Run from the repository root with the Week 4 environment active.
python week4/day2/01_transformers_and_inference/bonus/02_attention.py
"""

import math

import sys
from pathlib import Path

# This script lives in bonus. Look one folder up to find the same web
# package used by the three main lessons, even when running from the root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from web.examples import REPAIR, STUDY, WORDS


def demo_1():
    """Check what the last position knows before attention."""
    print("\n1. Can the last word alone tell these sentences apart?")
    for sentence in [STUDY, REPAIR]:
        tokens = sentence.lower().split()
        # The last item is machine in both sentences. Count positions from zero.
        last_word = tokens[-1]
        position = len(tokens) - 1
        print(sentence, "| last ID:", WORDS.index(last_word), "| position:", position)

    # Reuse the hand-made word and position rows from bonus/01_embedding_math.py.
    # Both sentences give the same two numbers at the last position.
    word_row = [0.6, 0.2]
    position_row = [0.1, 0.3]
    first = word_row[0] + position_row[0]
    second = word_row[1] + position_row[1]
    print("Both give", word_row, "+", position_row, "=", [first, second], "at machine.")
    print("The clues are earlier: interested or repairing.")

    # Attention lets a position take a share of information from each visible
    # position, including itself. We will follow only the last position.
    # It is self-attention because all the information comes from this same sentence.


# SMALL PRACTICE EXAMPLE
# Keep the last three words of each sentence so we can do the maths on paper.
# Replace the decimal rows with easy whole numbers. We chose these rows by hand.
# [1, 0] is a new practice input for machine. We did not round [0.7, 0.5].
# Each pair stands for the word and position information already added together.
practice_inputs = {
    "interested": [0, 1],
    "in": [1, 1],
    "machine": [1, 0],
    "repairing": [0, 2],
    "the": [0, 1],
}


# WHERE DO Q, K AND V COME FROM?
# Think back to the neuron. Each output is a weighted sum of its inputs.
# We choose easy weights and zero biases. The same rules apply at every position.
# Our real Transformer starts with random weights. Training adjusts them using
# backpropagation and the optimizer. Its rules are learned, not typed in by hand.
def make_query(first, second):
    """Q is the pair we use to look for matches."""
    # First output uses weights 1 and 1. Second output uses 2 and 0.
    # For machine, [1, 0] gives [1 + 0, 2 × 1] = [1, 2].
    return [first + second, 2 * first]


def make_key(first, second):
    """K is the pair each word offers for comparison with the query."""
    # Weights [0, 1] keep the second number. Weights [1, 0] keep the first.
    # So this particular choice of weights swaps the two numbers.
    return [second, first]


def make_value(first, second):
    """V is the information this position can contribute to the result."""
    # Use just one number to keep the arithmetic small. Real values are lists.
    # For machine, 20 × 1 + 10 × 0 gives 20.
    return 20 * first + 10 * second


def demo_2():
    """Follow a single input through three different calculations."""
    print("\n2. Where do Q, K and V come from? Hand-picked practice numbers")
    for word in ["machine", "interested", "in"]:
        # Unpack the two numbers so we can see the inputs to each rule.
        first, second = practice_inputs[word]
        query = make_query(first, second)
        key = make_key(first, second)
        value = make_value(first, second)
        print(word, [first, second], "| Q:", query, "| K:", key, "| V:", value)


def attention(sentence):
    """Mix information from three words for the final word, machine."""
    # [-3:] keeps the final three words. Both examples end with machine.
    words = sentence.lower().split()[-3:]
    first, second = practice_inputs[words[-1]]
    # We only need the last query because we only want the last result.
    query = make_query(first, second)
    scores = []
    values = []
    for word in words:
        first, second = practice_inputs[word]
        key = make_key(first, second)
        # Match Q with K. Multiply the first entries, then the second, then add.
        # For "in" this gives 1 × 1 + 2 × 1 = 3. This is a dot product.
        score = query[0] * key[0] + query[1] * key[1]
        scores.append(score)
        values.append(make_value(first, second))

    # Softmax converts scores into shares that add up to 100%.
    # First make each score positive using exp, then divide by the total below.
    # For clarity we leave out the scaling step until the optional check.
    amounts = []
    for score in scores:
        amounts.append(math.exp(score))

    print("\n", sentence, "| query at machine:", query)
    total = sum(amounts)
    result = 0
    for index in range(len(words)):
        share = amounts[index] / total
        # Q and K decide how much to take. V supplies what we take a share of.
        contribution = share * values[index]
        result = result + contribution
        print(words[index], "| score:", scores[index], "| share:", round(share * 100, 1),
              "% | value:", values[index], "| contributes:", round(contribution, 2))
    # Only round the display. This number goes to the next part of the network.
    print("Mixed information at machine:", round(result, 2))
    return result


def demo_3():
    """Keep machine fixed and change the words that come before it."""
    print("\n3. Same last word. Does it now receive different information?")
    attention(STUDY)
    attention(REPAIR)
    print("Earlier words changed the mix. The output layer scores possible next words.")


def demo_4():
    """Optional check using the scaling step in standard attention."""
    import torch

    # Use the same calculations as demo_2 for the study sentence.
    keys = []
    values = []
    for word in ["interested", "in", "machine"]:
        first, second = practice_inputs[word]
        keys.append(make_key(first, second))
        values.append(make_value(first, second))
    first, second = practice_inputs["machine"]
    query = make_query(first, second)

    # @ multiplies matching entries and adds them, once per key.
    scores = torch.tensor(keys).float() @ torch.tensor(query).float()
    # Standard attention divides by the square root of the key length before
    # softmax. This controls the size of scores. Each key has two numbers.
    shares = torch.softmax(scores / math.sqrt(len(query)), dim=0)
    result = shares @ torch.tensor(values).float()
    print("Scaled result for the study sentence:", round(result.item(), 2))


# Run one demonstration at a time by putting # before the others.
demo_1()
# demo_2()
demo_3()
# demo_4()  # Optional. Compare with the scaling switch in the web calculator.
