"""
Optional bonus

Problem statement
In "I am interested in machine", machine has ID 0. Does that mean the word
is worth zero? What can our model learn about a word if its ID stays fixed?

Run from the repository root with the Week 4 environment active.
python week4/day2/01_transformers_and_inference/bonus/01_embedding_math.py
"""

import torch
from torch import nn

# Use the same sentence and vocabulary as lesson 01 and the autocomplete app.
import sys
from pathlib import Path

# This script lives in bonus. Look one folder up to find the same web
# package used by the three main lessons, even when running from the root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from web.examples import STUDY, WORDS

# A vocabulary ID is a label, like a student's roll number.
# Changing a roll number should not change the student's marks.
machine_id = WORDS.index("machine")  # 0 because machine was listed first.


def demo_1():
    """Show why the size of a word ID tells us nothing about the word."""
    print("\n1. Should a different ID change the answer?")
    print("Sentence:", STUDY)
    # Try a familiar linear neuron with weight 10 and bias 0.
    # Pretend we gave machine a different label. Keep the word and rule fixed.
    for label in [0, 7]:
        score = label * 10 + 0
        print("Same word: machine | pretend ID:", label, "| 10 x ID =", score)
    # We never changed the real vocabulary. In the app, ID 7 belongs to am.
    print("Only the label changed. We need a way to learn numbers for each word.")


def demo_2():
    """Use the ID to select a row instead of multiplying the ID by a weight."""
    # An embedding is a list of numbers the model can learn for a token.
    # An embedding table has one row per token. The ID selects the row.
    # Below is a small part of a pretend table. WE chose every number by hand
    # so we can follow the calculation. ID 0 does not produce 0.6 or 0.2.
    # A dictionary lets us pair an ID on the left with its row on the right.
    example_table = {
        0: [0.6, 0.2],  # machine
        6: [0.3, 0.2],  # i
        7: [0.4, 0.1],  # am
        8: [0.9, 0.5],  # interested
        9: [0.2, 0.7],  # in
    }
    print("\n2. Look up each word in our hand-made table")
    # Repeat the two steps from lesson 01. Split the sentence and find each ID.
    for word in STUDY.lower().split():
        token_id = WORDS.index(word)
        # Square brackets fetch the row stored under this ID.
        embedding = example_table[token_id]
        print(word, "-> ID", token_id, "->", embedding)
    print("The ID selects the row. Training can change the numbers inside it.")


def demo_3():
    """Compare the same word before and after training in our tiny Transformer."""
    # In the real project, PyTorch starts each row with random numbers.
    # Use the same seed as web/train_transformer.py to repeat its starting point.
    torch.manual_seed(42)
    # One row per vocabulary entry. We chose 16 numbers per row for this model.
    # Each number is a parameter that training can adjust, just like a weight.
    table = nn.Embedding(len(WORDS), 16)
    # A tensor carries the ID into PyTorch. The lookup returns all 16 numbers.
    row = table(torch.tensor(machine_id))
    # Show just the first two numbers. Round for display so we can compare easily.
    first = round(row[0].item(), 4)
    second = round(row[1].item(), 4)
    print("\n3. Real PyTorch example | machine | ID", machine_id)
    print("First two of 16 numbers at startup:", [first, second])

    # These two snapshots came from one CPU run of web/train_transformer.py.
    # We replay them here so we can study the changes without training in class.
    # The model tried to predict the next word in each training sentence.
    # Loss measured its mistakes. Backpropagation found slopes for the entries
    # in the table. The optimizer used those slopes to update the numbers.
    print("Recorded after 1 update:           ", [1.9167, 1.4971])
    print("Recorded after 31 updates:         ", [1.8415, 1.5991])
    print("The word still has ID", machine_id)
    # The entries work together. Neither number has a fixed meaning like
    # 'importance' or 'chance of learning'. A lookup alone never trains a row.


def demo_4():
    """Show how the same word can carry different information about its position."""
    print("\n4. Back to our hand-made example")
    # An ordered list of numbers is called a vector. Reuse the row from demo_2.
    word_vector = [0.6, 0.2]
    # Our model has a separate table for positions. We choose simple example
    # rows here. The real model learns its position rows during training too.
    positions = {0: [0.2, 0.1], 4: [0.1, 0.3]}
    for sentence in [STUDY, "machine learning"]:
        # Count from zero. Machine is at position 4 in the first sentence.
        position = sentence.lower().split().index("machine")
        position_vector = positions[position]
        # Add matching entries. At position 4 we add 0.6 + 0.1 and 0.2 + 0.3.
        first = word_vector[0] + position_vector[0]
        second = word_vector[1] + position_vector[1]
        print(sentence, "| machine at position", position)
        print(word_vector, "+", position_vector, "=", [round(first, 1), round(second, 1)])


# Put a # before any call to pause there during the lesson.
demo_1()
demo_2()
demo_3()
demo_4()
