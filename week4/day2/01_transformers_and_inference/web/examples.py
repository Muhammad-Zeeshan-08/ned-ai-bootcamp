"""
Invented classroom sentences. Split complete sentences before making examples.

This is a helper file. Python loads it when you run the lesson below.
Run from the repository root with the Week 4 environment active.
python week4/day2/01_transformers_and_inference/01_tokenization.py
"""

STUDY = "I am interested in machine"
REPAIR = "I am repairing the machine"
TRAIN = [
    "machine learning helps people solve problems",
    "i am interested in machine learning",
    "machine vision recognises objects in images",
    "students build useful software with python",
    "neural networks learn patterns from examples",
    "attention helps a model use earlier context",
    "autocomplete predicts what may come next",
    "write code test ideas and improve the model",
    "i am repairing the machine today",
    "we are interested in machine learning",
    "we are repairing the machine today",
    "students are interested in machine learning",
    "students are repairing the machine today",
    "i am interested in machine vision",
    "i am studying machine learning",
    "we are studying machine learning",
]
VALIDATION = [
    "students are studying machine learning",
    "we are interested in machine vision",
    "i am repairing the machine with students",
]
TEST = [
    "students are interested in machine vision",
    "we are repairing the machine with students",
]

# Give each new word the next available ID, starting at zero. Only training words enter.
WORDS = []
for sentence in TRAIN:
    for word in sentence.split():
        if word not in WORDS:
            WORDS.append(word)
WORDS.append("<end>")
