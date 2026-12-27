"""
Problem statement
A fourth student studied for four hours. Can we predict their exam mark out
of 100 from three earlier records? Find the pattern before running this file.

Run from the repository root with the Week 4 environment active.
python week4/day2/00_student_marks/01_neuron.py

All records are invented. They help us understand a calculation.
They cannot tell us how much an extra hour improves a real student's mark.
"""

# Import means we can use the functions defined in the file next to this one.
from neuron_helpers import identity, linear_neuron, prediction_error, squared_loss, weighted_score

# Each pair is (study hours, exam marks out of 100). Each row is one student.
# Before you run the file, guess the next mark in the first list.
straight_records = [
    (1, 30),
    (2, 40),
    (3, 50),
]

# Keep the same hours but change the marks. Can one line still fit all three?
changed_records = [
    (1, 32),
    (2, 38),
    (3, 52),
]


# WHAT IS AN ARTIFICIAL NEURON?
# A neuron takes one or more inputs, multiplies each by its own weight, adds
# the contributions and a bias, then applies an output rule called an activation.
#
# Our neuron has ONE input. Its activation leaves the score unchanged.
# This is called the identity activation. A neuron using it is a linear neuron.
# The same arithmetic can describe a straight line in linear regression.
#
# Other neurons can use different activations. For example, if the score is -2,
# a linear neuron returns -2, while a ReLU neuron returns 0. Lesson 03 shows why.
# Open neuron_helpers.py to see how linear_neuron combines the two steps below.


def line_separator():
    """Print a line of dashes to separate demos."""
    print("\n" + "-" * 80 + "\n")


def demo_1():
    """Find the weight and bias from two records. Use the third as a check."""
    # Python counts from zero. Read the two numbers in the first pair into two names.
    first_hours, first_marks = straight_records[0]    # 1 hour, 30 marks
    second_hours, second_marks = straight_records[1]  # 2 hours, 40 marks
    # Subtract to see what changed from one record to the next.
    extra_marks = second_marks - first_marks  # 40 - 30 = 10
    extra_hours = second_hours - first_hours  # 2 - 1 = 1
    # The graph calls this slope. The neuron uses it as the weight multiplying hours.
    weight = extra_marks / extra_hours
    print("Marks per hour (calculated weight):", weight)

    # The first mark was 30. One hour accounts for 10. The missing 20 is our bias.
    bias = first_marks - weight * first_hours
    print("Predicted marks at zero hours (calculated bias) (intercept on graph):", bias)  # Nobody supplied a zero-hour record.

    # Use the third student's hours first. Only then compare with the recorded answer.
    third_hours, third_marks = straight_records[2]
    # First do both steps ourselves. The score is 3 × 10 + 20 = 50.
    score = weighted_score(third_hours, weight, bias)
    # Our answer is already in marks, so the identity activation keeps all 50.
    prediction = identity(score)
    print("Third student prediction:", prediction, "| actual:", third_marks)
    # linear_neuron puts those same two steps in one function.
    # The fourth mark is unknown. We supply only the new student's study time.
    print("Predicted marks for four hours:", linear_neuron(4, weight, bias))


def demo_2():
    """Check whether one straight line can still pass through all three records."""
    line_separator()
    print("Check whether one straight line can still pass through all three records.")
    # Read the changed marks in order. Each step adds exactly one hour.
    first_hours, first_mark = changed_records[0]
    second_hours, second_mark = changed_records[1]
    third_hours, third_mark = changed_records[2]
    print("First extra hour adds", second_mark - first_mark, "marks.")
    print("Next extra hour adds", third_mark - second_mark, "marks.")
    # A line adds the same amount per hour. It cannot add both 6 and 14.
    print("Which weight fits better if we keep the bias at 20?")


# WHAT IS AN ERROR?
# An error is the signed difference between our prediction and the recorded answer.
# We use prediction minus actual. The sign tells us which way we missed.
# For example, 28 - 32 = -4 marks. The guess was four marks too low.
#
# WHAT IS A LOSS FUNCTION?
# A loss function is a rule that assigns a numerical penalty to a prediction
# by comparing it with the recorded answer. Training tries to reduce this penalty.
# Here we split that comparison into two small steps so you can inspect each one.
# First find the signed error. Then decide how much to penalize that error.
def demo_3():
    """See why adding signed errors can hide two mistakes."""
    line_separator()
    print("See why adding signed errors can hide two mistakes.")
    # Error means prediction minus recorded mark. Its sign tells us the direction.
    # Try our original weight of 10 with the first two CHANGED records.
    first_hours, first_actual = changed_records[0]
    second_hours, second_actual = changed_records[1]
    first_guess = linear_neuron(first_hours, 10, 20)
    second_guess = linear_neuron(second_hours, 10, 20)
    print("First guess:", first_guess, "| actual:", first_actual)
    print("Second guess:", second_guess, "| actual:", second_actual)
    first_error = prediction_error(first_guess, first_actual)     # 30 - 32 = -2 marks
    second_error = prediction_error(second_guess, second_actual)  # 40 - 38 = +2 marks
    print("Errors in marks:", first_error, second_error)
    print("Sum of errors:", first_error + second_error)
    # Zero sounds perfect, yet neither prediction matched. We need a penalty
    # that counts both misses. We choose squared error as our loss for one row.
    print("First penalty:", squared_loss(first_error))    # (-2) × (-2) = 4
    print("Second penalty:", squared_loss(second_error))  # 2 × 2 = 4


def demo_4():
    """Trace one candidate from predictions to a single loss for three rows."""
    line_separator()
    print("Trace one candidate from predictions to a single loss for three rows.")
    # The weight 8 is a trial value, not something the model learned.
    weight = 8
    bias = 20
    total_squared_error = 0
    for hours, actual in changed_records:
        # Use only the hours for the prediction. Reveal the answer afterwards.
        prediction = linear_neuron(hours, weight, bias)
        error = prediction_error(prediction, actual)  # For one hour, 28 - 32 = -4 marks.
        squared_error = squared_loss(error)  # The penalty is 16 squared marks.
        total_squared_error = total_squared_error + squared_error
        print("Hours:", hours, "| prediction:", prediction, "| actual:", actual,
              "| error:", error, "| squared error:", squared_error)

    # A loss function is a rule for scoring mistakes. We chose mean squared error
    # (MSE) for this group. Average the three penalties so every row counts equally.
    loss = total_squared_error / len(changed_records)  # (16 + 4 + 64) / 3
    print("Weight 8 gives MSE", loss, "in squared marks.")


def demo_5():
    """Compare three weights fairly by using the same records and bias."""
    bias = 20
    line_separator()
    print("Compare three weights fairly by using the same records and bias.")
    # Repeat the calculation from demo_4 for each proposed weight.
    for weight in [8, 10, 12]:
        # Start a fresh list so we never mix penalties from different weights.
        penalties = []
        for hours, actual in changed_records:
            prediction = linear_neuron(hours, weight, bias)
            error = prediction_error(prediction, actual)
            penalties.append(squared_loss(error))
        # sum adds the penalties. len counts how many students we compared.
        loss = sum(penalties) / len(penalties)
        print("Weight:", weight, "| squared errors:", penalties, "| MSE:", round(loss, 2))

    # We tested only three choices. A smaller loss may lie between two of them.
    print("Weight 10 has the lowest MSE of these three. What do you predict for 10.1?")


def demo_6():
    """Try decimal weights and find where taking another step starts to hurt."""
    line_separator()
    print("Can a decimal weight beat the loss of 4 at weight 10?")

    # We chose these guesses ourselves. Start at 10 and move right in tenths.
    # When the loss starts rising, look more closely between 10.2 and 10.3.
    # The last two entries are extra guesses. Python did not learn them.
    guesses = [10.0, 10.1, 10.2, 10.3, 10.4, 10.5, 10.25, 10.2857]
    # Change only the weight. All guesses get the same bias and the same three students.
    bias = 20

    # Before the first trial there is no winning weight or loss. None means no value yet.
    best_weight = None
    best_loss = None
    for weight in guesses:
        # Start a new list for this guess. We want three penalties, one per student.
        penalties = []
        for hours, actual in changed_records:
            # At weight 10.1, one hour gives 10.1 × 1 + 20 = 30.1 marks.
            prediction = linear_neuron(hours, weight, bias)
            # The recorded mark is 32. The signed error is 30.1 - 32 = -1.9 marks.
            error = prediction_error(prediction, actual)
            # Squaring gives 3.61. Append keeps that penalty for the average.
            penalties.append(squared_loss(error))

        # At weight 10.1 the other two penalties are 4.84 and 2.89.
        # The mean is (3.61 + 4.84 + 2.89) / 3 = 3.78. We already beat 4!
        loss = sum(penalties) / len(penalties)

        # Keep the first result. After that, replace it only if the loss is smaller.
        # Python checks the left side of "or" first. On the first trip through the
        # loop it stops there, so it never tries to compare a number with None.
        if best_loss is None or loss < best_loss:
            best_weight = weight
            best_loss = loss

        # Round only for display. Two decimal places would make 3.6190 and 3.6200
        # both look like 3.62. Use four places so we can see the difference.
        print(f"Weight {weight:.4f} | MSE {loss:.4f} | Best weight so far {best_weight:.4f}")

    # The loop compared our list. It never decided which weight to try next.
    print(f"Best of these guesses: {best_weight:.4f} with MSE {best_loss:.4f}")
    print("Why did 10.4 do worse than 10.3? Which direction would you try next?")
    print("With thousands of weights, how could Python choose the direction and size of each step?")


# Run these in order. Put a # before a call to pause the lesson before that step.
demo_1()
demo_2()
demo_3()
demo_4()
demo_5()
# Pause after demo_5 to predict the next loss. Then run the decimal trials.
demo_6()
