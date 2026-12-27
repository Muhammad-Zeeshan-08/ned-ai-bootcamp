"""
Optional bonus after 03_cnn.py

Problem statement
We still predict marks from hours. This time we have six new invented records.
Use the first four rows to predict the mark at eight hours. Check the fifth row.
Can we connect neurons to follow the pattern that one straight line misses?
What changes if we ask about passing or grades instead of exact marks?

Run from the repository root.
python week4/day2/00_student_marks/03_hidden_layer.py
"""

# math provides exp, which we will use to turn scores into positive amounts.
import math

# Keep the same score calculation so we can compare different activations fairly.
from neuron_helpers import identity, linear_neuron, weighted_score

# Each pair contains study hours and marks out of 100. Find where the pattern changes.
records = [
    (0, 20),
    (2, 40),
    (4, 60),
    (6, 80),
    (8, 60),
    (10, 40),
]

# Separate examples for passing and grading. These sample scores are supplied by hand.
study_hours = 4
grades = ["A", "B", "C", "D"]
scores = [3, 2, 1, 0]


# In the picture example, 0 is dark and 1 is bright. Each row has four pixels.
pixels = [[0, 0, 1, 1],
          [0, 0, 1, 1]]
# Choose a small grid of weights by hand to look for a dark-to-bright edge.
edge_filter = [[-1, 1],
               [-1, 1]]


def compare_linear_neurons():
    """Try one neuron, then connect two linear neurons and check the same students."""
    # The zero-hour record gives us 20 marks. The next two hours add 20 marks.
    # That is 10 marks per hour. Will the same rule still work at eight hours?
    for hours, actual in records:
        # Lesson 01 used this same function. At eight hours, 8 × 10 + 20 = 100.
        one_prediction = linear_neuron(hours, 10, 20)

        # A neural network connects neurons. One neuron's output becomes
        # another neuron's input. Let's build the smallest chain we need here.
        # A layer is one stage of the network. A stage can have just one neuron.
        # A hidden layer sits between the input and the final prediction.
        # It is called hidden because the model calculates its values internally.
        # The student supplies hours. Nobody supplies this intermediate number.
        hidden_value = linear_neuron(hours, 2, 0)  # 8 × 2 + 0 = 16
        # The output layer produces the answer we want, here one predicted mark.
        # This neuron receives 16 from the first neuron. It never sees the actual mark.
        two_prediction = linear_neuron(hidden_value, 5, 20)  # 16 × 5 + 20 = 100
        print("Hours:", hours, "| one neuron:", one_prediction,
              "| two in a row:", two_prediction, "| actual:", actual)

    # We chose 2 and 5 because doubling and then multiplying by 5 gives × 10.
    # Other weights can tilt the line. Other biases can shift it up or down.
    # Connecting only linear neurons still gives one straight line.
    # Our records rise by 10 per hour up to six hours, then fall by 10 per hour.
    # We need a calculation that behaves differently on either side of six.


# WHAT IS ReLU?
# ReLU stands for Rectified Linear Unit. Read it aloud as "ree-loo".
# It is an activation function, a rule a neuron applies to its calculated score
# before passing a number to the next layer. A layer is a group of neurons.
# ReLU returns zero for a negative score. It leaves zero and positive scores alone.
#
# WHY IS IT NONLINEAR?
# Move from -2 to 0. The input rises by 2, but the output stays at 0.
# Move from 0 to 2. The input rises by 2 again, and now the output rises by 2.
# The slope changes at zero. That bend is what one straight line cannot give us.
#
# HOW DO WE WRITE IT IN PYTHON?
# def creates a function. We choose the name relu. The name number stands for
# the one score we supply when we call the function, for example relu(-2).
def relu(number):
    """Apply the Rectified Linear Unit activation to one neuron's score."""
    # Python's max chooses the larger of two numbers. Here it compares 0 with the score.
    # For relu(-2), max(0, -2) picks 0. For relu(2), max(0, 2) picks 2.
    # return sends that result back to the line that called relu.
    return max(0, number)


def relu_neuron(hours, weight, bias):
    """Apply ReLU after the same weighted calculation used by a linear neuron."""
    # Keep the familiar multiplication and addition from lesson 01.
    score = weighted_score(hours, weight, bias)
    # Change only the activation. A negative score now becomes zero.
    return relu(score)


def demo_0():
    """See how subtracting six moves the bend from zero to six study hours."""
    # Use the records just before the peak, at the peak and just after it.
    for hours in [4, 6, 8]:
        # Six is the observed turning point in our invented records.
        # Subtract it so the score reaches zero at exactly six study hours.
        score = weighted_score(hours, 1, -6)   # 1 × hours - 6 gives -2, 0, 2
        hours_beyond_six = relu(score)  #  0, 0, 2
        # The output counts extra hours. We have not calculated a mark yet.
        print("Hours:", hours, "| score:", score, "| ReLU output:", hours_beyond_six)


# WIDEN THE HIDDEN LAYER
# Put two neurons side by side in the SAME layer. Both receive the original hours.
# The second neuron does not use the first neuron's answer.
# Each has its own weight and bias. We choose them by hand to see how they work.
def hidden_layer(hours):
    """Turn one study time into two useful numbers, both measured in hours."""
    # Keep all the hours. At 8 hours, ReLU(1 × 8 + 0) gives 8.
    all_hours = relu_neuron(hours, 1, 0)
    # Count only the hours beyond six. At 8 hours we get 2. At 4 we get 0.
    extra_hours = relu_neuron(hours, 1, -6)
    # The comma lets us send both numbers back together. Neither is a mark.
    return all_hours, extra_hours


def linear_output_neuron(all_hours, extra_hours):
    """Use one weight per hidden input, one bias and the identity activation."""
    # Start with our old rule. Even after six hours it keeps adding 10 per hour.
    # We want each extra hour to LOWER the prediction by 10 instead.
    # Subtracting 10 would only stop the rise. We need +10 - 20 = -10.
    # The weight -20 applies only to extra hours. The bias +20 is added once.
    # At 8 hours, 8 × 10 + 2 × (-20) + 20 = 80 - 40 + 20 = 60 marks.
    score = all_hours * 10 + extra_hours * (-20) + 20
    # This score is already in marks, so keep it unchanged.
    return identity(score)


def neural_network(hours):
    """Make one prediction by passing hours through the hidden and output layers."""
    # Step 1. Unpack the two answers in the same order hidden_layer returns them.
    all_hours, extra_hours = hidden_layer(hours)
    # Step 2. Pass both numbers into one output neuron. This is the forward pass.
    prediction = linear_output_neuron(all_hours, extra_hours)
    # The network has three neurons. The input is a number we supply.
    return prediction


def demo_1():
    """Combine two hidden numbers to follow a rise and a fall."""
    # Inspect the hidden values before asking for marks. Try 4, 6 and 8 hours.
    for hours in [4, 6, 8]:
        all_hours, extra_hours = hidden_layer(hours)
        print("Input:", hours, "| all hours:", all_hours, "| extra hours:", extra_hours)

    # Compare the original line with the network on exactly the same six rows.
    for hours, actual in records:
        # Only hours go into each model. Use the actual mark to check afterwards.
        line = linear_neuron(hours, 10, 20)
        prediction = neural_network(hours)
        print("Hours:", hours, "| line:", line, "| network:", prediction, "| actual:", actual)

    # Predict the hidden values for seven hours before running the next line.
    # No seven-hour mark was recorded. This is our hand-built rule's estimate.
    print("Seven-hour estimate:", neural_network(7))
    # In lesson 04 we keep the two hidden calculations and learn the output weights
    # and bias from examples. Matching these six invented rows proves no real effect.


# A pass probability must be between zero and one. A raw score could be -2 or 5.
# Sigmoid is an activation that bends any score into that probability range.
def sigmoid(score):
    """Convert a score into a number between zero and one."""
    # exp(x) raises about 2.718 to the power x. At score 0, exp(0) is 1.
    # The result is then 1 / (1 + 1) = 0.5, halfway between 0 and 1.
    return 1 / (1 + math.exp(-score))


def sigmoid_neuron(hours, weight, bias):
    """Use sigmoid on a weighted score, as in binary logistic regression."""
    score = weighted_score(hours, weight, bias)
    return sigmoid(score)


def demo_2():
    """Hold the input, weight and bias still. Change only the activation."""
    # Use 4 hours and the same weight and bias as our second hidden neuron.
    # The raw score is 4 × 1 - 6 = -2. Predict each output before running.
    print("Linear:", linear_neuron(4, 1, -6))   # -2
    print("ReLU:", relu_neuron(4, 1, -6))       # 0
    print("Sigmoid:", round(sigmoid_neuron(4, 1, -6), 3))  # 0.119

    # A separate invented pass model uses a different bias. We chose 3.5 hours
    # as the halfway point. At four hours its score is 4 × 1 - 3.5 = 0.5.
    probability = sigmoid_neuron(study_hours, 1, -3.5)
    print("Pass:", round(100 * probability, 1), "%")


def softmax(raw_scores):
    """Turn several competing scores into positive shares that sum to one."""
    # Softmax sees the whole list. Raising one grade's score changes every share.
    positive_values = []
    for score in raw_scores:
        # For these small scores, exp gives a positive amount even for score zero.
        positive_values.append(math.exp(score))
    total = sum(positive_values)
    probabilities = []
    for amount in positive_values:
        # Every grade uses the same denominator.
        probabilities.append(amount / total)
    return probabilities


def demo_3():
    """Pair each grade with the probability at the same list position."""
    # A, B, C and D have the example scores 3, 2, 1 and 0.
    probabilities = softmax(scores)
    for index in range(len(grades)):
        print(grades[index], round(100 * probabilities[index], 1), "%")


def demo_4():
    """Optional extension of 03_cnn.py using loops to move the filter."""
    # A convolutional neural network (CNN) includes a layer that moves the same
    # grid of weights, called a filter, over neighbouring groups of pixels.
    # At each stop the calculation is a neuron with four inputs and zero bias.
    # We chose these weights to show the operation. A CNN usually learns them.
    responses = []
    # A two-column window fits at columns 0, 1 and 2 of our four-column picture.
    for left in range(3):
        score = 0  # Reset the sum for this patch. Our bias is zero.
        for row in range(2):
            for column in range(2):
                # Move across the picture while keeping the filter unchanged.
                pixel = pixels[row][left + column]
                weight = edge_filter[row][column]
                score = score + pixel * weight
        # The middle patch has two rows of [0, 1]. Each gives 0 × (-1) + 1 × 1 = 1.
        responses.append(relu(score))
    # The positions of the responses form a feature map. The strongest edge is in the middle.
    print("CNN feature map:", responses)  # [0, 2, 0]


# Run one demonstration at a time by putting # before the other calls.
compare_linear_neurons()
demo_0()
demo_1()
demo_2()
demo_3()
demo_4()
