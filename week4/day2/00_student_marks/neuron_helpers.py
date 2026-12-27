"""Shared calculations for lessons 01, 02 and the hidden-layer bonus. Open this file alongside lesson 01.

Try one student first. Lesson 02 uses the same arithmetic on a tensor,
so each student gets a separate prediction, error and penalty.
"""


def weighted_score(hours, weight, bias):
    """Calculate the score before the activation, using wx + b."""
    # Multiply the input by its weight, then add the fixed bias.
    return hours * weight + bias


def identity(score):
    """Leave the score unchanged. This is the identity activation."""
    # Why keep the score? Our line already predicts marks. If 10 × 4 + 20 gives 60,
    # we want to report 60 marks. We do not need to convert it to a probability.
    # Why name this step? We could write "return score" directly in linear_neuron.
    # Calling identity(score) shows where we choose the activation. In the hidden-layer bonus,
    # compare identity(-2) with relu(-2). The first returns -2 and the second returns 0.
    # Identity also leaves scores above 100 unchanged. It cannot enforce exam limits.
    return score


def linear_neuron(hours, weight, bias):
    """Compute one weighted score and apply the identity activation."""
    # Keep the two steps visible so we can change the activation in the bonus.
    score = weighted_score(hours, weight, bias)
    # An activation function decides what the neuron sends out.
    # Identity is one such function. Here it sends out the score exactly as it is.
    return identity(score)


def prediction_error(prediction, actual):
    """Return how far above or below the recorded mark our prediction landed."""
    return prediction - actual


def squared_loss(error):
    """Return the penalty for one prediction by squaring its signed error."""
    # Squaring is our choice of rule. Other loss functions use different rules.
    # Both -4 and +4 give 16 squared marks. The direction no longer matters.
    # Doubling the miss from 2 to 4 increases this penalty from 4 to 16.
    return error * error


def feed_forward(hours, weight, bias):
    """Pass study hours through our one-neuron network to predict marks."""
    # A forward pass takes inputs to predictions. We know the hours, weight and bias.
    # A feed-forward network has no connections that loop back to earlier layers.
    # Our entire network is one linear neuron, so one call makes all three predictions.
    # At weight 8 and bias 20, the first student gets 1 × 8 + 20 = 28 marks.
    predictions = linear_neuron(hours, weight, bias)
    # Return the predictions only. We need the actual marks later to check our guesses.
    return predictions


def backpropagation(loss):
    """Trace the loss backwards to calculate gradients for the tracked numbers."""
    # PyTorch remembers the calculations that led to this one loss.
    # It works backwards through the mean, squares, errors and predictions.
    # PyTorch stores the weight slope in weight.grad. When we track the bias
    # in demo_3, this same call also stores the bias slope in bias.grad.
    # Calling backward again adds to stored gradients. Clear them before each new step.
    # The weight itself stays unchanged until we use the slope to update it.
    loss.backward()


def gradient_descent(weight, gradient, learning_rate):
    """Return the next weight by taking a small step downhill on the loss graph."""
    # The gradient is the slope of loss at our current weight.
    # The learning rate scales the slope to control how far we move.
    step = learning_rate * gradient
    # Subtract because the slope points uphill. Subtracting a negative adds.
    # With our first guess, 8 - (0.1 × -21.333...) gives about 10.13.
    return weight - step
