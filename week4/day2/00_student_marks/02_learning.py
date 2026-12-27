"""
Problem statement
In demo_6 we supplied every guess. Can Python choose the next weight itself?
Start again at 8 marks per hour. In demos 0 to 2, keep the bias at 20 so
we can see what changing the weight alone does. In demo_3, learn both.

The gradient here is the slope of loss against weight. It tells us which way
loss rises nearby. Gradient descent takes a small step in the opposite direction.
The learning rate controls how much of that slope we use for the step.

Run from the repository root.
python week4/day2/00_student_marks/02_learning.py
"""

# PyTorch tracks the calculations so it can work out how a weight affects our loss.
import torch

# Reuse the exact prediction and loss rules from lesson 01.
from neuron_helpers import linear_neuron, prediction_error, squared_loss
# Open neuron_helpers.py to see each training step written out.
from neuron_helpers import feed_forward, backpropagation, gradient_descent

# Same three students as demo_4 in 01_neuron.py. Match each time to the mark below it.
# The first student studied 1 hour and scored 32. The second studied 2 and scored 38.
study_times = [1.0, 2.0, 3.0]
recorded_marks = [32.0, 38.0, 52.0]

# The first straight line in lesson 01 gave 20 at zero hours. Our three marks
# have changed, so 20 is only a starting guess for these students.
bias = 20


def demo_0():
    """Compare a Python loop with one call to the same linear neuron using a tensor."""
    # A Python list stores the times. We can calculate one mark at a time.
    weight = 8  # Start at 8 marks per hour. We will learn a better slope later.
    for time in study_times:
        print("One student:", time, "hours gives", linear_neuron(time, weight, bias), "marks")

    # Why not just pass the list to linear_neuron? Multiplying a list repeats its contents.
    print("List times 2:", study_times * 2)  # [1, 2, 3, 1, 2, 3]
    # A tensor is a collection of numbers arranged in a shape. These three numbers
    # have shape [3], meaning a single dimension of length 3.
    hours = torch.tensor(study_times)
    print("Hours tensor:", hours)
    # Multiplication acts on each number, so each student keeps their own result.
    print("Tensor times 2:", hours * 2)  # [2, 4, 6]
    # One group processed together is called a batch. This batch has three students.
    print("Whole batch:", linear_neuron(hours, weight, bias))  # [28, 36, 44]
    # PyTorch can also track operations on tensors to calculate gradients.


def show_marks(hours, marks, predictions):
    """Show each student's recorded mark beside our prediction."""
    print("Hours | Actual marks | Predicted marks")
    # Each position belongs to one student. Position 0 is the first student.
    for index in range(len(hours)):
        # item() reads a single number from a tensor.
        time = hours[index].item()
        actual = marks[index].item()
        # Round only what we display. The loss still uses the full predictions.
        predicted = predictions[index].item()
        # The f lets us insert numbers inside braces. The widths line up the columns.
        # .0f displays whole numbers and .2f displays two decimal places.
        print(f"{time:5.0f} | {actual:12.0f} | {predicted:15.2f}")


def demo_1():
    """Use PyTorch to find the slope of the loss, then take one step ourselves."""
    # The first entries go together, 1 hour and 32 marks. Keep the rows aligned.
    hours = torch.tensor(study_times)
    marks = torch.tensor(recorded_marks)
    # We chose 8 marks per extra hour as a starting guess, just as in lesson 01.
    # The hours come from students. This 8 is the weight we want to improve.
    # Write 8.0 so PyTorch stores a decimal number. Our next guess could be 8.1.
    # grad means gradient, the slope of loss as we change this weight.
    # requires_grad=True tells PyTorch to track calculations involving the weight.
    # Does this change the weight? Check it now and again after loss.backward().
    weight = torch.tensor(8.0, requires_grad=True)
    # STEP 1. Predict from study hours. Use the recorded marks only to check.
    print("\n1. BEFORE BACKPROPAGATION")
    print("Weight:", weight.item(), "| bias:", bias)
    predictions = feed_forward(hours, weight, bias)
    show_marks(hours, marks, predictions)

    # The first error is 28 - 32 = -4. Squaring it gives a penalty of 16.
    errors = prediction_error(predictions, marks)
    penalties = squared_loss(errors)
    # Average the three penalties to measure how far off the whole line is.
    loss = penalties.mean()
    print("Mean squared loss:", round(loss.item(), 2))
    # Squaring hides the direction. A miss of +4 also gives a penalty of 16.
    print("The loss tells us how far off we are. Should the weight go up or down?")

    # STEP 2. Backpropagation traces the loss back through our calculations.
    # It finds the slope of loss as the weight changes, keeping bias fixed.
    # PyTorch stores that slope in weight.grad and leaves the weight alone.
    backpropagation(loss)
    gradient = weight.grad.item()
    print("\n2. AFTER BACKPROPAGATION")
    print("Weight:", weight.item(), "| mean squared loss:", round(loss.item(), 2), "| both unchanged")
    print("Gradient:", round(gradient, 2))
    # On the loss graph, moving right means increasing the weight.
    if gradient < 0:
        print("The slope is negative. Try increasing the weight a little.")
    elif gradient > 0:
        print("The slope is positive. Try decreasing the weight a little.")
    else:
        print("The slope is zero. This step will leave the weight unchanged.")

    # STEP 3. Gradient descent uses the slope to choose a new weight.
    # Subtract 0.1 times the gradient. Here 8 - 0.1 × (-21.33) gives about 10.13.
    learning_rate = 0.1
    new_weight = gradient_descent(weight.item(), gradient, learning_rate)
    print("\n3. AFTER ONE GRADIENT DESCENT STEP")
    print("Weight:", round(new_weight, 2), "| bias:", bias)

    # Make fresh predictions for the same three students. Did the loss fall?
    new_predictions = feed_forward(hours, new_weight, bias)
    show_marks(hours, marks, new_predictions)
    new_errors = prediction_error(new_predictions, marks)
    new_loss = squared_loss(new_errors).mean()
    print("Mean squared loss:", round(loss.item(), 2), "->", round(new_loss.item(), 2))

    # Optional. Remove the # below to see where the original gradient came from.
    # explain_gradient(hours, errors)


# OPTIONAL MATH FOR DEMO 1. Skip to demo_2 to see repeated updates.
def squared_loss_slope(error):
    """Find how steep the squared penalty curve is at the current error."""
    # WHY 2? We chose penalty = error × error. The error appears TWICE.
    # Imagine a square with side length 8. Its area is 8 × 8 = 64.
    # As the square grows, both its width and its height change.
    # Each side contributes 8 to the rate of growth. Together that gives 8 + 8.
    # Our error is -8. Moving right toward zero SHRINKS the square, so the
    # penalty falls. That makes the slope negative, giving -8 + (-8) = -16.
    #
    # Check it with numbers. We predicted 44 and the recorded mark was 52.
    # Try predictions just below and above 44. Keep the recorded mark fixed.
    #   Prediction 43.9 gives error -8.1 and penalty 8.1 × 8.1 = 65.61.
    #   Prediction 44.1 gives error -7.9 and penalty 7.9 × 7.9 = 62.41.
    # The error rose by 0.2. The penalty changed by 62.41 - 65.61 = -3.2.
    # Slope = change in penalty divided by change in error = -3.2 / 0.2 = -16.
    # For a square, comparing equally spaced points gives the exact middle slope.
    # The same rule works for one number or a tensor of all three errors.
    return 2 * error


def explain_chain_rule(hours, error):
    """Follow a small weight change through one student's error to the penalty."""
    # The third student studied 3 hours. Our prediction was 44 and the mark was 52.
    # The error is -8. The penalty is (-8) × (-8) = 64.
    old_penalty = squared_loss(error)

    # First link. Each small change in weight appears once for each hour studied.
    # Second link. Each small change in error affects the penalty at this rate.
    # Squaring uses the error twice. At -8 the penalty is 64 and its slope is -16.
    penalty_slope = squared_loss_slope(error)
    print("Third student | error:", error, "| penalty:", old_penalty, "| slope:", penalty_slope)

    # Why multiply? The OUTPUT change from the first link becomes the INPUT
    # change for the second. For a weight increase of 0.1, the error rises by 0.3.
    # Apply -16 to that 0.3. The penalty should change by about -4.8.
    # In one line, (0.1 × 3) × (-16) = 0.1 × (3 × -16).
    # Adding 3 and -16 would skip the fact that the second link acts on 0.3.
    # Multiplying the slopes of linked calculations is called the chain rule.
    weight_slope = hours * penalty_slope
    print("Penalty slope for the third student:", weight_slope)

    # Try two small increases from the SAME starting weight. We are testing
    # the slope here, so we leave the real training weight alone.
    for weight_change in [0.1, 0.01]:
        # Pass the change through each link in order.
        error_change = weight_change * hours
        estimated_change = error_change * penalty_slope
        # Check our estimate by squaring the new error and comparing with 64.
        new_error = error + error_change
        actual_change = squared_loss(new_error) - old_penalty
        # The penalty curve bends. The starting slope works better for smaller steps.
        # Round only the displayed values to hide tiny computer rounding differences.
        print("Weight increase:", weight_change, "| error increase:", round(error_change, 2))
        print("Estimated penalty change:", round(estimated_change, 4),
              "| actual change:", round(actual_change, 4))


def explain_gradient(hours, errors):
    """Find the slope of mean squared loss by hand for our one linear neuron."""
    print("\nOPTIONAL MATH | Where did the starting gradient come from?")
    # Step 1. Why does the slope of a squared error equal twice the error?
    # Start with our first error, -4. Its penalty is (-4) × (-4) = 16.
    # On the slide we started one mark to either side, at -5 and -3.
    # Picture a square shrinking from 5 by 5 to 3 by 3. BOTH sides shrink.
    # The top strip loses 5 × 2 squares. The side strip loses another 3 × 2.
    # The penalty falls by 16 as the error rises by 2. The slope is -16 / 2 = -8.
    # Dividing by the strip width leaves the two lengths, 5 + 3 = 2 × 4.
    # What happens if we bring both dots much closer to -4?
    # Look the same distance on either side. What happens as the error increases?
    # At -4.1 the penalty is 16.81. At -3.9 it is 15.21.
    # Slope means change in height divided by change along the horizontal axis.
    # Here the height is the penalty and the horizontal axis is the error.
    # (15.21 - 16.81) / 0.2 = -8. That is 2 × (-4).
    #
    # The two lengths still add to 4.1 + 3.9 = 8. Each approaches 4.
    # That is where the 2 comes from. Both sides of the square change.
    # On the positive side of zero the square grows, so the slope is positive.
    penalty_slopes = squared_loss_slope(errors)
    print("Slope of each penalty as its error changes:", penalty_slopes.tolist())

    # Step 2. We control the weight. How does changing it change each error?
    # Raise the weight by 0.1 and keep the bias and recorded marks fixed.
    # At 1 hour the prediction rises by 0.1. At 3 hours it rises by 0.3.
    # Three hours means we use the weight three times, so 0.1 + 0.1 + 0.1 = 0.3.
    # Prediction moves from 44 to 44.3. The recorded mark stays at 52.
    # Error moves from -8 to -7.7. Divide the change by 0.1 to get 0.3 / 0.1 = 3.
    # Error = prediction minus a fixed mark, so it rises by exactly as much.

    # Step 3. Trace the two linked changes for the third student first.
    # Python starts counting at zero, so index 2 selects the third entry.
    # item() gives us a plain number from each tensor.
    explain_chain_rule(hours[2].item(), errors[2].item())
    # Now use the same chain rule for all three students at once.
    row_slopes = penalty_slopes * hours
    print("Slope of each penalty as the weight changes:", row_slopes.tolist())

    # Step 4. Our loss averages three penalties, so average their slopes too.
    # The first two students contribute equally. The second miss is half as big
    # but a weight change affects that prediction twice as much.
    # 2 × (-4) × 1 = -8
    # 2 × (-2) × 2 = -8
    # 2 × (-8) × 3 = -48
    # (-8 - 8 - 48) / 3 = -64 / 3, about -21.33.
    gradient = row_slopes.mean().item()
    # Round only for display. A negative slope means loss falls as we move
    # a little to the right on the weight graph. The loss itself is still 28.
    print("Mean slope by hand:", round(gradient, 2))


def demo_2():
    """Let an optimizer repeat the same update starting from the original guess."""
    # Rebuild the two batches so this demo also works if you skip the earlier ones.
    hours = torch.tensor(study_times)
    marks = torch.tensor(recorded_marks)
    # Start again at 8 marks per hour so the first step matches the graph and demo_1.
    # Enable tracking again. backward() finds the slope and step() changes the weight.
    weight = torch.tensor(8.0, requires_grad=True)
    # SGD uses the gradient descent rule above. The list tells it which numbers to change.
    # Only weight is in the list. lr is short for learning rate.
    optimizer = torch.optim.SGD([weight], lr=0.1)
    # In the lab, change only lr to see how step size affects progress.
    # range(6) gives the step numbers 0 through 5. Each step uses all three rows.
    for step in range(6):
        # Recalculate predictions because the optimizer may have changed the weight.
        predictions = feed_forward(hours, weight, bias)
        # One signed error per student, then one penalty per student.
        errors = prediction_error(predictions, marks)
        penalties = squared_loss(errors)
        # Use the same mean squared error so the comparison stays fair.
        loss = penalties.mean()
        # Print before the update. round changes only what we display.
        print(step, "weight", round(weight.item(), 4), "loss", round(loss.item(), 4))

        # Gradients accumulate by default. Clear the old one before calculating the next.
        optimizer.zero_grad()
        # Follow the current loss back to the weight and calculate the new slope.
        backpropagation(loss)
        # SGD performs the same subtraction as gradient_descent in demo_1.
        # It updates the weight directly. Calling both would take two steps.
        optimizer.step()

    # Show the result of the last update too, since the loop printed before each change.
    print("Weight after six updates:", round(weight.item(), 4))


def demo_3():
    """Learn the weight and bias together using the same three students."""
    # Start over so we can compare the first step with demo_2.
    hours = torch.tensor(study_times)
    marks = torch.tensor(recorded_marks)
    # Weight controls how much the prediction rises per extra hour.
    weight = torch.tensor(8.0, requires_grad=True)
    # Bias is the prediction at zero hours. This local bias belongs to demo_3.
    # We now ask PyTorch to track both numbers so it can find both slopes.
    bias = torch.tensor(20.0, requires_grad=True)
    # Put BOTH numbers in the list so the optimizer can change both.
    optimizer = torch.optim.SGD([weight, bias], lr=0.1)

    # Before training, try raising only the bias by one mark. Predict the result.
    predictions = feed_forward(hours, weight, bias)
    print("Bias 20:", predictions.tolist())  # [28, 36, 44]
    # Adding 1 here leaves the starting bias unchanged for the real update.
    print("Bias 21:", feed_forward(hours, weight, bias + 1).tolist())  # [29, 37, 45]

    # A gradient now has two parts. Each asks what happens to the same loss
    # if we change one number while holding the other number still.
    errors = prediction_error(predictions, marks)  # [-4, -2, -8]
    penalty_slopes = squared_loss_slope(errors)  # [-8, -4, -16] from squaring each error.
    # Weight appears once per hour. Multiply by 1, 2 and 3 respectively.
    weight_slopes = penalty_slopes * hours  # [-8, -8, -48]
    # Bias is added exactly once for every student. Each error rises by 1
    # when bias rises by 1. Write out the × 1 to show the same chain rule.
    bias_slopes = penalty_slopes * 1  # [-8, -4, -16]
    # Average each group separately because our loss averages three penalties.
    print("Weight gradient by hand:", round(weight_slopes.mean().item(), 4))
    print("Bias gradient by hand:", round(bias_slopes.mean().item(), 4))

    # Repeat six updates, just as in demo_2. Step 0 is our starting point.
    for step in range(6):
        # Use the current pair of numbers to make one set of predictions.
        predictions = feed_forward(hours, weight, bias)
        errors = prediction_error(predictions, marks)
        loss = squared_loss(errors).mean()
        print("Step", step, "| weight", round(weight.item(), 4),
              "| bias", round(bias.item(), 4), "| loss", round(loss.item(), 4))
        # Clear both old slopes. One backward pass finds both new slopes.
        optimizer.zero_grad()
        backpropagation(loss)
        print("Weight gradient:", round(weight.grad.item(), 4),
              "| bias gradient:", round(bias.grad.item(), 4))
        # Use both slopes from the SAME starting predictions, then update together.
        # First weight = 8 - 0.1 × (-21.3333...) = about 10.1333.
        # First bias = 20 - 0.1 × (-9.3333...) = about 20.9333.
        optimizer.step()

    # Recalculate the loss after the last update so it matches the final pair.
    predictions = feed_forward(hours, weight, bias)
    errors = prediction_error(predictions, marks)
    loss = squared_loss(errors).mean()
    print("Step 6 | weight", round(weight.item(), 4),
          "| bias", round(bias.item(), 4), "| loss", round(loss.item(), 4))


# Compare data types, trace one update, then learn one number and finally both.
# demo_0()
# demo_1()
# demo_2()
demo_3()
