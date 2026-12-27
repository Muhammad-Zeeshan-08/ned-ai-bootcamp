"""
Optional bonus mini-project · Can our neuron learn the exam pattern?

A student studied for seven hours. Predict their mark out of 100.
In 03_hidden_layer.py we chose the numbers 20, 10 and -20 ourselves. This time give
Python only the recorded examples and the idea of a bend at six hours.
Can it learn the three numbers? Compare it with two simpler guesses.

Run from the repository root.
python week4/day2/00_student_marks/04_mini_exam_predictor.py
"""

# PyTorch calculates gradients. Scikit-learn provides two simple comparisons.
import torch
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from torch import nn

# Step 1. One pair means (hours studied, recorded marks). These are invented.
# Step 2. Decide which students serve each purpose BEFORE fitting any model.
# Train on the same six rows from lesson 03. Each study time occurs once.
training = [(0, 20), (2, 40), (4, 60), (6, 80), (8, 60), (10, 40)]
# We added small variations. Use these rows to choose between the models.
validation = [(1, 32), (5, 68), (9, 51)]
# Reserve these answers until we have made our choice.
test = [(3, 49), (7.5, 66)]
# We have no recorded answer for our new student. Supply only study time.
new_hours = 7.0


def make_table(records):
    """Separate one input column of hours from one answer column of marks."""
    inputs = []
    answers = []
    # The model can know study hours before the exam. A final grade would leak the answer.
    for hours, mark in records:
        # Each inner list is one row with one number. Six students give shape [6, 1].
        inputs.append([hours])
        answers.append([mark])
    # Use decimal numbers so that training can make small changes.
    return torch.tensor(inputs, dtype=torch.float32), torch.tensor(answers, dtype=torch.float32)


def hidden_layer(hours):
    """Make the two hidden columns we built by hand in lesson 03."""
    # torch.relu applies max(0, number) separately to every row.
    all_hours = torch.relu(hours)
    # Subtracting six turns the second neuron on only for hours beyond six.
    extra_hours = torch.relu(hours - 6)
    # Join the two columns side by side. Seven hours becomes one row [7, 1].
    return torch.cat([all_hours, extra_hours], dim=1)


# X holds inputs. y holds answers. Keep training rows and validation rows separate.
X_train, y_train = make_table(training)
X_val, y_val = make_table(validation)

# Step 3. Start with the simplest guess, the average training mark for everyone.
average = DummyRegressor(strategy="mean")
# A second candidate learns one slope and one bias from the training records.
line = LinearRegression()
# Use a seed so the initial random weights repeat when we rerun this file.
torch.manual_seed(42)
# Two hidden values go in and one mark comes out. The layer learns two weights and a bias.
output = nn.Linear(2, 1)
# MSELoss averages squared differences between predicted and recorded marks.
loss_function = nn.MSELoss()
# AdamW adjusts the step for each parameter. Set weight decay to zero here
# so that shrinking weights does not interfere with recovering our example rule.
optimizer = torch.optim.AdamW(output.parameters(), lr=0.1, weight_decay=0.0)

# Step 4. Fit all three candidates on exactly the same training students.
# fit reads the study times and marks and stores each model's learned numbers.
average.fit(X_train, y_train)
line.fit(X_train, y_train)
# The hidden rule stays fixed, so its two columns can be calculated once.
hidden_train = hidden_layer(X_train)
# Each pass uses all six records. We chose the number of passes before testing.
for epoch in range(1, 1001):
    predictions = output(hidden_train)        # Forward pass, one mark for each row.
    loss = loss_function(predictions, y_train)  # How far did we miss the recorded marks?
    optimizer.zero_grad()                    # Clear the previous gradients.
    loss.backward()                          # Work out which changes could reduce loss.
    optimizer.step()                         # Update the two weights and the bias.
    # Inspect the same rows at three points without changing any weights.
    if epoch in [1, 100, 1000]:
        with torch.no_grad():
            train_loss = loss_function(output(hidden_train), y_train)
            val_loss = loss_function(output(hidden_layer(X_val)), y_val)
        print("Epoch", epoch, "| training MSE", round(train_loss.item(), 2),
              "| validation MSE", round(val_loss.item(), 2))

# The first row of weights belongs to our only output neuron. item() reads one number.
print("Weight for all hours:", round(output.weight[0, 0].item(), 2))
print("Weight for extra hours:", round(output.weight[0, 1].item(), 2))
print("Bias:", round(output.bias.item(), 2))


def predict(name, hours):
    """Use an already fitted candidate to predict marks for the supplied rows."""
    # The two scikit-learn models return arrays. Convert them to tensors for the same loss.
    # reshape(-1, 1) keeps exactly one column so each row meets only its own answer.
    if name == "Average":
        return torch.tensor(average.predict(hours), dtype=torch.float32).reshape(-1, 1)
    if name == "Line":
        return torch.tensor(line.predict(hours), dtype=torch.float32).reshape(-1, 1)
    # During inference we only want answers, so there is no need to track gradients.
    with torch.no_grad():
        return output(hidden_layer(hours))


# Step 5. Compare validation errors. Smaller MSE wins. We still have not used test marks.
best_loss = float("inf")  # Any real loss will beat this starting value.
for name in ["Average", "Line", "Two hidden neurons"]:
    guesses = predict(name, X_val)
    score = loss_function(guesses, y_val).item()
    print(name, "| validation MSE", round(score, 2))
    if score < best_loss:
        best_loss = score
        winner = name
print("Selected using validation:", winner)

# Now evaluate the selected model once. Print individual mistakes as well as the average.
X_test, y_test = make_table(test)
test_guesses = predict(winner, X_test)
for index in range(len(test)):
    print("Hours:", X_test[index].item(), "| predicted:", round(test_guesses[index].item(), 1),
          "| recorded:", y_test[index].item())
print("Test MSE:", round(loss_function(test_guesses, y_test).item(), 2))

# One new student means one row with one input. The answer is an estimate, not a guarantee.
if not 0 <= new_hours <= 10:
    raise ValueError("Use study hours between 0 and 10, the range in our examples.")
new_student = torch.tensor([[new_hours]], dtype=torch.float32)
predicted_mark = predict(winner, new_student).item()
print("For", new_hours, "hours, estimated mark:", round(predicted_mark, 1), "out of 100")
# TODO: Check the seven-hour prediction by hand. Then change only new_hours to 8.5.
