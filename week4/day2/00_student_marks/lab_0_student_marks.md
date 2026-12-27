# Lab 0 · Can your neuron predict the fourth mark?

## Problem statement

Three students took the same exam. We know how many hours each studied and their marks out of 100. A fourth student studied for four hours. Can you predict a mark and explain each number in your calculation?

All records are invented. Use the hardcoded lists below. You need no data files.

## Follow the worked examples

| Script | Data at the top | Try before running |
|---|---|---|
| [01_neuron.py](01_neuron.py) | (1, 30), (2, 40), (3, 50) | How many marks does each extra hour add? What is left after multiplying hours by that number? |
| [02_learning.py](02_learning.py) | (1, 32), (2, 38), (3, 52) | At a weight of 8 and bias of 20, is the line too high or too low? |
| [03_cnn.py](03_cnn.py) | Two rows of 0, 0, 1, 1 | Where does dark change to bright? |

## Five minutes on your own

Open a blank file named `my_neuron.py`. Copy only these starting numbers and questions.

```python
# Each pair gives hours studied and the recorded mark out of 100.
records = [(1, 25), (2, 40), (3, 55)]
new_hours = 4

# TODO: Compare the first two students to find marks per extra hour (weight).
# TODO: Use the first record to find the fixed amount to add (bias).
# TODO: Write weighted_score(hours, weight, bias) and identity(score).
# TODO: Use both functions inside linear_neuron(hours, weight, bias).
# TODO: Check the third record. Then print your prediction for four hours.

# The third mark has changed. Keep the original weight and bias.
changed_records = [(1, 25), (2, 40), (3, 52)]
# TODO: For each row, subtract the recorded mark from your prediction.
# TODO: Square each error, add the squares and divide by the number of records.
```

**Check with a partner.** Can your partner point to the input, the two numbers your rule uses and the recorded answer? Which row now contributes to the loss? Explain why a new student only needs to supply hours.

## Optional experiments

- Before `demo_6()`, predict whether 10.1 beats 10. Try each guess on the slide. When does the loss start rising? Add 10.28 to the end of `guesses` and compare its loss with the best so far. Keep the bias fixed. Explain why the two errors −2 and +2 have the same loss.
- In `02_learning.py`, predict what happens if you multiply a Python list by 2. Compare it with the tensor result. Pause before `backpropagation(loss)`. For each student, multiply twice the signed error by the study hours. Average the three results. Does PyTorch agree? Open [neuron_helpers.py](neuron_helpers.py) and point to the line that computes the gradient. Which line in `demo_2()` changes the weight?
- In `03_cnn.py`, change each image row to `[0, 1, 1, 1]`. Predict which of the three responses will now be strongest.

## Can the neuron learn its bias too?

In `demo_3()`, keep weight 8 and predict what happens to all three marks if the bias rises from 20 to 21. Check the graph. Return the bias to 20. For each error, multiply twice the error by hours for the weight and by 1 for the bias. Average each column separately. Can you predict both new values at learning rate 0.1?

Compare the losses in `demo_2()` and `demo_3()` at steps 1 and 2. Which run has the lower loss at each step?

## Learning rate comparison

In `demo_2()` of `02_learning.py`, compare learning rates 0.01, 0.10 and 0.25. Start every run at weight 8 and bias 20. Record the loss at steps 0, 1 and 5. Which setting moves too far?

## Optional bonus · Hidden layers

Run [03_hidden_layer.py](03_hidden_layer.py). Trace seven hours through both hidden neurons. Compare linear_neuron, relu_neuron and sigmoid_neuron at (4, 1, -6).

### Bonus mini-project · Can Python learn the three numbers?

Open [04_mini_exam_predictor.py](04_mini_exam_predictor.py). All rows are at the top of the file.

1. For seven hours, write down the two hidden values from the hidden-layer example. Use the hand-built rule to predict a mark.
2. Run the project. Compare the two learned weights and bias with the values you used. Which part of the rule did we supply?
3. Find the three validation errors. Why would predicting one average miss the peak? Compare that with a single straight line.
4. Inspect the two test mistakes after selection. Keep those rows out of all model choices.
5. Change only `new_hours` to 8.5. Explain why the model returns a number and why a probability of passing would require a different question.

These small invented records demonstrate the steps. Never use this exercise to decide real grades.
