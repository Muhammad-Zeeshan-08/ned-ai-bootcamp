# From a straight line to a neural network

Use invented exam marks out of 100 to see what a neuron calculates. These tiny examples explain the mechanics. They cannot establish how studying affects real students or predict performance on new data reliably.

From the repository root with the [Week 4 environment](../../README.md#setup) active, run one file at a time. Only the second core lesson needs PyTorch.

```bash
python week4/day2/00_student_marks/01_neuron.py
python week4/day2/00_student_marks/02_learning.py
python week4/day2/00_student_marks/03_cnn.py
```

Keep [neuron_helpers.py](neuron_helpers.py) beside lessons 01 and 02. Open it to trace the calculations. Python loads those functions when you run a lesson.

1. Predict the fourth mark before running the first file. For the changed records, compare the mean squared error at weights 8, 10 and 12. Pause before `demo_6()`. Guess what happens at 10.1, then compare the decimal trials with the slide. Who chose each guess?
2. Run `demo_1()` in `02_learning.py`. Compare the actual and predicted marks. Which step changes the weight? To see the arithmetic, uncomment `explain_gradient(hours, errors)` at the end of `demo_1()`. In `demo_2()` only the weight changes. In `demo_3()` learn both weight and bias.
3. Find the edge between a wall and a window in [03_cnn.py](03_cnn.py). Predict the score at each of three positions. Move the edge one column left and run again.

Open [Lab 0](lab_0_student_marks.md) for the five-minute challenge. Each script has the data at the top. Comment out a demo call at the bottom to pause between examples.

## Optional bonus · Hidden layers

After the CNN lesson you can go straight to [autocomplete](../01_transformers_and_inference/README.md). For extra practice, run [03_hidden_layer.py](03_hidden_layer.py) and trace seven hours through two hidden neurons.

### Bonus mini-project · [Predict the seventh hour](04_mini_exam_predictor.py)

This bonus uses PyTorch and scikit-learn. Use the six records from the hidden-layer example. Compare one average, a straight line and a neuron using two hidden values. We supply the bend at six hours. The optimizer learns the two output weights and bias. Check the validation and test mistakes before predicting a mark for a new student.
