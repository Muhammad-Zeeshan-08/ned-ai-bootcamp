# Chapter 1 · Neural Networks & PyTorch Foundations

**Learning outcome:** explain tensors, shapes, dtypes, devices, neurons, layers, weights, bias, activations, forward pass, logits, loss, gradients and a basic PyTorch training loop.

## Before you start

Use the Python environment described in [Week 4 setup](../README.md). Run commands from the repository root. The lesson scripts use small made-up examples first, then connect the same calculations to handwritten-digit classification.

## Lessons

Run these files in order:

1. `python week4/day1/01_neural_networks/01_tensors.py`: build from a scalar to a vector, matrix and 3D tensor; compare PyTorch tensors with NumPy arrays and Pandas DataFrames; inspect image shapes, dtype and device. The default run demonstrates the student-marks table. Open the file and run the other demos in `main()` to explore the remaining examples.
2. `python week4/day1/01_neural_networks/02_neurons_and_layers.py`: calculate a neuron's weighted sum and bias by hand, then reproduce it with `nn.Linear` and ReLU.
3. `python week4/day1/01_neural_networks/03_forward_pass_and_loss.py`: inspect ten class scores (logits), convert scores to probabilities with softmax, and calculate cross-entropy loss from raw logits and the correct class ID.
4. `python week4/day1/01_neural_networks/04_training_loop.py`: calculate predictions and loss, clear old gradients, run `backward()` (backpropagation across layers), and compare SGD, Adam, and AdamW optimizers.

Each file begins with a description and run command. Read the comments beside each operation; they explain what the input represents and what the printed result means. Some scripts keep one demonstration active by default. To run another demonstration, uncomment its function call in `main()`.

## Mini-project · MNIST digit classifier

Run:

```bash
python week4/day1/01_neural_networks/05_mini_digit_classifier.py
streamlit run week4/day1/01_neural_networks/web/app.py
```

MNIST contains 28 × 28 grayscale images of handwritten digits from 0 to 9. The training script:

- calculates a majority-class baseline before fitting the neural network;
- separates training and validation examples;
- uses a Dataset and DataLoader to provide batches of images and labels;
- trains a small multilayer perceptron (MLP) with PyTorch autograd;
- records training and validation loss and saves a learning curve;
- saves the best validation checkpoint;
- evaluates the reserved test set after model selection.

Outputs are written to the ignored `artifacts/` folder. The script uses CUDA when available and falls back to CPU.

**Try changing:** hidden-layer size, batch size, learning rate, dropout and number of epochs. Write down what you expect before running each experiment. Change one setting at a time and compare validation results.
