# Chapter 1 · Neural Networks & PyTorch Foundations

**Learning outcome:** explain tensors, layers, weights, bias, activations, forward pass, loss and a basic training loop.

## Lessons
Run the scripts in order from the repository root. Each file has small `demo_1()` blocks so the trainer can reveal one idea at a time.

1. `lessons/01_tensors.py` · image tensors, shapes, dtypes and devices.
2. `lessons/02_neurons_and_layers.py` · calculate a neuron by hand, then inspect `nn.Linear`.
3. `lessons/03_forward_pass_and_loss.py` · class scores, softmax and cross-entropy.
4. `lessons/04_training_loop.py` · gradients, SGD and parameter updates.

## Mini-project · MNIST digit classifier

Run `python week4/chapter-01-neural-networks/mini-project/train.py`.

The script:
- uses a majority-class baseline;
- splits training rows into train and validation before learning;
- trains an MLP with a DataLoader and PyTorch autograd;
- plots training and validation loss;
- saves the best validation checkpoint;
- opens the reserved test set once after model selection.

Outputs are written to the ignored `mini-project/artifacts/` folder. The script selects CUDA when available and runs on CPU otherwise.

**Try changing:** hidden-layer size, batch size, learning rate, dropout and number of epochs. Change one setting at a time and record what happens.
