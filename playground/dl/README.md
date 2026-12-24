# Module 4 Interactive Deep Learning Playground

Offline-first interactive playground for Week 4 (Deep Learning in Practice). Open `index.html` directly in any browser (`file://`) or serve it locally with `python3 -m http.server` from this folder.

## Interactive labs included

1. **Neuron & Activations (`#neuron`):** Adjust inputs, weights, bias, and toggle **ReLU**, **Sigmoid**, and **GELU** to match `week4/day1/01_neural_networks/02_neurons_and_layers.py`.
2. **Backpropagation & Optimizers (`#backprop`):** Step through forward pass, loss, `loss.backward()` gradients, and compare **SGD**, **Adam**, and **AdamW** (with weight decay) live on a convex loss curve.
3. **CNN Filter & Pooling (`#cnn`):** Toggle pixels in a 5x5 image, apply 3x3 edge/smoothing filters, inspect the exact multiply-and-add calculation for each feature map cell, and view 2x2 Max Pooling.
4. **Attention & Sampling (`#attention`):** Inspect causal self-attention weights across a 4-token sentence and adjust **Temperature** and **Top-k** on next-token probabilities.
