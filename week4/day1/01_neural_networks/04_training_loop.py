"""
Week 4, Chapter 1, Lesson 4: Gradients and the Training Loop
===========================================================
Run from the repository root:
  python week4/day1/01_neural_networks/04_training_loop.py

WHAT IS BACKPROPAGATION AND GRADIENT DESCENT?
- A neural network starts with random weights and makes bad predictions.
- Backpropagation (loss.backward()) calculates a gradient for every weight:
  a number telling us whether increasing that weight makes the loss go UP
  or DOWN.
- Gradient descent (optimizer.step()) nudges every weight slightly in the
  direction that lowers the loss. Repeating this loop is "training".

We use a tiny straight-line dataset (y = 2x + 1) so you can watch each update.
"""

import torch
from torch import nn


def demo_1_one_update() -> None:
    """Show prediction, loss, gradient and one optimizer update."""
    print("=== Demo 1: One training update ===")
    torch.manual_seed(7)

    # The model starts with random weight and bias values.
    model = nn.Linear(in_features=1, out_features=1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_function = nn.MSELoss()

    # The examples follow y = 2x + 1. The model must learn the relationship.
    inputs = torch.tensor([[1.0], [2.0], [3.0]])
    targets = torch.tensor([[3.0], [5.0], [7.0]])

    print("initial weight:", model.weight.item())
    print("initial bias:", model.bias.item())

    # The forward pass uses the current parameters to make predictions.
    predictions = model(inputs)
    loss = loss_function(predictions, targets)
    print("predictions before update:", predictions.detach().flatten().tolist())
    print("loss before update:", round(loss.item(), 4))

    # Clear old gradients, calculate new gradients, then update the parameters.
    optimizer.zero_grad()
    loss.backward()
    print("weight gradient:", model.weight.grad.item())
    optimizer.step()

    print("weight after update:", model.weight.item())
    print("bias after update:", model.bias.item())


def demo_2_repeat_updates() -> None:
    """Repeat the same update and observe the loss changing."""
    print("\n=== Demo 2: Several training updates ===")
    torch.manual_seed(7)
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_function = nn.MSELoss()
    inputs = torch.tensor([[1.0], [2.0], [3.0]])
    targets = torch.tensor([[3.0], [5.0], [7.0]])

    # Repeat the exact same 5-step training loop 10 times and watch loss drop.
    for step in range(10):
        predictions = model(inputs)          # 1. Forward pass: predict y from x
        loss = loss_function(predictions, targets)  # 2. Measure mean squared error
        optimizer.zero_grad()                # 3. Clear gradients from the previous step
        loss.backward()                      # 4. Compute new gradients via autograd
        optimizer.step()                     # 5. Update weight and bias to lower loss
        print(f"step {step + 1}: loss={loss.item():.4f}")



def demo_3_scalar_gradient_step() -> None:
    """Match the slide's one-parameter gradient-descent calculation."""
    print("\n=== Demo 3: One scalar gradient step ===")
    weight = torch.tensor(1.0, requires_grad=True)
    learning_rate = 0.1

    # The toy loss is L(w) = w squared. At w = 1, its gradient is 2.
    loss = weight ** 2
    loss.backward()
    print("weight before update:", weight.item())
    print("gradient:", weight.grad.item())

    # Gradient descent subtracts learning_rate multiplied by the gradient.
    with torch.no_grad():
        weight -= learning_rate * weight.grad
    print("weight after update:", weight.item())

def main() -> None:
    # Uncomment one demo at a time during class.
    demo_1_one_update()
    # demo_2_repeat_updates()
    # demo_3_scalar_gradient_step()


main()
