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


def demo_4_backprop_two_layers() -> None:
    """Show how backpropagation computes gradients for EVERY layer backward."""
    print("\n=== Demo 4: Backpropagation across two layers ===")
    torch.manual_seed(42)

    # A 2-layer network: 2 inputs -> 3 hidden neurons (with ReLU) -> 1 output.
    hidden_layer = nn.Linear(in_features=2, out_features=3)
    relu = nn.ReLU()
    output_layer = nn.Linear(in_features=3, out_features=1)

    # One example with 2 input numbers and 1 target answer.
    sample_input = torch.tensor([[1.0, 2.0]])
    target = torch.tensor([[5.0]])

    # --- STEP 1: FORWARD PROPAGATION (input -> hidden -> output -> loss) ---
    # Data flows forward from left to right to produce a prediction and error.
    hidden_values = relu(hidden_layer(sample_input))
    prediction = output_layer(hidden_values)
    loss = nn.MSELoss()(prediction, target)

    print("Before loss.backward():")
    print("  output_layer.weight.grad =", output_layer.weight.grad)  # None
    print("  hidden_layer.weight.grad =", hidden_layer.weight.grad)  # None

    # --- STEP 2: BACKPROPAGATION (loss -> output -> hidden) ---
    # loss.backward() applies the chain rule from calculus automatically:
    # first it finds how output_layer weights affected the loss, then it passes
    # that blame backward so hidden_layer weights get their own gradients too.
    loss.backward()

    print("\nAfter loss.backward() (gradients filled for EVERY layer):")
    print("  loss =", round(loss.item(), 4))
    print("  output_layer.weight.grad =", output_layer.weight.grad.round(decimals=3))
    print("  hidden_layer.weight.grad =", hidden_layer.weight.grad.round(decimals=3))


def demo_5_compare_optimizers() -> None:
    """Compare SGD, Adam, and AdamW from the exact same starting weights."""
    print("\n=== Demo 5: Compare SGD vs Adam vs AdamW ===")
    # Tiny straight-line task: learn y = 2x + 1 from 4 examples.
    inputs = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    targets = torch.tensor([[3.0], [5.0], [7.0], [9.0]])
    loss_function = nn.MSELoss()

    # Each optimizer uses a different rule to turn gradients into weight updates:
    # - SGD:   plain fixed step size (lr) on every parameter.
    # - Adam:  adapts step size per parameter using moving averages of past gradients.
    # - AdamW: Adam + decoupled weight decay (gently shrinks large weights cleanly).
    optimizer_builders = [
        ("SGD (lr=0.05)", lambda params: torch.optim.SGD(params, lr=0.05)),
        ("Adam (lr=0.05)", lambda params: torch.optim.Adam(params, lr=0.05)),
        ("AdamW (lr=0.05, wd=0.01)", lambda params: torch.optim.AdamW(params, lr=0.05, weight_decay=0.01)),
    ]

    for name, build_optimizer in optimizer_builders:
        # Reset the seed before each run so every optimizer starts from identical weights.
        torch.manual_seed(7)
        model = nn.Linear(1, 1)
        optimizer = build_optimizer(model.parameters())

        # Run 30 training steps and inspect the final loss and learned parameters.
        for _ in range(30):
            predictions = model(inputs)
            loss = loss_function(predictions, targets)
            optimizer.zero_grad()  # 1. Clear old gradients
            loss.backward()        # 2. Backpropagate error to compute new gradients
            optimizer.step()       # 3. Update weights using this optimizer's rule

        print(
            f"{name:26s} -> final loss={loss.item():.4f}, "
            f"weight={model.weight.item():.3f} (target 2.0), "
            f"bias={model.bias.item():.3f} (target 1.0)"
        )


def main() -> None:
    # Uncomment one demo at a time during class.
    demo_1_one_update()
    # demo_2_repeat_updates()
    # demo_3_scalar_gradient_step()
    # demo_4_backprop_two_layers()
    # demo_5_compare_optimizers()


main()
