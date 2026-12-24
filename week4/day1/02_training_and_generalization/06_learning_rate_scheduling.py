"""
Week 4, Chapter 2, Lesson 6: Learning-Rate Scheduling
=====================================================
Run:
  python week4/day1/02_training_and_generalization/06_learning_rate_scheduling.py

A scheduler changes the optimizer's learning rate during training. It does
not calculate gradients; it adjusts the step size used for future updates.
"""
import torch
from torch import nn


def demo_1_reduce_on_plateau() -> None:
    """Lower the learning rate when validation loss stops improving."""
    print("=== Demo 1: ReduceLROnPlateau ===")
    # Tiny 1-layer model just so we have parameters for the optimizer to manage.
    model = nn.Linear(2, 1)
    # Start with a learning rate (step size) of 0.01.
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    # ReduceLROnPlateau watches validation loss after each epoch:
    # - mode="min": smaller validation loss is better
    # - factor=0.5: multiply the learning rate by 0.5 (cut it in half) when stuck
    # - patience=1: wait 1 epoch without improvement before cutting the learning rate
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )
    # Illustrative validation losses so we can watch exactly when the scheduler reacts.
    validation_losses = [0.90, 0.70, 0.69, 0.71, 0.72, 0.65]
    for epoch, validation_loss in enumerate(validation_losses, start=1):
        # Pass the latest validation loss so the scheduler decides whether to shrink lr.
        scheduler.step(validation_loss)
        # param_groups[0]["lr"] reads the optimizer's current learning rate.
        current_rate = optimizer.param_groups[0]["lr"]
        print(
            f"epoch {epoch}: validation_loss={validation_loss:.2f}, "
            f"learning_rate={current_rate:.4f}"
        )


def demo_2_step_schedule() -> None:
    """Lower the learning rate after a fixed number of epochs."""
    print("\n=== Demo 2: StepLR ===")
    model = nn.Linear(2, 1)
    # SGD (Stochastic Gradient Descent) starts with a step size (lr) of 0.1.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    # StepLR shrinks the learning rate on a fixed clock (regardless of validation loss):
    # - step_size=2: adjust every 2 epochs (after epoch 2, epoch 4, ...)
    # - gamma=0.5:   multiply the current learning rate by 0.5 each time (0.1 -> 0.05 -> 0.025)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=2, gamma=0.5
    )
    for epoch in range(6):
        # Print the learning rate that will be used during this epoch.
        print(f"epoch {epoch + 1}: learning_rate={optimizer.param_groups[0]['lr']:.4f}")
        # Always call optimizer.step() first, then scheduler.step() once per epoch.
        optimizer.step()  # a real loop updates after calculating and backpropagating loss
        scheduler.step()


def main() -> None:
    # Uncomment one demo at a time during class.
    demo_1_reduce_on_plateau()
    # demo_2_step_schedule()


main()
