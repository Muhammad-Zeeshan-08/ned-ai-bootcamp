"""
Week 4, Chapter 2, Lesson 6: Learning-Rate Scheduling
=====================================================
Run:
  python week4/chapter-02-training-and-generalization/lessons/06_learning_rate_scheduling.py

A scheduler changes the optimizer's learning rate during training. It does
not calculate gradients; it adjusts the step size used for future updates.
"""
import torch
from torch import nn


def demo_1_reduce_on_plateau() -> None:
    """Lower the learning rate when validation loss stops improving."""
    print("=== Demo 1: ReduceLROnPlateau ===")
    model = nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )
    # Illustrative values help us see when the scheduler changes the rate.
    validation_losses = [0.90, 0.70, 0.69, 0.71, 0.72, 0.65]
    for epoch, validation_loss in enumerate(validation_losses, start=1):
        scheduler.step(validation_loss)
        current_rate = optimizer.param_groups[0]["lr"]
        print(
            f"epoch {epoch}: validation_loss={validation_loss:.2f}, "
            f"learning_rate={current_rate:.4f}"
        )


def demo_2_step_schedule() -> None:
    """Lower the learning rate after a fixed number of epochs."""
    print("\n=== Demo 2: StepLR ===")
    model = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=2, gamma=0.5
    )
    for epoch in range(6):
        print(f"epoch {epoch + 1}: learning_rate={optimizer.param_groups[0]['lr']:.4f}")
        optimizer.step()  # a real loop updates after calculating and backpropagating loss
        scheduler.step()


def main() -> None:
    # Uncomment one demo at a time during class.
    demo_1_reduce_on_plateau()
    # demo_2_step_schedule()


if __name__ == "__main__":
    main()
