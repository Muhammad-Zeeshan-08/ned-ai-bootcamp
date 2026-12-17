# Saturday · Can a model learn a useful pattern?

Start with [Week 3 setup](../README.md) and open [Day 1 in the playground](../../playground/ml/index.html#foundations). The six chapter folders are a resource library. Use these three activities in class and keep the complete builds for practice.

| Activity | Live steps | Student checkpoint |
| --- | --- | --- |
| 1 · Hide the price | [Sort AI examples](../../playground/ml/index.html#foundations), [find the pattern](../../playground/ml/index.html#foundations-2) and [spot a leak](../../playground/ml/index.html#foundations-7) | Name a clue, a target and one field that gives away the answer. |
| 2 · Test a prediction | [Compare price rules](../../playground/ml/index.html#regression-5), then [change a calling threshold](../../playground/ml/index.html#logistic-5) | Explain why a model with zero training error can lose on validation. |
| 3 · Judge a model | [Move tree depth](../../playground/ml/index.html#trees-6) from 1 to 2 to 4. [Inspect mistakes](../../playground/ml/index.html#evaluation-2) and [compare a forest](../../playground/ml/index.html#forest-7). | Choose a depth using the validation evidence. Explain one mistake. |

**Class 2 assessment** · Move the [R² slider](../../playground/ml/index.html#regression-6) past the perfect line. Then open the [companion notebook](../Module_3_Companion.ipynb). Save your comparison and explain one underestimate and one overestimate. [Setup and Colab instructions](../README.md#run-the-class-2-notebook).

## The beginner checkpoint

At depth 1, the tree misses a pattern. It gets 16 of 20 training and 5 of 8 validation cases right. That suggests **underfitting**. At depth 2, it gets 18 and 8 right. At depth 4, it gets all 20 training cases right but only 5 validation cases right. That is evidence of **overfitting**. Ask students why they would choose depth 2 over depth 4 and how much confidence eight cases justify.

## Pick a practice build

[01 Leakage Detective](01_ml_foundations/README.md) · [02 PlotPrice](02_linear_regression/README.md) · [03 BudgetCheck](03_logistic_regression/README.md) · [04 LoanLens](04_decision_trees/README.md) · [05 Model Arena](05_model_evaluation/README.md) · [06 HomeVote](06_random_forest/README.md)

[Continue to Sunday](../day2/README.md)
