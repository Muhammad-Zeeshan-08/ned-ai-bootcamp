# Using the slide tutor with the code examples

Open the [published slides](https://zafarali110.github.io/ned-ai-bootcamp-slides/), choose a class and press **Q** to ask a question. You can ask about a different topic from the slide on screen. Use **New chat** when you want to clear the conversation.

## Try a question alongside a Python file

1. Open [splits, baselines and leakage](week3/day1/01_ml_foundations/02_splits_baselines_and_leakage.py). A restaurant estimates cooking time when you order. The actual cooking time becomes known only after the food is ready.
2. Predict which number you can use to estimate delivery time at checkout.
3. Ask the tutor “Why would using actual cooking time make my delivery prediction look better in testing than it works at checkout?”
4. Ask “Draw the timeline and show me when each value becomes available.” Check that the answer uses only information available when the prediction is made.

For a different exercise, open [Week 2](week2/README.md) and try “How can I fill blank cells with a typical value in pandas?”

## Checking an answer

The tutor searches the published slides, guide and selected examples in Weeks 1 to 3. It compares exact words such as `train_test_split` and also looks for passages with a similar meaning. It then gives selected passages to the AI. This is called retrieval-augmented generation (RAG).

**Course excerpt matched** means the quoted words occur in the course. Check the explanation against the source and run the example. **General AI answer** means the tutor could not verify a quote. If you see **Low confidence**, check the source or ask the teaching team before relying on the answer.

Use fictional examples. Keep names, trainee IDs, API keys and private data out of chat. Live questions can go to external AI services. The course guide remains available when free model capacity runs out.
