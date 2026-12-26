# Class 5 · Instructor Reference App

This folder contains a complete reference implementation for the required Class 5 Streamlit prediction interface. It uses the Chapter 3 pretrained ResNet18 checkpoint; it does not combine the image model with the Chapter 4 autocomplete demonstration.

## Train the model

From the repository root:

```bash
python week4/day1/03_cnns/05_mini_cifar10_transfer.py
```

For a faster CPU-only run:

```bash
python week4/day1/03_cnns/05_mini_cifar10_transfer.py --per-class 10 --epochs 1
```

## Run the reference app

```bash
streamlit run instructor-solutions/week4/ai_prediction_studio_reference/app.py
```

The app loads the saved checkpoint once, validates a PNG/JPEG upload, converts it to RGB, applies the matching ResNet18 transforms and displays the top three class predictions.

Keep this complete implementation separate from the student starter in `week4/day2/02_prediction_studio_starter/`. Use it to check expected behaviour and support debugging; students should explain and implement their own inference workflow.
