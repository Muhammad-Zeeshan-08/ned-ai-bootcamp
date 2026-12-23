# Class 5 Project Brief · AI Prediction Studio

## Problem

Build a small, reproducible deep-learning application that can classify an image with a pretrained CNN. As an integration extension, add a second tab that suggests a text continuation using the Chapter 4 autocomplete model.

The image-classification path is the required transfer-learning demonstration. The text-completion path shows how a second model can be integrated into the same application. The two models remain independent.

## Required workflow

1. **Dataset and task:** document CIFAR-10 or another approved small image dataset, its class labels, licence/terms and intended use.
2. **Split:** create training, validation and held-out test sets. Do not tune on test rows.
3. **Baseline:** calculate a majority-class baseline (or another justified simple baseline) on the same validation split.
4. **Model:** use the Chapter 3 pretrained ResNet18 workflow. Freeze the backbone first; fine-tuning the final block is optional.
5. **Training:** record training loss and validation metric. Save the best validation checkpoint and configuration.
6. **Evaluation:** open the held-out test set once after choices are locked. Report accuracy and class-wise precision/recall/F1; inspect representative errors.
7. **Inference:** provide a reusable image inference function. Validate file type and image dimensions before model inference.
8. **Streamlit:** implement an upload/select input flow and display predicted class and confidence.
9. **Autocomplete extension:** load the Chapter 4 character model or optional pretrained Transformer and display a continuation as ghost text. Acceptance must be explicit.
10. **Documentation:** complete README and MODEL_CARD.md with setup, data, split, baseline, metrics, compute, limitations and when not to use the model.

## Which files do I edit vs run?

| File | Student action | Purpose |
|---|---|---|
| `vision.py` | Edit TODOs 1–3 | Load CNN, use matching transforms, validate and score an image |
| `autocomplete.py` | Edit TODOs 1–4 | Load character model and generate a text continuation |
| `app.py` | Edit TODO 4 | Connect the two inference paths to the Streamlit UI |
| `tests/test_inference_contracts.py` | Run and extend TODO tests | Verify input validation and inference output contracts |
| `MODEL_CARD.md` | Complete | Record intended use, data, metrics, risks and limitations |
| `README.md` | Complete | Add reproducible run instructions and screenshots/examples |

## 150-minute TA sprint

| Time | Activity |
|---|---|
| 2:00 PM – 2:15 PM | Review acceptance criteria, dataset, labels and split |
| 2:15 PM – 2:40 PM | Confirm baseline and run the saved CNN checkpoint |
| 2:40 PM – 3:00 PM | Implement/verify image inference and inspect tensor shapes |
| 3:00 PM – 3:15 PM | Afternoon break |
| 3:15 PM – 3:40 PM | Complete Streamlit image-upload and prediction UI |
| 3:40 PM – 4:05 PM | Integrate autocomplete extension and validate accept/dismiss |
| 4:05 PM – 4:25 PM | Held-out evaluation, class-wise errors and failure cases |
| 4:25 PM – 4:45 PM | Finish Model Card, README and run instructions |
| 4:45 PM – 5:00 PM | Team demos and explanation |

The TA helps debug tensor shapes, device mismatches, data loading and training loops. The TA asks students to interpret metrics and errors, but does not write the complete model for them.

## Acceptance criteria

- [ ] Dataset, class labels, licence/terms and split are documented.
- [ ] A baseline is reported on the validation split.
- [ ] Training and validation metrics/curves are recorded.
- [ ] Best checkpoint and configuration are saved outside Git.
- [ ] Held-out test metrics and class-wise results are reported.
- [ ] At least five image predictions and representative errors are inspected.
- [ ] Invalid uploads are rejected before inference.
- [ ] Streamlit displays a prediction and confidence.
- [ ] Autocomplete extension displays ghost text and supports accept/dismiss.
- [ ] README and MODEL_CARD.md are complete.
- [ ] The team can explain the architecture, preprocessing and limitations.

## Suggested rubric (100%)

| Criterion | Weight |
|---|---:|
| Data/split and baseline | 20% |
| Model/training correctness | 20% |
| Evaluation and error analysis | 20% |
| App integration/usability | 15% |
| Reproducibility/documentation | 10% |
| Explanation/demo | 15% |

## Compute and responsible use

The image model is small-sample transfer learning. CPU is supported with a reduced `--per-class` value and one epoch; Colab GPU is optional. Do not commit datasets or model checkpoints. Do not use private student images or personal records. This is a teaching demonstration, not a production decision system.
