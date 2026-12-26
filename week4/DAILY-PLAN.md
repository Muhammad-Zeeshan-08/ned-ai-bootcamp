# Module 4 · Deep Learning · Approved Daily Plan

This document mirrors the supplied Module 4 Daily Plan and is the content checklist for the student code and slides.

## Delivery
- One week.
- Four trainer-led classes.
- One TA-led project class.
- Trainer prepares a small dataset/model option, starter repository, acceptance criteria and rubric. Compute must be feasible and include a CPU-friendly fallback.

## Class 1 · Neural Networks & PyTorch Foundations
**Learning outcome:** Explain neural-network components and training; build and train a small neural network with PyTorch.

**Topics:** tensors, shapes, dtypes and device basics; neurons, layers, weights, biases and activations; forward pass and loss; gradient descent and backpropagation intuition; learning rate, batch size and epochs; PyTorch tensors and autograd; `nn.Module`, loss functions and optimizers; Dataset/DataLoader and training loop; train/validation split and learning curves; CPU vs GPU and reproducible seeds.

**Practice:** Implement a small MLP for classification or regression; plot training/validation loss; discuss learning rate and model size changes.

**Deliverable:** Runnable PyTorch script/notebook, loss curve, baseline metric and brief architecture/training explanation.

## Class 2 · Deep Learning Training & Generalization
**Learning outcome:** Improve training stability; diagnose overfitting; apply regularization and select a suitable validation strategy.

**Topics:** training vs validation loss and metrics; underfitting and overfitting; learning rate and optimizer choices; SGD and Adam/AdamW; weight decay and dropout; early stopping and checkpointing; batch normalization; class imbalance and augmentation; learning-rate scheduling; experiment tracking and reproducibility.

**Practice:** Change one setting at a time; compare training/validation curves; demonstrate early stopping or checkpoint saving.

**Deliverable:** Baseline/improved experiment table, learning curves, best checkpoint and generalization interpretation.

## Class 3 · CNNs, Transfer Learning & Pretrained Models
**Learning outcome:** Describe CNNs; use a pretrained vision model; adapt a pretrained backbone for a small supervised task.

**Topics:** image tensors, channels, normalization and batching; convolution, filters, stride, padding and pooling; CNN feature hierarchies; augmentation and preprocessing; transfer learning vs scratch; frozen backbone vs fine-tuning; pretrained weights and inference transforms; validation and class-wise evaluation; GPU memory/batch trade-offs; dataset licensing and image privacy.

**Practice:** Use a pretrained CNN on sample images; freeze or fine-tune a backbone for a small dataset; compare with a simple baseline and inspect class-wise results.

**Deliverable:** Transfer-learning script/notebook, evaluation metrics, example predictions and data/model limitations.

## Class 4 · Attention, Transformers & Model Inference
**Learning outcome:** Explain the high-level Transformer architecture; use a pretrained model for inference; distinguish foundational deep learning from later LLM application engineering.

**Topics:** embeddings and positional information; Q/K/V intuition; self-attention and multi-head attention; Transformer encoder/decoder at a high level; tokenization and sequence length; pretrained inference workflows; model input/output shapes and batching; GPU/latency/memory trade-offs; evaluation examples and failure cases; next-token prediction bridge to LLMs; introductory FastAPI serving; Streamlit model input/prediction UI.

**Practice:** Run inference with a small pretrained Transformer or ViT where compute allows; inspect inputs, outputs and failure cases. Prompt engineering and RAG are out of scope.

**Deliverable:** Pretrained inference demo, short architecture explanation/diagram and documented successful/failed examples.

## Class 5 · TA-led Project Class
**Project:** Small Deep Learning Model or Transfer-Learning Demo.

**Required work:** dataset and transforms; baseline and metric; model/training or transfer-learning workflow; training/validation tracking; saved best checkpoint and configuration; held-out evaluation; representative error inspection; architecture/compute/data limitations; README and run instructions; predictions and explanation.

**TA guidance:** Debug tensor shapes, device mismatches, data loading and training loops. Ask students to interpret metrics and errors. The TA does not write the complete model for students.

**Required app:** Streamlit interface for uploading/selecting an input and displaying prediction results. FastAPI endpoint is optional.

**Deliverables:** Runnable notebook/repository, checkpoint, learning curve, evaluation summary, inference examples, Streamlit demo and README.

**Suggested rubric:** data/split and baseline 20%; model/training correctness 20%; evaluation and error analysis 20%; app integration/usability 15%; reproducibility/documentation 10%; explanation/demo 15%.

Keep model and dataset small enough for available compute. Colab GPU is optional, not mandatory.
