# Show, Attend and Tell Walkthrough

This document explains the original paper step by step and compares each stage with this repository. The goal here is not a strict reproduction. It is a moderated, modern PyTorch implementation that keeps the paper's main idea while using practical engineering choices.

## 1. What The Paper Is Doing

The paper "Show, Attend and Tell" solves image captioning by combining three ideas:

1. A CNN encoder extracts visual features from the image.
2. An attention mechanism lets the model look at different image regions while generating each word.
3. An RNN decoder generates the caption word by word.

The main benefit is that the model does not compress the whole image into a single vector. Instead, it keeps a spatial grid of features and learns where to focus at each decoding step.

## 2. Step-By-Step Comparison

### Step 1: Input Image

Paper:
The model takes a raw image and converts it into visual features.

Your project:
Images are loaded from disk in [src/captioning/data/datasets.py](/workspaces/DL_project/src/captioning/data/datasets.py) and resized/normalized in [src/captioning/data/transforms.py](/workspaces/DL_project/src/captioning/data/transforms.py).

What matches:
The input pipeline prepares images for a CNN encoder, which is exactly what the paper needs.

What is moderated:
You use a modern torchvision transform pipeline and ImageNet normalization instead of the original paper's older preprocessing setup.

### Step 2: CNN Encoder

Paper:
The encoder is a convolutional network that produces a 2D spatial feature map. The decoder attends over these spatial locations.

Your project:
The encoder is [src/captioning/models/encoder.py](/workspaces/DL_project/src/captioning/models/encoder.py). It uses a pretrained ResNet18 backbone, removes the classification head, applies adaptive pooling to 14x14, and projects the channels to the embedding dimension.

What matches:
The encoder keeps a spatial grid of features instead of collapsing the image to one vector. That is the key paper idea.

What is moderated:
The original paper used a different CNN backbone. Your version uses ResNet18 as a practical modern substitute. That is a reasonable engineering choice, but it is not a faithful architectural clone.

### Step 3: Spatial Features

Paper:
The decoder attends over feature vectors for each image region.

Your project:
The encoder reshapes features into [batch, num_pixels, embed_dim] in [src/captioning/models/encoder.py](/workspaces/DL_project/src/captioning/models/encoder.py).

What matches:
This is the correct interface for attention-based captioning.

### Step 4: Attention Mechanism

Paper:
At every word generation step, the model computes alignment scores between the current decoder state and each image region, then turns those scores into attention weights.

Your project:
The attention module is [src/captioning/models/attention.py](/workspaces/DL_project/src/captioning/models/attention.py). It applies linear projections to encoder features and decoder state, adds them, passes through ReLU, computes a scalar score, and softmax-normalizes over spatial positions.

What matches:
This is the core additive attention mechanism from the paper.

What is moderated:
The implementation is clean and modern, but it does not include every paper-specific training trick around attention regularization.

### Step 5: Decoder Initialization

Paper:
The decoder state is initialized from the image features so caption generation begins with image-aware context.

Your project:
The decoder initializes hidden and cell states from the mean encoder output in [src/captioning/models/decoder.py](/workspaces/DL_project/src/captioning/models/decoder.py).

What matches:
This follows the paper idea that the image should influence the initial language state.

### Step 6: Word By Word Caption Generation

Paper:
The decoder consumes the previous word, attends to image regions, updates the recurrent state, and predicts the next word.

Your project:
The logic is in [src/captioning/models/decoder.py](/workspaces/DL_project/src/captioning/models/decoder.py), especially `forward_step`. It embeds the previous token, applies attention, runs an LSTMCell, and projects to vocabulary logits.

What matches:
This is the same decoding pattern as the paper.

### Step 7: Training With Teacher Forcing

Paper:
During training, the true previous word is fed to the decoder, and the model learns to predict the next word.

Your project:
Training is handled in [src/captioning/training/trainer.py](/workspaces/DL_project/src/captioning/training/trainer.py). The model receives the caption sequence, predicts next-token logits, and is optimized with cross-entropy.

What matches:
This is standard teacher forcing and is aligned with the paper.

What is moderated:
The training loop is simplified. It does not yet include every paper-specific auxiliary term or metric.

### Step 8: Padding And Variable-Length Captions

Paper:
The model must handle captions of different lengths.

Your project:
Captions are padded in the data loader, and padding is ignored in the loss.

What matches:
This is a necessary implementation detail for real training.

### Step 9: Inference

Paper:
At test time, the model generates a caption token by token.

Your project:
Greedy decoding is implemented in [src/captioning/inference/generate.py](/workspaces/DL_project/src/captioning/inference/generate.py), and beam search is implemented in [src/captioning/inference/beam_search.py](/workspaces/DL_project/src/captioning/inference/beam_search.py).

What matches:
The project can generate captions autoregressively, which is the correct inference behavior.

What is moderated:
Beam search is a practical implementation, but it is still a simplified search strategy compared with a heavily tuned research-grade captioning system.

### Step 10: Attention Visualization

Paper:
The paper emphasizes interpretability by showing where the model attends at each step.

Your project:
Attention visualization is implemented in [src/captioning/inference/attention_viz.py](/workspaces/DL_project/src/captioning/inference/attention_viz.py).

What matches:
This is a good paper-aligned feature because it lets you inspect the learned alignment between words and image regions.

## 3. What Your Project Matches Well

- A spatial CNN encoder is used instead of a single global image vector.
- Additive attention is implemented in the correct form.
- The decoder works step by step with attention at each word.
- Training uses teacher forcing and next-token prediction.
- The project includes inference and attention visualization.
- The code is organized into data, models, training, inference, and utilities, which is cleaner than the original research code style.

## 4. What Is Still Different From The Paper

This is where the project is intentionally moderated rather than strictly reproduced.

- The backbone is ResNet18 instead of the original CNN choice.
- The training objective is simplified and does not yet include the paper's doubly stochastic attention regularization.
- Validation is currently loss-based, not full captioning-metric based.
- Beam search is implemented in a practical way, but not with all possible length-normalization or coverage refinements.
- The preprocessing and vocabulary handling are more modern and explicit than the original paper pipeline.

## 5. Repository Flow

The project flow is:

1. Load images and captions from COCO-style annotations.
2. Build a vocabulary from training captions.
3. Transform images into CNN-ready tensors.
4. Encode each image into a spatial feature map.
5. Attend to image regions while decoding captions word by word.
6. Train with teacher forcing and cross-entropy.
7. Save checkpoints and vocabulary for later reuse.
8. Run greedy decoding or beam search for inference.
9. Optionally visualize attention maps.

That flow is the right practical shape for a captioning project based on the paper.

## 6. If You Want A More Faithful Reproduction Later

The main upgrades would be:

- Add doubly stochastic attention regularization.
- Try a backbone closer to the paper's original setup.
- Add BLEU, CIDEr, and METEOR evaluation.
- Add length-normalized beam search scoring.
- Track caption quality during training, not only loss.

## 7. Bottom Line

This repository is a solid moderated reproduction of Show, Attend and Tell, not a literal clone. It preserves the paper's central idea: a spatial encoder plus attention-based word generation. The differences are mostly practical engineering choices that make the code easier to run, maintain, and demo.
