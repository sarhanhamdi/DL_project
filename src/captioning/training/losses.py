import torch.nn as nn


def get_caption_loss(pad_idx):
    """
    Cross-entropy loss for captioning.

    We ignore the padding token so padded positions do not contribute
    to the training objective.
    """
    return nn.CrossEntropyLoss(ignore_index=pad_idx)