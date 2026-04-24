import torch
import torch.nn as nn

from captioning.models.encoder import EncoderCNN
from captioning.models.decoder import DecoderRNN


class CaptioningModel(nn.Module):
    """
    Full image captioning model: CNN encoder + RNN decoder.
    """

    def __init__(self, vocab_size, embed_dim=256, hidden_dim=512, dropout=0.5):
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size

        self.encoder = EncoderCNN(embed_dim=embed_dim)
        self.decoder = DecoderRNN(
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            vocab_size=vocab_size,
            dropout=dropout,
        )

    def forward(self, images, captions):
        """
        Args:
            images: tensor [B, 3, H, W]
            captions: tensor [B, T]

        Returns:
            logits: tensor [B, T-1, vocab_size]
        """
        features = self.encoder(images)
        logits = self.decoder(features, captions)
        return logits