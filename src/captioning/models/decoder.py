import torch
import torch.nn as nn

from download.src.captioning.models.attention import Attention


class DecoderRNN(nn.Module):
    """
    Attention-based RNN decoder for image captioning.
    """

    def __init__(
        self,
        embed_dim,
        hidden_dim,
        vocab_size,
        encoder_dim=None,
        attention_dim=512,
        dropout=0.5,
    ):
        super().__init__()
        if encoder_dim is None:
            encoder_dim = embed_dim

        self.attention = Attention(
            encoder_dim=encoder_dim,
            decoder_dim=hidden_dim,
            attention_dim=attention_dim,
        )

        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.decode_step = nn.LSTMCell(embed_dim + encoder_dim, hidden_dim)
        self.init_h = nn.Linear(encoder_dim, hidden_dim)
        self.init_c = nn.Linear(encoder_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, encoder_out, captions):
        """
        Args:
            encoder_out: [B, num_pixels, encoder_dim]
            captions: [B, T]

        Returns:
            logits: [B, T-1, vocab_size]
        """
        batch_size = encoder_out.size(0)
        seq_len = captions.size(1)

        mean_encoder_out = encoder_out.mean(dim=1)
        h = self.init_h(mean_encoder_out)
        c = self.init_c(mean_encoder_out)

        embeddings = self.dropout(self.embed(captions[:, :-1]))

        outputs = []
        for t in range(seq_len - 1):
            attention_weighted_encoding, _ = self.attention(encoder_out, h)
            lstm_input = torch.cat([embeddings[:, t, :], attention_weighted_encoding], dim=1)
            h, c = self.decode_step(lstm_input, (h, c))
            out = self.fc(self.dropout(h))
            outputs.append(out.unsqueeze(1))

        return torch.cat(outputs, dim=1)