import torch
import torch.nn as nn

from captioning.models.attention import Attention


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
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim

        if encoder_dim is None:
            encoder_dim = embed_dim
        self.encoder_dim = encoder_dim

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

    def init_hidden_state(self, encoder_out):
        mean_encoder_out = encoder_out.mean(dim=1)
        h = self.init_h(mean_encoder_out)
        c = self.init_c(mean_encoder_out)
        return h, c

    def forward_step(self, prev_word, encoder_out, hidden_state, cell_state):
        embeddings = self.dropout(self.embed(prev_word))
        attention_weighted_encoding, alpha = self.attention(encoder_out, hidden_state)
        lstm_input = torch.cat([embeddings, attention_weighted_encoding], dim=1)
        hidden_state, cell_state = self.decode_step(lstm_input, (hidden_state, cell_state))
        logits = self.fc(self.dropout(hidden_state))
        return logits, hidden_state, cell_state, alpha

    def forward(self, encoder_out, captions):
        """
        Args:
            encoder_out: [B, num_pixels, encoder_dim]
            captions: [B, T]

        Returns:
            logits: [B, T-1, vocab_size]
        """
        seq_len = captions.size(1)

        h, c = self.init_hidden_state(encoder_out)

        outputs = []
        for t in range(seq_len - 1):
            logits, h, c, _ = self.forward_step(captions[:, t], encoder_out, h, c)
            outputs.append(logits.unsqueeze(1))

        return torch.cat(outputs, dim=1)