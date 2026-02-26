import torch
import torch.nn as nn
import math


class GarmentTransformerDecoder(nn.Module):
    def __init__(self, encoding_size, hidden_size, out_elem_size, out_len, n_layers=3, nhead=8, dropout=0.1):
        super().__init__()
        self.out_len = out_len
        self.d_model = hidden_size

        # Project latent vector to Transformer dimension
        self.latent_proj = nn.Linear(encoding_size, hidden_size)

        # Learnable Queries (one for each panel or each Bezier edge)
        self.queries = nn.Parameter(torch.randn(out_len, hidden_size))

        # Fixed Sinusoidal Positional Encoding for geometric order
        self.register_buffer('pos_encoding', self._generate_sinusoidal_pe(out_len, hidden_size))

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_size,
            nhead=nhead,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=n_layers)

        # Final projection to match output size (Bezier + stitches + free_tag)
        self.out_proj = nn.Linear(hidden_size, out_elem_size)

    def _generate_sinusoidal_pe(self, length, dim):
        pe = torch.zeros(length, dim)
        position = torch.arange(0, length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)

    def forward(self, z):
        # z is the pooled garment encoding [batch, encoding_size]
        batch_size = z.size(0)
        memory = self.latent_proj(z).unsqueeze(1)  # [batch, 1, hidden_size]

        # Combine queries with positional info
        tgt = self.queries.unsqueeze(0).expand(batch_size, -1, -1) + self.pos_encoding

        # Cross-attention: queries look at the 3D features (memory)
        output = self.transformer(tgt, memory)
        return self.out_proj(output)