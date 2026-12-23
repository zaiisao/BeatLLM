"""A small temporal adapter shared by the upstream encoders."""
import torch
from torch import nn


class RhythmAdapter(nn.Module):
    def __init__(self, dimensions, llm_dim, width=256, heads=8, layers=2,
                 transformer_chunks=1):
        super().__init__()
        self.names = tuple(dimensions)
        self.width = width
        self.transformer_chunks = transformer_chunks
        if transformer_chunks > 1:
            dim = dimensions["transformer"] // transformer_chunks
            self.transformer_layer_norms = nn.ModuleList(
                nn.LayerNorm(dim) for _ in range(transformer_chunks))
        for name, dim in dimensions.items():
            self.add_module(f"{name}_proj", nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width)))
        self.stream_embedding = nn.Embedding(len(dimensions), width)
        self.time_projection = nn.Sequential(nn.Linear(32, width), nn.GELU(), nn.Linear(width, width))
        block = nn.TransformerEncoderLayer(width, heads, width * 4, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.context = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, llm_dim))

    def forward(self, streams):
        projected, times = [], []
        for i, name in enumerate(self.names):
            s = streams[name]
            x = s.values[None].float()
            if name == "transformer" and self.transformer_chunks > 1:
                x = torch.cat([norm(chunk) for norm, chunk in zip(
                    self.transformer_layer_norms, x.chunk(self.transformer_chunks, -1))], -1)
            x = getattr(self, f"{name}_proj")(x) + self.stream_embedding.weight[i]
            t = s.times.float().to(x)
            freq = torch.exp(torch.linspace(0, -8, 16, device=x.device, dtype=x.dtype))
            phase = t[:, None] * freq * (2.0 * torch.pi)
            x = x + self.time_projection(torch.cat((phase.sin(), phase.cos()), -1))[None]
            projected.append(x)
            times.append(t)

        x = torch.cat(projected, dim=1)
        # All sparse invalid frames were removed by the frozen encoder.
        valid = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
        x = self.output(self.context(x, src_key_padding_mask=~valid))[0]
        n = len(times[0])
        return x[:n], times[0], x[n:], torch.cat((times[0][:0], *times[1:]))
