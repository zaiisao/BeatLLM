"""A small temporal adapter shared by the upstream encoders."""
import torch
from torch import nn


class RhythmAdapter(nn.Module):
    def __init__(self, dimensions, llm_dim, width=256, heads=8, layers=2,
                 transformer_chunks=1):
        super().__init__()

        self.names = tuple(dimensions)
        self.transformer_chunks = transformer_chunks

        if transformer_chunks > 1:
            chunk_dim = dimensions["transformer"] // transformer_chunks
            self.transformer_layer_norms = nn.ModuleList(
                nn.LayerNorm(chunk_dim) for _ in range(transformer_chunks)
            )

        for name, input_dim in dimensions.items():
            projection = nn.Sequential(
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, width),
            )
            self.add_module(f"{name}_proj", projection)

        self.stream_embedding = nn.Embedding(len(dimensions), width)
        self.time_projection = nn.Sequential(
            nn.Linear(32, width),
            nn.GELU(),
            nn.Linear(width, width),
        )

        block = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=width * 4,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )

        self.context = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.output = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, llm_dim),
        )

    def forward(self, streams):
        projected_streams = []
        stream_times = []

        for index, name in enumerate(self.names):
            stream = streams[name]
            values = stream.values[None].float()
            if name == "transformer" and self.transformer_chunks > 1:
                normalized_chunks = [
                    norm(chunk)
                    for norm, chunk in zip(
                        self.transformer_layer_norms,
                        values.chunk(self.transformer_chunks, dim=-1),
                    )
                ]
                values = torch.cat(normalized_chunks, dim=-1)

            projection = getattr(self, f"{name}_proj")
            values = projection(values) + self.stream_embedding.weight[index]

            times = stream.times.float().to(values)
            frequencies = torch.exp(torch.linspace(
                0, -8, 16, device=values.device, dtype=values.dtype
            ))
            phase = times[:, None] * frequencies * (2.0 * torch.pi)
            time_features = torch.cat((phase.sin(), phase.cos()), dim=-1)
            values = values + self.time_projection(time_features)[None]

            projected_streams.append(values)
            stream_times.append(times)

        values = torch.cat(projected_streams, dim=1)
        valid = torch.ones(values.shape[:2], device=values.device, dtype=torch.bool)
        values = self.context(values, src_key_padding_mask=~valid)
        values = self.output(values)[0]

        frame_count = len(stream_times[0])
        frame_values = values[:frame_count]
        aux_values = values[frame_count:]
        aux_times = torch.cat((stream_times[0][:0], *stream_times[1:]))
        return frame_values, stream_times[0], aux_values, aux_times
