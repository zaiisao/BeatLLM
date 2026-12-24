"""A small temporal adapter shared by the upstream encoders."""
import torch
from torch import nn
from torch.nn import functional as F


class RhythmAdapter(nn.Module):
    def __init__(self, dimensions, llm_dim, width=256, heads=8, layers=2,
                 transformer_chunks=1, contextualizer="transformer"):
        super().__init__()

        self.names = tuple(dimensions)
        self.width = width
        self.transformer_chunks = transformer_chunks
        self.contextualizer = contextualizer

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

        if contextualizer == "transformer":
            block = nn.TransformerEncoderLayer(
                d_model=width,
                nhead=heads,
                dim_feedforward=width * 4,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            )
            self.context = nn.TransformerEncoder(
                block, layers, enable_nested_tensor=False
            )
        elif contextualizer == "tcn":
            self.timeline_projection = nn.Conv1d(
                len(dimensions) * (width + 1), width, kernel_size=1
            )
            dilations = (1, 2, 4, 8, 16, 32, 64)
            self.context = nn.ModuleList(
                nn.Conv1d(width, width, kernel_size=3, dilation=dilation,
                          padding=dilation)
                for dilation in dilations
            )
        else:
            raise ValueError(f"Unknown adapter contextualizer: {contextualizer}")

        self.output = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, llm_dim),
        )

    def forward(self, streams):
        projected_streams = []
        stream_times = []
        weights = self.stream_embedding.weight
        frequencies = torch.exp(torch.linspace(
            0, -8, 16, device=weights.device, dtype=weights.dtype
        ))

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
            values = projection(values) + weights[index]

            times = stream.times.float().to(values)
            phase = times[:, None] * frequencies * (2.0 * torch.pi)
            time_features = torch.cat((phase.sin(), phase.cos()), dim=-1)
            values = values + self.time_projection(time_features)[None]

            projected_streams.append(values)
            stream_times.append(times)

        if self.contextualizer == "transformer":
            values = torch.cat(projected_streams, dim=1)
            values = self.context(values)
        else:
            frame_count = len(stream_times[0])
            timeline = projected_streams[0].new_zeros(
                (len(self.names), self.width + 1, frame_count)
            )

            # Each stream gets separate channels. Tokens are placed at the
            # nearest 50 Hz frame, with a marker for real observations; sample
            # the context back at those same indices below.
            frame_indices = []
            for index, (stream_values, times) in enumerate(
                zip(projected_streams, stream_times)
            ):
                indices = torch.round(times * 50).long()
                timeline[index, :self.width, :][:, indices] = stream_values[0].T
                timeline[index, self.width, indices] = 1
                frame_indices.append(indices)

            timeline_channels = timeline.reshape(1, -1, frame_count)
            values = self.timeline_projection(timeline_channels)
            for convolution in self.context:
                values = values + F.gelu(convolution(values))

            contextualized_streams = []
            for stream_values, indices in zip(projected_streams, frame_indices):
                contextualized = values[:, :, indices].transpose(1, 2)
                contextualized_streams.append(stream_values + contextualized)
            values = torch.cat(contextualized_streams, dim=1)

        values = self.output(values)[0]

        frame_count = len(stream_times[0])
        frame_values = values[:frame_count]
        aux_values = values[frame_count:]
        aux_times = torch.cat((stream_times[0][:0], *stream_times[1:]))
        return frame_values, stream_times[0], aux_values, aux_times
