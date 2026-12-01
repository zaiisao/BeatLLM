"""Protect timestamp ordering and seeded sampling through the second refactor."""
import random

import torch

from beatllm.data.sampling import ManifestExampleSampler
from beatllm.representations.temporal import AnchorConfig, interleave_explicit_anchors, timestamp_token_ids


def test_timestamp_interleaving_matches_original():
    config = AnchorConfig(duration_s=0.1)
    frame_times = torch.arange(5, dtype=torch.float32) / 50
    aux_times = torch.tensor([0., 0.02, 0.03, 0.02, 0.1, -0.01])
    semantic_times = frame_times[1:3]
    frame = torch.arange(20, dtype=torch.float32).reshape(5, 4).requires_grad_()
    auxiliary = torch.arange(24, dtype=torch.float32).reshape(6, 4).requires_grad_()
    semantic = torch.arange(8, dtype=torch.float32).reshape(2, 4).requires_grad_()
    embedding = torch.nn.Embedding(20, 4).to(torch.bfloat16)
    embedding.requires_grad_(False)

    def tokenizer(text, add_special_tokens=False):
        i = round(float(text[:-1]) * 50)
        return {"input_ids": [i + 1] * (1 + i % 3)}

    entries = []
    for i, t in enumerate(frame_times.tolist()):
        ids = torch.tensor(timestamp_token_ids(tokenizer, i, config))
        for token in embedding(ids):
            entries.append((t, 0, len(entries), token.unsqueeze(0)))
        entries.append((t, 1, i, frame[i:i + 1]))
    valid = (aux_times >= -1e-6) & (aux_times < config.duration_s - 1e-9)
    for i, t in enumerate(aux_times.tolist()):
        if valid[i]:
            entries.append((t, 2, i, auxiliary[i:i + 1]))
    for i, t in enumerate(semantic_times.tolist()):
        entries.append((t, 3, i, semantic[i:i + 1]))
    entries.sort(key=lambda entry: entry[:3])
    expected = torch.cat([entry[3] for entry in entries]).unsqueeze(0)
    actual = interleave_explicit_anchors(
        frame, frame_times, auxiliary, aux_times, tokenizer, embedding,
        config, semantic, semantic_times,
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    weights = torch.arange(actual.numel()).reshape_as(actual)
    a = torch.autograd.grad((actual * weights).sum(), (frame, auxiliary, semantic))
    b = torch.autograd.grad((expected * weights).sum(), (frame, auxiliary, semantic))
    for left, right in zip(a, b):
        torch.testing.assert_close(left, right, atol=0, rtol=0)


def test_sampler_preserves_seeded_order_and_state():
    rows = [{"recording_id": str(i), "start_frame": i * 3,
             "task": ["joint_list", "beat_list", "downbeat_list"][i % 3],
             "corpus": ["asap", "ballroom", "guitarset", "candombe"][i % 4]}
            for i in range(29)]
    corpus_weights = {"asap": 0.5, "ballroom": 2.0}
    task_weights = {"beat_list": 0.3, "joint_list": 2.0}
    sampler = ManifestExampleSampler(rows, 31, corpus_weights, task_weights)
    rng = random.Random(31)
    for _ in range(1000):
        tasks = sorted({str(row.get("task", "beat_list")) for row in rows})
        task = rng.choices(tasks, [task_weights.get(t, 1.0) for t in tasks], k=1)[0]
        pool = [row for row in rows if str(row.get("task", "beat_list")) == task]
        corpora = sorted({str(row["corpus"]) for row in pool})
        corpus = rng.choices(corpora, [corpus_weights.get(c, 1.0) for c in corpora], k=1)[0]
        expected = rng.choice([row for row in pool if str(row["corpus"]) == corpus])
        assert sampler.sample() == expected
    assert sampler.rng.getstate() == rng.getstate()
    assert sampler.presentations == 1000
    state = sampler.state_dict()
    restored = ManifestExampleSampler(rows, 999, corpus_weights, task_weights)
    restored.load_state_dict(state)
    assert restored.sample() == sampler.sample()
    assert restored.sample_index(0) == rows[0]
