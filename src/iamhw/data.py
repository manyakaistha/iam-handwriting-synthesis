"""Train-only normalized IAM tensors and a reusable pinned batch buffer."""


import hashlib
import html
import json
import math
from pathlib import Path
import pickle
import random

import numpy as np
import torch


# The recovered archive stores deltas after this original corpus normalization.
# Training may restandardize them; rendering must invert BOTH affine transforms.
ARCHIVE_MEAN = np.array([8.1534, .1262])
ARCHIVE_STD = np.array([41.9146, 36.9429])


def to_raw_strokes(points, mean, std):
    result = np.asarray(points).copy()
    result[:, :2] = (result[:, :2] * np.asarray(std) + np.asarray(mean)) * ARCHIVE_STD + ARCHIVE_MEAN
    return result


def build_cache(source, destination, max_points=700, truncate=True, charset_override=None, raw_norm_override=None):
    with Path(source).open("rb") as stream:
        corpus = pickle.load(stream)
    held = set(random.Random(17).sample(sorted(corpus), 20))
    entries = []
    num_truncated = 0
    for writer, lines in corpus.items():
        for sample in lines:
            if not sample["text"] or len(sample["trajectory"]) == 0:
                continue
            traj = np.asarray(sample["trajectory"], dtype=np.float32)
            if len(traj) > max_points:
                if not truncate:
                    continue
                traj = traj[:max_points].copy()
                traj[-1, 2] = 1.0
                num_truncated += 1
            elif not truncate and len(traj) < 32:
                continue
            entries.append((writer, dict(sample, text=html.unescape(sample["text"]), trajectory=traj)))
    training = [sample for writer, sample in entries if writer not in held]
    if raw_norm_override is not None:
        e46_mu, e46_std = raw_norm_override
        mean = (np.asarray(e46_mu[:2], dtype=np.float64) - ARCHIVE_MEAN) / ARCHIVE_STD
        std = np.asarray(e46_std[:2], dtype=np.float64) / ARCHIVE_STD
        assert np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()
    else:
        raw = np.concatenate([sample["trajectory"][:, :2] for sample in training]).astype(np.float64)
        # Preserve the data exactly; recalculate normalization strictly on training writers.
        mean = raw.mean(0)
        std = raw.std(0)
        assert np.isfinite(raw).all() and (std > 0).all()
    charset = str(charset_override) if charset_override is not None else "".join(sorted({c for sample in training for c in sample["text"] + " "}))
    vocabulary = {char: index + 1 for index, char in enumerate(charset)}
    records, train, validation = [], [], []
    for writer, sample in entries:
        a = torch.tensor(sample["trajectory"], dtype=torch.float32)
        a[:, :2] = (a[:, :2] - torch.tensor(mean)) / torch.tensor(std)
        assert a.isfinite().all() and ((a[:, 2] == 0) | (a[:, 2] == 1)).all()
        tokens = torch.tensor([vocabulary.get(c, 0) for c in sample["text"] + " "], dtype=torch.long)
        index = len(records)
        records.append(dict(writer=writer, line_id=sample["line_id"], prompt=sample["text"],
                            points=a, tokens=tokens))
        (validation if writer in held else train).append(index)
    assert {records[i]["writer"] for i in train}.isdisjoint(records[i]["writer"] for i in validation)
    with Path(source).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    value = dict(records=records, train=train, validation=validation, mean=mean.tolist(), std=std.tolist(),
                 charset=charset, vocab_size=len(charset) + 1, dataset_sha256=digest,
                 held_out_writers=sorted(held), max_points=max_points, truncate=truncate,
                 num_truncated=num_truncated,
                 charset_override=charset_override is not None,
                 raw_norm_override=raw_norm_override is not None)
    torch.save(value, destination)
    metadata = {key: value[key] for key in ("mean", "std", "charset", "dataset_sha256",
                                            "held_out_writers", "max_points", "truncate", "num_truncated",
                                            "charset_override", "raw_norm_override")}
    metadata.update(num_records=len(records), num_train=len(train), num_validation=len(validation),
                    coordinate_units="training z-score of archive-normalized deltas; invert train then archive normalization for raw rendering",
                    archive_mean=ARCHIVE_MEAN.tolist(), archive_std=ARCHIVE_STD.tolist(),
                    train_ids=[records[i]["line_id"] for i in train],
                    validation_ids=[records[i]["line_id"] for i in validation])
    Path(destination).with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return value


def make_bucketed_batches(indices, records, batch_size, rng, num_buckets=16, bucketed=True, min_batch_size=1):
    """Build length-bucketed batches (shuffled within buckets) or globally shuffled batches."""
    pool = list(indices)
    rng.shuffle(pool)
    if bucketed and len(pool) > batch_size:
        pool.sort(key=lambda i: len(records[i]["points"]))
        k_buckets = min(max(1, num_buckets), max(1, len(pool) // max(1, batch_size)))
        ordered = []
        for b_idx in range(k_buckets):
            lo = (b_idx * len(pool)) // k_buckets
            hi = ((b_idx + 1) * len(pool)) // k_buckets
            bucket = pool[lo:hi]
            rng.shuffle(bucket)
            ordered.extend(bucket)
    else:
        ordered = pool
    batches = [ordered[i:i + batch_size] for i in range(0, len(ordered), batch_size)]
    if batches and len(batches[-1]) < min_batch_size:
        batches.pop()
    rng.shuffle(batches)
    return batches


class TensorBatches:
    """One high-water-mark allocation per host field, independent of step count."""
    def __init__(self, cache, device):
        self.cache = cache
        self.device = torch.device(device)
        self.capacity = (0, 0, 0)
        self.transfer_done = None
        self.buffers = {}
        self.transfer_stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None

    def prepare(self, indices, pad_to=None):
        if self.transfer_done is not None:
            self.transfer_done.synchronize()
        records = [self.cache["records"][index] for index in indices]
        time_size = pad_to or max(len(record["points"]) for record in records)
        text_size = max(len(record["tokens"]) for record in records)
        sizes = (len(indices), time_size, text_size)
        if any(new > old for new, old in zip(sizes, self.capacity)):
            self.capacity = tuple(max(a, b) for a, b in zip(sizes, self.capacity))
            b, t, u = self.capacity
            options = dict(pin_memory=self.device.type == "cuda")
            self.buffers = dict(target=torch.empty((b, t, 3), **options),
                                tokens=torch.empty((b, u), dtype=torch.long, **options),
                                lengths=torch.empty(b, dtype=torch.long, **options))
        b, t, u = sizes
        target = self.buffers["target"][:b, :t]
        tokens = self.buffers["tokens"][:b, :u]
        lengths = self.buffers["lengths"][:b]
        target.zero_()
        tokens.zero_()
        for row, record in enumerate(records):
            count = len(record["points"])
            if count > t:
                raise ValueError("A batch must preserve complete trajectories.")
            target[row, :count].copy_(record["points"])
            tokens[row, :len(record["tokens"])].copy_(record["tokens"])
            lengths[row] = count
        if self.device.type == "cuda":
            # The next host buffer reuse is ordered after the preceding transfer.
            with torch.cuda.stream(self.transfer_stream):
                y = target.to(self.device, non_blocking=True)
                ids = tokens.to(self.device, non_blocking=True)
                lens = lengths.to(self.device, non_blocking=True)
            torch.cuda.current_stream(self.device).wait_stream(self.transfer_stream)
            self.transfer_done = torch.cuda.Event()
            self.transfer_done.record(self.transfer_stream)
            for tensor in (y, ids, lens):
                tensor.record_stream(torch.cuda.current_stream(self.device))
        else:
            y, ids, lens = target.clone(), tokens.clone(), lengths.clone()
        text = torch.nn.functional.one_hot(ids, self.cache["vocab_size"]).float()
        text *= ids.ne(0)[..., None]
        mask = torch.arange(t, device=self.device)[None] < lens[:, None]
        x = torch.nn.functional.pad(y[:, :-1], (0, 0, 1, 0))
        return x, text, y, mask

    def host_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.buffers.values())
