"""Resumable Qwen3 embeddings for the scene_overview annotation text."""

import argparse
from collections import deque
import fcntl
import json
from pathlib import Path
import time

import duckdb
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from datasets_config import MODEL

ROOT = Path(__file__).resolve().parent
SCENE = ROOT / "full" / "scene"
DIMENSIONS = 1024
SHARD_SIZE = 4096


def complete(path, size):
    if not path.exists():
        return False
    array = np.load(path, mmap_mode="r")
    if array.shape != (size, DIMENSIONS) or array.dtype != np.float16:
        raise ValueError(f"Unexpected embedding shard shape or dtype in {path}")
    return True


def encode_shard(tokenizer, model, labels, output, device, batch_size):
    tokens = tokenizer(labels, padding=False, return_attention_mask=False)["input_ids"]
    order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            batch = tokenizer.pad({"input_ids": [tokens[index] for index in rows]}, return_tensors="pt")
            encoded = model(**batch.to(device), use_cache=False).last_hidden_state[:, -1].float()
            normalized = torch.nn.functional.normalize(encoded, dim=-1)
            output[rows] = normalized.cpu().numpy()
    if not np.isfinite(output).all():
        raise ValueError("Non-finite scene embeddings")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--start-id", type=int, default=0, help="Only claim shards starting at or after this ID")
    parser.add_argument("--tail-first", action="store_true", help="Claim pending shards from highest IDs first")
    parser.add_argument("--benchmark", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.worker < args.workers or min(args.threads, args.batch_size) < 1 or args.start_id < 0:
        parser.error("Invalid worker, thread or batch count")

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    output_dir = SCENE / "vectors"
    output_dir.mkdir(exist_ok=True)
    audit = json.loads((SCENE / "audit.json").read_text())
    if args.benchmark:
        lock = None
    else:
        if args.tail_first:
            lock_prefix = "tail-worker"
        elif args.start_id:
            lock_prefix = f"worker-from-{args.start_id}"
        else:
            lock_prefix = "worker"
        lock = (output_dir / f"{lock_prefix}-{args.workers}-{args.worker}.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    with duckdb.connect(str(SCENE / "scenes.duckdb"), read_only=True) as database:
        database.execute("SET threads=2")
        total = database.execute("SELECT count(*) FROM labels").fetchone()[0]
        if total != audit["unique"]:
            raise ValueError("Scene labels and audit disagree")
        pending = deque()
        for number, start in enumerate(range(0, total, SHARD_SIZE)):
            if start < args.start_id or number % args.workers != args.worker:
                continue
            path = output_dir / f"{start:010}.npy"
            size = min(SHARD_SIZE, total - start)
            if not complete(path, size):
                pending.append((path, start, size))
        if args.tail_first:
            pending.reverse()
        if not args.benchmark and not pending:
            print(f"Worker {args.worker}: all assigned shards complete.", flush=True)
            return
        tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
        model = AutoModel.from_pretrained(
            args.model, dtype=torch.bfloat16, attn_implementation="sdpa",
        ).to(args.device).eval()
        if tokenizer.padding_side != "left":
            raise ValueError("Last-token pooling requires left padding")

        if args.benchmark:
            labels = [row[0] for row in database.execute(
                "SELECT label FROM labels WHERE id % ? = 0 ORDER BY id LIMIT ?",
                [max(1, total // args.benchmark), args.benchmark],
            ).fetchall()]
            output = np.empty((len(labels), DIMENSIONS), dtype=np.float32)
            start_time = time.monotonic()
            encode_shard(tokenizer, model, labels, output, args.device, args.batch_size)
            elapsed = time.monotonic() - start_time
            print(f"Benchmark: {len(labels)} labels / {elapsed:.2f}s = {len(labels) / elapsed:.1f}/s; "
                  f"norms {np.linalg.norm(output, axis=1).min():.5f}‒{np.linalg.norm(output, axis=1).max():.5f}", flush=True)
            return

        while pending:
            path, start, size = pending.popleft()
            shard_lock = path.with_suffix(".lock")
            start_time = time.monotonic()
            with shard_lock.open("a") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX)
                if complete(path, size):
                    continue
                labels = [row[0] for row in database.execute(
                    "SELECT label FROM labels WHERE id >= ? AND id < ? ORDER BY id", [start, start + size],
                ).fetchall()]
                if len(labels) != size:
                    raise ValueError(f"Missing scene labels at offset {start}")
                temporary = path.with_suffix(".tmp")
                output = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float16, shape=(size, DIMENSIONS))
                encode_shard(tokenizer, model, labels, output, args.device, args.batch_size)
                output.flush()
                del output
                temporary.replace(path)
            print(f"Worker {args.worker}: saved {path.name}, {size} vectors in "
                  f"{time.monotonic() - start_time:.1f}s, {len(pending)} shards pending.", flush=True)


if __name__ == "__main__":
    main()
