"""Aggregate exact frequencies and encode every distinct nonempty normalized text."""
import argparse
from pathlib import Path

import duckdb
import numpy as np

from datasets_config import MODEL, SPACE, load_sources

FULL = Path('full')
SHARD = 32768


def database():
    db = duckdb.connect(str(FULL / 'labels.duckdb'))
    db.execute("SET threads=8")
    db.execute("SET memory_limit='20GB'")
    return db


def prepare(db):
    if db.execute("SELECT count(*) FROM information_schema.tables WHERE table_name='frequency'").fetchone()[0]:
        return
    db.execute('BEGIN')
    db.execute("""
        CREATE TEMP TABLE totals (dataset VARCHAR, level VARCHAR, label VARCHAR, raw BIGINT)
    """)
    for name, source in load_sources().items():
        pattern = str(source / 'meta/episodes/*/*.parquet')
        for level in ('actions', 'subtasks'):
            db.execute(f"""
                INSERT INTO totals
                SELECT ?, ?, label, count(*) AS raw
                FROM (
                    SELECT trim(regexp_replace(segment.value, ?, ' ', 'g')) AS label
                    FROM read_parquet(?), unnest(annotations.{level}) AS u(segment)
                ) GROUP BY label
            """, [name, level, SPACE, pattern])
        print('Prepared exact text frequencies:', name, flush=True)
    db.execute("""
        CREATE TABLE labels AS
        SELECT (row_number() OVER (ORDER BY label)-1)::BIGINT AS id, label
        FROM (SELECT DISTINCT label FROM totals WHERE coalesce(label,'') <> '') ORDER BY id
    """)
    db.execute("""
        CREATE TABLE frequency AS
        SELECT dataset, level, id, raw FROM totals JOIN labels USING(label) ORDER BY id
    """)
    db.execute("""
        CREATE TABLE empty_counts AS
        SELECT dataset, level, sum(raw)::BIGINT AS raw FROM totals
        WHERE coalesce(label,'') = '' GROUP BY dataset, level
    """)
    db.execute('COMMIT')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=256)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')

    import torch
    from transformers import AutoModel, AutoTokenizer

    FULL.mkdir(exist_ok=True)
    db = database()
    prepare(db)
    total = db.execute('SELECT count(*) FROM labels').fetchone()[0]
    out = FULL / 'vectors'
    out.mkdir(exist_ok=True)
    print(f'Total distinct texts: {total}', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side='left')
    model = AutoModel.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation='sdpa').to(args.device).eval()
    with torch.inference_mode():
        for start in range(0, total, SHARD):
            path = out / f'{start:010}.npy'
            size = min(SHARD, total - start)
            if path.exists():
                assert np.load(path, mmap_mode='r').shape == (size, 1024)
                continue
            labels = [r[0] for r in db.execute('SELECT label FROM labels WHERE id>=? AND id<? ORDER BY id',
                                                [start, start+size]).fetchall()]
            tmp = path.with_suffix('.tmp')
            output = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float16, shape=(size, 1024))
            for i in range(0, size, args.batch_size):
                tokens = tokenizer(labels[i:i+args.batch_size], padding=True, return_tensors='pt').to(args.device)
                vec = model(**tokens).last_hidden_state[:, -1].float()
                output[i:i+len(vec)] = torch.nn.functional.normalize(vec, dim=1).cpu().numpy()
            output.flush()
            del output
            tmp.replace(path)
            print(f'Embeddings {start+size}/{total}', flush=True)


if __name__ == '__main__':
    main()
