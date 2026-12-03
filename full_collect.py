"""Scan every published episode and preserve raw and valid label multiplicity."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from datasets_config import load_sources

MASK = 'observation.state.annotation_valid_mask'
COLUMNS = ['episode_index', 'length', 'data/chunk_index', 'data/file_index', 'annotations']

OUT = Path('full/counts')
SCHEMA = pa.schema([
    ('level', pa.string()), ('label', pa.string()), ('raw', pa.int64()),
    ('valid', pa.int64()), ('valid_frames', pa.int64()), ('episode', pa.int64()),
    ('start_s', pa.float64()),
])


def read_mask(path, rows):
    frames = pq.ParquetFile(path).read(columns=['episode_index', 'frame_index', MASK],
                                      use_threads=False)
    ids, indices, mask = (frames[c].to_numpy() for c in ['episode_index', 'frame_index', MASK])
    if frames[MASK].null_count:
        raise ValueError(f'Null mask in {path}')
    if len(rows) == 1 and len(ids) == rows[0]['length']:
        slices = {rows[0]['episode_index']: slice(None)}
    else:
        edges = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
        slices = {ids[lo]: slice(lo, hi) for lo, hi in zip(edges[:-1], edges[1:]) if lo < hi}
    for row in rows:
        ep, length = row['episode_index'], row['length']
        span = slices[ep]
        if len(ids[span]) != length or not np.all(ids[span] == ep) or not np.array_equal(indices[span], np.arange(length)):
            raise ValueError(f'Mask alignment failed for {path}, episode {ep}')
        yield row, np.r_[0, np.cumsum(mask[span])]


def process_batch(root, info, rows, output):
    audit = Counter(episodes=len(rows))
    groups = defaultdict(list)
    for row in rows:
        if row['annotations']:
            audit['episodes_with_annotations'] += 1
            rel = info['data_path'].format(chunk_index=row['data/chunk_index'],
                                           file_index=row['data/file_index'])
            groups[rel].append(row)
    counts = {}
    for rel, group in groups.items():
        for row, prefix in read_mask(root / rel, group):
            for level in ('actions', 'subtasks'):
                for seg in row['annotations'][level]:
                    audit[f'{level}_raw'] += 1
                    label = ' '.join((seg['value'] or '').split())
                    if not label:
                        audit[f'{level}_empty_text'] += 1
                        continue
                    start, end = seg['start_frame'], seg['end_frame']
                    if not 0 <= start <= end < len(prefix):
                        raise ValueError(f'Segment outside episode {row["episode_index"]} in {root}')
                    value = counts.setdefault((level, label), [0, 0, 0, None, None])
                    value[0] += 1
                    valid_frames = int(prefix[end] - prefix[start])
                    if start == end:
                        audit[f'{level}_zero_frames'] += 1
                    elif not valid_frames:
                        audit[f'{level}_fully_masked'] += 1
                    else:
                        audit[f'{level}_valid'] += 1
                        value[1] += 1
                        value[2] += valid_frames
                        if value[3] is None:
                            value[3:] = [row['episode_index'], seg['start_s']]
    records = [dict(zip(SCHEMA.names, (*key, *value))) for key, value in counts.items()]
    table = pa.Table.from_pylist(records, schema=SCHEMA)
    table = table.replace_schema_metadata({b'audit': json.dumps(dict(audit)).encode()})
    tmp = output.with_suffix('.tmp')
    pq.write_table(table, tmp, compression='zstd')
    tmp.replace(output)
    return audit


def scan(spec):
    name, root = spec
    info = json.loads((root / 'meta/info.json').read_text())
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    files = sorted((root / 'meta/episodes').glob('*/*.parquet'))
    totals = Counter()
    for file_no, path in enumerate(files):
        batches = pq.ParquetFile(path).iter_batches(batch_size=2048, columns=COLUMNS)
        for batch_no, batch in enumerate(batches):
            output = folder / f'{file_no:03}-{batch_no:05}.parquet'
            if output.exists():
                audit = Counter(json.loads(pq.read_schema(output).metadata[b'audit']))
            else:
                audit = process_batch(root, info, batch.to_pylist(), output)
            if audit['episodes'] != batch.num_rows:
                raise ValueError(f'Episode count mismatch in {output}')
            totals.update(audit)
            if batch_no % 8 == 0:
                print(name, totals['episodes'], '/', info['total_episodes'], flush=True)
    if totals['episodes'] != info['total_episodes']:
        raise ValueError(f'Expected {info["total_episodes"]} episodes for {name}, read {totals["episodes"]}')
    for level in ('actions', 'subtasks'):
        assert totals[f'{level}_raw'] == sum(totals[f'{level}_{key}'] for key in
                                            ('empty_text', 'zero_frames', 'fully_masked', 'valid'))
    tmp = folder / 'audit.tmp'
    tmp.write_text(json.dumps(dict(dataset=name, source=str(root), **totals), indent=2))
    tmp.replace(folder / 'audit.json')
    print('DONE', name, dict(totals), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(scan, load_sources().items()))


if __name__ == '__main__':
    main()
