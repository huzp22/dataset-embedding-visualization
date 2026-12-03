"""Project a 10% per-dataset sample of annotation texts into one shared space."""
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import duckdb
import numpy as np
from sklearn.decomposition import PCA

from datasets_config import load_sources

FULL = Path(__file__).resolve().parents[1] / "full"
ROOT = FULL / "scene"


def fetch_rows(paths, selected, callback):
    offsets = [int(path.stem) for path in paths]
    limits = np.searchsorted(selected, offsets + [int(selected[-1]) + 1])

    def read(index):
        a, b = limits[index:index+2]
        if a != b:
            data = np.load(paths[index], mmap_mode="r")
            callback(a, b, data[selected[a:b]-offsets[index]].astype(np.float32))

    with ThreadPoolExecutor(max_workers=12) as pool:
        for _ in pool.map(read, range(len(paths))):
            pass


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-10)


def reduce_sample(cache, level):
    names = sorted(load_sources())
    corpus = ROOT if level == "scene" else FULL
    if level == "scene":
        with duckdb.connect(str(ROOT/"scenes.duckdb"), read_only=True) as db:
            db.execute("SET threads=12")
            rows = db.execute("""
                SELECT l.id::INTEGER AS id, (list_position(?, c.dataset)-1)::INTEGER AS dataset
                FROM scene_counts c JOIN labels l USING(label)
                WHERE hash(l.id, c.dataset, 42) % 10 = 0
                ORDER BY dataset, id
            """, [names]).fetchnumpy()
    else:
        with duckdb.connect() as db:
            db.execute("SET threads=12")
            rows = db.execute("""
                WITH sample AS (
                    SELECT id, regexp_extract(filename, '([^/]+)[.]parquet$', 1) AS name
                    FROM read_parquet(?, filename=true) WHERE level=? AND valid>0
                )
                SELECT id::INTEGER AS id, (list_position(?, name)-1)::INTEGER AS dataset
                FROM sample WHERE hash(id::BIGINT, name, ?, 42) % 10=0
                ORDER BY dataset, id
            """, [str(FULL/"drilldown/*.parquet"), level, names, level]).fetchnumpy()
    if np.ma.isMaskedArray(rows["dataset"]) and np.any(rows["dataset"].mask):
        raise ValueError("The index contains datasets outside datasets.json")
    used_groups, groups = np.unique(rows["dataset"], return_inverse=True)
    names = [names[index] for index in used_groups]
    unique, inverse = np.unique(rows["id"], return_inverse=True)
    paths = sorted((corpus/"vectors").glob("*.npy"))
    if len(unique) < 3:
        raise ValueError("The sample needs at least three distinct texts")
    if not paths or unique[-1] >= int(paths[-1].stem) + len(np.load(paths[-1], mmap_mode="r")):
        raise ValueError("The embedding cache is missing or incomplete")
    print(f"{len(rows['id']):,} dataset/text pairs, {len(unique):,} distinct vectors", flush=True)
    rng = np.random.default_rng(42)
    anchor_rows = []
    for group in range(len(names)):
        candidates = np.flatnonzero(groups == group)
        anchor_rows.extend(rng.choice(candidates, size=min(1600, len(candidates)), replace=False))
    anchors = np.unique(rows["id"][anchor_rows])
    anchor_x = np.empty((len(anchors), 1024), np.float32)
    fetch_rows(paths, anchors, lambda a,b,x: anchor_x.__setitem__(slice(a,b), normalize(x)))
    dimensions = min(32, len(anchors))
    pca = PCA(n_components=dimensions, svd_solver="randomized", random_state=42)
    pca.fit(anchor_x)
    print("Shared PCA basis fitted", flush=True)
    features = np.empty((len(unique), dimensions), np.float32)
    fetch_rows(paths, unique, lambda a,b,x: features.__setitem__(slice(a,b), pca.transform(normalize(x))))
    np.savez(cache, features=features, unique=unique, inverse=inverse, groups=groups,
             anchorIndices=np.searchsorted(unique, anchors), names=names, level=level)
    print(f"Projected all sampled vectors to {dimensions} dimensions", flush=True)


def landmarks(features, ids):
    import faiss
    from umap import UMAP

    anchors = normalize(features[ids])
    layout = UMAP(n_neighbors=min(28, len(ids) - 1), min_dist=.20, metric="cosine",
                  random_state=42, n_jobs=1, init="random" if len(ids) <= 3 else "spectral")
    positions = layout.fit_transform(anchors)
    print(f"UMAP fitted on {len(ids):,} shared landmarks", flush=True)
    faiss.omp_set_num_threads(20)
    graph = faiss.IndexHNSWFlat(anchors.shape[1], 24)
    graph.hnsw.efConstruction = 100
    graph.hnsw.efSearch = 48
    graph.add(np.ascontiguousarray(anchors))
    result = np.empty((len(features), 2), dtype=np.float32)
    for start in range(0, len(features), 16384):
        stop = min(start+16384, len(features))
        distances, nearest = graph.search(np.ascontiguousarray(normalize(features[start:stop])), min(9, len(anchors)))
        weights = np.exp(-2.0 * (distances-distances[:, :1]) / np.maximum(distances[:, -1:], 1e-4))
        result[start:stop] = (positions[nearest] * weights[:, :, None]).sum(axis=1) / weights.sum(axis=1)[:, None]
        if start % (16384 * 10) == 0:
            print(f"Placed {stop:,}/{len(features):,} points", flush=True)
    result[ids] = positions
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--level", choices=("scene", "actions", "subtasks"), default="scene")
    args = parser.parse_args()
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not args.cache.exists():
        reduce_sample(args.cache, args.level)
    with np.load(args.cache) as cache:
        if "level" in cache and str(cache["level"]) != args.level:
            raise ValueError("Wrong label level in cached vectors")
        features = cache["features"]
        np.savez(args.out, names=cache["names"], groups=cache["groups"], id=cache["unique"][cache["inverse"]],
                 pca=features[cache["inverse"], :2],
                 umap=landmarks(features, cache["anchorIndices"])[cache["inverse"]])


if __name__ == "__main__":
    main()
