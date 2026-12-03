"""Package sampled annotation points and per-dataset density contours for the site."""
import argparse
import json
from pathlib import Path

from contourpy import contour_generator
import numpy as np
from scipy.ndimage import gaussian_filter

GRID = 192
MASS = 0.9
DTYPE = np.dtype([("xy", "<u2", (2,)), ("id", "<u4")])


def boundaries(points):
    edges = np.linspace(0, 1, GRID + 1)
    center = (edges[1:] + edges[:-1]) / 2
    cells = np.minimum((points * GRID).astype(int), GRID - 1)
    counts = np.zeros((GRID, GRID), dtype=np.int32)
    np.add.at(counts, (cells[:, 1], cells[:, 0]), 1)
    density = gaussian_filter(counts.astype(float), sigma=1.55, mode="constant")
    point_density = density[cells[:, 1], cells[:, 0]]
    threshold = np.quantile(point_density, 1 - MASS, method="inverted_cdf")
    coverage = float((point_density >= threshold).mean())
    lines = contour_generator(x=center, y=center, z=density).lines(threshold)
    contours = [np.round(line, 5).tolist() for line in lines if len(line) >= 4]
    return contours, coverage


def package(source, root, methods):
    with np.load(source) as archive:
        names = archive["names"].tolist()
        groups, ids = archive["groups"], archive["id"]
        assert len(groups) == len(ids) and 0 < len(names) <= 16
        meta = {"sampleRate": 0.1, "mass": MASS, "total": len(ids), "methods": {}}
        for method in methods:
            coords = archive[method].astype(np.float64)
            assert len(coords) == len(ids) and np.all(np.isfinite(coords))
            width = float((coords.max(axis=0) - coords.min(axis=0)).max())
            mid = (coords.max(axis=0) + coords.min(axis=0)) / 2
            xy = (coords - mid) * .93 / max(width, np.finfo(float).eps) + .5
            datasets = []
            for i, name in enumerate(names):
                mask = groups == i
                points = xy[mask]
                assert len(points) == len(np.unique(ids[mask]))
                lines, coverage = boundaries(points)
                assert coverage >= MASS
                filename = f"{method}-{i}.bin"
                array = np.empty(len(points), dtype=DTYPE)
                array["xy"] = np.rint(points * 65535).astype(np.uint16)
                array["id"] = ids[mask]
                array.tofile(root/filename)
                datasets.append({"name": name, "count": len(points), "file": filename,
                                 "contours": lines, "coverage": coverage})
            meta["methods"][method] = datasets
    (root/"map.json").write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")))
    print(f"Packaged {meta['total']:,} points per projection", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--methods", nargs="+", choices=("pca", "umap"), default=("umap","pca"))
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    package(args.source, args.destination, args.methods)


if __name__ == "__main__":
    main()
