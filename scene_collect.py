"""Extract scene_overview counts and one real clip location per dataset and text."""

import json
from pathlib import Path

import duckdb

from datasets_config import SPACE, load_sources

ROOT = Path(__file__).resolve().parent
SCENE = ROOT / "full" / "scene"


def source_files(path):
    files = sorted(path.glob("meta/episodes/*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"No episode metadata under {path}")
    return list(map(str, files))


def main():
    SCENE.mkdir(parents=True, exist_ok=True)
    target = SCENE / "scenes.duckdb"
    audit_path = SCENE / "audit.json"
    if target.exists() or audit_path.exists() or (SCENE / "vectors").exists():
        raise FileExistsError("Scene files already exist. Keep their label IDs paired with the vector cache.")
    tmp = target.with_suffix(".tmp.duckdb")
    if tmp.exists():
        raise FileExistsError(f"Inspect unfinished build {tmp} before rerunning")
    audit = []
    with duckdb.connect(str(tmp)) as database:
        database.execute("SET threads=12")
        database.execute("""
            CREATE TABLE scene_counts(
                dataset VARCHAR, label VARCHAR, occurrences BIGINT,
                episode BIGINT, start_s DOUBLE, end_s DOUBLE
            )
        """)
        for name, source in load_sources().items():
            files = source_files(source)
            database.execute("""
                INSERT INTO scene_counts
                WITH labeled AS (
                    SELECT episode_index, seg.start_s, seg.end_s,
                      trim(regexp_replace(seg.scene_overview, ?, ' ', 'g')) AS label
                    FROM read_parquet(?), unnest(annotations.subtasks) AS s(seg)
                )
                SELECT ?, label, count(*),
                       arg_min(episode_index, [episode_index::DOUBLE, start_s]),
                       arg_min(start_s, [episode_index::DOUBLE, start_s]),
                       arg_min(end_s, [episode_index::DOUBLE, start_s])
                FROM labeled
                WHERE label <> '' AND end_s > start_s
                GROUP BY label
            """, [SPACE, files, name])
            count, distinct = database.execute("""
                SELECT coalesce(sum(occurrences),0), count(*) FROM scene_counts WHERE dataset=?
            """, [name]).fetchone()
            audit.append(dict(dataset=name, scenes=count, distinct=distinct))
            print(name, count, distinct, flush=True)
        database.execute("""
            CREATE TABLE labels AS
            SELECT row_number() OVER (ORDER BY label)-1 AS id, label
            FROM (SELECT DISTINCT label FROM scene_counts)
        """)
        unique = database.execute("SELECT count(*) FROM labels").fetchone()[0]
    tmp.replace(target)
    audit_path.write_text(json.dumps(dict(unique=unique, datasets=audit), indent=2) + "\n")
    print(f"Indexed {unique:,} unique scene texts.", flush=True)


if __name__ == "__main__":
    main()
