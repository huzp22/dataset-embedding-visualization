"""Join mask-valid Action/Subtask labels and clip references to embedding IDs."""
from pathlib import Path

import duckdb

from datasets_config import load_sources

FULL = Path(__file__).resolve().parent / "full"


def main():
    index = FULL / "drilldown"
    index.mkdir(exist_ok=True)
    with duckdb.connect(str(FULL / "labels.duckdb"), read_only=True) as db:
        db.execute("SET threads=6")
        for name in load_sources():
            destination = index / f"{name}.parquet"
            temporary = destination.with_suffix(".tmp")
            db.execute("""
                COPY (
                    SELECT counts.level, labels.id, count_label AS label, count_label AS valid_label,
                           sum(counts.raw)::BIGINT AS raw, sum(counts.valid)::BIGINT AS valid,
                           first(counts.episode ORDER BY counts.episode, counts.start_s) AS episode,
                           first(counts.start_s ORDER BY counts.episode, counts.start_s) AS start
                    FROM (
                        SELECT *, label AS count_label
                        FROM read_parquet(?) WHERE valid > 0
                    ) counts JOIN labels ON labels.label = counts.count_label
                    GROUP BY counts.level, labels.id, count_label
                    ORDER BY counts.level, labels.id
                ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
            """, [str(FULL / "counts" / name / "*.parquet"), str(temporary)])
            temporary.replace(destination)
            print("Indexed", name, flush=True)


if __name__ == "__main__":
    main()
