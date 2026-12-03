"""Serve point maps and local, on-demand label and clip lookups."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.parse import parse_qs, urlsplit

import duckdb

from datasets_config import MANIFEST, load_sources
from video_lookup import scene_video_source, video_source

ROOT = Path(__file__).resolve().parent
FULL = ROOT / "full"
SCENES = FULL / "scene/scenes.duckdb"


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, sources, **kwargs):
        self.sources = sources
        super().__init__(*args, directory=str(ROOT / "web"), **kwargs)

    def send_json(self, body, status=200):
        payload = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        route = urlsplit(self.path)
        if not route.path.startswith("/api/"):
            return super().do_GET()
        if route.path not in ("/api/scene-label", "/api/annotation-label", "/api/clip"):
            return self.send_json({"error": "接口不存在"}, 404)
        try:
            query = parse_qs(route.query)
            name, level = query["dataset"][0], query["level"][0]
            label_id = int(query["id"][0])
            if name not in self.sources or level not in ("scene", "actions", "subtasks") or label_id < 0:
                raise ValueError("参数无效")
            clip = route.path == "/api/clip"
            if level == "scene":
                if not SCENES.is_file():
                    raise FileNotFoundError("尚未构建 Scene 索引")
                with duckdb.connect(str(SCENES), read_only=True) as db:
                    db.execute("SET threads=4")
                    row = db.execute("""
                        SELECT l.label, c.occurrences FROM labels l JOIN scene_counts c USING(label)
                        WHERE l.id=? AND c.dataset=? AND hash(l.id, c.dataset, 42) % 10=0
                    """, [label_id, name]).fetchone()
                    if clip and row:
                        source = scene_video_source(db, self.sources[name], name, label_id)
            else:
                index = FULL / "drilldown" / f"{name}.parquet"
                if not index.is_file():
                    raise FileNotFoundError("尚未构建标注索引")
                with duckdb.connect() as db:
                    db.execute("SET threads=4")
                    row = db.execute("""
                        SELECT valid_label, valid FROM read_parquet(?)
                        WHERE id=? AND level=? AND valid>0 AND hash(id::BIGINT, ?, ?, 42) % 10=0
                    """, [str(index), label_id, level, name, level]).fetchone()
                    if clip and row:
                        source = video_source(db, self.sources[name], index, level, label_id)
            if not row:
                raise FileNotFoundError("找不到该标注样例")
            if clip:
                return self.send_clip(*source)
            return self.send_json({"label": row[0], "occurrences": row[1]})
        except (KeyError, ValueError):
            return self.send_json({"error": "请求参数无效"}, 400)
        except FileNotFoundError as error:
            return self.send_json({"error": str(error)}, 404)
        except (OSError, duckdb.Error, subprocess.SubprocessError) as error:
            self.log_error("%s", error)
            return self.send_json({"error": "读取描述或生成片段失败"}, 500)

    def send_clip(self, path, start, duration):
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise FileNotFoundError("视频播放需要 ffmpeg")
        with tempfile.TemporaryFile() as output:
            subprocess.run(
                [ffmpeg, "-nostdin", "-v", "error", "-ss", str(start), "-i", str(path),
                 "-t", str(min(10, duration)), "-map", "0:v:0", "-an",
                 "-vf", r"scale=-2:min(240\,ih)", "-c:v", "libx264",
                 "-threads", "2", "-preset", "veryfast", "-crf", "34",
                 "-pix_fmt", "yuv420p", "-movflags", "frag_keyframe+empty_moov",
                 "-f", "mp4", "pipe:1"],
                stdout=output, stderr=subprocess.PIPE, check=True, timeout=180,
            )
            size = output.tell()
            if not size:
                raise FileNotFoundError("视频片段为空")
            output.seek(0)
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            shutil.copyfileobj(output, self.wfile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    sources = load_sources() if MANIFEST.exists() else {}
    with ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, sources=sources)) as server:
        print(f"http://127.0.0.1:{args.port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
