"""Resolve representative clips against their original LeRobot videos."""
import json
from pathlib import Path

from datasets_config import SPACE


def video_source(db, root, index, level, label_id):
    if level not in ("actions", "subtasks"):
        raise ValueError("Invalid annotation level")
    record = db.execute("""
        SELECT valid_label, episode, start FROM read_parquet(?)
        WHERE level=? AND id=? AND valid>0
    """, [str(index), level, label_id]).fetchone()
    if not record:
        raise FileNotFoundError('找不到该描述')
    label, episode, expected_start = record
    cameras, projections = video_columns(db, root)
    pattern = str(root / 'meta/episodes/*/*.parquet')
    result = db.execute(f"""
        SELECT e.episode_index, seg.start_s, seg.end_s, {projections}
        FROM read_parquet(?) e, unnest(e.annotations.{level}) AS u(seg)
        WHERE e.episode_index=? AND abs(seg.start_s-?)<0.000001
          AND trim(regexp_replace(seg.value, ?, ' ', 'g'))=? AND seg.end_s>seg.start_s
        LIMIT 1
    """, [pattern, episode, expected_start, SPACE, label]).fetchone()
    if not result:
        raise FileNotFoundError('没有可播放的匹配片段')
    episode,start,end,*metadata = result
    return video_file(root, cameras, episode, start, end, metadata)


def video_columns(db, root):
    files = sorted((root/'meta/episodes').glob('*/*.parquet'))
    if not files:
        raise FileNotFoundError('这个数据集没有轨迹元数据')
    columns = [row[0] for row in db.execute('DESCRIBE SELECT * FROM read_parquet(?)', [str(files[0])]).fetchall()]
    cameras = [n.removesuffix('/chunk_index') for n in columns
               if n.startswith('videos/') and n.endswith('/chunk_index')]
    cameras.sort(key=lambda key:'camera_reference' not in key)
    if not cameras:
        raise FileNotFoundError('这个数据集没有视频元数据')
    fields = [f'{camera}/{field}' for camera in cameras
              for field in ('chunk_index','file_index','from_timestamp','to_timestamp')]
    quoted = [field.replace('"', '""') for field in fields]
    projections = ','.join(f'e."{field}"' for field in quoted)
    return cameras, projections


def video_file(root, cameras, episode, start, end, metadata):
    template = json.loads((root/'meta/info.json').read_text())['video_path']
    report = root / 'meta/annotation_mount_report.json'
    source = Path(json.loads(report.read_text())['source_dataset_root']) if report.is_file() else root
    for i,camera in enumerate(cameras):
        chunk,file,base,stop = metadata[i*4:i*4+4]
        if None in (chunk,file,base,stop):
            continue
        relative = template.format(video_key=camera.removeprefix('videos/'),chunk_index=chunk,file_index=file)
        duration = min(end-start, stop-base-max(0,start))
        for video_root in dict.fromkeys((root, source)):
            path = video_root/relative
            if path.is_file() and duration>0:
                return path,base+max(0,start),duration
    raise FileNotFoundError(f'Episode {episode} 没有可用的视频文件')


def scene_video_source(db, root, dataset, label_id):
    record = db.execute(
        'SELECT episode,start_s,end_s FROM labels JOIN scene_counts USING(label) WHERE id=? AND dataset=?',
        [label_id, dataset],
    ).fetchone()
    if not record:
        raise FileNotFoundError('找不到该 Scene 描述')
    episode, start, end = record
    cameras, projections = video_columns(db, root)
    metadata = db.execute(
        f'SELECT {projections} FROM read_parquet(?) e WHERE episode_index=? LIMIT 1',
        [str(root / 'meta/episodes/*/*.parquet'), episode],
    ).fetchone()
    if metadata is None:
        raise FileNotFoundError('找不到该 Scene 对应的 episode')
    return video_file(root, cameras, episode, start, end, metadata)
