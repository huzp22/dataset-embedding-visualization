# Dataset Embedding Visualization

在同一张二维图里比较多个数据集的 Scene、Action 和 Subtask 分布。每个点对应数据集内的一条去重标注，可缩放、按数据集筛选、切换共享 UMAP 和共享 PCA。启动本地服务后，点击点可查看原文、出现次数和代表性视频片段。

## 投影与轮廓

- 每个层级内，各数据集使用同一套坐标。同一文本只编码一次，在不同数据集共享坐标。默认编码器为 Qwen3-Embedding-0.6B，取末 token 向量并做 L2 归一化。
- 每个数据集按标注 ID 确定性抽取约 10%。Action 和 Subtask 只采用至少覆盖一个有效标注帧的文本。Scene 来自 Subtask 的 `scene_overview`。
- 对各数据集贡献的共享参考点拟合 PCA（最多 32 维）和 UMAP，其余点按向量近邻加权放置。PCA 视图直接显示前两个主成分。
- 对每个数据集单独估计二维密度，用样本点处的密度分位数提取约 90% 核心区轮廓。密度网格只用于计算轮廓，图上的点仍是真实抽样点。轮廓面积受投影和采样影响，可用于比较主要覆盖区，不能直接当作原空间的多样性指标。

## 本地运行

需要 Linux、Python 3.10+，以及带 libx264 的 FFmpeg（用于视频回看）。编码可用 CPU 或 CUDA。使用 CUDA 时按机器环境安装相应的 PyTorch 版本。

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

在仓库根目录创建本地 `datasets.json`，填写 1–16 个已挂载分层标注的 LeRobot v3 数据集。相对路径按仓库根目录解析。

```json
[
  {"dataset": "dataset-a", "source": "/path/to/dataset-a"},
  {"dataset": "dataset-b", "source": "/path/to/dataset-b"}
]
```

每个数据集需要 `meta/info.json` 和 `meta/episodes/*/*.parquet`。Action/Subtask 需有 `annotations.actions`、`annotations.subtasks` 及对应的数据 Parquet，其中 `observation.state.annotation_valid_mask` 是逐帧布尔值。Scene 需有 Subtask 的 `scene_overview`。视频回看需要相机的文件索引与起止时间元数据，以及对应视频文件。

```sh
# Scene
python scene_collect.py
python scene_embed.py --device cpu

# Action 和 Subtask
python full_collect.py
python full_embed.py --device cpu
python build_index.py

# 投影和轮廓
for level in scene actions subtasks; do
  case "$level" in
    scene) folder=scene ;;
    actions) folder=action ;;
    subtasks) folder=subtask ;;
  esac
  python -m point_viewer.project_scene_samples --level "$level" \
    --cache "full/${level}-pca32.npz" --out "full/${level}-points.npz"
  python -m point_viewer.package_scene_samples \
    "full/${level}-points.npz" "web/${folder}-points-data"
done

python serve.py --port 8000
```

打开 [本地可视化](http://127.0.0.1:8000/)。编码脚本的 `--model` 可以指向与默认编码器相同的本地模型目录。构建产物在 `full/` 和 `web/*-points-data/` 下，标注 ID 与向量缓存成对使用。更换数据来源或模型时，请在干净工作目录重新构建。已有轮廓数据时，也可用 `python -m http.server 8000 --directory web` 仅查看图，文本和视频回看由 `serve.py` 提供。

公开仓库包含源码。数据、标注原文、视频、模型权重和 embedding 构建产物由各自的本地环境提供。
