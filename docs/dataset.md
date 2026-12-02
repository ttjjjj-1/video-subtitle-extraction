# 数据格式

## 1. 是否包含数据

不包含。仓库只提供数据接口和目录约定，不公开原始视频、抽帧图像、人工标注、参考字幕或实验输出。

使用者需要确保自己对输入视频、帧图像和标注拥有相应使用权。

## 2. 剧集目录

默认配置从 `data/episodes` 读取数据，每个子目录代表一个剧集：

```text
data/episodes/
└── <episode>/
    ├── frames/
    │   ├── frame_000001.jpg
    │   ├── frame_000002.jpg
    │   └── ...
    └── project.json
```

`frames/` 中应放置 JPG 图像。帧文件按文件名排序，帧号从文件名中的第一段数字提取。

如果 `<episode>/frames/` 不存在，程序会退回到扫描 `<episode>/*.jpg`。

## 3. 时间戳

`project.json` 是可选文件。程序只读取其中的 `frames` 列表：

```json
{
  "frames": [
    {
      "path": "frames/frame_000001.jpg",
      "timestamp": 0.5
    },
    {
      "path": "frames/frame_000002.jpg",
      "timestamp": 1.0
    }
  ]
}
```

如果没有时间戳，程序使用帧号除以配置中的 `default_fps`。因此当抽帧率与 `default_fps` 不一致时，应提供 `project.json`。

## 4. 参考字幕

评估脚本支持文本文件或 JSON。推荐使用与预测结构对齐的 JSON：

```json
{
  "episode": "<episode>",
  "segments": [
    {
      "segment_id": "seg_0001",
      "start_ts": 1.0,
      "end_ts": 3.0,
      "ref_text": "这里填写人工校对后的参考文本"
    }
  ]
}
```

`ref_text` 为空或只有空白字符的条目会被忽略。评估脚本同时支持 `items[].ref_text` 和单个 `text` 字段，但推荐保持 `segments` 结构。

## 5. 标注文件

原始实验中可能包含 `yolo_bbox/`、`labels/`、`yolo_labels/` 或 LabelImg 工程文件。这些文件用于数据构建和训练分析，默认推理主流程不读取它们。

## 6. 隐私与版权

- 不要将无权公开的视频、帧图像、字幕文本或标注提交到公共仓库。
- 本仓库的 `.gitignore` 已忽略 `data/*`，仅保留 `data/README.md`。
- 如需发布小样例，应使用合成帧、合成字幕或已获授权的素材。
