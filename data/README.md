# 数据目录

本目录默认只包含这份说明，不包含原始视频、帧图像、标注或参考字幕。

默认配置从 `data/episodes` 读取剧集：

```text
data/episodes/<episode>/
├── frames/
│   └── *.jpg
└── project.json
```

请只放入自己有权使用的数据。详细格式见 [docs/dataset.md](../docs/dataset.md)。

`.gitignore` 会忽略本目录中除 `README.md` 以外的内容。
