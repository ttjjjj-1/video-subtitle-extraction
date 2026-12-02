# 模型目录

本目录不包含训练好的模型权重。

默认配置期望存在：

```text
models/last.pt
```

该文件应是 Ultralytics YOLO 格式的字幕检测权重。也可以通过 `configs/mvp.yaml` 的 `model_path` 指向其他位置。

仓库中的 Siamese 分类实验使用独立权重，默认配置未启用。启用前需要自行训练或准备对应模型，并设置 `grouping_siamese.model_path`；默认实验配置指向 `models/grouping_pair_model.json`。

`.gitignore` 会忽略本目录中除 `README.md` 以外的内容，以及所有 `*.pt` 文件。
