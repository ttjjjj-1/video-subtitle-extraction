# 复现指南

## 1. 环境要求

- Python 3.10 或更高版本；
- 能运行 PyTorch 和 Ultralytics 的 CPU 或 CUDA 环境；
- 已抽取为 JPG 的剧集帧；
- 一个 Ultralytics YOLO 检测权重。

仓库不包含数据、权重和完整实验输出。

本次隔离验证使用的环境为 Python 3.11.9、torch 2.15.0+cpu、ultralytics 8.4.224、RapidOCR 1.4.4、OpenCV 5.1.0.95、NumPy 2.4.6、PyYAML 6.0.4、tqdm 4.70.1。其他兼容版本可能可用，但这一组版本已经完成过 30 帧端到端验证。

## 2. 创建环境

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.venv\Scripts\Activate.ps1
```

Linux 或 macOS：

```bash
source .venv/bin/activate
```

安装基础依赖：

```bash
pip install -r requirements.txt
```

如果使用 NVIDIA GPU，建议先按照 PyTorch 官方安装说明选择与本机驱动和 CUDA 匹配的 `torch` 版本，再安装其余依赖。

## 3. 准备数据

默认目录如下：

```text
data/episodes/<episode>/
├── frames/
│   └── *.jpg
└── project.json
```

`project.json` 可选；详细格式见 [dataset.md](dataset.md)。

如需复用本地已有的剧集目录，可以修改 `configs/mvp.yaml`：

```yaml
dataset_root: data/episodes
model_path: models/last.pt
output_root: outputs
```

将 `dataset_root` 改为实际剧集根目录，将 `model_path` 改为实际 YOLO 权重路径。

## 4. 准备模型

将检测权重放到：

```text
models/last.pt
```

模型文件未被 `.gitignore` 跟踪。如果没有该文件，YOLO 初始化会失败，这是预期行为，不会静默回退。

## 5. 小规模冒烟运行

先处理少量帧，确认数据、模型和设备正常：

```bash
python scripts/run_pipeline.py \
  --episode <episode> \
  --max-frames 20 \
  --device cpu
```

成功后会生成：

```text
outputs/<episode>/
├── groups.json
├── ocr.json
├── subtitles.json
├── subtitles_clean.json
├── subtitles_kb.json
├── kb_passages.json
├── kb_topic_blocks.json
├── perf.json
└── 其他诊断文件
```

## 6. 完整运行

```bash
python -m src.main \
  --config configs/mvp.yaml \
  --episode <episode> \
  --start-frame 0 \
  --max-frames 300 \
  --device auto
```

`--max-frames` 会截取当前起始位置之后的前 N 帧。需要完整处理时，传入不小于实际帧数的值，或根据代码入口扩展为可选参数。

分阶段调试可以复用中间结果：

```bash
python -m src.main \
  --config configs/mvp.yaml \
  --episode <episode> \
  --reuse-groups
```

此时必须已经存在 `outputs/<episode>/groups.json`。`--reuse-ocr` 同样要求 `ocr.json` 已存在。

## 7. OCR 后端

默认配置使用 RapidOCR：

```yaml
ocr:
  backend: rapidocr
```

临时切换后端：

```bash
python -m src.main \
  --config configs/mvp.yaml \
  --episode <episode> \
  --ocr-backend rapidocr
```

PaddleOCR 属于可选后端，未包含在基础依赖中。使用前需要根据本地 CUDA/CPU 环境安装匹配的 PaddlePaddle 和 PaddleOCR 版本，再通过 `--ocr-backend paddleocr` 或配置切换。若 PaddleOCR 初始化失败，程序会记录警告并尝试 RapidOCR。

## 8. 评估

主流程输出可与人工参考字幕比较：

```bash
python scripts/evaluate_pipeline.py \
  --subtitles outputs/<episode>/subtitles.json \
  --subtitles-clean outputs/<episode>/subtitles_clean.json \
  --perf outputs/<episode>/perf.json \
  --ocr outputs/<episode>/ocr.json \
  --reference path/to/reference_subtitles_template.json \
  --output outputs/<episode>/evaluation.json
```

评估脚本会输出重复统计、字符错误率、词错误率和段序列误差。中文没有空格分词时，空白分词 WER 的解释力有限，应结合 CER 和段序列误差判断。

## 9. 实验脚本

`scripts/` 中保留了数据构建、Siamese 训练、候选排序、人工复核和错误分析脚本。这些脚本通常需要额外的中间文件或实验目录，不能保证仅靠本仓库的数据约定直接运行。使用前应检查对应脚本的 `argparse` 参数和输入路径。

## 10. 已知限制

- 仓库不负责从视频抽帧。
- 权重和数据未随仓库分发。
- `examples/` 中的文本与性能数值仅用于说明结构，不是实验基准。
- 运行时间与设备、帧分辨率、OCR 后端和字幕组数量相关。
