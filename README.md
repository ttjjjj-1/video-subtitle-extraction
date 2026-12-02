# 视频字幕提取与知识库分层

本仓库是毕业设计的代码展示版本，实现一条从视频帧到字幕文本和知识库分层结果的离线处理流水线。项目重点不是单一 OCR 调用，而是字幕检测、跨帧分组、文本清洗和多层语义聚合之间的协同。

> 论文正文、原始视频与数据集、训练权重、完整实验输出均不包含在本仓库中。

## 功能概览

- 基于 YOLO 的逐帧字幕区域检测。
- 基于位置、面积、时间和感知哈希的几何过滤与跨帧分组。
- 支持 RapidOCR 默认后端，并保留 PaddleOCR 可选后端接口。
- 长字幕组复查、邻接文本去重和展示层清洗。
- 生成保守输出、展示输出和三层知识库结构。
- 提供数据构建、训练、评估和错误分析的辅助脚本。

## 处理流程

```mermaid
flowchart LR
    A[逐帧图像] --> B[YOLO 字幕检测]
    B --> C[几何过滤与动态字幕带]
    C --> D[跨帧分组]
    D --> E[可选二次判别]
    E --> F[OCR]
    F --> G[字幕后处理]
    G --> H[subtitles.json]
    G --> I[subtitles_clean.json]
    I --> J[句子级知识库]
    J --> K[段落级聚合]
    K --> L[主题块聚合]
```

默认配置 `configs/mvp.yaml` 启用主检测、分组、RapidOCR 和知识库分层，关闭 `grouping_siamese` 与 `oversplit_postmerge`。相关模型和实验脚本保留在仓库中，便于研究复现，但不影响默认链路。

## 目录结构

```text
.
├── src/                     # 核心实现
│   ├── detection/           # YOLO 检测与几何过滤
│   ├── grouping/            # 跨帧分组与 Siamese 实验模块
│   ├── ocr/                 # OCR 后端封装
│   ├── pipeline/            # 主流程编排
│   ├── kb/                  # 句子、段落、主题块分层
│   └── segment_merge/       # 候选构建与排序实验模块
├── scripts/                 # 运行、训练、评估和数据构建脚本
├── configs/mvp.yaml         # 默认配置
├── docs/                    # 架构、数据与复现说明
├── data/                    # 本地数据占位，不包含原始数据
├── models/                  # 本地模型占位，不包含权重
└── examples/                # 脱敏的输入输出结构示例
```

详细模块说明见 [docs/architecture.md](docs/architecture.md)。

## 快速开始

要求 Python 3.10 或更高版本。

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

安装依赖：

```bash
pip install -r requirements.txt
```

如需 GPU 推理，请先按照 PyTorch 官方说明安装与本机 CUDA 匹配的 `torch`，再执行上述依赖安装。

### 准备数据与模型

本仓库不附带原始数据或训练好的权重。默认配置期望以下布局：

```text
data/episodes/<episode>/
├── frames/
│   ├── frame_000001.jpg
│   └── ...
└── project.json             # 可选，提供帧时间戳
```

将 YOLO 检测权重放到：

```text
models/last.pt
```

也可以修改 `configs/mvp.yaml` 中的 `dataset_root`、`model_path` 和 `output_root` 指向本地路径。数据格式见 [docs/dataset.md](docs/dataset.md)。

### 运行

快速运行一个剧集的前 300 帧：

```bash
python scripts/run_pipeline.py --episode <episode_directory_name> --max-frames 300
```

等价的手动入口：

```bash
python -m src.main \
  --config configs/mvp.yaml \
  --episode <episode_directory_name> \
  --start-frame 0 \
  --max-frames 300 \
  --device auto
```

常用参数：

- `--device cpu` 或 `--device cuda:0`：覆盖配置中的设备选择。
- `--reuse-groups`：复用已有 `groups.json`，跳过检测与分组。
- `--reuse-ocr`：复用已有 `ocr.json`，跳过检测、分组与 OCR。
- `--ocr-backend rapidocr|paddleocr|auto`：覆盖 OCR 后端。

完整步骤见 [docs/reproduction.md](docs/reproduction.md)。

## 输出说明

结果写入 `outputs/<episode>/`：

| 文件 | 用途 |
| --- | --- |
| `groups.json` | 检测与跨帧分组结果 |
| `groups_review.json` | 分组人工复核记录 |
| `ocr.json` | 每个字幕组的 OCR 结果 |
| `subtitles.json` | 保守字幕结果，默认用于评估 |
| `subtitles_clean.json` | 展示层清洗结果，默认用于人工查看 |
| `subtitles_kb.json` | 句子级知识库条目 |
| `kb_passages.json` | 段落级聚合结果 |
| `kb_topic_blocks.json` | 主题块级聚合结果 |
| `kb_merge_candidates.json` | 知识库合并候选 |
| `segment_merge_candidates.json` | 字幕段合并候选 |
| `subtitles_diagnostic.json` | 分组与后处理诊断信息 |
| `perf.json` | 阶段耗时与吞吐统计 |

`subtitles.json` 保留更多短段和重复段，便于与参考标注对齐；`subtitles_clean.json` 会执行额外的边界抑制和邻接去重，更适合展示。结构样例见 [examples/](examples/)，样例文本为虚构内容，不代表真实数据集。

## 评估

仓库提供独立评估脚本：

```bash
python scripts/evaluate_pipeline.py \
  --subtitles outputs/<episode>/subtitles.json \
  --subtitles-clean outputs/<episode>/subtitles_clean.json \
  --perf outputs/<episode>/perf.json \
  --ocr outputs/<episode>/ocr.json \
  --reference path/to/reference_subtitles_template.json \
  --output outputs/<episode>/evaluation.json
```

参考文件格式与评估口径见 [docs/dataset.md](docs/dataset.md) 和 [docs/reproduction.md](docs/reproduction.md)。

## 项目边界

- 输入是已经抽好的帧图像，仓库不包含视频解码或抽帧脚本。
- 原始数据、YOLO 权重和实验输出未公开，需要使用者自行准备。
- `grouping_siamese`、`segment_merge` 等模块属于实验性实现，默认主链路不启用。
- 示例性能文件仅说明字段结构，不可作为硬件基准或论文指标复现结果。
- 当前知识库主题聚合使用轻量字符 n-gram 向量，不是神经句向量模型。

## 许可证

本仓库中的代码与文档采用 [MIT License](LICENSE)。

MIT 许可证允许使用、复制、修改、合并、发布、分发和商业使用，但需要保留版权声明与许可证文本。软件按“现状”提供，不附带任何明示或暗示的担保。

该许可证仅覆盖本仓库中有权授权的内容，不适用于未包含在本仓库中的论文、原始数据、标注或模型权重。
