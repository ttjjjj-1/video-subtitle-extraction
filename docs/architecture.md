# 系统架构

## 1. 目标

系统将逐帧图像转换为字幕文本，并在普通字幕结果之上构建句子、段落和主题块三层知识库结构。设计重点是保持主链可评估，同时让后处理不干扰检测和 OCR 的稳定输出。

## 2. 模块划分

| 模块 | 主要职责 |
| --- | --- |
| `src/core` | 配置加载、路径解析、设备选择 |
| `src/data` | 扫描节目帧目录、读取时间戳 |
| `src/detection` | YOLO 推理、字幕区域几何过滤、动态字幕带 |
| `src/grouping` | 跨帧分组、相似度判定、可选 Siamese 二次判别 |
| `src/ocr` | RapidOCR/PaddleOCR 后端封装、裁剪与结果融合 |
| `src/pipeline` | 串联检测、分组、OCR、后处理和输出 |
| `src/kb` | 句子级归一化、段落聚合、主题块聚合 |
| `src/segment_merge` | 字幕段候选构建、排序与分类实验模块 |
| `src/schemas` | 核心数据结构定义 |
| `scripts` | 运行、数据构建、训练、评估和人工复核工具 |

## 3. 主数据流

```text
帧目录
  -> build_episode_index()
  -> YoloDetector
  -> GeometryFilter / DynamicCenterBand
  -> SemanticGrouper
  -> [可选] GroupingSiameseJudge
  -> OcrEngine
  -> 字幕段后处理
  -> subtitles.json / subtitles_clean.json
  -> KB 分层输出
```

### 3.1 输入索引

`build_episode_index()` 优先读取 `<episode>/frames/*.jpg`，如果不存在则读取剧集根目录下的 JPG。时间戳优先取自 `project.json` 的 `frames[].path` 与 `frames[].timestamp`；缺失时按帧号除以 `default_fps` 估算。

### 3.2 检测与几何过滤

`YoloDetector` 加载 Ultralytics YOLO 权重并按批次推理。`GeometryFilter` 根据面积、宽高比和中心位置筛选字幕候选，动态字幕带根据近期高置信检测调整后续帧的有效区域。

### 3.3 跨帧分组

`SemanticGrouper` 综合时间间隔、IoU、位置和尺寸变化、感知哈希距离，将相邻帧中的同一字幕合并为组。短组会尝试与邻近组合并。

`grouping_siamese` 是可选二次判别层，对高疑似误拆的组进行成对判断。默认配置将其关闭。相关训练和离线评分逻辑位于 `src/grouping/siamese_*.py`。

### 3.4 OCR

`OcrEngine` 支持：

- `rapidocr`：默认后端；
- `paddleocr`：可选后端；
- `auto`：按可用性选择。

环境缺少某一后端时，初始化会被捕获并降级，不会在模块导入阶段直接中断。OCR 结果可以按组裁剪、融合，并统计缓存和合并情况。

### 3.5 字幕后处理

主流程同时生成两类字幕：

- `subtitles.json`：保留更多短段和重复段，用于评估；
- `subtitles_clean.json`：执行边界段抑制、邻接文本合并和可选的语义清洗，用于展示。

两者共享基础时间戳、帧来源、置信度和文本字段，但段数和清洗强度不同。

### 3.6 知识库分层

知识库层建立在清洗后的字幕之上：

1. `subtitles_kb.json`：句子级条目，包含归一化文本、合并键、来源段、时间范围和置信度；
2. `kb_passages.json`：在相邻时间窗内按主题重叠聚合段落；
3. `kb_topic_blocks.json`：在段落之上执行更大粒度的主题块聚合。

默认主题后端 `embedding_light` 使用字符 unigram/bigram 统计和余弦相似度，不依赖神经句向量模型。该实现是可离线运行的可复现基线。

## 4. 配置与路径

`configs/mvp.yaml` 是默认入口。配置中的相对路径以 `project_root` 为基准解析：

- `dataset_root`：剧集根目录，默认 `data/episodes`；
- `model_path`：YOLO 权重，默认 `models/last.pt`；
- `output_root`：结果目录，默认 `outputs`。

主程序参数可以覆盖设备、OCR 后端和帧范围。`--reuse-groups` 和 `--reuse-ocr` 用于分阶段调试，但要求对应的中间文件已经存在。

## 5. 输出层

| 层级 | 文件 | 说明 |
| --- | --- | --- |
| 中间结果 | `groups.json` | 分组边界、代表框、帧列表 |
| 中间结果 | `groups_review.json` | 分组人工复核记录 |
| 中间结果 | `ocr.json` | OCR 文本、分数、后端状态 |
| 稳定字幕 | `subtitles.json` | 评估用保守结果 |
| 展示字幕 | `subtitles_clean.json` | 清洗后的展示结果 |
| 句子知识库 | `subtitles_kb.json` | 归一化句子级条目 |
| 段落知识库 | `kb_passages.json` | 局部主题聚合 |
| 主题知识库 | `kb_topic_blocks.json` | 更大粒度聚合 |
| 知识库候选 | `kb_merge_candidates.json` | 知识库合并候选 |
| 字幕候选 | `segment_merge_candidates.json` | 字幕段合并候选 |
| 诊断 | `subtitles_diagnostic.json` | 后处理与分组诊断 |
| 性能 | `perf.json` | 各阶段耗时和吞吐 |

## 6. 评估与实验

评估逻辑独立于主流程，`scripts/evaluate_pipeline.py` 读取字幕、OCR、性能文件和可选参考文本，计算重复率、CER/WER、段序列误差等指标。

训练和实验脚本主要覆盖：

- 字幕组对数据构建与分类；
- Siamese 成对分类训练与评分；
- 过拆分候选构造与合并实验；
- 知识库段落和主题块的人工复核；
- 质量门禁和参考字幕审计。

这些脚本依赖仓库外数据和本地实验目录，不能仅凭公开代码独立运行。

## 7. 设计约束

- 主链失败应显式报错，例如缺少剧集目录或必须复用的中间文件；
- 评估口径与展示口径分离；
- 知识库层不改变检测和 OCR 的稳定输出；
- 实验模块通过配置开关隔离，不作为默认依赖；
- 路径尽量相对项目根目录，避免绑定本机环境。
