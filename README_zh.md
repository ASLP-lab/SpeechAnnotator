<div align="center">

# SpeechAnnotator：A Context-Aware Multi-Agent Framework and Benchmark for Multidimensional Speech Annotation

[![ZH](https://img.shields.io/badge/ZH-blue?style=for-the-badge)](README_zh.md)
[![EN](https://img.shields.io/badge/EN-grey?style=for-the-badge)](README.md)

Qirui Zhan, Shuiyuan Wang, Jingbin Hu, Haoyu Zhang, Xiaming Ren, Jinrui Liang, Chaoren Yu,<br>
Bengu Wu, Yunxiang Chen, Houdun Liu, Su Feng, Liumeng Xue, Lei Xie

[![Paper: arXiv](https://img.shields.io/badge/Paper-arXiv%3A2609.09947-b31b1b)](https://arxiv.org/abs/2609.09947)
[![Demo](https://img.shields.io/badge/Project-Demo-5b6ee1)](https://zhanqirui.github.io/SpeechAnnotator-demo-page/)
[![License: Apache 2.0](https://img.shields.io/badge/Code%20License-Apache%202.0-blue.svg)](LICENSE)
[![Models: Hugging Face](https://img.shields.io/badge/Models-Hugging%20Face-yellow)](#-预训练模型)

[概览](#-系统概览) · [SA-Bench](#-sa-bench) · [SA-Eval](#-sa-eval) · [实验结果](#-实验结果) · [快速开始](#-快速开始) · [模型](#-预训练模型) · [引用](#引用)

</div>

## 💡 系统概览

本仓库是论文 [**SpeechAnnotator: A Context-Aware Multi-Agent Framework and Benchmark for Multidimensional Speech Annotation**](https://arxiv.org/abs/2609.09947) 的官方代码仓库。

SpeechAnnotator 基于开源模型和工具构建，支持本地部署，面向长音频的多维语音标注。它生成带说话人信息的转写，以及涵盖说话人特征、韵律、音质、情感、副语言线索、声学场景和上下文的多维描述，为构建精细标注的语音数据集提供支持。

框架以三个专业智能体为核心，通过共享的片段级状态协作：

| 智能体 | 职责 |
|---|---|
| **规划智能体（Planning Agent）** | 将局部证据、同一说话人的历史片段、相邻话轮及录音全局上下文转化为字段级标注契约，明确可采用的证据和标注约束。 |
| **标注智能体（Labeling Agent）** | 结合原始片段音频、转写、选定的先验和字段契约，预测可直接观察的属性。 |
| **复审智能体（Review Agent）** | 检查证据支持和跨片段一致性，在限定的修订预算内，对缺乏依据或存在冲突的字段发起定向重新标注。 |

辅助模块负责构建时间线和声学先验。音频、转写、证据、契约、预测和复审记录通过共享片段标识关联。复审完成后，输出处理模块统一标注格式，生成音频描述和上下文推断。

<p align="center">
  <img src="assets/paper-architecture.png" alt="SpeechAnnotator 论文原始图 1：输入预处理、先验证据提取、规划、标注、复审与输出。" width="100%">
</p>

*论文图 1：SpeechAnnotator 框架概览，直接使用未经修改的原图。* 发布流程使用 FullSubNet、MOSS 和 Omni 转写修订；DataSpeech 使用增强音频，Emotion2vec 和 SED 使用原始音频片段。

### ✨ 功能特点

- **上下文感知的多智能体标注：** 通过规划、多模态标注和一致性复审，为不同字段分配相关证据。
- **有界的字段级修订：** 对受影响的属性进行修订，保留已有时间线和已通过复审的标签。
- **多维语音描述：** 涵盖六组共 15 项评估属性，同时输出转写、说话人信息和时间戳。
- **本地部署与批量处理：** 在本地运行开源模型，跨录音复用模型，并利用保存的中间产物恢复分阶段处理。
- **SA-Bench：** 采用统一标注体系，包含九种来源形式、共 8.87 小时的人工标注音频。
- **SA-Eval：** 分别评估时间线恢复、封闭集属性匹配和开放式语义描述。

## 🧩 SA-Bench

**SpeechAnnotator-Bench（SA-Bench）** 面向带说话人信息的时间线恢复和片段级多维属性标注，包含 **8.87 小时以中文为主的音频**。九种来源形式覆盖不同的话轮模式、说话风格、背景条件和语篇结构：

直播解说 · 知识讲座 · 动画 · 新闻播报 · 影视与评论 · 对话与销售 · 个人独白 · 有声书朗读 · 政治辩论

五名经过培训的标注员标注片段边界、说话人标识、转写和属性；两名质检员审核标注，并将不一致的记录退回修订。每个参考片段包含结构字段和 **15 项评估属性**，分为六组：

| 标注分组 | 评估属性 |
|---|---|
| 语义理解 | 音频描述、上下文推断 |
| 说话人特征 | 感知性别、感知年龄、口音 |
| 韵律与表达方式 | 音高、语速、节奏、语气 |
| 音质与发音 | 音色质感、发音 |
| 情感与副语言线索 | 情感、副语言线索 |
| 声学场景 | 环境、背景声音 |

<p align="center">
  <img src="assets/paper-annotation-schema.png" alt="SpeechAnnotator 标注体系：六组证据导向的属性分组及 15 项评估属性示例。" width="100%">
</p>

*论文图 3：多维标注体系，直接使用未经修改的原图。* 片段边界、说话人标识和转写属于结构字段，与上述属性分开评估。

**数据集发布：** SA-Bench 音频和参考标注计划公开，当前源码压缩包尚未包含这些数据。

## 📊 SA-Eval

**SpeechAnnotator-Eval（SA-Eval）** 将评估分为三个互补部分：

| 组成部分 | 评估对象 | 指标 |
|---|---|---|
| **Timeline-Eval** | 转写、说话人归属和时间对齐 | 字符级 CER、cpCER 和 tcpCER，越低越好。 |
| **Closed-Eval** | 感知性别和感知年龄 | 按字段规范化后进行精确匹配。 |
| **Open-Eval** | 其余 13 项自然语言属性 | 基于冻结的 Qwen3.6-27B 表征计算语义相似度。 |

Open-Eval 提取最后一层隐藏状态，根据注意力掩码进行均值池化和 L2 归一化，对规范化后的预测与参考计算 `max(0, cosine(prediction, reference))`。模型用于提取表征，不进行生成式评分。

论文使用**参考片段边界、说话人标识和转写**评估属性，将标注质量与时间线误差分开。缺失、失败或无法解析的预测记为零分，仍保留在分母中；规范化后的无事件、无背景声等空事件标签参与评分。属性宏平均为 15 个字段均值的等权平均。时间线指标与属性分数分别报告。

运行命令与当前实现的评分行为见[运行评估工具](#6-运行评估工具)。

## 🏆 实验结果

以下结果来自[论文表 1–3](https://arxiv.org/abs/2609.09947)。所有数值均为百分比，报告在独立测试集 SA-Bench 上运行**五次的均值 ± 标准差**，未进行训练或适配。这些数值对应论文实验；当前源码版本的验证状态见[发布进度](#-发布进度)。

### 说话人感知的时间线恢复

| 系统 | CER ↓ | cpCER ↓ | tcpCER ↓ |
|---|---|---|---|
| Gemini 2.5 Pro | 20.51 ± 0.71 | 37.80 ± 1.05 | 69.59 ± 2.31 |
| Gemini 3.1 Pro Preview | 23.06 ± 0.82 | 42.58 ± 1.22 | 67.18 ± 2.08 |
| Qwen3.5-Omni-plus | 14.17 ± 0.46 | **26.31 ± 0.73** | 56.25 ± 1.84 |
| Seed2.0 Lite | 13.90 ± 0.58 | 33.62 ± 0.96 | 53.61 ± 1.67 |
| MOSS-Transcribe-Diarize | 12.84 ± 0.18 | 28.70 ± 0.31 | 34.08 ± 0.42 |
| **SpeechAnnotator** | **12.42 ± 0.18** | 28.16 ± 0.18 | **33.69 ± 0.12** |

SpeechAnnotator 取得最低的 CER 和 tcpCER。该时间线结果使用 MOSS 预测的边界和说话人标签，并由 Qwen3-Omni 修订转写。

### 多维属性标注

在固定时间线和参考转写条件下，SpeechAnnotator 的综合分数位列**第二**，在 15 项属性中的**七项排名第一**：音高、语速、节奏、语气、音色质感、发音和副语言线索。

| 系统 | 属性宏平均 ↑ |
|---|---|
| Gemini 2.5 Pro | **81.73 ± 1.18** |
| **SpeechAnnotator** | 81.27 ± 0.34 |
| Seed2.0 Lite | 79.40 ± 1.11 |
| Gemini 3.1 Pro Preview | 78.25 ± 1.29 |
| Qwen3.5-Omni-plus | 72.69 ± 1.58 |

<details>
<summary>表 2：各属性结果</summary>

数值越高越好。粗体表示该属性的最佳均值。

| 属性 | SpeechAnnotator | Gemini 2.5 Pro | Gemini 3.1 Pro Preview | Qwen3.5-Omni-plus | Seed2.0 Lite |
|---|---|---|---|---|---|
| 音频描述 | 87.06 ± 0.18 | **92.80 ± 0.72** | 90.30 ± 0.83 | 89.80 ± 0.91 | 85.20 ± 0.78 |
| 上下文推断 | 73.60 ± 0.31 | **86.40 ± 1.18** | 81.70 ± 1.07 | 78.00 ± 1.26 | 83.10 ± 0.94 |
| 感知性别 | 93.43 ± 0.28 | 90.20 ± 1.03 | 91.20 ± 1.09 | **95.10 ± 0.80** | 85.40 ± 1.42 |
| 感知年龄 | 75.57 ± 0.48 | 86.10 ± 1.64 | 77.20 ± 1.71 | 65.70 ± 2.04 | **92.20 ± 1.18** |
| 口音 | 95.27 ± 0.22 | **96.90 ± 0.64** | 88.90 ± 1.36 | 93.90 ± 0.95 | 95.70 ± 0.71 |
| 音高 | **86.87 ± 0.20** | 85.70 ± 0.82 | 76.60 ± 1.35 | 68.90 ± 1.58 | 75.90 ± 1.16 |
| 语速 | **92.30 ± 0.17** | 62.10 ± 1.72 | 70.70 ± 1.45 | 50.20 ± 2.08 | 66.30 ± 1.63 |
| 节奏 | **85.49 ± 0.24** | 76.80 ± 1.13 | 76.50 ± 1.26 | 63.10 ± 1.84 | 77.40 ± 1.05 |
| 语气 | **82.34 ± 0.26** | 80.70 ± 1.04 | 77.30 ± 1.28 | 69.00 ± 1.66 | 76.60 ± 1.21 |
| 音色质感 | **85.08 ± 0.21** | 71.80 ± 1.22 | 75.70 ± 1.09 | 62.10 ± 1.73 | 73.90 ± 1.14 |
| 发音 | **87.89 ± 0.19** | 77.90 ± 1.18 | 77.50 ± 1.22 | 62.20 ± 1.81 | 80.40 ± 0.96 |
| 情感 | 62.85 ± 0.49 | **73.90 ± 1.46** | 63.00 ± 1.37 | 66.00 ± 1.51 | 64.60 ± 1.30 |
| 副语言线索 | **89.19 ± 0.25** | 89.10 ± 0.91 | 83.00 ± 1.22 | 81.00 ± 1.34 | 87.70 ± 0.98 |
| 环境 | 55.04 ± 0.68 | 72.90 ± 1.54 | **74.00 ± 1.33** | 71.20 ± 1.71 | 73.30 ± 1.25 |
| 背景声音 | 67.07 ± 0.71 | **82.60 ± 1.37** | 70.10 ± 1.59 | 74.10 ± 1.66 | 73.30 ± 1.28 |

</details>

### 消融实验

| 配置 | 属性宏平均 ↑ |
|---|---|
| **完整 SpeechAnnotator** | **81.27 ± 0.34** |
| 去掉复审循环 | 80.42 ± 0.39 |
| 去掉上下文 | 79.79 ± 0.48 |
| 去掉先验 | 80.07 ± 0.42 |

复审循环、上下文证据和异构先验均能提高整体属性分数。

## 🚀 快速开始

克隆仓库，或解压 `audio-annotation-pipeline-source.tar.gz` 并进入其顶层目录。以下安装与推理命令均在仓库根目录运行。

```bash
git clone https://github.com/ASLP-lab/SpeechAnnotator.git
cd SpeechAnnotator
```

### 1. 环境配置

准备 Linux x86_64、NVIDIA 驱动、Conda、完整的 CUDA 工具包、C++ 编译工具、FFmpeg 和 libsndfile。编译 CUDA 内核时，将 `CUDA_HOME` 指向所用工具包。

参考配置使用 **8 张 NVIDIA RTX PRO 5000，每张显存 72 GB**。这是原开发环境的硬件配置，尚未测定最低硬件要求。GPU 数量、张量并行和显存利用率需要配合设置。

流水线使用独立环境，以兼容不同模型的运行依赖：

| 环境 | Python | 用途 | 依赖 |
|---|---|---|---|
| `data` | 3.10 | 切片、特征、评估与文本客户端 | [data.txt](requirements/data.txt) |
| `frontend` | 3.12 | FullSubNet 增强与 MOSS 转写 | [frontend.txt](requirements/frontend.txt) |
| `emotion` | 3.10 | Emotion2vec 情感先验 | [emotion.txt](requirements/emotion.txt) |
| `sed` | 3.12 | BEATs 声音事件先验 | [sed.txt](requirements/sed.txt) |
| `omni` | 3.12 | Qwen3-Omni 与 Qwen3.6 服务 | [omni.txt](requirements/omni.txt) |

```bash
bash scripts/create_envs.sh
cp configs/local.env.example configs/local.env
```

编辑 `configs/local.env`，设置环境路径、GPU 和模型位置。默认环境目录为 `.venvs/`，模型权重目录为 `models/`。

> **安装状态：** 安装配方来自开发环境记录。当前发布版尚待完成空白机器安装和完整 GPU 流程验证。

### 2. 下载预训练模型

```bash
.venvs/data/bin/python -m pip install -r requirements/download.txt

# 查看官方仓库、固定版本和本地下载位置。
python3 scripts/download_models.py --list

# 将所需权重下载到 ./models。
.venvs/data/bin/python scripts/download_models.py --model-root ./models
```

下载器会保留分片索引对应的权重文件，以及分词器、预处理配置和对话模板。模型来源与固定版本见[预训练模型](#-预训练模型)。

### 3. 安装 DataSpeech 资源

[下载 DataSpeech 资源包](https://github.com/ASLP-lab/SpeechAnnotator/releases/download/v0.1.0/dataspeech-resources.tar.gz)，此资源包可供当前论文版本复用。

源码包配套提供独立附件 **`dataspeech-resources.tar.gz`**，大小约 **401 MiB**。获取源码时一并下载该资源包，并执行：

```bash
python3 scripts/install_resources.py /path/to/dataspeech-resources.tar.gz
```

安装器校验文件大小和 SHA-256 后，将资源恢复到 `resources/dataspeech/`。资源包含音素前端模型、词典、NLTK 数据，以及基于音素估计语速所需的原生文本归一化模块。该原生模块要求 **Linux x86_64 和 Python 3.10**。

如需使用自定义路径，请在 `configs/local.env` 中设置 `MODEL_ROOT` 和 `DATASPEECH_RESOURCE_DIR`。

### 4. 准备音频清单

创建 JSON 数组，每条记录对应一段录音：

```json
[
  {"new_audio_path": "/path/to/recording_001.wav"},
  {"new_audio_path": "/path/to/recording_002.wav"}
]
```

支持 WAV、MP3、M4A 等 FFmpeg 可解码格式。压缩音频先解码为保留原采样率的 PCM WAV，原始文件不会被覆盖。相对音频路径以清单文件所在目录为基准解析。每段录音的文件名主体必须唯一，因为它将用作输出目录名。

### 5. 运行推理

对原始音频进行推理时，在 `configs/local.env` 中保持 `EVAL_MODE=0`。

```bash
# 校验音频清单并查看各阶段命令，不加载模型。
bash bin/run_manifest.sh --manifest /path/to/manifest.json \
  --output-root outputs/my_run --dry-run

# 检查所需环境、模型文件和资源。
bash bin/run_manifest.sh --manifest /path/to/manifest.json \
  --output-root outputs/my_run --check

# 运行论文流程的全部阶段。
bash bin/run_manifest.sh 1 12 --manifest /path/to/manifest.json \
  --output-root outputs/my_run
```

每段录音生成 `outputs/my_run/<recording_stem>/final_postprocessed.json`。完整运行结束时会自动校验输出，也可单独执行：

```bash
python3 scripts/validate_outputs.py --manifest /path/to/manifest.json \
  --output-root outputs/my_run
```

运行器会管理本地 Qwen3.6 服务。如端口已被占用，请在配置中修改 `QWEN36_SERVER_PORT`。

### 6. 运行评估工具

如需基于人工说话人边界评估后续标注，请准备含 `audio_segments` 数组的参考 JSON。参考时间戳使用**以秒为单位的小数字符串**：

```json
{
  "audio_segments": [
    {
      "speaker_id": "spk_00",
      "start_time": "0.480",
      "end_time": "3.360",
      "text": "欢迎收听今天的节目。",
      "gender": "女声",
      "age": "青年"
    }
  ]
}
```

补充其他需要评估的目标标签。参考文件和音频按完全一致的文件名主体配对：

```bash
python3 eval/Bench/build_annotated_manifest.py \
  --json-root /path/to/annotations --wav-dir /path/to/wavs \
  --output /path/to/eval_manifest.json
```

在 **`configs/local.env` 中设置 `EVAL_MODE=1`**，然后执行：

```bash
bash bin/run_manifest.sh 1 12 --manifest /path/to/eval_manifest.json \
  --output-root outputs/eval_run

bash bin/evaluate.sh --model-output-dir outputs/eval_run \
  --gt-dir /path/to/eval_manifest.json --output-dir outputs/metrics
```

该模式保留参考边界、说话人和人工转写，跳过 MOSS 和转写修订，同时保留增强与三个先验模块。处理原始音频前，请恢复 `EVAL_MODE=0`。

当前属性评分工具使用以下方法：

| 评估字段 | 方法 |
|---|---|
| `gender`、`age` | 规范化后精确匹配 |
| `caption`、`contextual_inference`、`environment`、`accent`、`tone`、`emotion`、`pitch`、`speed`、`rhythm`、`texture`、`pronunciation`、`background_sound`、`paralinguistic` | Qwen3.6 最后一层隐藏状态均值池化与余弦相似度，保留精确匹配快捷路径 |

评估器生成 `evaluation_report.json`。缺失、失败及无法解析的预测计零分，所有参考片段保留在分母中；总分为 15 个字段均值的等权平均。无事件标签规范化后参与评分。

参考片段应完整包含所有待评估字段。评估按参考文件遍历，即使整段录音缺少预测文件也会计零分。

时间线指标独立运行，按字符计算 CER、cpCER、tcpCER。使用 meeteval 0.4.3，并在片段内插值字符时间；默认 collar 为 0.25 秒，可通过参数调整。

```bash
.venvs/data/bin/python eval/timeline_eval.py \
  --manifest /path/to/eval_manifest.json \
  --prediction-root outputs/my_run \
  --output outputs/metrics/timeline.json
```

## 🤗 预训练模型

| 组件 | 官方权重 | models/ 下的本地路径 |
|---|---|---|
| 语音增强 | [FullSubNet, original 58-epoch checkpoint](https://github.com/Audio-WestlakeU/FullSubNet/releases/tag/v0.2) | `FullSubNet/fullsubnet_best_model_58epochs.tar` |
| 说话人分段与转写 | [OpenMOSS-Team/MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) | `MOSS-Transcribe-Diarize/` |
| 情感先验 | [emotion2vec/emotion2vec_plus_large](https://huggingface.co/emotion2vec/emotion2vec_plus_large) | `emotion2vec_plus_large/` |
| 声音事件先验 | [PretrainedSED BEATs strong](https://github.com/fschmid56/PretrainedSED/releases/tag/v0.0.1) | `PretrainedSED/BEATs_strong_1.pt` |
| 转写修订与音频标注 | [Qwen/Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) | `Qwen3-Omni-30B-A3B-Instruct/` |
| 规划、复审、后处理与嵌入评估 | [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) | `Qwen3.6-27B/` |

模型版本及参考哈希见 [configs/models.json](configs/models.json)。FullSubNet 和 BEATs 从官方 GitHub Release 获取，其余模型使用官方 Hugging Face 仓库。

```bash
.venvs/data/bin/python scripts/download_models.py --only MOSS-Transcribe-Diarize
.venvs/data/bin/python scripts/download_models.py --check-remote
python3 scripts/download_models.py --verify-only --model-root ./models
```

## 📝 标注输出

最终输出为 JSON 数组，每个片段包含 **22 个字段**：

| 类别 | 字段 |
|---|---|
| 说话人 | `speaker_id`、`speaker_name` |
| 转写 | `text`、`text_and_paralanguage` |
| 时间 | `start_time`、`end_time` |
| 语言与声学场景 | `language`、`background_sound`、`environment` |
| 声音属性 | `gender`、`age`、`pitch`、`speed` |
| 发声表现 | `emotion`、`accent`、`tone`、`rhythm`、`texture`、`pronunciation` |
| 事件与描述 | `paralinguistic`、`contextual_inference`、`caption` |

<details>
<summary>输出格式示例</summary>

以下示例用于说明数据结构，并非模型实测预测。当前提示词中的描述性输出主要为中文。

```json
[
  {
    "speaker_id": "spk_0",
    "speaker_name": "说话人1_青年",
    "text": "欢迎收听今天的节目。",
    "text_and_paralanguage": "欢迎收听今天的节目。",
    "start_time": 480,
    "end_time": 3360,
    "language": "中文",
    "background_sound": "无",
    "environment": "背景安静，混响较弱",
    "gender": "女声",
    "age": "青年",
    "pitch": "音高适中",
    "speed": "语速适中",
    "emotion": "平静",
    "accent": "普通话",
    "tone": "温和",
    "rhythm": "节奏平稳，句末停顿清晰",
    "texture": "音质清亮",
    "pronunciation": "吐字清晰",
    "paralinguistic": "无",
    "contextual_inference": "人声近距离拾音，背景安静，句末自然收音。",
    "caption": "青年女声，音高和语速适中，音质清亮。普通话发音清晰，语气温和，节奏平稳。"
  }
]
```

</details>

**时间戳单位：** `final.json` 和 `final_postprocessed.json` 使用整数毫秒，`segments.jsonl` 使用秒。`gender` 和 `age` 是模型根据声音估计的属性。`speaker_name` 是生成的标签，不能据此确定真实身份。

## 🗂️ 仓库结构

```text
SpeechAnnotator/
├── bin/                    # 流水线和评估启动脚本
├── configs/                # 本地配置、固定模型版本和资源哈希
├── tools/                  # 推理适配、提示词、编排和后处理
├── eval/                   # 评估清单准备与评估工具
├── requirements/           # 运行环境依赖
├── scripts/                # 安装、下载、资源恢复、验证和打包
├── tests/                  # CPU 可移植性和模型文件检查
├── THIRD_PARTY_NOTICES.md
└── LICENSE
```

`.venvs/`、`models/`、`resources/` 和 `outputs/` 等运行时目录不包含在源码发行包中。

## 📋 发布进度

- [x] 整理推理源码和属性评估工具。
- [x] 提供官方 Hugging Face 链接和固定模型版本。
- [x] 提供 DataSpeech 资源安装器和文件哈希。
- [x] 完成 CPU 检查，包括原始 FullSubNet、MOSS 权重的小样本推理及 MP3/M4A 解码。
- [ ] 在空白机器上验证完整安装。
- [ ] 验证发布配置下的完整 GPU 流水线。
- [x] 接回论文前端、转写修订和三类先验。
- [x] 固定时间线保留人工文本，缺失预测计零分，并按字段宏平均。
- [ ] 发布 SA-Bench。

本地检查命令：

```bash
python3 scripts/check_release.py
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
```

各阶段可以复用已有产物。修改提示词、分段或模型版本后，请使用**新的输出目录**。上述检查验证文件完整性和结构行为，不用于证明标注准确率。

## 引用

如果在研究中使用 SpeechAnnotator、SA-Bench 或 SA-Eval，请引用我们的论文：

```bibtex
@misc{zhan2026speechannotator,
  title={SpeechAnnotator: A Context-Aware Multi-Agent Framework and Benchmark for Multidimensional Speech Annotation},
  author={Qirui Zhan and Shuiyuan Wang and Jingbin Hu and Haoyu Zhang and Xiaming Ren and Jinrui Liang and Chaoren Yu and Bengu Wu and Yunxiang Chen and Houdun Liu and Su Feng and Liumeng Xue and Lei Xie},
  year={2026},
  eprint={2609.09947},
  archivePrefix={arXiv},
  primaryClass={eess.AS},
  url={https://arxiv.org/abs/2609.09947}
}
```

## 致谢

本项目基于 [FullSubNet, original 58-epoch checkpoint](https://github.com/Audio-WestlakeU/FullSubNet/releases/tag/v0.2), [OpenMOSS-Team/MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize), [emotion2vec/emotion2vec_plus_large](https://huggingface.co/emotion2vec/emotion2vec_plus_large), [PretrainedSED BEATs strong](https://github.com/fschmid56/PretrainedSED/releases/tag/v0.0.1), [Qwen/Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct), [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) 和 DataSpeech。保留的第三方推理源码遵循各自的许可证与原始署名。

## 许可证

本项目贡献的流水线代码采用 [Apache-2.0](LICENSE) 许可证。保留的第三方代码、预训练权重和资源文件遵循各自的条款，详情见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
