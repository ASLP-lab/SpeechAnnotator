<div align="center">

# SpeechAnnotator：A Context-Aware Multi-Agent Framework and Benchmark for Multidimensional Speech Annotation

[![ZH](https://img.shields.io/badge/ZH-grey?style=for-the-badge)](README_zh.md)
[![EN](https://img.shields.io/badge/EN-blue?style=for-the-badge)](README.md)

Qirui Zhan, Shuiyuan Wang, Jingbin Hu, Haoyu Zhang, Xiaming Ren, Jinrui Liang, Chaoren Yu,<br>
Bengu Wu, Yunxiang Chen, Houdun Liu, Su Feng, Liumeng Xue, Lei Xie

[![Paper: arXiv](https://img.shields.io/badge/Paper-arXiv%3A2609.09947-b31b1b)](https://arxiv.org/abs/2609.09947)
[![Demo](https://img.shields.io/badge/Project-Demo-5b6ee1)](https://zhanqirui.github.io/SpeechAnnotator-demo-page/)
[![License: Apache 2.0](https://img.shields.io/badge/Code%20License-Apache%202.0-blue.svg)](LICENSE)
[![Models: Hugging Face](https://img.shields.io/badge/Models-Hugging%20Face-yellow)](#-pretrained-models)

[Overview](#-system-overview) · [SA-Bench](#-sa-bench) · [SA-Eval](#-sa-eval) · [Results](#-results) · [Getting Started](#-getting-started) · [Models](#-pretrained-models) · [Citation](#citation)

</div>

## 💡 System Overview

This is the official code repository for [**SpeechAnnotator: A Context-Aware Multi-Agent Framework and Benchmark for Multidimensional Speech Annotation**](https://arxiv.org/abs/2609.09947).

SpeechAnnotator is a locally deployable framework built from open-source models and tools for annotating long-form speech. It produces speaker-aware transcripts and multidimensional descriptions of speaker traits, prosody, voice quality, emotion, paralinguistic cues, acoustic scenes, and context, supporting the construction of richly annotated speech datasets.

The framework centers on three specialist agents that collaborate through shared segment-level state:

| Agent | Role |
|---|---|
| **Planning Agent** | Converts local evidence, speaker history, neighboring turns, and recording-level context into field-specific contracts that specify admissible evidence and annotation constraints. |
| **Labeling Agent** | Uses original segment audio, transcripts, selected priors, and the field contracts to predict directly observable attributes. |
| **Review Agent** | Checks evidence support and cross-segment consistency, then requests targeted relabeling of unsupported or conflicting fields within a bounded revision budget. |

Supporting modules construct the timeline and acoustic priors. Shared segment keys connect audio, transcripts, evidence, contracts, predictions, and review records. After review, output processing normalizes the schema and constructs captions and contextual descriptions.

<p align="center">
  <img src="assets/paper-architecture.png" alt="Original Figure 1 from the SpeechAnnotator paper: input preprocessing, prior evidence extractors, planning, labeling, review, and output." width="100%">
</p>

*Figure 1 from our paper: SpeechAnnotator framework overview. The original image is included without modification.* The release uses FullSubNet, MOSS, and Omni transcript refinement. DataSpeech uses enhanced audio; Emotion2vec and SED use original audio segments.

### ✨ Features

- **Context-aware multi-agent annotation:** route field-relevant evidence through planning, multimodal labeling, and consistency review.
- **Bounded field-level recovery:** revise affected attributes while preserving the timeline and accepted labels.
- **Multidimensional speech descriptions:** cover 15 evaluated attributes in six evidence-oriented groups, alongside transcripts, speakers, and timestamps.
- **Local deployment and batch processing:** run open-source models locally, reuse models across recordings, and resume staged processing from saved artifacts.
- **SA-Bench:** 8.87 hours of human-annotated audio across nine source formats under a unified annotation schema.
- **SA-Eval:** separate timeline recovery, closed-set attribute matching, and open-ended semantic scoring.

## 🧩 SA-Bench

**SpeechAnnotator-Bench (SA-Bench)** evaluates speaker-aware timeline recovery and segment-level multidimensional annotation on **8.87 hours of Chinese-dominant audio**. Its nine source formats cover varied turn-taking patterns, speaking styles, background conditions, and discourse structures:

Live Commentary · Knowledge Talks · Cartoon · Broadcast News · Film and Review · Dialogue and Sales · Personal Monologue · Audiobook Narration · Political Debate

Five trained annotators labeled segment boundaries, speaker identifiers, transcripts, and attributes; two inspectors reviewed the annotations and returned inconsistent records for revision. Each reference segment contains structural fields and **15 evaluated attributes**, organized into six groups:

| Annotation group | Evaluated attributes |
|---|---|
| Semantic Understanding | Caption, contextual inference |
| Speaker Profile | Perceived gender, perceived age, accent |
| Prosody and Delivery | Pitch, speed, rhythm, tone |
| Voice Quality and Articulation | Texture, pronunciation |
| Affective and Paralinguistic Cues | Emotion, paralinguistic cues |
| Acoustic Scene | Environment, background sound |

<p align="center">
  <img src="assets/paper-annotation-schema.png" alt="SpeechAnnotator annotation schema: six evidence-oriented groups and examples of the 15 evaluated attributes." width="100%">
</p>

*Figure 3 from our paper: the multidimensional annotation schema, included without modification.* Segment boundaries, speaker identifiers, and transcripts are structural fields and are evaluated separately from these attributes.

**Dataset release:** SA-Bench audio and reference annotations are planned for release and are not included in the current source archive.

## 📊 SA-Eval

**SpeechAnnotator-Eval (SA-Eval)** separates three complementary evaluation components:

| Component | Target | Metrics |
|---|---|---|
| **Timeline-Eval** | Transcription, speaker attribution, and temporal alignment | Character-level CER, cpCER, and tcpCER; lower is better. |
| **Closed-Eval** | Perceived gender and perceived age | Exact matching after field-specific canonicalization. |
| **Open-Eval** | The remaining 13 natural-language attributes | Semantic similarity using frozen Qwen3.6-27B representations. |

Open-Eval takes last-layer hidden states, applies attention-mask-aware mean pooling and L2 normalization, and computes `max(0, cosine(prediction, reference))` after canonicalization. It uses the model as a representation encoder without generative judging.

The paper evaluates attributes with **reference boundaries, speaker identifiers, and transcripts** to isolate annotation quality from timeline errors. Missing, failed, or unparsable predictions receive zero and remain in the denominator; canonical no-event and none-style labels are retained. The attribute macro average is the unweighted mean of the 15 field means. Timeline metrics and attribute scores are reported separately.

See [Running the Bundled Evaluator](#6-run-the-bundled-evaluator) for commands and the current implementation's scoring behavior.

## 🏆 Results

The following results are reported in [our paper, Tables 1–3](https://arxiv.org/abs/2609.09947). All entries are percentages, shown as **mean ± standard deviation over five runs** on held-out SA-Bench without training or adaptation. They describe the paper experiments; the validation status of this source snapshot is listed under [Release Status](#-release-status).

### Speaker-Aware Timeline Recovery

| System | CER ↓ | cpCER ↓ | tcpCER ↓ |
|---|---|---|---|
| Gemini 2.5 Pro | 20.51 ± 0.71 | 37.80 ± 1.05 | 69.59 ± 2.31 |
| Gemini 3.1 Pro Preview | 23.06 ± 0.82 | 42.58 ± 1.22 | 67.18 ± 2.08 |
| Qwen3.5-Omni-plus | 14.17 ± 0.46 | **26.31 ± 0.73** | 56.25 ± 1.84 |
| Seed2.0 Lite | 13.90 ± 0.58 | 33.62 ± 0.96 | 53.61 ± 1.67 |
| MOSS-Transcribe-Diarize | 12.84 ± 0.18 | 28.70 ± 0.31 | 34.08 ± 0.42 |
| **SpeechAnnotator** | **12.42 ± 0.18** | 28.16 ± 0.18 | **33.69 ± 0.12** |

SpeechAnnotator achieves the lowest CER and tcpCER. Its timeline result uses MOSS-predicted boundaries and speaker labels with Qwen3-Omni transcript refinement.

### Multidimensional Attribute Annotation

Under the fixed-timeline and reference-transcript setting, SpeechAnnotator ranks **second overall** and **first on seven of the 15 attributes**: pitch, speed, rhythm, tone, texture, pronunciation, and paralinguistic cues.

| System | Attribute macro average ↑ |
|---|---|
| Gemini 2.5 Pro | **81.73 ± 1.18** |
| **SpeechAnnotator** | 81.27 ± 0.34 |
| Seed2.0 Lite | 79.40 ± 1.11 |
| Gemini 3.1 Pro Preview | 78.25 ± 1.29 |
| Qwen3.5-Omni-plus | 72.69 ± 1.58 |

<details>
<summary>Per-attribute results from Table 2</summary>

Higher is better. Bold values mark the best mean score for each attribute.

| Attribute | SpeechAnnotator | Gemini 2.5 Pro | Gemini 3.1 Pro Preview | Qwen3.5-Omni-plus | Seed2.0 Lite |
|---|---|---|---|---|---|
| Caption | 87.06 ± 0.18 | **92.80 ± 0.72** | 90.30 ± 0.83 | 89.80 ± 0.91 | 85.20 ± 0.78 |
| Contextual inference | 73.60 ± 0.31 | **86.40 ± 1.18** | 81.70 ± 1.07 | 78.00 ± 1.26 | 83.10 ± 0.94 |
| Perceived gender | 93.43 ± 0.28 | 90.20 ± 1.03 | 91.20 ± 1.09 | **95.10 ± 0.80** | 85.40 ± 1.42 |
| Perceived age | 75.57 ± 0.48 | 86.10 ± 1.64 | 77.20 ± 1.71 | 65.70 ± 2.04 | **92.20 ± 1.18** |
| Accent | 95.27 ± 0.22 | **96.90 ± 0.64** | 88.90 ± 1.36 | 93.90 ± 0.95 | 95.70 ± 0.71 |
| Pitch | **86.87 ± 0.20** | 85.70 ± 0.82 | 76.60 ± 1.35 | 68.90 ± 1.58 | 75.90 ± 1.16 |
| Speed | **92.30 ± 0.17** | 62.10 ± 1.72 | 70.70 ± 1.45 | 50.20 ± 2.08 | 66.30 ± 1.63 |
| Rhythm | **85.49 ± 0.24** | 76.80 ± 1.13 | 76.50 ± 1.26 | 63.10 ± 1.84 | 77.40 ± 1.05 |
| Tone | **82.34 ± 0.26** | 80.70 ± 1.04 | 77.30 ± 1.28 | 69.00 ± 1.66 | 76.60 ± 1.21 |
| Texture | **85.08 ± 0.21** | 71.80 ± 1.22 | 75.70 ± 1.09 | 62.10 ± 1.73 | 73.90 ± 1.14 |
| Pronunciation | **87.89 ± 0.19** | 77.90 ± 1.18 | 77.50 ± 1.22 | 62.20 ± 1.81 | 80.40 ± 0.96 |
| Emotion | 62.85 ± 0.49 | **73.90 ± 1.46** | 63.00 ± 1.37 | 66.00 ± 1.51 | 64.60 ± 1.30 |
| Paralinguistic cues | **89.19 ± 0.25** | 89.10 ± 0.91 | 83.00 ± 1.22 | 81.00 ± 1.34 | 87.70 ± 0.98 |
| Environment | 55.04 ± 0.68 | 72.90 ± 1.54 | **74.00 ± 1.33** | 71.20 ± 1.71 | 73.30 ± 1.25 |
| Background sound | 67.07 ± 0.71 | **82.60 ± 1.37** | 70.10 ± 1.59 | 74.10 ± 1.66 | 73.30 ± 1.28 |

</details>

### Ablations

| Configuration | Attribute macro average ↑ |
|---|---|
| **Full SpeechAnnotator** | **81.27 ± 0.34** |
| Without review loop | 80.42 ± 0.39 |
| Without context | 79.79 ± 0.48 |
| Without priors | 80.07 ± 0.42 |

The review loop, contextual evidence, and heterogeneous priors each improve the overall attribute score.

## 🚀 Getting Started

Clone the repository, or extract `audio-annotation-pipeline-source.tar.gz` and enter its top-level directory. Run the setup and inference commands from the repository root.

```bash
git clone https://github.com/ASLP-lab/SpeechAnnotator.git
cd SpeechAnnotator
```

### 1. Environment Setup

Prepare Linux x86_64, an NVIDIA driver, Conda, a complete CUDA toolkit, C++ build tools, FFmpeg, and libsndfile. Set `CUDA_HOME` to your toolkit when compiling CUDA kernels.

The reference configuration used **8 × NVIDIA RTX PRO 5000 GPUs with 72 GB per GPU**. This records the original development topology; it is not a measured minimum requirement. GPU counts, tensor parallelism, and memory utilization must be configured together.

The pipeline uses separate environments to accommodate different model runtimes:

| Environment | Python | Purpose | Dependencies |
|---|---|---|---|
| `data` | 3.10 | Segmentation, features, evaluation and text clients | [data.txt](requirements/data.txt) |
| `frontend` | 3.12 | FullSubNet and MOSS | [frontend.txt](requirements/frontend.txt) |
| `emotion` | 3.10 | Emotion2vec | [emotion.txt](requirements/emotion.txt) |
| `sed` | 3.12 | BEATs-SED | [sed.txt](requirements/sed.txt) |
| `omni` | 3.12 | Qwen3-Omni and Qwen3.6 server | [omni.txt](requirements/omni.txt) |

```bash
bash scripts/create_envs.sh
cp configs/local.env.example configs/local.env
```

Edit `configs/local.env` to set environment paths, GPU selection, and model locations. Defaults place environments under `.venvs/` and model weights under `models/`.

> **Installation status:** the environment recipe is based on recorded development environments. Clean-host installation and a complete GPU run of this release remain to be validated.

### 2. Download Pretrained Models

```bash
.venvs/data/bin/python -m pip install -r requirements/download.txt

# Inspect official repositories, fixed revisions, and local destinations.
python3 scripts/download_models.py --list

# Download the required checkpoints into ./models.
.venvs/data/bin/python scripts/download_models.py --model-root ./models
```

The downloader retains tokenizer, preprocessing, and chat-template files alongside the indexed weight shards. Model sources and exact revisions are listed in [Pretrained Models](#-pretrained-models).

### 3. Install DataSpeech Resources

[Download DataSpeech resources](https://github.com/ASLP-lab/SpeechAnnotator/releases/download/v0.1.0/dataspeech-resources.tar.gz). This unchanged resource bundle is reusable with the paper-aligned source.

The source package is distributed with a separate **`dataspeech-resources.tar.gz`** attachment, approximately **401 MiB**. Obtain this archive together with the source release and install it:

```bash
python3 scripts/install_resources.py /path/to/dataspeech-resources.tar.gz
```

The installer checks file sizes and SHA-256 hashes before restoring the resources to `resources/dataspeech/`. These resources include the phonetic frontend models, dictionaries, NLTK data, and native text normalizer needed for phoneme-based speaking-rate estimation. The native normalizer requires **Python 3.10 on Linux x86_64**.

If you choose custom locations, set `MODEL_ROOT` and `DATASPEECH_RESOURCE_DIR` in `configs/local.env` accordingly.

### 4. Prepare an Audio Manifest

Create a JSON array with one item per recording:

```json
[
  {"new_audio_path": "/path/to/recording_001.wav"},
  {"new_audio_path": "/path/to/recording_002.wav"}
]
```

WAV, MP3, M4A, and other FFmpeg-decodable formats are supported. Compressed inputs are decoded to PCM WAV at their original sampling rate. Relative audio paths resolve against the manifest directory. Each recording must have a unique filename stem because that stem becomes its output directory name.

### 5. Run Inference

Keep `EVAL_MODE=0` in `configs/local.env` for audio-only inference.

```bash
# Validate the manifest and inspect stage commands without loading models.
bash bin/run_manifest.sh --manifest /path/to/manifest.json \
  --output-root outputs/my_run --dry-run

# Check required environments, model files, and resources.
bash bin/run_manifest.sh --manifest /path/to/manifest.json \
  --output-root outputs/my_run --check

# Run all paper pipeline stages.
bash bin/run_manifest.sh 1 12 --manifest /path/to/manifest.json \
  --output-root outputs/my_run
```

Each recording produces `outputs/my_run/<recording_stem>/final_postprocessed.json`. A complete run also invokes the output validator. You can run it independently:

```bash
python3 scripts/validate_outputs.py --manifest /path/to/manifest.json \
  --output-root outputs/my_run
```

The runner manages its own local Qwen3.6 server. If its port is occupied, choose another `QWEN36_SERVER_PORT` in your configuration.

### 6. Run the Bundled Evaluator

To evaluate downstream labels with human speaker boundaries, prepare reference JSON files containing an `audio_segments` array. Use decimal **strings in seconds** for reference timestamps:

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

Add the other target labels to evaluate them. Match reference files and recordings by exact filename stem:

```bash
python3 eval/Bench/build_annotated_manifest.py \
  --json-root /path/to/annotations --wav-dir /path/to/wavs \
  --output /path/to/eval_manifest.json
```

Set **`EVAL_MODE=1` in `configs/local.env`**, then run:

```bash
bash bin/run_manifest.sh 1 12 --manifest /path/to/eval_manifest.json \
  --output-root outputs/eval_run

bash bin/evaluate.sh --model-output-dir outputs/eval_run \
  --gt-dir /path/to/eval_manifest.json --output-dir outputs/metrics
```

This mode preserves reference boundaries, speaker identifiers, and transcripts, skipping MOSS and transcript refinement while retaining enhancement and all three priors. Restore `EVAL_MODE=0` before processing raw audio.

The bundled attribute scorer uses the following methods:

| Evaluated fields | Method |
|---|---|
| `gender`, `age` | Normalized exact matching |
| `caption`, `contextual_inference`, `environment`, `accent`, `tone`, `emotion`, `pitch`, `speed`, `rhythm`, `texture`, `pronunciation`, `background_sound`, `paralinguistic` | Qwen3.6 last-hidden-state mean pooling and cosine similarity, with the evaluator's exact-match shortcut |

The evaluator writes `evaluation_report.json`. Missing, failed, or unparsable predictions score zero; all reference segments remain in the denominator. The overall score is the unweighted mean of 15 field means. Canonical no-event labels are retained.

Each reference segment must contain every requested attribute. Evaluation iterates reference files, including recordings with missing prediction files.

Timeline metrics run separately as character-level CER, cpCER, and tcpCER, using meeteval 0.4.3 and interpolated character timings within segments. The default collar is 0.25 seconds and is configurable.

```bash
.venvs/data/bin/python eval/timeline_eval.py \
  --manifest /path/to/eval_manifest.json \
  --prediction-root outputs/my_run \
  --output outputs/metrics/timeline.json
```

## 🤗 Pretrained Models

| Component | Official checkpoints | Local path below models/ |
|---|---|---|
| Speech enhancement | [FullSubNet, original 58-epoch checkpoint](https://github.com/Audio-WestlakeU/FullSubNet/releases/tag/v0.2) | `FullSubNet/fullsubnet_best_model_58epochs.tar` |
| Diarized transcription | [OpenMOSS-Team/MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) | `MOSS-Transcribe-Diarize/` |
| Emotion prior | [emotion2vec/emotion2vec_plus_large](https://huggingface.co/emotion2vec/emotion2vec_plus_large) | `emotion2vec_plus_large/` |
| Sound-event prior | [PretrainedSED BEATs strong](https://github.com/fschmid56/PretrainedSED/releases/tag/v0.0.1) | `PretrainedSED/BEATs_strong_1.pt` |
| Transcript refinement and audio annotation | [Qwen/Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) | `Qwen3-Omni-30B-A3B-Instruct/` |
| Planning, review, postprocessing and embedding evaluation | [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) | `Qwen3.6-27B/` |

Model revisions and reference hashes are in [configs/models.json](configs/models.json). FullSubNet and BEATs use official GitHub releases; the remaining checkpoints use official Hugging Face repositories.

```bash
.venvs/data/bin/python scripts/download_models.py --only MOSS-Transcribe-Diarize
.venvs/data/bin/python scripts/download_models.py --check-remote
python3 scripts/download_models.py --verify-only --model-root ./models
```

## 📝 Annotation Output

The final output is a JSON array containing **22 fields per segment**:

| Category | Fields |
|---|---|
| Speaker | `speaker_id`, `speaker_name` |
| Transcript | `text`, `text_and_paralanguage` |
| Timing | `start_time`, `end_time` |
| Language and acoustic scene | `language`, `background_sound`, `environment` |
| Voice attributes | `gender`, `age`, `pitch`, `speed` |
| Vocal expression | `emotion`, `accent`, `tone`, `rhythm`, `texture`, `pronunciation` |
| Events and descriptions | `paralinguistic`, `contextual_inference`, `caption` |

<details>
<summary>Illustrative output record</summary>

The example below illustrates the schema and is not a measured model prediction. Descriptive values in the current prompts are primarily Chinese.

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

**Timestamp units:** `final.json` and `final_postprocessed.json` use integer milliseconds; `segments.jsonl` uses seconds. `gender` and `age` are model-estimated voice attributes. `speaker_name` is a generated label and does not establish a person's real identity.

## 🗂️ Repository Structure

```text
SpeechAnnotator/
├── bin/                    # Pipeline and evaluation launchers
├── configs/                # Local configuration, fixed model versions, resource hashes
├── tools/                  # Inference adapters, prompts, orchestration, postprocessing
├── eval/                   # Manifest preparation and evaluation
├── requirements/           # Runtime dependencies
├── scripts/                # Setup, downloads, resource restoration, validation, packaging
├── tests/                  # CPU portability and model-file checks
├── THIRD_PARTY_NOTICES.md
└── LICENSE
```

Runtime directories such as `.venvs/`, `models/`, `resources/`, and `outputs/` are excluded from the source distribution.

## 📋 Release Status

- [x] Curated inference source code and attribute evaluation tools.
- [x] Official Hugging Face links and fixed model revisions.
- [x] DataSpeech resource installer and file hashes.
- [x] CPU checks, including original FullSubNet/MOSS checkpoint inference and MP3/M4A decoding.
- [ ] Validate installation from scratch on a clean host.
- [ ] Validate the complete GPU pipeline on the released configuration.
- [x] Restore the paper frontend, transcript refinement, and all three priors.
- [x] Preserve reference transcripts and use zero penalties and field macro averaging.
- [ ] Publish SA-Bench.

For local checks:

```bash
python3 scripts/check_release.py
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
```

Stages can reuse matching paper artifacts. Use a new output directory when changing prompts or models; legacy experiment outputs are rejected.

## Citation

If you use SpeechAnnotator, SA-Bench, or SA-Eval in your research, please cite our paper:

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

## Acknowledgements

This project builds on [FullSubNet, original 58-epoch checkpoint](https://github.com/Audio-WestlakeU/FullSubNet/releases/tag/v0.2), [OpenMOSS-Team/MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize), [emotion2vec/emotion2vec_plus_large](https://huggingface.co/emotion2vec/emotion2vec_plus_large), [PretrainedSED BEATs strong](https://github.com/fschmid56/PretrainedSED/releases/tag/v0.0.1), [Qwen/Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct), [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B), and DataSpeech. Retained third-party inference sources keep their original licenses and attribution.

## License

Pipeline contributions are released under [Apache-2.0](LICENSE). Retained third-party code, pretrained weights, and resource files keep their respective terms. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details.
