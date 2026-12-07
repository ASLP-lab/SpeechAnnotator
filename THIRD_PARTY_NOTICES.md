# Third-party notices

The root Apache-2.0 license applies to pipeline contributions. Retained third-party code, model weights and resource contents retain their own notices and terms.

| Component | Source | Treatment in this release |
|---|---|---|
| FullSubNet | [Audio-WestlakeU](https://github.com/Audio-WestlakeU/FullSubNet) | Original inference subset recovered from the project backup; MIT license in tools/fullsubnet/LICENSE. |
| MOSS-Transcribe-Diarize | [OpenMOSS](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize) | Original local parser and inference utilities; Apache-2.0 license in tools/moss/LICENSE. Package exports trimmed to inference only. |
| PretrainedSED / BEATs | [fschmid56](https://github.com/fschmid56/PretrainedSED) | Original BEATs inference closure; MIT license in tools/sed/LICENSE and original file headers retained. |
| Emotion2vec | [Official model](https://huggingface.co/emotion2vec/emotion2vec_plus_large) | Original FunASR AutoModel inference interface; weights retain their own model license. |
| DataSpeech NPU frontend | Existing project frontend; files include PaddlePaddle Apache-2.0 notices | Original file headers preserved. Resource location made configurable; author-confirmed resource redistribution accompanies this release. |
| English G2P implementation | [kyubyong/g2p](https://github.com/kyubyong/g2p) | Apache-2.0; original author attribution retained in `en_g2p/g2p.py`; local resource loading adaptations retained. The full Apache license is included at the root. |
| CMU pronunciation dictionary and NLTK tagger | Bundled frontend resources / [NLTK data](https://www.nltk.org/nltk_data/) | Required resource files supplied in a separate attachment; the bundled CMU dictionary README is retained. |
| Qwen models | [Omni Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct), [Qwen3.6](https://huggingface.co/Qwen/Qwen3.6-27B) | Weights downloaded separately; see model cards. |
| SpeechAnnotator paper figures | [arXiv:2609.09947v1](https://arxiv.org/abs/2609.09947v1) | Original Figures 1 and 3 included unchanged at the project owner's request; their original authorship and terms are retained. Sources and hashes are listed in `assets/paper_figures.json`. |

Modified third-party source files retain inline release-adaptation notices. The separately supplied DataSpeech resources are distributed with the project owner's permission and are not automatically relicensed by the root license. No dataset audio or third-party API credentials are distributed.
