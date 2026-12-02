# Third-party notices

The root Apache-2.0 license applies to pipeline contributions. Retained third-party code, model weights and resource contents retain their own notices and terms.

| Component | Source | Treatment in this release |
|---|---|---|
| CleanMel | [Audio-WestlakeU/CleanMel](https://github.com/Audio-WestlakeU/CleanMel) | Minimal inference dependency closure; upstream Apache-2.0 license retained in `tools/CleanMel/LICENSE`. Resource paths adjusted for separate weight downloads. |
| CleanMel weights | [WestlakeAudioLab/CleanMel](https://huggingface.co/WestlakeAudioLab/CleanMel) | Downloaded separately; upstream model card identifies BigScience OpenRAIL-M. These weight terms differ from the code license. |
| Vocos implementation embedded in CleanMel | [gemelo-ai/vocos](https://github.com/gemelo-ai/vocos) | Retained as part of the CleanMel inference implementation; MIT license retained in `third_party/VOCOS_LICENSE`. |
| DataSpeech NPU frontend | Existing project frontend; files include PaddlePaddle Apache-2.0 notices | Original file headers preserved. Resource location made configurable; author-confirmed resource redistribution accompanies this release. |
| English G2P implementation | [kyubyong/g2p](https://github.com/kyubyong/g2p) | Apache-2.0; original author attribution retained in `en_g2p/g2p.py`; local resource loading adaptations retained. The full Apache license is included at the root. |
| CMU pronunciation dictionary and NLTK tagger | Bundled frontend resources / [NLTK data](https://www.nltk.org/nltk_data/) | Required resource files supplied in a separate attachment; the bundled CMU dictionary README is retained. |
| VibeVoice | [microsoft/VibeVoice-ASR-HF](https://huggingface.co/microsoft/VibeVoice-ASR-HF) | Model downloaded separately. |
| Qwen models | [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B), [Qwen3-Omni](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct), [Qwen3.6](https://huggingface.co/Qwen/Qwen3.6-27B) | Model weights downloaded separately; see their model cards. |
| SpeechAnnotator paper figures | [arXiv:2609.09947v1](https://arxiv.org/abs/2609.09947v1) | Original Figures 1 and 3 included unchanged at the project owner's request; their original authorship and terms are retained. Sources and hashes are listed in `assets/paper_figures.json`. |

Modified third-party source files retain inline release-adaptation notices. The separately supplied DataSpeech resources are distributed with the project owner's permission and are not automatically relicensed by the root license. No dataset audio or third-party API credentials are distributed.
