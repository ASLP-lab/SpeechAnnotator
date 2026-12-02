from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelineArtifacts:
    output_dir: Path
    cleanmel_audio: Path
    vibevoice_segments_json: Path
    segments_dir: Path
    segments_jsonl: Path
    dataspeech_jsonl: Path
    global_context_json: Path
    label_plan_json: Path
    qwen3omni_jsonl: Path
    vox_jsonl: Path
    emotion2vec_jsonl: Path
    pretrained_sed_jsonl: Path
    final_json: Path
    review_json: Path
    postprocessed_json: Path

    @classmethod
    def for_output_dir(cls, output_dir: Path | str) -> "PipelineArtifacts":
        out = Path(output_dir)
        return cls(
            output_dir=out,
            cleanmel_audio=out / "cleanmel.wav",
            vibevoice_segments_json=out / "vibevoice_segments.json",
            segments_dir=out / "segments",
            segments_jsonl=out / "segments.jsonl",
            dataspeech_jsonl=out / "dataspeech.jsonl",
            global_context_json=out / "qwen3omni_global_context.json",
            label_plan_json=out / "qwen36_label_plan.json",
            qwen3omni_jsonl=out / "qwen3omni.jsonl",
            vox_jsonl=out / "vox.jsonl",
            emotion2vec_jsonl=out / "emotion2vec.jsonl",
            pretrained_sed_jsonl=out / "pretrained_sed.jsonl",
            final_json=out / "final.json",
            review_json=out / "qwen36_review_loop.json",
            postprocessed_json=out / "final_postprocessed.json",
        )

    def preferred_qwen3omni_jsonl(self) -> Path:
        legacy_qwen_jsonl = self.output_dir / "qwen.jsonl"
        if not self.qwen3omni_jsonl.exists() and legacy_qwen_jsonl.exists():
            return legacy_qwen_jsonl
        return self.qwen3omni_jsonl

    def merge_inputs(self) -> list[Path]:
        # qwen3omni 放在最后:它是主标注器,vox/dataspeech 只是辅助特征,
        # 不能覆盖 omni 的性别/年龄标签(age 不采取 vox 先验)。
        return [
            self.segments_jsonl,
            self.dataspeech_jsonl,
            self.preferred_qwen3omni_jsonl(),
        ]
