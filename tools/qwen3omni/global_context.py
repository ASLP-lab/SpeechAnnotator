import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwen_omni_utils import process_mm_info
from transformers import Qwen3OmniMoeProcessor
from vllm import LLM, SamplingParams

from tools.llm_utils import parse_json_object
from tools.qwen3omni.infer import DEFAULT_MODEL_PATH, default_tensor_parallel_size
from tools.qwen3omni.runtime_config import (
    omni_enable_thinking,
    omni_global_context_batch_size,
    omni_gpu_memory_utilization,
    omni_host_chunk,
    omni_limit_mm_per_prompt,
    omni_max_num_batched_tokens,
    omni_max_num_seqs,
    omni_moe_backend,
)

GLOBAL_CONTEXT_FIELDS = [
    "detailed_description",
    "scene_overview",
    "speaker_dynamics",
    "background_and_environment",
    "emotion_and_tension",
    "language_and_accent",
    "paralinguistic_overview",
    "labeling_risks",
]

GLOBAL_CONTEXT_DEFAULTS = {
    "detailed_description": "长音频全局特征暂不明确，请以逐片段听觉证据为主。",
    "scene_overview": "场景整体不明确。",
    "speaker_dynamics": "说话人关系和轮换模式不明确。",
    "background_and_environment": "背景声和环境线索不稳定或不明确。",
    "emotion_and_tension": "整体情绪基调不稳定或不明显。",
    "language_and_accent": "语种、口音整体趋势不明确。",
    "paralinguistic_overview": "整段副语言现象不突出或分布不稳定。",
    "labeling_risks": "请以逐片段听觉证据为唯一依据，尤其注意不要让文本语义覆盖实际听感；情绪、语气、副语言三个维度最容易受语义干扰。",
}


def default_global_context(audio_path: str, reason: str | None = None) -> dict:
    result = dict(GLOBAL_CONTEXT_DEFAULTS)
    if reason:
        result["labeling_risks"] = (
            "整段全局上下文未能由 Omni 稳定生成，请以逐片段听觉证据为主；"
            "不要让默认全局描述影响当前片段判断。"
        )
    result["audio_path"] = audio_path
    return result


def _is_encoder_cache_error(exc: BaseException) -> bool:
    message = str(exc)
    return (
        "exceeds the pre-allocated encoder cache size" in message
        or "reduce the input size" in message and "limit-mm-per-prompt" in message
    )


def _parse_context_output(audio_path: str, output) -> dict:
    raw_text = output.outputs[0].text
    parsed = parse_json_object(raw_text)
    normalized = _normalize_global_context(parsed)
    normalized["audio_path"] = audio_path
    return normalized


def _generate_context_batch(
    llm, processor, audio_paths: list[str], sampling_params, enable_thinking: bool | None = None
) -> list[dict]:
    inputs = []
    for audio_path in audio_paths:
        prompt = _build_global_context_prompt(audio_path)
        inputs.append(_build_input(processor, audio_path, prompt, enable_thinking=enable_thinking))
    try:
        outputs = llm.generate(inputs, sampling_params=sampling_params)
    except ValueError as exc:
        if not _is_encoder_cache_error(exc):
            raise
        if len(audio_paths) == 1:
            audio_path = audio_paths[0]
            print(f"Stage 7 fallback global context: {audio_path} ({exc})")
            return [default_global_context(audio_path, reason=str(exc))]
        results: list[dict] = []
        for audio_path in audio_paths:
            results.extend(_generate_context_batch(llm, processor, [audio_path], sampling_params))
        return results
    return [_parse_context_output(audio_path, output) for audio_path, output in zip(audio_paths, outputs)]

GLOBAL_SYSTEM_PROMPT = (
    "你是一名长音频全局分析专家。你需要先听完整段音频，"
    "抽取后续逐片段打标可复用的全局信号。你的所有输出必须严格基于可听证据："
    "只能描述从音频中实际听到的场景、声场、说话人特征和声音事件，"
    "不得根据文本语义、对话内容推断任何声学标签。"
    "不确定时必须输出保守结论，不编造具体细节。"
)


def _normalize_global_context(raw: dict) -> dict:
    result = {}
    for field in GLOBAL_CONTEXT_FIELDS:
        value = raw.get(field)
        if isinstance(value, list):
            text = "；".join(str(v).strip() for v in value if str(v).strip())
        elif isinstance(value, dict):
            text = "；".join(
                f"{k}: {v}" for k, v in value.items() if v not in (None, "", [], {})
            )
        else:
            text = str(value).strip() if value not in (None, "") else ""
        result[field] = text or GLOBAL_CONTEXT_DEFAULTS[field]
    return result


def _build_global_context_prompt(audio_path: str) -> str:
    return (
        "请先整体理解这段长音频，再输出一份可用于后续逐片段打标的全局描述。\n\n"
        "你不是在给最终标签，而是在总结整段音频中值得后续标注器重点关注的全局信号。\n\n"
        "核心要求：\n"
        "- 只能基于整段音频的可听觉信息，不能依据文本语义、剧情内容或对话含义进行推断。\n"
        "- 描述要具体、可操作，避免泛泛而谈的空话。例如不能只说「情绪有起伏」，而要说「前半段语调平稳，中段出现明显急促和音高上升」。\n"
        "- 可以总结整体场景、说话人切换模式、背景声、环境、整体情绪张力、语种/口音趋势、副语言现象分布。\n"
        "- 对于背景声和环境，要特别关注持续存在的低频背景声（如音乐、底噪、混响模式），这些容易被逐片段标注器忽略。\n"
        "- 可以指出后续逐片段标注时最容易出错的地方，尤其是语义干扰风险高的维度（如情绪、语气、副语言）。\n"
        "- 不要编造具体剧情、身份关系、职业或文本语义结论。\n"
        "- 不确定的信号宁可说「不明确」也不要猜测具体细节。\n"
        "- 输出必须是合法 JSON，不要解释。\n\n"
        "请严格输出如下 JSON 键：\n"
        "{\n"
        '  "detailed_description": "对整段音频的详细总体描述（基于可听证据）",\n'
        '  "scene_overview": "整体场景与空间感",\n'
        '  "speaker_dynamics": "说话人数量感知、轮换方式、主次角色线索",\n'
        '  "background_and_environment": "背景声和环境整体趋势（特别关注持续背景音乐、稳定底噪模式等易被忽略的信号）",\n'
        '  "emotion_and_tension": "整段情绪基调与张力变化（基于语调、音高、语速等声学证据，非文本语义）",\n'
        '  "language_and_accent": "语种和口音整体趋势",\n'
        '  "paralinguistic_overview": "副语言现象整体分布（只基于实际听到的非语言人声事件）",\n'
        '  "labeling_risks": "后续逐片段标注最需要警惕的误判点（尤其标注语义干扰风险高的维度）"\n'
        "}\n\n"
        f"当前长音频文件：{audio_path}"
    )


def _build_input(processor, audio_path: str, prompt: str, enable_thinking: bool | None = None):
    conversation = [
        {
            "role": "system",
            "content": [{"type": "text", "text": GLOBAL_SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": audio_path},
                {"type": "text", "text": prompt},
            ],
        },
    ]
    template_kwargs = {}
    if enable_thinking is not None:
        template_kwargs["enable_thinking"] = enable_thinking
    text = processor.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=True,
        **template_kwargs,
    )
    audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
    inputs = {
        "prompt": text,
        "multi_modal_data": {},
        "mm_processor_kwargs": {"use_audio_in_video": False},
    }
    if images is not None:
        inputs["multi_modal_data"]["image"] = images
    if videos is not None:
        inputs["multi_modal_data"]["video"] = videos
    if audios is not None:
        inputs["multi_modal_data"]["audio"] = audios
    return inputs


def generate_global_audio_context(
    audio_path: str,
    model_path: str = DEFAULT_MODEL_PATH,
    llm: LLM | None = None,
    processor: Qwen3OmniMoeProcessor | None = None,
    tensor_parallel_size: int = 0,
    gpu_memory_utilization: float | None = None,
    max_model_len: int = 32768,
    seed: int = 1234,
) -> dict:
    results = generate_global_audio_context_batch(
        [audio_path],
        model_path=model_path,
        llm=llm,
        processor=processor,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        seed=seed,
    )
    return results[0]


def generate_global_audio_context_batch(
    audio_paths: list[str],
    model_path: str = DEFAULT_MODEL_PATH,
    llm: LLM | None = None,
    processor: Qwen3OmniMoeProcessor | None = None,
    tensor_parallel_size: int = 0,
    gpu_memory_utilization: float | None = None,
    max_model_len: int = 32768,
    seed: int = 1234,
    batch_size: int | None = None,
    host_chunk: int | None = None,
) -> list[dict]:
    if not audio_paths:
        return []

    tp_size = tensor_parallel_size or default_tensor_parallel_size()
    gpu_mem = (
        gpu_memory_utilization
        if gpu_memory_utilization is not None
        else omni_gpu_memory_utilization()
    )
    max_seqs = omni_max_num_seqs()
    max_batched_tokens = omni_max_num_batched_tokens(max_model_len)
    host_chunk_size = host_chunk if host_chunk is not None else omni_host_chunk()
    batch_size = batch_size if batch_size is not None else omni_global_context_batch_size()
    generate_batch_size = max(1, min(host_chunk_size, batch_size))

    if llm is None or processor is None:
        print(
            f"Qwen3-Omni global context: {len(audio_paths)} audios, "
            f"model={model_path}, tp={tp_size}, max_num_seqs={max_seqs}, "
            f"max_num_batched_tokens={max_batched_tokens}"
        )
        llm = LLM(
            model=model_path,
            trust_remote_code=True,
            gpu_memory_utilization=gpu_mem,
            tensor_parallel_size=tp_size,
            limit_mm_per_prompt=omni_limit_mm_per_prompt(),
            max_num_seqs=max_seqs,
            max_num_batched_tokens=max_batched_tokens,
            max_model_len=max_model_len,
            seed=seed,
            moe_backend=omni_moe_backend(),
        )
        processor = Qwen3OmniMoeProcessor.from_pretrained(model_path)

    # 与逐片段打标一致:默认关闭思考(见 runtime_config.omni_enable_thinking)。
    # 1024 + 思考会把输出截断在 <think> 内 → 全部落成 GLOBAL_CONTEXT_DEFAULTS。
    enable_thinking = omni_enable_thinking()
    sampling_params = SamplingParams(
        temperature=0.2,
        top_p=0.9,
        top_k=20,
        max_tokens=2048,
    )

    results: list[dict] = []
    from tqdm import tqdm

    for chunk_start in tqdm(
        range(0, len(audio_paths), host_chunk_size),
        desc="qwen3omni-global-context",
    ):
        chunk_paths = audio_paths[chunk_start : chunk_start + host_chunk_size]
        for batch_start in range(0, len(chunk_paths), generate_batch_size):
            batch_paths = chunk_paths[batch_start : batch_start + generate_batch_size]
            results.extend(
                _generate_context_batch(
                    llm, processor, batch_paths, sampling_params,
                    enable_thinking=enable_thinking,
                )
            )
    return results


def _write_json_object(data: dict, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="Generate long-audio global context with Qwen3-Omni"
    )
    parser.add_argument("--audio", required=True, help="Original long audio path")
    parser.add_argument("--output-file", required=True, help="Output JSON path")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--tensor-parallel-size", type=int, default=0)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    result = generate_global_audio_context(
        audio_path=args.audio,
        model_path=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
    )
    _write_json_object(result, Path(args.output_file))
    print(f"Done. Global context written to {args.output_file}")


if __name__ == "__main__":
    main()
