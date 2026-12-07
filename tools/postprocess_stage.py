import argparse
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tqdm import tqdm

from tools.common import read_json, write_json
from tools.llm_utils import (
    DEFAULT_OPENAI_BASE_URL,
    create_openai_client,
    parse_json_object,
    request_chat_completion,
)

POSTPROCESS_CONTEXT_FIELDS = [
    "text",
    "language",
    "background_sound",
    "environment",
    "gender",
    "age",
    "pitch",
    "speed",
    "emotion",
    "accent",
    "tone",
    "rhythm",
    "texture",
    "pronunciation",
    "paralinguistic",
]


def _format_global_record(record: dict, idx: int) -> str:
    fields = [f"idx={idx}", f"speaker_id={record.get('speaker_id')}"]
    for field in POSTPROCESS_CONTEXT_FIELDS:
        fields.append(f"{field}={record.get(field, '')}")
    return " | ".join(fields)


def _build_global_context(records: list[dict]) -> str:
    return "\n".join(
        _format_global_record(record, idx) for idx, record in enumerate(records)
    )


def _build_speaker_identity_prompt(records: list[dict]) -> str:
    return (
        "请根据全音频所有短片段的结构化信息，为每个 speaker_id 分配一个稳定的说话人身份。\n"
        "可使用的信息只有以下字段：text、language、background_sound、environment、gender、age、"
        "pitch、speed、emotion、accent、tone、rhythm、texture、pronunciation、paralinguistic。\n\n"
        "要求:\n"
        "- 同一个 speaker_id 只能有一个 speaker_name，必须全局一致。\n"
        "- speaker_name 格式必须为 身份_年龄段，例如 医生_中年、演讲家_中年、旁白_青年。\n"
        "- 年龄段应综合该 speaker_id 的所有片段，选择最稳定、最常见的年龄判断，不要被单个片段异常值左右。\n"
        "- 身份可以结合全局 text 和声音特征做保守概括；如果无法确定具体身份，使用占位身份（如 神秘男/神秘女/说话人），"
        "并在后面加上 speaker_id 的数字编号以确保唯一性，例如：说话人1_中年、说话人2_中年、神秘男1_青年。\n"
        "- 不要为同一 speaker_id 在不同片段生成不同身份。\n"
        "- 不同的 speaker_id 必须有不同的 speaker_name，即使身份类型相同也要通过编号区分。\n"
        "- 只输出合法 JSON 对象，key 为 speaker_id，value 为 speaker_name，不要输出解释。\n\n"
        "全局片段信息:\n"
        f"{_build_global_context(records)}"
    )


def _build_postprocess_prompt(
    record: dict, all_records: list[dict], speaker_name: str
) -> str:
    paralinguistic = record.get("paralinguistic", "无")
    has_paralinguistic = paralinguistic not in ("无", "", None)
    paralinguistic_hint = (
        "摘要中可以纳入该副语言表现，但只能作为声学现象简要描述。"
        if has_paralinguistic
        else "摘要中不得提及副语言事件，也不得说“无副语言事件”。"
    )
    # Sliding window: ±10 segments around the current one for local context
    cur_idx = record.get("_idx", 0)
    window_start = max(0, cur_idx - 10)
    window_end = min(len(all_records), cur_idx + 11)
    window_records = all_records[window_start:window_end]
    sid = record.get("speaker_id", "")
    return (
        "以下是当前片段及其上下文片段的结构化信息。"
        "请基于局部上下文为当前片段补充 contextual_inference 和 caption。\n\n"
        "可使用的信息字段仅包括：text、language、background_sound、environment、gender、age、"
        "pitch、speed、emotion、accent、tone、rhythm、texture、pronunciation、paralinguistic。\n\n"
        f"上下文窗口 ({window_start}-{window_end-1}，当前说话人 {sid}):\n"
        f"{_build_global_context(window_records)}\n\n"
        "当前片段:\n"
        f"speaker_id: {record.get('speaker_id')}\n"
        f"speaker_name: {speaker_name}\n"
        f"当前片段文本（仅作定位，不要总结剧情或观点）: {record.get('text', '')}\n"
        f"性别: {record.get('gender')}\n"
        f"年龄: {record.get('age')}\n"
        f"音高: {record.get('pitch')}\n"
        f"语速: {record.get('speed')}\n"
        f"情绪: {record.get('emotion')}\n"
        f"口音: {record.get('accent')}\n"
        f"语气: {record.get('tone')}\n"
        f"节奏: {record.get('rhythm')}\n"
        f"音质: {record.get('texture')}\n"
        f"发音: {record.get('pronunciation')}\n"
        f"副语言: {paralinguistic}\n"
        f"背景声: {record.get('background_sound')}\n"
        f"环境: {record.get('environment')}\n\n"
        "严格约束:\n"
        "- 可以参考全局片段信息来保持同一说话人的身份、年龄段和整体声音特征一致，但当前输出必须服务于当前片段。\n"
        "- 不要推断医学/心理学背景、剧情身份或人物关系，除非这些能由全局 text 与声音信息稳定支持；不确定时使用保守身份。\n"
        "- contextual_inference 只描述当前片段可能的听觉场景、说话状态或全局一致的说话身份，不总结文本观点。\n"
        "- contextual_inference 不得根据文本语义推断说话目的、关系、剧情或心理动机；禁止使用“私密空间”“告别”“倾诉”“渴望被倾听”“一对一对话”“医生/患者”等无法仅凭声音验证的表达。\n"
        "- contextual_inference 应优先描述可听觉验证的内容，例如近距离拾音、室内混响、背景安静、语速变化、停顿、气息、音高和力度变化。\n"
        "- caption 必须是声学摘要，覆盖性别、年龄、音高、语速、情绪、口音、语气、节奏、音质、发音等；不要复述或总结文本内容。\n"
        "- 如果语速和节奏看似冲突，应写成可共存的声学描述，例如“句内语速偏快，但句间停顿明显”。\n"
        f"- {paralinguistic_hint}\n\n"
        "请严格输出两行，不要输出其他内容:\n"
        "推理: <仅基于当前片段语音表现和听觉背景进行 contextual_inference，不写职业/剧情/上下文推断>\n"
        "摘要: <生成 1-4 句声学 caption，只写声音特征，不总结文本内容>"
    )


def _parse_postprocess_result(result: str) -> tuple[str, str, str]:
    result = re.sub(r"<think>.*?</think>", "", result, flags=re.DOTALL).strip()
    speaker_name = ""
    inference = ""
    caption = ""
    for line in result.split("\n"):
        if "说话人:" in line:
            speaker_name = line.split("说话人:")[-1].strip()
        elif "推理:" in line:
            inference = line.split("推理:")[-1].strip()
        elif "摘要:" in line:
            caption = line.split("摘要:")[-1].strip()
    return speaker_name, inference, caption


def _vote_speaker_ages(records: list[dict]) -> dict[str, str]:
    age_votes: dict[str, Counter] = defaultdict(Counter)
    for record in records:
        sid = record.get("speaker_id")
        age = record.get("age")
        if sid and age and age != "未知":
            age_votes[sid][str(age)] += 1
    return {
        sid: counter.most_common(1)[0][0]
        for sid, counter in age_votes.items()
        if counter
    }


def _align_speaker_name_age(speaker_name: str, age: str) -> str:
    if not speaker_name or speaker_name == "未标注":
        return speaker_name
    if "_" in speaker_name:
        identity = speaker_name.rsplit("_", 1)[0]
        return f"{identity}_{age}"
    return f"{speaker_name}_{age}"


def _resolve_speaker_names(
    client,
    model_path: str,
    records: list[dict],
    speaker_name_by_id: dict[str, str],
) -> dict[str, str]:
    try:
        raw = request_chat_completion(
            client,
            model=model_path,
            prompt=_build_speaker_identity_prompt(records),
            max_tokens=1024,
            temperature=0.2,
            top_p=0.9,
        )
        parsed_names = parse_json_object(raw)
        for sid, name in parsed_names.items():
            if sid in speaker_name_by_id and name:
                speaker_name_by_id[sid] = str(name).strip()
    except Exception as exc:
        print(f"  Warning: global speaker identity failed: {exc}")
    return speaker_name_by_id


def _postprocess_record(
    record: dict,
    *,
    client,
    model_path: str,
    all_records: list[dict],
    speaker_name_by_id: dict[str, str],
) -> dict:
    item = dict(record)
    item["_idx"] = record.get("_idx", 0)
    sid = item["speaker_id"]
    speaker_name = str(
        speaker_name_by_id.get(sid, item.get("speaker_name", "未标注")) or "未标注"
    )
    prompt = _build_postprocess_prompt(item, all_records, speaker_name)
    try:
        result = request_chat_completion(
            client,
            model=model_path,
            prompt=prompt,
            max_tokens=768,
            temperature=0.4,
            top_p=0.9,
        )
        _speaker_name, inference, caption = _parse_postprocess_result(result)
        item["speaker_name"] = speaker_name_by_id.get(
            sid, item.get("speaker_name", "未标注")
        )
        item["contextual_inference"] = inference or "无法推理"
        item["caption"] = caption or "未标注"
    except Exception as exc:
        print(f"  Warning: postprocess failed for {item.get('key')}: {exc}")
    return item


def stage_postprocess(
    final_json: Path,
    output_json: Path,
    model_path: str,
    batch_size: int = 8,
    stage_label: str = "12",
    base_url: str | None = None,
):
    print(f"\n[Stage {stage_label}] Qwen3.6 text enrichment ...")
    records = read_json(final_json)
    speaker_age_by_id = _vote_speaker_ages(records)
    for record in records:
        sid = record.get("speaker_id")
        if sid in speaker_age_by_id:
            record["age"] = speaker_age_by_id[sid]

    resolved_base_url = base_url or os.getenv(
        "OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL
    )
    print(f"  Connecting to Qwen3.6 via {resolved_base_url} (batch_size={batch_size})")
    client = create_openai_client(base_url=resolved_base_url)

    speaker_name_by_id = {
        record["speaker_id"]: record.get("speaker_name", "未标注") for record in records
    }
    speaker_name_by_id = _resolve_speaker_names(
        client, model_path, records, speaker_name_by_id
    )
    for sid, age in speaker_age_by_id.items():
        if sid in speaker_name_by_id:
            speaker_name_by_id[sid] = _align_speaker_name_age(
                speaker_name_by_id[sid], age
            )

    # Tag each record with its index for sliding window
    for idx, record in enumerate(records):
        record["_idx"] = idx

    process_record = partial(
        _postprocess_record,
        client=client,
        model_path=model_path,
        all_records=records,
        speaker_name_by_id=speaker_name_by_id,
    )

    concurrency = max(1, int(os.environ.get("QWEN36_POSTPROCESS_CONCURRENCY", 64)))
    results: list = [None] * len(records)
    with tqdm(total=len(records), desc="Post-processing") as pbar:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = {
                executor.submit(process_record, record): idx
                for idx, record in enumerate(records)
            }
            for future in as_completed(futures):
                idx = futures[future]
                results[idx] = future.result()
                pbar.update(1)

    for record in results:
        sid = record["speaker_id"]
        if sid in speaker_name_by_id:
            record["speaker_name"] = speaker_name_by_id[sid]
        if sid in speaker_age_by_id:
            record["age"] = speaker_age_by_id[sid]
        record.pop("key", None)
        record.pop("_idx", None)

    write_json(results, output_json)
    print(f"  Post-processing complete -> {output_json}")


def main():
    parser = argparse.ArgumentParser(
        description="Enrich merged labels with Qwen3.6 text LLM"
    )
    parser.add_argument(
        "--output-dir", "-d", required=True, help="Working output directory"
    )
    parser.add_argument(
        "--qwen36-model", default=os.environ.get("QWEN36_MODEL", "Qwen3.6-27B")
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--base-url", default=DEFAULT_OPENAI_BASE_URL)
    args = parser.parse_args()

    out = Path(args.output_dir)
    stage_postprocess(
        out / "final.json",
        out / "final_postprocessed.json",
        args.qwen36_model,
        batch_size=args.batch_size,
        base_url=args.base_url,
    )


if __name__ == "__main__":
    main()
