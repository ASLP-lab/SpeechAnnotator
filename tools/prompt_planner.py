import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.common import DEFAULT_QWEN36_MODEL, read_jsonl
from tools.llm_utils import (
    create_openai_client,
    parse_json_object,
    request_chat_completion,
)
from tools.qwen3omni.planner_contracts import (
    FIELD_CONTRACTS,
    PLANNED_FIELDS,
    default_field_plan,
    field_text_usage_rule,
)

GENERIC_SENTINELS = {
    "优先关注当前片段中最直接、最可听见的证据",
    "必要时结合转录、dataspeech 和全局摘要做保守交叉核验",
    "不要把全局主题或文本语义强行套到当前片段",
}

TEXT_AND_PARALANGUAGE_FORBIDDEN_MARKERS = (
    "[sfx]",
    "[electronic_sfx]",
    "[speaker_change]",
    "[roleplay_tone]",
    "[dramatic_pause]",
    "[laughter]",
    "[laugh]",
    "[playful_tone]",
    "[scream]",
)

FIELD_EXTRA_RULES = {
    "environment": [
        "environment 必须优先输出可听觉验证的通用声学环境结论；禁止仅因声音干净、贴耳、戏剧化、无背景噪或带后期质感就写成’安静室内’、’录音棚’、’后期合成环境’等场景。",
        "若缺乏稳定、可复核的空间反射、环境底噪或持续声场证据，应把规划写成’证据不足时输出无’，而不是鼓励模型补充具体地点、制作方式或泛化室内环境。",
        "不要把文本主题、角色关系、表演风格、背景音乐/音效氛围直接映射成物理环境判断。",
    ],
    "paralinguistic": [
        "paralinguistic 必须接近 zero-recall：只在当前片段里能单独听到、并且不依赖正文/标点/语义解释的独立人声副语言事件时才建议标注；宁可输出无，也不要把气声、哭腔、笑腔、反问、戏谑、夸张朗读当成副语言。",
        "不要把纯语气态度、角色扮演风格、背景电子音效、配乐氛围写成 paralinguistic。",
        "正常问句语调、感叹语调、俏皮/挑衅口气本身不等于副语言标签；文本里的’嘿嘿’’啊’’哦’’哈’’呜哇’等正常说出口的词语也不能自动当成笑声、叹气、哭声或迟疑。",
    ],
    "text_and_paralanguage": [
        "text_and_paralanguage 只能使用 schema 固定 XML 标签，禁止发明任何 [sfx]、[electronic_sfx]、[speaker_change]、[roleplay_tone]、[dramatic_pause] 等标签。",
        "纯背景声、电子音效、环境声不属于 text_and_paralanguage；只有已确认的人声副语言事件才可加标签。",
        "普通问句语调、感叹语调、俏皮/挑衅语气不应单独插成标签；文本里的’嘿嘿’’啊’’哦’等正常语气词默认保留原文。",
    ],
}

# 字段 → 推荐的辅助数据源（用于 auxiliary_priority 规划）
# 规划 LLM 应该为每个字段的 auxiliary_priority 优先引用对应源
FIELD_AUX_SOURCES: dict[str, str] = {
    "emotion": "emotion2vec（纯声学情绪分类，不受文本语义影响）",
    "background_sound": "pretrained_sed.Backgroundsound（纯声学背景声事件检测）",
    "paralinguistic": "pretrained_sed.Paralingustic（纯声学副语言事件检测）",
    "gender": "当前片段听感（音色/共鸣/音高范围）",
    "age": "当前片段听感（声音成熟度/气息控制/音高稳定性）",
    "pitch": "dataspeech（pitch_mean / pitch_std）",
    "speed": "dataspeech（speaking_rate）",
}

PLAN_DEFAULT = {
    "shared_guidance": (
        "全局信息只能作为关注点提示，不能覆盖当前片段的可听证据；"
        "存在不确定性时优先保守输出，并保持同一说话人跨片段的稳定性。"
    ),
    "field_plans": {field: default_field_plan(field) for field in PLANNED_FIELDS},
}

DEFAULT_REFINEMENT_FIELDS = (
    "environment",
    "paralinguistic",
    "text_and_paralanguage",
    "emotion",
    "background_sound",
)


def _truncate(text: str, limit: int = 80) -> str:
    text = str(text or "").strip().replace("\n", " ")
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def _safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _enabled_refinement_fields() -> list[str]:
    raw = os.getenv(
        "QWEN36_REFINEMENT_FIELDS",
        ",".join(DEFAULT_REFINEMENT_FIELDS),
    ).strip()
    if not raw:
        return []
    lowered = raw.lower()
    if lowered == "all":
        return list(PLANNED_FIELDS)
    if lowered == "none":
        return []
    requested = [item.strip() for item in raw.split(",") if item.strip()]
    valid = [field for field in PLANNED_FIELDS if field in requested]
    return valid


def _read_json_object(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def _write_json_object(data: dict, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _write_text(text: str, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _format_global_context(global_context: dict) -> str:
    if not global_context:
        return "无"
    lines = []
    for key, value in global_context.items():
        if value in (None, "", [], {}):
            continue
        if isinstance(value, list):
            value_text = "；".join(str(v) for v in value if str(v).strip())
        elif isinstance(value, dict):
            value_text = "；".join(
                f"{k}: {v}" for k, v in value.items() if v not in (None, "", [], {})
            )
        else:
            value_text = str(value).strip()
        if value_text:
            lines.append(f"- {key}: {value_text}")
    return "\n".join(lines) if lines else "无"


def _speaker_stats_text(
    segments: list[dict],
    dataspeech_by_key: dict[str, dict],
    emotion2vec_by_key: dict[str, dict] | None = None,
    pretrained_sed_by_key: dict[str, dict] | None = None,
) -> str:
    emotion2vec_by_key = emotion2vec_by_key or {}
    pretrained_sed_by_key = pretrained_sed_by_key or {}
    grouped: dict[str, list[dict]] = defaultdict(list)
    for rec in segments:
        grouped[str(rec.get("speaker", 0))].append(rec)

    lines = []
    for speaker in sorted(
        grouped.keys(), key=lambda x: int(x) if str(x).isdigit() else 0
    ):
        items = grouped[speaker]
        durations = []
        text_samples = []
        pitch_values = []
        rate_values = []
        emotion_votes = Counter()
        sed_events = Counter()

        for rec in items:
            durations.append(
                max(
                    0.0, float(rec.get("end", 0) or 0) - float(rec.get("start", 0) or 0)
                )
            )
            text_val = _truncate(rec.get("text", ""), 40)
            if text_val:
                text_samples.append(text_val)
            aux_ds = dataspeech_by_key.get(str(rec.get("key", "")), {})
            aux_e2v = emotion2vec_by_key.get(str(rec.get("key", "")), {})
            aux_sed = pretrained_sed_by_key.get(str(rec.get("key", "")), {})
            pitch = _safe_float(aux_ds.get("pitch_mean"))
            rate = _safe_float(aux_ds.get("speaking_rate"))
            emotion = str(aux_e2v.get("emotion", aux_e2v.get("label", ""))).strip()
            # pretrained_sed uses Paralingustic + Backgroundsound arrays
            sed_paralinguistic = aux_sed.get("Paralingustic") or []
            sed_background = aux_sed.get("Backgroundsound") or []
            if pitch is not None:
                pitch_values.append(pitch)
            if rate is not None:
                rate_values.append(rate)
            if emotion:
                emotion_votes[emotion] += 1
            for ev in sed_paralinguistic:
                label = str(ev.get("event_label", "")).strip()
                if label:
                    sed_events[label] += 1
            for ev in sed_background:
                label = str(ev.get("event_label", "")).strip()
                if label:
                    sed_events[label] += 1

        avg_duration = sum(durations) / len(durations) if durations else 0.0
        avg_pitch = sum(pitch_values) / len(pitch_values) if pitch_values else None
        avg_rate = sum(rate_values) / len(rate_values) if rate_values else None
        top_emotion = emotion_votes.most_common(3) if emotion_votes else []
        top_sed = sed_events.most_common(3) if sed_events else []
        sample_text = " / ".join(text_samples[:3]) or "无"
        line = (
            "- speaker={speaker} | segments={count} | avg_duration={avg_duration:.2f}s | "
            "pitch_mean={pitch} | speaking_rate={rate} | samples={samples}"
        ).format(
            speaker=speaker,
            count=len(items),
            avg_duration=avg_duration,
            pitch=f"{avg_pitch:.1f}" if avg_pitch is not None else "未知",
            rate=f"{avg_rate:.1f}" if avg_rate is not None else "未知",
            samples=sample_text,
        )
        if top_emotion:
            line += " | emotion2vec=" + ",".join(f"{e}({c})" for e, c in top_emotion)
        if top_sed:
            line += " | pretrained_sed=" + ",".join(f"{e}({c})" for e, c in top_sed)
        lines.append(line)
    return "\n".join(lines) if lines else "无"


def _timeline_preview_text(segments: list[dict], limit: int = 24) -> str:
    lines = []
    for idx, rec in enumerate(segments[:limit]):
        start = float(rec.get("start", 0) or 0)
        end = float(rec.get("end", 0) or 0)
        lines.append(
            f"- idx={idx} | speaker={rec.get('speaker', 0)} | {start:.2f}-{end:.2f}s | text={_truncate(rec.get('text', ''), 60)}"
        )
    if len(segments) > limit:
        lines.append(f"- ... 共 {len(segments)} 个片段，仅展示前 {limit} 个")
    return "\n".join(lines) if lines else "无"


def _field_contracts_text() -> str:
    lines = []
    for field in PLANNED_FIELDS:
        contract = FIELD_CONTRACTS[field]
        lines.append(f"### {field}")
        lines.append(f"- objective: {contract['objective']}")
        lines.append(f"- allowed_outputs: {contract['allowed_outputs']}")
        lines.append(f"- baseline_global_dependency: {contract['global_dependency']}")
        lines.append("- hard_constraints:")
        lines.extend(f"  - {item}" for item in contract["hard_constraints"])
        lines.append(f"- baseline_prompt_suffix: {contract['default_prompt_suffix']}")
    return "\n".join(lines)


def _build_planning_prompt(
    audio_path: str,
    segments: list[dict],
    global_context: dict,
    dataspeech_by_key: dict[str, dict],
    emotion2vec_by_key: dict[str, dict] | None = None,
    pretrained_sed_by_key: dict[str, dict] | None = None,
) -> str:
    total_duration = 0.0
    if segments:
        total_duration = max(float(rec.get("end", 0) or 0) for rec in segments)
    return (
        "你是一名音频标注规划专家。目标不是直接输出最终标签，而是为后续逐片段的 Qwen3-Omni 标注生成一份动态规划。\n\n"
        "你需要根据这条长音频的全局信息，判断每个维度真正需要特别关注的证据、风险和冲突处理策略。\n"
        "你的输出会被直接拼进后续 Qwen3-Omni 的 prompt，所以必须具体、可执行、保守、稳定。\n"
        "如果你输出模板化空话，例如‘优先关注当前片段中最直接、最可听见的证据’，将视为失败。每条 evidence_priority / auxiliary_priority / avoid 都必须结合这条样本的实际特征来写。\n\n"
        "后续逐片段标注的维度包括：" + "、".join(PLANNED_FIELDS) + "。\n\n"
        "请为每个维度输出以下键：\n"
        "- evidence_priority: 当前维度最应该优先听什么证据，建议 2-4 条；\n"
        "- auxiliary_priority: 可以如何利用 text / dataspeech / emotion2vec / pretrained_sed / 全局摘要做辅助交叉核验，建议 1-3 条；\n"
        "- **auxiliary_priority 字段专属先验引导**：以下字段在 speaker_stats 中有对应先验数据时，应优先引用：\n"
        + "".join(
            f"  - {field} → 若 speaker_stats 中 {src.split('（')[0]} 有数据，**建议**在 auxiliary_priority 中至少用 1 条说明如何用它做交叉核验\n"
            for field, src in FIELD_AUX_SOURCES.items()
        )
        + "- 若 speaker_stats 中该字段的先验数据为空，在 auxiliary_priority 中写明'当前无该先验数据，以听觉为准'即可。\n"
        "- 对于未在上表中列出的字段，auxiliary_priority 可以结合 text / dataspeech / 全局摘要中最相关的来源。\n"
        "- global_dependency: 只能从 forbidden / minimal / moderate / strong_non_binding 中选一个；\n"
        "- consistency_strategy: 如何在不压过当前片段证据的前提下保持同 speaker 的跨片段稳定性；\n"
        "- conflict_resolution: 当局部听感、全局摘要、dataspeech、转录文本互相冲突时应该如何裁决；\n"
        "- hard_constraints: 当前维度绝不能违反的硬约束，建议 2-5 条；\n"
        "- avoid: 当前维度最容易出现的误判或过拟合点，建议 2-4 条；\n"
        "- prompt_suffix: 一句最终可直接拼进 prompt 的强化提醒。\n\n"
        "严格原则：\n"
        "- 这是给逐片段标注器的规划，不是最终标签。\n"
        "- 全局信息只能作为先验提醒，不能覆盖当前片段的实际听感。\n"
        "- 如果某个维度本质上应以当前片段为准，就要明确压低全局依赖。\n"
        "- language 必须是强局部维度，应该倾向 forbidden 或 minimal，而不是 strong_non_binding。\n"
        "- environment 必须优先规划成‘根据空间反射、混响、持续底噪、远近感做保守判断’；若证据不足，应明确要求输出‘无’或宽泛环境，禁止因为声音很干、很近、很戏剧化就脑补成‘录音棚’、‘后期合成环境’、‘病房’等具体场景。\n"
        "- paralinguistic 必须以 precision 优先：只有独立、清晰、可重复确认的人声副语言事件才建议标注；轻微呼吸、句首吸气、句尾气流、正常停顿、问句上扬、沉重语义都不能单独当成副语言证据。\n"
        "- text_and_paralanguage 必须被 paralinguistic 结果强约束，且只能使用 schema 固定 XML 标签；禁止发明 [sfx]、[electronic_sfx]、[speaker_change]、[roleplay_tone] 等标签。\n"
        "- 纯背景声、电子音效、环境声不属于 text_and_paralanguage，不得为了补充听感而给 text 加任何 SFX 标签。\n"
        "- emotion / accent 可以参考跨片段稳定性，但冲突时仍优先当前片段。\n"
        "- evidence_priority 至少 2 条，且不能是抽象空话，必须点出当前样本里真正要听的线索，例如：句尾下沉、长停顿、安静底噪、单人独白、发音标准、无互动、无笑声等。\n"
        "- auxiliary_priority 至少 1 条，且要说明 text / dataspeech / emotion2vec / pretrained_sed / 全局摘要在这个维度上如何辅助，而不是泛泛说’可交叉核验’。\n"
        "- **emotion / background_sound / paralinguistic 的 auxiliary_priority 应优先引用其专属先验（emotion2vec / pretrained_sed），尤其当 speaker_stats 中有对应数据时；若数据为空则如实说明。**\n"
        "- auxiliary_priority 只能写’如何辅助判断’，不能提前写死最终标签结论。像’因此必须判为男声 / 中年 / zh’这类内容视为失败。\n"
        "- hard_constraints 必须写程序性约束，不能把先验直接写成不可推翻的答案。\n"
        "- prompt_suffix 只能是听觉提醒，不能直接给出最终标签答案。\n"
        "- 除 language 与 text_and_paralanguage 外，text 语义默认只可用于定位、引用/复述识别、结构分析，不能直接决定声学标签。\n"
        "- avoid 至少 2 条，且至少 1 条要直接针对这条样本的风险，比如‘不要把安静误判成无情绪’。\n"
        "- 输出必须是合法 JSON，不要解释，不要额外包裹 markdown。\n\n"
        "请严格输出如下 JSON 结构：\n"
        "{\n"
        '  "shared_guidance": "对所有维度共享的总体规划",\n'
        '  "field_plans": {\n'
        '    "gender": {\n'
        '      "evidence_priority": ["..."],\n'
        '      "auxiliary_priority": ["..."],\n'
        '      "global_dependency": "minimal",\n'
        '      "consistency_strategy": "...",\n'
        '      "conflict_resolution": "...",\n'
        '      "hard_constraints": ["..."],\n'
        '      "avoid": ["..."],\n'
        '      "prompt_suffix": "..."\n'
        "    }\n"
        "  }\n"
        "}\n\n"
        f"音频文件: {audio_path}\n"
        f"片段数量: {len(segments)}\n"
        f"覆盖时长(约): {total_duration:.2f} 秒\n\n"
        "Qwen3-Omni 对整段长音频的全局描述：\n"
        f"{_format_global_context(global_context)}\n\n"
        "按说话人聚合的已有信号：\n"
        f"{_speaker_stats_text(segments, dataspeech_by_key, emotion2vec_by_key, pretrained_sed_by_key)}\n\n"
        "片段时间线预览：\n"
        f"{_timeline_preview_text(segments)}\n\n"
        "各维度的静态任务契约（你必须在这些约束内做动态规划）：\n"
        f"{_field_contracts_text()}"
    )


def _normalize_list(value, fallback: str) -> list[str]:
    if isinstance(value, list):
        items = [str(v).strip() for v in value if str(v).strip()]
        return items or [fallback]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return [fallback]


def _normalize_field_plan(field: str, src: dict | None) -> dict:
    default_plan = default_field_plan(field)
    src = src if isinstance(src, dict) else {}
    normalized = {}
    normalized["evidence_priority"] = _normalize_list(
        src.get("evidence_priority"),
        default_plan["evidence_priority"][0],
    )
    normalized["auxiliary_priority"] = _normalize_list(
        src.get("auxiliary_priority"),
        default_plan["auxiliary_priority"][0],
    )
    global_dependency = str(
        src.get("global_dependency") or default_plan["global_dependency"]
    ).strip()
    if global_dependency not in {
        "forbidden",
        "minimal",
        "moderate",
        "strong_non_binding",
    }:
        global_dependency = default_plan["global_dependency"]
    normalized["global_dependency"] = global_dependency
    normalized["consistency_strategy"] = str(
        src.get("consistency_strategy") or default_plan["consistency_strategy"]
    ).strip()
    normalized["conflict_resolution"] = str(
        src.get("conflict_resolution") or default_plan["conflict_resolution"]
    ).strip()
    normalized["hard_constraints"] = _normalize_list(
        src.get("hard_constraints"),
        default_plan["hard_constraints"][0],
    )
    normalized["avoid"] = _normalize_list(
        src.get("avoid"),
        default_plan["avoid"][0],
    )
    normalized["prompt_suffix"] = str(
        src.get("prompt_suffix") or default_plan["prompt_suffix"]
    ).strip()
    return normalized


def _looks_generic(items: list[str], default_items: list[str]) -> bool:
    stripped = [str(x).strip() for x in items if str(x).strip()]
    if not stripped:
        return True
    if stripped == default_items:
        return True
    if len(stripped) == 1 and stripped[0] in GENERIC_SENTINELS:
        return True
    return False


def _needs_field_refinement(field: str, plan: dict) -> bool:
    default_plan = default_field_plan(field)
    if _looks_generic(
        plan.get("evidence_priority", []), default_plan["evidence_priority"]
    ):
        return True
    if _looks_generic(
        plan.get("auxiliary_priority", []), default_plan["auxiliary_priority"]
    ):
        return True
    if _looks_generic(plan.get("avoid", []), default_plan["avoid"]):
        return True
    if len(plan.get("hard_constraints", [])) <= 1:
        return True
    return False


def _build_field_refinement_prompt(
    field: str,
    audio_path: str,
    segments: list[dict],
    global_context: dict,
    dataspeech_by_key: dict[str, dict],
    current_plan: dict,
    emotion2vec_by_key: dict[str, dict] | None = None,
    pretrained_sed_by_key: dict[str, dict] | None = None,
) -> str:
    contract = FIELD_CONTRACTS[field]
    text_rule = field_text_usage_rule(field)
    extra_rules = FIELD_EXTRA_RULES.get(field, [])
    extra_rules_text = "".join(f"- {rule}\n" for rule in extra_rules)
    return (
        f"你正在补写维度 {field} 的动态标注规划。\n\n"
        "上一版规划过于模板化，缺少这条样本的具体线索。现在你只能输出这个维度的规划对象，必须写得具体。\n\n"
        "严格要求：\n"
        f"- 当前维度 objective: {contract['objective']}\n"
        f"- allowed_outputs: {contract['allowed_outputs']}\n"
        f"- baseline_global_dependency: {contract['global_dependency']}\n"
        f"- text_usage_rule: {text_rule}\n"
        "- evidence_priority 必须 2-4 条，每条都要点出当前样本里真正该听的线索，禁止写模板句。\n"
        "- auxiliary_priority 必须 1-3 条，优先说明该字段最相关的辅助源如何辅助校验。"
        + (
            f" 当前维度推荐辅助源: {FIELD_AUX_SOURCES[field]}"
            if field in FIELD_AUX_SOURCES
            else " 可酌情结合 text / dataspeech / 全局摘要中最相关的来源。"
        )
        + "\n"
        "- **若 speaker_stats 中有该先验数据，auxiliary_priority 请显式引用；若数据为空如实记录即可。**\n"
        "- auxiliary_priority 不能把先验写成最终答案；只能写’如何辅助校验’，不能写’因此必须判为某标签’。\n"
        "- hard_constraints 必须 2-5 条，至少 1 条来自静态契约，至少 1 条来自当前样本风险；不得写成‘必须输出男声/中年/zh’这类提前下结论的话。\n"
        "- avoid 必须 2-4 条，而且要写出当前样本里最容易发生的误判。\n"
        "- prompt_suffix 必须是一句可直接拼进最终 prompt 的听觉提醒，不能直接给出答案。\n"
        f"{extra_rules_text}"
        "- 不要输出任何解释，只输出该字段的合法 JSON 对象。\n\n"
        f"音频文件: {audio_path}\n"
        f"片段数量: {len(segments)}\n\n"
        "整段长音频全局描述：\n"
        f"{_format_global_context(global_context)}\n\n"
        "按说话人聚合的已有信号：\n"
        f"{_speaker_stats_text(segments, dataspeech_by_key, emotion2vec_by_key, pretrained_sed_by_key)}\n\n"
        "片段时间线预览：\n"
        f"{_timeline_preview_text(segments, limit=16)}\n\n"
        "上一版（过于泛化）的规划：\n"
        f"{json.dumps(current_plan, ensure_ascii=False, indent=2)}\n\n"
        "请只输出如下 JSON 对象：\n"
        "{\n"
        '  "evidence_priority": ["...", "..."],\n'
        '  "auxiliary_priority": ["..."],\n'
        '  "global_dependency": "minimal",\n'
        '  "consistency_strategy": "...",\n'
        '  "conflict_resolution": "...",\n'
        '  "hard_constraints": ["...", "..."],\n'
        '  "avoid": ["...", "..."],\n'
        '  "prompt_suffix": "..."\n'
        "}"
    )


def _contains_forbidden_text_and_paralanguage_marker(text: str) -> bool:
    lowered = str(text or "").lower()
    return any(marker in lowered for marker in TEXT_AND_PARALANGUAGE_FORBIDDEN_MARKERS)


def _dedupe_keep_order(items: list[str]) -> list[str]:
    seen = set()
    output = []
    for item in items:
        key = str(item).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        output.append(key)
    return output


def _sanitize_field_plan(field: str, plan: dict) -> dict:
    plan = dict(plan)
    if field == "paralinguistic":
        hard_constraints = list(plan.get("hard_constraints", []))
        hard_constraints.extend(
            [
                "只有当前片段中存在独立、清晰、可重复确认的人声副语言事件时才标注；不能仅凭情绪沉重、停顿、轻微换气或句尾气流推断。",
                "轻微呼吸、轻微吸气、普通换气、句间停顿默认不标注；除非它们明显独立于正文、音量突出且可稳定复核。",
                "不要把纯语气态度、角色扮演风格、背景电子音效当作副语言事件。",
                "正常问句语调、感叹语调、俏皮/挑衅口气本身不等于疑问、惊讶、不满等副语言标签。",
                "文本里的‘嘿嘿’‘啊’‘哦’‘哈’等若被正常说出且仍属于可懂话语内容，不自动视为笑声、叹气或迟疑。",
            ]
        )
        avoid = list(plan.get("avoid", []))
        avoid.extend(
            [
                "不要把普通问句上扬、俏皮腔调、沉重语义、长停顿或文本里的语气词直接误判成疑问、笑声、叹气。",
                "不要因为想提高召回率，就把边缘性的呼吸感、句首吸气、尾音泄气、配乐氛围扩写成副语言事件。",
            ]
        )
        prompt_suffix = str(plan.get("prompt_suffix") or "").strip()
        if not prompt_suffix:
            prompt_suffix = "请只在听到独立、清晰、可重复确认的人声副语言事件时才标注；普通换气、停顿、问句上扬和沉重语义都不要当成副语言。"
        plan["hard_constraints"] = _dedupe_keep_order(hard_constraints)
        plan["avoid"] = _dedupe_keep_order(avoid)
        plan["prompt_suffix"] = prompt_suffix
        return plan

    if field == "environment":
        hard_constraints = list(plan.get("hard_constraints", []))
        hard_constraints.extend(
            [
                "优先输出可听觉验证的宽泛环境结论，如‘无’、‘安静室内’、‘轻微混响’；没有稳定声学证据时不得补充具体场景名。",
                "不能因为声音很干、贴耳、戏剧化或带明显表演感，就直接推断为‘录音棚’、‘后期合成环境’或其他制作场景。",
                "不能把文本主题、角色关系、配乐氛围、背景音效内容直接映射成物理环境。",
            ]
        )
        avoid = list(plan.get("avoid", []))
        avoid.extend(
            [
                "不要把‘声音干净’误写成‘录音棚’，也不要把‘带音效/配乐’误写成‘后期合成环境’。",
                "不要为了丰富描述而从医院、走廊、卧室、户外等具体地点里硬选一个。",
            ]
        )
        prompt_suffix = str(plan.get("prompt_suffix") or "").strip()
        if not prompt_suffix:
            prompt_suffix = "请只根据混响、空间反射、持续底噪和远近感做保守环境判断；证据不足时输出无或宽泛环境，不要脑补具体场景。"
        plan["hard_constraints"] = _dedupe_keep_order(hard_constraints)
        plan["avoid"] = _dedupe_keep_order(avoid)
        plan["prompt_suffix"] = prompt_suffix
        return plan

    if field == "text_and_paralanguage":
        for key in (
            "evidence_priority",
            "auxiliary_priority",
            "hard_constraints",
            "avoid",
        ):
            items = [
                item
                for item in plan.get(key, [])
                if not _contains_forbidden_text_and_paralanguage_marker(item)
            ]
            plan[key] = _dedupe_keep_order(items)

        if not plan.get("evidence_priority"):
            plan["evidence_priority"] = [
                "先根据已确认的 paralinguistic 结果决定是否插标签；若没有明确人声副语言事件，就保持原文。",
                "只为能在当前片段中定位到的人声副语言事件插入标签，不为电子音效、环境声或角色切换造标签。",
            ]
        if not plan.get("auxiliary_priority"):
            plan["auxiliary_priority"] = [
                "可利用 text 仅定位标签插入位置，但不能据文本语义臆造副语言或 SFX 标签。"
            ]

        hard_constraints = list(plan.get("hard_constraints", []))
        hard_constraints.extend(
            [
                "只能使用 schema 允许的 XML 标签，禁止发明 [sfx]、[electronic_sfx]、[speaker_change]、[roleplay_tone]、[dramatic_pause] 等标签。",
                "电子音效、环境声、背景 SFX 不属于 text_and_paralanguage，不得插入任何标签。",
                "若 paralinguistic 为无，必须原样输出 text；只有与文本对应的人声副语言事件才可插标签。",
                "普通问句语调、感叹语调、俏皮/挑衅语气不应单独插成标签；文本里的‘嘿嘿’‘啊’‘哦’等正常语气词默认保留原文。",
            ]
        )
        avoid = list(plan.get("avoid", []))
        avoid.extend(
            [
                "不要发明方括号标签或场景标签。",
                "不要把游戏音效、背景 SFX、speaker 切换、角色扮演语气写成 text_and_paralanguage。",
                "不要把普通问句上扬或文本里的语气词直接改写成 <疑问>、<笑声>、<叹气> 等标签。",
            ]
        )
        prompt_suffix = str(plan.get("prompt_suffix") or "").strip()
        if (
            _contains_forbidden_text_and_paralanguage_marker(prompt_suffix)
            or not prompt_suffix
        ):
            prompt_suffix = "请只为已确认的人声副语言事件插入 schema 固定 XML 标签；电子音效、环境声和背景 SFX 一律不要加标签。"
        plan["hard_constraints"] = _dedupe_keep_order(hard_constraints)
        plan["avoid"] = _dedupe_keep_order(avoid)
        plan["prompt_suffix"] = prompt_suffix
        return plan

    return plan


def _normalize_plan(raw: dict) -> dict:
    plan = {
        "shared_guidance": str(
            raw.get("shared_guidance") or PLAN_DEFAULT["shared_guidance"]
        ).strip(),
        "field_plans": {},
    }
    raw_fields = (
        raw.get("field_plans") if isinstance(raw.get("field_plans"), dict) else {}
    )
    for field in PLANNED_FIELDS:
        src = raw_fields.get(field) if isinstance(raw_fields.get(field), dict) else {}
        field_plan = _normalize_field_plan(field, src)
        plan["field_plans"][field] = _sanitize_field_plan(field, field_plan)
    return plan


def stage_prompt_plan(
    audio_path: str,
    segments_jsonl: Path,
    output_json: Path,
    qwen36_model: str = DEFAULT_QWEN36_MODEL,
    global_context_json: Path | None = None,
    dataspeech_jsonl: Path | None = None,
    vox_jsonl: Path | None = None,
    emotion2vec_jsonl: Path | None = None,
    pretrained_sed_jsonl: Path | None = None,
    base_url: str | None = None,
):
    audio_name = Path(audio_path).name
    print(f"\n[Stage 8] Qwen3.6 dynamic prompt planning for {audio_name} ...")
    segments = read_jsonl(segments_jsonl)
    global_context = _read_json_object(global_context_json)
    dataspeech_by_key = {
        str(rec.get("key", "")): rec
        for rec in (
            read_jsonl(dataspeech_jsonl)
            if dataspeech_jsonl and dataspeech_jsonl.exists()
            else []
        )
        if rec.get("key")
    }
    # vox 先验已整体移除:vox_jsonl 参数仅为兼容保留,不再加载。
    del vox_jsonl
    emotion2vec_by_key = {
        str(rec.get("audio_id") or rec.get("key", "")): rec
        for rec in (
            read_jsonl(emotion2vec_jsonl)
            if emotion2vec_jsonl and emotion2vec_jsonl.exists()
            else []
        )
        if rec.get("audio_id") or rec.get("key")
    }
    pretrained_sed_by_key = {
        str(rec.get("key", "")): rec
        for rec in (
            read_jsonl(pretrained_sed_jsonl)
            if pretrained_sed_jsonl and pretrained_sed_jsonl.exists()
            else []
        )
        if rec.get("key")
    }

    prompt = _build_planning_prompt(
        audio_path, segments, global_context,
        dataspeech_by_key,
        emotion2vec_by_key, pretrained_sed_by_key,
    )
    resolved_base_url = base_url or os.getenv(
        "OPENAI_BASE_URL", "http://localhost:8000/v1"
    )
    print(f"  [{audio_name}] Connecting to Qwen3.6 via {resolved_base_url}")
    client = create_openai_client(base_url=resolved_base_url)
    content = request_chat_completion(
        client,
        model=qwen36_model,
        prompt=prompt,
        max_tokens=4096,
        temperature=0.2,
        top_p=0.9,
    )
    parsed = parse_json_object(content)
    normalized = _normalize_plan(parsed)

    refinement_candidates = _enabled_refinement_fields()
    print(
        f"  [{audio_name}] Refinement fields: {', '.join(refinement_candidates) if refinement_candidates else 'none'}"
    )

    refined_fields = []
    refinement_raw = {}
    for field in refinement_candidates:
        field_plan = normalized["field_plans"][field]
        if not _needs_field_refinement(field, field_plan):
            continue
        refine_prompt = _build_field_refinement_prompt(
            field,
            audio_path,
            segments,
            global_context,
            dataspeech_by_key,
            field_plan,
            emotion2vec_by_key=emotion2vec_by_key,
            pretrained_sed_by_key=pretrained_sed_by_key,
        )
        refine_text = request_chat_completion(
            client,
            model=qwen36_model,
            prompt=refine_prompt,
            max_tokens=1024,
            temperature=0.2,
            top_p=0.9,
        )
        refinement_raw[field] = refine_text
        refined_obj = parse_json_object(refine_text)
        normalized["field_plans"][field] = _normalize_field_plan(field, refined_obj)
        refined_fields.append(field)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    _write_json_object(normalized, output_json)
    debug_dir = output_json.parent
    _write_text(content, debug_dir / "qwen36_label_plan_raw.txt")
    _write_json_object(
        {
            "refined_fields": refined_fields,
            "refinement_raw": refinement_raw,
        },
        debug_dir / "qwen36_label_plan_debug.json",
    )
    print(f"  [{audio_name}] Dynamic prompt plan written to {output_json}")
    return normalized


def main():
    parser = argparse.ArgumentParser(
        description="Generate dynamic labeling plan with Qwen3.6"
    )
    parser.add_argument("--audio", required=True, help="Original long audio path")
    parser.add_argument("--segments-jsonl", required=True, help="segments.jsonl path")
    parser.add_argument("--output-file", required=True, help="Output JSON path")
    parser.add_argument(
        "--global-context-json",
        required=True,
        help="Global context JSON from Qwen3-Omni",
    )
    parser.add_argument("--dataspeech-jsonl", help="Optional dataspeech JSONL")
    parser.add_argument("--vox-jsonl", help="Optional vox JSONL")
    parser.add_argument("--emotion2vec-jsonl", help="Optional emotion2vec JSONL")
    parser.add_argument("--pretrained-sed-jsonl", help="Optional pretrained_sed JSONL")
    parser.add_argument("--qwen36-model", default=DEFAULT_QWEN36_MODEL)
    parser.add_argument(
        "--base-url", default=os.getenv("OPENAI_BASE_URL", "http://localhost:8000/v1")
    )
    args = parser.parse_args()

    os.environ.setdefault("OPENAI_BASE_URL", args.base_url)
    os.environ.setdefault("OPENAI_API_KEY", "EMPTY")

    stage_prompt_plan(
        audio_path=args.audio,
        segments_jsonl=Path(args.segments_jsonl),
        output_json=Path(args.output_file),
        qwen36_model=args.qwen36_model,
        global_context_json=Path(args.global_context_json),
        dataspeech_jsonl=Path(args.dataspeech_jsonl) if args.dataspeech_jsonl else None,
        vox_jsonl=Path(args.vox_jsonl) if args.vox_jsonl else None,
        emotion2vec_jsonl=Path(args.emotion2vec_jsonl) if args.emotion2vec_jsonl else None,
        pretrained_sed_jsonl=Path(args.pretrained_sed_jsonl) if args.pretrained_sed_jsonl else None,
        base_url=args.base_url,
    )


if __name__ == "__main__":
    main()
