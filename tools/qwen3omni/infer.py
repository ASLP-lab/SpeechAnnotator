import argparse
import gc
import importlib
import json
import logging
import os
import re
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# vLLM forks workers by default in some environments. If CUDA has been touched
# in the parent process, forked workers fail with "Cannot re-initialize CUDA".
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import librosa
import torch
from qwen_omni_utils import process_mm_info
from tqdm import tqdm

from tools.qwen3omni.planner_contracts import default_field_plan
from tools.qwen3omni.record_utils import (
    record_global_context as _record_global_context,
    record_label_plan as _record_label_plan,
    speaker_chain_key as _speaker_chain_key,
)
from tools.qwen3omni.runtime_config import (
    omni_enable_thinking,
    omni_gpu_memory_utilization,
    omni_host_chunk,
    omni_input_workers,
    omni_limit_mm_per_prompt,
    omni_max_num_batched_tokens,
    omni_max_num_seqs,
    omni_merge_fields_enabled,
    omni_moe_backend,
)
from tools.qwen3omni.warm_cache import omni_keep_warm_between_stages, store_warm_engine

from tools.common import DEFAULT_QWEN_OMNI_MODEL
DEFAULT_MODEL_PATH = DEFAULT_QWEN_OMNI_MODEL

from tools.qwen3omni.field_subset import (
    fields_for_item,
    item_wants_field,
    needs_speaker_history,
    partition_fields,
)
from tools.qwen3omni.fields import (
    FOLLOWUP_FIELDS,
    LANGUAGE_FIELDS,
    OUTPUT_FIELDS,
    PRIOR_FIELDS,
    TEXT_FIELDS,
)

DEFAULT_VALUES = {
    "language": "unknown",
    "text_and_paralanguage": "",
    "background_sound": "无",
    "environment": "无",
    "gender": "未知",
    "age": "未知",
    "pitch": "音高特征不明显",
    "speed": "语速特征不明显",
    "emotion": "情绪不明显（极弱）",
    "accent": "口音不明显，接近标准普通话",
    "tone": "语气平稳，以陈述为主",
    "rhythm": "节奏平稳，停顿自然",
    "texture": "音色清晰，质感自然",
    "pronunciation": "发音清晰，咬字自然",
    "paralinguistic": "无",
}

PARALINGUISTIC_LABELS = {
    "呼吸",
    "吸鼻",
    "笑声",
    "哭声",
    "咳嗽",
    "清嗓",
    "打喷嚏",
    "叹气",
    "倒吸气",
    "打鼾",
    "哈欠",
    "鼓掌",
    "吹口哨",
    "哼唱",
    "嘘声",
    "嘶声",
    "咂嘴",
    "呻吟",
    "迟疑",
    "确认",
    "不满",
    "惊讶",
    "疑问",
}

TEXT_PARALANGUAGE_TAGS = {f"<{label}>" for label in PARALINGUISTIC_LABELS}
RESTRICTED_PARALINGUISTIC_LABELS = {"疑问", "不满"}

ATTRIBUTE_DEFINITIONS = {
    "language": (
        "只输出 language 这一个键。请根据当前片段实际口语语言输出 ISO 639-1 代码，"
        "例如 zh、en、ja。不能根据整段音频主题推断，只能基于当前片段。"
    ),
    "text_and_paralanguage": (
        "只输出 text_and_paralanguage 这一个键。"
        + (
            os.getenv("ASR_REFINE_ENABLED", "") == "1"
            and "**请基于音频修正参考转录中明显的同音字、近音字、漏字、多字错误，确保文本与音频实际内容一致。**"
            or "**必须完整输出参考文本的全部内容，一字不差。**"
        )
        + "在此基础上，基于已经推理出的 paralinguistic 结果，在合适位置插入可听见的人声副语言事件标签。"
        "标签只能从以下列表中选择：<呼吸>、<吸鼻>、<笑声>、<哭声>、<咳嗽>、<清嗓>、<打喷嚏>、"
        "<叹气>、<倒吸气>、<打鼾>、<哈欠>、<鼓掌>、<吹口哨>、<哼唱>、<嘘声>、<嘶声>、<咂嘴>、"
        "<呻吟>、<迟疑>、<确认>、<不满>、<惊讶>、<疑问>。"
        "禁止发明任何额外标签，如 [sfx]、[electronic_sfx]、[speaker_change]、[roleplay_tone] 等。"
        "电子音效、环境声、背景 SFX 不属于 text_and_paralanguage，不得插入任何标签。"
        "普通问句语调、感叹语调、俏皮/挑衅语气不应单独插成标签；文本里的‘嘿嘿’‘啊’‘哦’等正常语气词默认保留原文。"
        "如果 paralinguistic 为”无”或没有明确人声副语言事件，必须原样输出参考文本，不得添加任何标签也不得删减任何内容。"
        "【严重警告】文本中提到的动作描述（如“拍手”“欢呼”“咳嗽”）不构成插入副语言标签的依据。"
        "只有当 paralinguistic 字段明确标注了该事件，且音频中稳定听到了对应的副语言声音时，才能插入对应标签。"
        "严禁因为文本语义暗示了某种声音就给文本添加标签——这是本字段最常见的误标来源。"
        "【严重警告】严禁删减、省略、改写参考文本的任何部分。输出必须是完整的参考文本 + 可选副语言标签，不能比原文短。"
    ),
    "background_sound": (
        "只输出 background_sound 这一个键。描述当前片段中可听到的非语音背景声，"
        "例如“微弱鸟鸣”“持续的引擎轰鸣”。若无明显背景声，必须填写“无”。"
    ),
    "environment": (
        "只输出 environment 这一个键。基于混响、回声、空间感和底噪判断物理环境。"
        "如果缺乏可验证听觉线索，必须填写“无”，不要为了丰富描述而猜测。"
        "不要仅因为声音干净、近讲、无背景噪声或录音质量好就输出“安静室内”；"
        "只有听到稳定可复核的房间反射、空间混响或持续室内底噪时，才允许输出室内类环境描述。"
    ),
    "gender": (
        "只输出 gender 这一个键。请基于声音的音色、共鸣特性与音高范围判断声音性别，"
        "只能从“男声”“女声”“未知”中选择。若证据不足，输出“未知”。"
    ),
    "age": (
        "只输出 age 这一个键。请基于声音成熟度、气息控制、音高稳定性判断年龄段，"
        "只能从“儿童”“少年”“青年”“中年”“老年”“未知”中选择。"
        "必须依据当前片段的实际听觉证据判断，禁止套用任何先验分布；"
        "证据不足时输出“未知”，不得默认输出“中年”。"
    ),
    "pitch": (
        "只输出 pitch 这一个键。描述当前片段语音的整体音高水平及变化特征，"
        "例如“低沉且带下降语调”“整体音高中等，句尾略有上扬”“音高偏高且波动明显”。"
    ),
    "speed": (
        "只输出 speed 这一个键。描述当前片段语音的语速与流畅度，"
        "例如“语速较快且音节推进紧凑”“语速偏慢，句间停顿较长”“句内语速适中，表达流畅”。"
    ),
        "emotion": (
        "只输出 emotion 这一个键。描述当前片段说话人自身的**情感状态**及其强度。"
        "情绪是说话人内在感受的声学表达——只能基于语调、力度、颤抖、气息紧张度、音高波动等听觉线索判断。"
        "格式：'情绪描述（强度）'，强度从极弱/较弱/中等/较强/极强中选一。"
        "情绪应以基础情绪词为核心：开心/高兴、悲伤/难过、愤怒/生气、恐惧/害怕、惊讶/吃惊、厌恶/嫌弃、紧张/焦虑、平静/中性。允许在此基础上叠加修饰形成复合描述，如'压抑的悲伤（较强）'、'克制的愤怒（中等）'、'略带紧张的期待（较弱）'、'疲惫的平静（极弱）'。"
        "**【不是情绪】严禁写入 emotion 的内容**："
        "- 语气/态度（属于 tone）：作为独立标签的'调侃'、'讽刺'、'严肃'、'温柔'、'生硬'、'无奈'"
        "- 言语行为：'陈述'、'叙述'、'答应'、'提问'、'命令'、'请求'、'宣告'"
        "- 无听感证据的认知状态：'思考'、'回忆'、'判断'"
        "- 副语言（属于 paralinguistic）：'笑声'、'哭声'、'叹气'"
        "**【判断方法】** 1) arousal（高低）+ valence（正负）→ 定位基础情绪 2) 声学强度定级 3) 可叠加修饰副词（'轻微的''极度的''压抑的''疲惫的'等）4) 听不出→'情绪不明显（极弱）' 5) 旁白读稿→'平静（极弱）'"
        "【严重警告】说话内容中出现的情绪词（如'高兴''伤心''生气'）不代表说话人自身的情绪状态。旁白平静陈述'某人高兴'时→'平静（极弱）'。文本语义情绪与声音情绪不一致时，以声音情绪为准。"
        "请优先参考 emotion2vec 纯声学结果做交叉验证——如果 emotion2vec 为中立/中性但文本含强烈情绪词，必须优先声学证据。"
    ),
    "accent": (
        "只输出 accent 这一个键。请尽可能具体描述说话人的口音，例如“标准普通话”、"
        "“带轻微南方口音的普通话”。若口音不明显，请使用最宽泛且可听觉验证的描述。"
    ),
    "tone": (
        "只输出 tone 这一个键。描述说话人的语调显示出的态度与立场，例如“低沉恳切的劝说语气”、"
        "“平稳克制的陈述语气”。"
    ),
    "rhythm": (
        "只输出 rhythm 这一个键。描述语音的韵律模式，例如“缓慢且句间停顿明显”、"
        "“节奏平稳，重音分布均匀”。"
    ),
    "texture": (
        "只输出 texture 这一个键。描述语音的音色与质感，例如“低沉略带沙哑”、"
        "“清晰且带轻微气声”。不得加入情绪或态度解读。"
    ),
    "pronunciation": (
        "只输出 pronunciation 这一个键。描述发音清晰度与咬字特征，例如“咬字清晰且尾音自然”、"
        "“部分字词拖长但可懂度高”。仅关注语音可懂度。"
    ),
    "paralinguistic": (
        "只输出 paralinguistic 这一个键。从以下标签列表中选择当前片段中独立、清晰、可稳定复核的人声副语言事件，"
        "多个事件用顿号分隔，例如”笑声、叹气”。"
        "可选标签：呼吸、吸鼻、笑声、哭声、咳嗽、清嗓、打喷嚏、叹气、倒吸气、打鼾、哈欠、鼓掌、"
        "吹口哨、哼唱、嘘声、嘶声、咂嘴、呻吟、迟疑、确认、不满、惊讶、疑问。"
        "轻微的呼吸声、轻微吸气、普通换气、句首吸气、句尾气流等正常生理性气息不应标注。"
        "只有当某个副语言事件能脱离正文单独听到，且不会被正常说话、语气词、标点或语义氛围解释掉时，才允许标注；宁可漏标也不要误标。"
        "不要把正常问句语调、感叹语调、俏皮/挑衅口气、气声、哭腔、笑腔、反问、戏谑、夸张朗读当作副语言标签。"
        "其中‘疑问’和‘不满’必须按近乎禁用处理：只有在脱离正文后仍能单独听到、且明确不是普通问句/反问/责备/讽刺语气时才允许标注；绝大多数情况下应输出“无”。"
        "文本里的‘嘿嘿’‘啊’‘哦’‘哈’‘呜哇’等若只是被正常说出、仍属于可懂话语内容，不自动视为笑声、叹气、哭声或迟疑。"
        "不要把纯语气态度、角色扮演风格、背景电子音效、配乐氛围当作副语言事件。"
        "如果输出任何不在上述列表内的标签，将视为错误；如果无法稳定判断，必须填写”无”。"
    ),
}
SYSTEM_PROMPT = (
    "你是一位经过专门训练的副语言分析专家。你只能基于当前音频片段的听觉信号进行标注，"
    "不得引用无法通过声音感知的信息，不确定时使用最宽泛合理描述。"
)


def load_jsonl(input_path: Path) -> list[dict]:
    with open(input_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_jsonl_by_key(input_path: Path | None, key_field: str = "key") -> dict[str, dict]:
    if input_path is None or not input_path.exists():
        return {}
    return {
        str(record.get(key_field, "")): record
        for record in load_jsonl(input_path)
        if record.get(key_field)
    }


def attach_auxiliary_features(
    records: list[dict],
    dataspeech_by_key: dict[str, dict],
    vox_by_key: dict[str, dict],
    emotion2vec_by_key: dict[str, dict] | None = None,
    pretrained_sed_by_key: dict[str, dict] | None = None,
) -> list[dict]:
    enriched = []
    for record in records:
        item = dict(record)
        key = str(item.get("key", ""))
        if key in dataspeech_by_key:
            item["_dataspeech"] = dataspeech_by_key[key]
        if key in vox_by_key:
            item["_vox"] = vox_by_key[key]
        if emotion2vec_by_key and key in emotion2vec_by_key:
            item["_emotion2vec"] = emotion2vec_by_key[key]
        if pretrained_sed_by_key and key in pretrained_sed_by_key:
            item["_pretrained_sed"] = pretrained_sed_by_key[key]
        enriched.append(item)
    return enriched


def load_json_object(input_path: Path | None) -> dict:
    if input_path is None or not input_path.exists():
        return {}
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def _stringify_prompt_value(value) -> str:
    if value in (None, "", [], {}):
        return ""
    if isinstance(value, list):
        return "；".join(str(v).strip() for v in value if str(v).strip())
    if isinstance(value, dict):
        return "；".join(
            f"{k}: {_stringify_prompt_value(v)}"
            for k, v in value.items()
            if _stringify_prompt_value(v)
        )
    return str(value).strip()


def build_global_context_text(global_context: dict | None) -> str:
    if not global_context:
        return "无"
    lines = []
    for key, value in global_context.items():
        text = _stringify_prompt_value(value)
        if text:
            lines.append(f"- {key}: {text}")
    return "\n".join(lines) if lines else "无"


def build_dynamic_plan_text(label_plan: dict | None, field: str) -> str:
    default_plan = default_field_plan(field)
    if not label_plan:
        label_plan = {
            "shared_guidance": "仅把全局信息当作先验提醒，最终仍以当前片段听觉为准。",
            "field_plans": {field: default_plan},
        }
    lines = []
    shared = _stringify_prompt_value(label_plan.get("shared_guidance"))
    if shared:
        lines.append(f"- shared_guidance: {shared}")

    field_plans = (
        label_plan.get("field_plans")
        if isinstance(label_plan.get("field_plans"), dict)
        else {}
    )
    field_plan = (
        field_plans.get(field)
        if isinstance(field_plans.get(field), dict)
        else default_plan
    )
    for key in (
        "evidence_priority",
        "auxiliary_priority",
        "global_dependency",
        "consistency_strategy",
        "conflict_resolution",
        "hard_constraints",
        "avoid",
        "prompt_suffix",
    ):
        text = _stringify_prompt_value(field_plan.get(key))
        if text:
            lines.append(f"- {key}: {text}")
    return "\n".join(lines) if lines else "无"


def build_auxiliary_context(item: dict, field: str) -> str:
    if field == "language":
        return "无"

    if field == "text_and_paralanguage":
        paralinguistic = item.get("paralinguistic", "无")
        return (
            f"paralinguistic 推理结果（参考信息）:\n- paralinguistic: {paralinguistic}"
        )

    lines = []
    dataspeech = item.get("_dataspeech") or {}

    if dataspeech:
        lines.append("dataspeech 辅助特征（仅作参考，最终以音频听感为准）:")
        for name in (
            "pitch_mean",
            "pitch_std",
            "speaking_rate",
            "loudness",
            "energy_mean",
            "energy_std",
        ):
            if name in dataspeech:
                lines.append(f"- {name}: {dataspeech.get(name)}")

    # vox 先验已整体移除:vox_profile 的性别/年龄是外部模型的预测,
    # 不再喂给任何字段的标注提示词。性别/年龄只依据当前片段听觉证据判断。

    if field not in PRIOR_FIELDS:
        priors = [
            f"{name}: {item.get(name)}" for name in PRIOR_FIELDS if item.get(name)
        ]
        if priors:
            lines.append("已由 qwen3omni 先验判断出的核心声学属性:")
            lines.extend(f"- {prior}" for prior in priors)

    if field == "accent" and item.get("_prev_accent"):
        lines.append(
            f"同一说话人上一片段的 accent 标注（仅作参考）: {item['_prev_accent']}"
        )

    if field == "emotion":
        if item.get("_prev_emotion"):
            lines.append(
                f"同一说话人上一片段的 emotion 标注（仅作参考）: {item['_prev_emotion']}"
            )
        e2v = item.get("_emotion2vec") or {}
        if e2v.get("emotion"):
            e2v_label = e2v.get("emotion", "")
            e2v_score = e2v.get("emotion_score")
            lines.append("emotion2vec 纯声学情绪分类结果（基于纯音频的独立信号，不受文本语义影响）:")
            lines.append(f"- emotion: {e2v_label}")
            if e2v_score is not None:
                lines.append(f"- confidence_score: {e2v_score}")
            lines.append("  **自检要求**: 在给出你的情绪判断之前，请先列出你听到的具体声学证据：")
            lines.append("    1) 音高变化趋势（上扬/下沉/平稳）")
            lines.append("    2) 力度强弱（重音、爆破音、气息力度）")
            lines.append("    3) 语速变化（加速/减速/均匀）")
            lines.append("    4) 音色线索（紧张、松弛、沙哑、明亮等）")
            lines.append("  **如果你的判断与 emotion2vec 不一致，上述声学证据必须足够具体才能推翻纯声学模型的结论。不要仅凭文本语义（如台词中有'大喊'、'痛哭'等词）推断情绪。**")

    if field == "paralinguistic":
        sed = item.get("_pretrained_sed") or {}
        sed_events = sed.get("Paralingustic") or []
        if sed_events:
            lines.append("pretrained_sed 纯声学事件检测结果（基于纯音频的独立信号，不受文本语义影响）:")
            sed_desc = "；".join(
                f"{e.get('event_label', '')} ({e.get('onset', 0):.2f}-{e.get('offset', 0):.2f}s)"
                for e in sed_events[:5]
            )
            lines.append(f"- detected_events: {sed_desc}")
            lines.append("  **自检要求**: 标注副语言事件时，必须确认当前片段中确实能**脱离正文独立听到**该声音事件。")
            lines.append("    如果你的判断与 pretrained_sed 不一致（如你标了'笑声'但 pretrained_sed 未检出），请再次确认：你听到的究竟是独立的非语义人声事件，还是只是文本台词中的语气词/角色扮演？")
        else:
            lines.append("pretrained_sed 纯声学事件检测：未检出任何副语言事件。")
            lines.append("  **提醒**: 这并不意味着一定没有副语言事件，但如果你要标注任何副语言标签，请确保该事件能**脱离正文独立听到**，而不是被文本语义（如台词中的'哈哈'、'唉'）或角色扮演语气误导。")

    if field == "background_sound":
        sed = item.get("_pretrained_sed") or {}
        bs_events = sed.get("Backgroundsound") or []
        if bs_events:
            lines.append("pretrained_sed 纯声学背景声检测结果（基于纯音频的独立信号，不受文本语义影响）:")
            bs_desc = "；".join(
                f"{e.get('event_label', '')} ({e.get('onset', 0):.2f}-{e.get('offset', 0):.2f}s)"
                for e in bs_events[:5]
            )
            lines.append(f"- background_events: {bs_desc}")
            lines.append("  **自检要求**: 请逐项确认上述事件是否在当前片段中实际可闻。不要将文本描述的场景音效（如'爆炸'、'剑气'）脑补为背景声。")
        else:
            lines.append("pretrained_sed 纯声学背景声检测：未检出任何背景声事件。")
            lines.append("  **提醒**: 如果你认为有背景声（如音乐、底噪、环境音），请确认它们确实可以**在当前音频中听到**，而不是被文本描述的场景（如'竞技场'、'战场'）暗示出来的。尤其注意：不要因为听到了语音就把'干净的人声'误判为'安静室内'等环境推断。")

    return "\n".join(lines) if lines else "无"


def write_jsonl(records: list[dict], output_path: Path):
    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_prompt(
    item: dict,
    field: str,
    global_context: dict | None = None,
    label_plan: dict | None = None,
) -> str:
    global_context = _record_global_context(item, global_context)
    label_plan = _record_label_plan(item, label_plan)
    text = item.get("text", "")
    definition = ATTRIBUTE_DEFINITIONS[field]
    global_context_text = build_global_context_text(global_context)
    dynamic_plan_text = build_dynamic_plan_text(label_plan, field)
    auxiliary_context = build_auxiliary_context(item, field)
    text_block = f"参考转录（仅用于定位）:\ntext: {text}\n" if text else ""
    if field in ("accent", "emotion"):
        context_constraint = "- 若辅助信息中提供了同一说话人上一片段的参考标注，可结合该参考判断连续性或变化，但最终以当前片段听感为准。"
    else:
        context_constraint = '- 不要使用"与上一句相比"等依赖上下文的说法。'
    return f"""
请分析当前短音频片段，并只输出一个合法 JSON 对象。

{text_block}
整段长音频的全局信号（仅作先验提醒，不能覆盖当前片段的实际听觉证据）：
{global_context_text}

针对当前维度的动态标注规划（仅作任务规划，最终仍以当前片段可听证据为准）：
{dynamic_plan_text}

辅助信息：
{auxiliary_context}

标注任务：
{definition}

约束：
- JSON 对象必须且只能包含 "{field}" 这一个键。
- 字段值必须是简体中文短语，避免只写"中等""正常""标准"这类过泛词。
- 全局信号和动态规划只能帮助你决定“要特别注意什么”，不能替代当前片段中的真实听觉证据。
{context_constraint}
- 不要输出 Markdown，不要输出解释，只输出 JSON。
""".strip()


def build_merged_fields_prompt(
    item: dict,
    fields: list[str],
    global_context: dict | None = None,
    label_plan: dict | None = None,
) -> str:
    global_context = _record_global_context(item, global_context)
    label_plan = _record_label_plan(item, label_plan)
    text = item.get("text", "")
    text_block = f"参考转录（仅用于定位）:\ntext: {text}\n" if text else ""
    global_context_text = build_global_context_text(global_context)
    field_blocks = []
    for field in fields:
        dynamic_plan_text = build_dynamic_plan_text(label_plan, field)
        auxiliary_context = build_auxiliary_context(item, field)
        field_blocks.append(
            f"### {field}\n"
            f"动态规划:\n{dynamic_plan_text}\n\n"
            f"辅助信息:\n{auxiliary_context}\n\n"
            f"任务:\n{ATTRIBUTE_DEFINITIONS[field]}"
        )
    keys = ", ".join(f'"{field}"' for field in fields)
    return f"""
请分析当前短音频片段，并只输出一个合法 JSON 对象。

{text_block}
整段长音频的全局信号（仅作先验提醒，不能覆盖当前片段的实际听觉证据）：
{global_context_text}

请同时完成以下 {len(fields)} 个维度的标注，每个维度单独遵循其任务说明：

{chr(10).join(field_blocks)}

约束：
- JSON 对象必须且只能包含以下键：{keys}。
- 每个字段值必须是简体中文短语，避免只写"中等""正常""标准"这类过泛词。
- 全局信号和动态规划只能帮助你决定“要特别注意什么”，不能替代当前片段中的真实听觉证据。
- 不要使用"与上一句相比"等依赖上下文的说法（accent/emotion 可参考辅助信息中的同说话人上一片段标注）。
- 不要输出 Markdown，不要输出解释，只输出 JSON。
""".strip()


def build_input(
    processor,
    item: dict,
    field: str,
    use_audio_in_video: bool,
    global_context: dict | None = None,
    label_plan: dict | None = None,
    fields: list[str] | None = None,
    enable_thinking: bool | None = None,
):
    if fields:
        prompt_text = build_merged_fields_prompt(
            item, fields, global_context=global_context, label_plan=label_plan
        )
    else:
        prompt_text = build_prompt(
            item,
            field,
            global_context=global_context,
            label_plan=label_plan,
        )
    conversation = [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": item["wav"]},
                {
                    "type": "text",
                    "text": prompt_text,
                },
            ],
        },
    ]
    template_kwargs = {}
    if enable_thinking is not None:
        # chat_template 支持 enable_thinking=False(注入闭合的 <think></think>,
        # 让模型跳过思考直接输出 JSON)——单字段短标注任务可大幅缩短输出。
        template_kwargs["enable_thinking"] = enable_thinking
    text = processor.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=True,
        **template_kwargs,
    )
    audios, images, videos = process_mm_info(
        conversation,
        use_audio_in_video=use_audio_in_video,
    )
    inputs = {
        "prompt": text,
        "multi_modal_data": {},
        "mm_processor_kwargs": {"use_audio_in_video": use_audio_in_video},
    }
    if images is not None:
        inputs["multi_modal_data"]["image"] = images
    if videos is not None:
        inputs["multi_modal_data"]["video"] = videos
    if audios is not None:
        inputs["multi_modal_data"]["audio"] = audios
    return inputs


def clean_model_text(text: str) -> str:
    # 截断未闭合的 <think> 也一并去掉(否则模型复述提示词被截断时,
    # 复述文本会被当成字段值写入输出)。
    text = re.sub(r"<think>.*?(?:</think>|$)", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    return text.strip()


def parse_model_output(text: str):
    text = clean_model_text(text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def extract_field_value(parsed, field: str) -> str | None:
    if isinstance(parsed, dict):
        if field in parsed and parsed[field] not in (None, ""):
            return str(parsed[field]).strip()
        if len(parsed) == 1:
            only_value = next(iter(parsed.values()))
            if only_value not in (None, ""):
                return str(only_value).strip()
        return None

    if isinstance(parsed, str):
        return parsed.strip()

    if parsed is None:
        return None

    return str(parsed).strip()


GENERIC_ENVIRONMENT_VALUES = {
    "安静室内",
    "安静的室内",
    "室内安静",
    "安静室内环境",
    "安静的室内环境",
}


def _normalize_environment_value(value: str) -> tuple[str, str | None]:
    text = str(value or "").strip().strip('"')
    if not text or text == "无":
        return "无", None
    if text in GENERIC_ENVIRONMENT_VALUES:
        return "无", "generic_environment_without_evidence"
    return text, None


def _normalize_paralinguistic_value(value: str) -> tuple[str, str | None]:
    text = str(value or "").strip().strip('"')
    if not text or text == "无":
        return "无", None

    parts = [
        part.strip() for part in re.split(r"[、，,;；/｜|]+", text) if part.strip()
    ]
    if not parts:
        return "无", None

    normalized = []
    invalid = False
    for part in parts:
        if part not in PARALINGUISTIC_LABELS:
            invalid = True
            continue
        if part in RESTRICTED_PARALINGUISTIC_LABELS:
            invalid = True
            continue
        if part not in normalized:
            normalized.append(part)

    if not normalized:
        return "无", "invalid_paralinguistic_label"
    return "、".join(normalized), ("invalid_paralinguistic_label" if invalid else None)


def _normalize_text_and_paralanguage_value(
    value: str, fallback_text: str
) -> tuple[str, str | None]:
    text = str(value or "").strip().strip('"')
    if not text:
        return fallback_text, "missing_field"

    found_tags = set(re.findall(r"<[^<>]+>", text))
    if any(tag not in TEXT_PARALANGUAGE_TAGS for tag in found_tags):
        return fallback_text, "invalid_text_and_paralanguage_tag"
    return text, None


def normalize_attribute(
    raw_text: str, field: str, fallback_text: str
) -> tuple[str, str | None]:
    cleaned = clean_model_text(raw_text)

    try:
        parsed = parse_model_output(raw_text)
        value = extract_field_value(parsed, field)
        if value:
            if field == "environment":
                return _normalize_environment_value(value)
            if field == "paralinguistic":
                return _normalize_paralinguistic_value(value)
            if field == "text_and_paralanguage":
                return _normalize_text_and_paralanguage_value(value, fallback_text)
            return value, None
    except Exception:
        pass

    # 模型有时直接返回标签文本，而不是 {"field": "..."} 对象。
    # 只要该文本本身可作为字段值使用，就不把它记录为错误。
    if cleaned and not cleaned.startswith("{"):
        if field == "environment":
            return _normalize_environment_value(cleaned)
        if field == "paralinguistic":
            return _normalize_paralinguistic_value(cleaned)
        if field == "text_and_paralanguage":
            return _normalize_text_and_paralanguage_value(cleaned, fallback_text)
        return cleaned.strip('"').strip(), None

    if field == "text_and_paralanguage" and fallback_text:
        return fallback_text, "missing_field"

    return DEFAULT_VALUES[field], "missing_field"


def setup_quiet(quiet: bool):
    if not quiet:
        return
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")
    warnings.filterwarnings("ignore")
    logging.basicConfig(level=logging.ERROR)
    for name in ("vllm", "transformers", "torch"):
        logging.getLogger(name).setLevel(logging.ERROR)


def default_tensor_parallel_size() -> int:
    device_count = torch.cuda.device_count()
    if device_count <= 0:
        return 1
    # Qwen3-Omni's audio tower has 20 heads, while the thinker text model has
    # 32 attention heads and 4 KV heads. TP=8 fails because 20 is not divisible.
    for candidate in (4, 2, 1):
        if candidate <= device_count:
            return candidate
    return 1


def _load_omni_runtime():
    try:
        transformers_mod = importlib.import_module("transformers")
    except ImportError as exc:
        raise ModuleNotFoundError(
            "Qwen3-Omni requires the 'transformers' package with Qwen3OmniMoeProcessor"
        ) from exc
    qwen_processor = getattr(transformers_mod, "Qwen3OmniMoeProcessor", None)
    if qwen_processor is None:
        raise ModuleNotFoundError(
            "Qwen3-Omni requires transformers.Qwen3OmniMoeProcessor"
        )

    try:
        vllm_mod = importlib.import_module("vllm")
    except ImportError as exc:
        raise ModuleNotFoundError(
            "Qwen3-Omni requires the 'vllm' package to run inference"
        ) from exc
    llm_cls = getattr(vllm_mod, "LLM", None)
    sampling_params_cls = getattr(vllm_mod, "SamplingParams", None)
    if llm_cls is None or sampling_params_cls is None:
        raise ModuleNotFoundError(
            "Qwen3-Omni requires vllm.LLM and vllm.SamplingParams"
        )

    return qwen_processor, llm_cls, sampling_params_cls


def shutdown_omni_runtime(llm, processor=None) -> None:
    """Release vLLM engine and CUDA memory after Omni inference."""
    try:
        shutdown_fn = getattr(llm, "shutdown", None)
        if callable(shutdown_fn):
            shutdown_fn()
    except Exception as exc:
        print(f"  Warning: vLLM shutdown raised {exc!r}")
    try:
        del llm
    except Exception:
        pass
    if processor is not None:
        try:
            del processor
        except Exception:
            pass
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception as exc:
        print(f"  Warning: CUDA cache cleanup raised {exc!r}")


def _build_chunk_inputs_single(
    processor,
    results: list[dict],
    chunk_tasks: list[tuple[int, str]],
    *,
    global_context,
    label_plan,
    input_workers: int,
    enable_thinking: bool | None = None,
) -> list:
    def _build_one(task: tuple[int, str]):
        item_idx, field = task
        return build_input(
            processor,
            results[item_idx],
            field,
            use_audio_in_video=False,
            global_context=global_context,
            label_plan=label_plan,
            enable_thinking=enable_thinking,
        )

    if len(chunk_tasks) <= 1 or input_workers <= 1:
        return [_build_one(task) for task in chunk_tasks]
    with ThreadPoolExecutor(max_workers=input_workers) as pool:
        return list(pool.map(_build_one, chunk_tasks))


def _build_chunk_inputs_merged(
    processor,
    results: list[dict],
    chunk_tasks: list[tuple[int, list[str]]],
    *,
    global_context,
    label_plan,
    input_workers: int,
    enable_thinking: bool | None = None,
) -> list:
    def _build_one(task: tuple[int, list[str]]):
        item_idx, field_group = task
        return build_input(
            processor,
            results[item_idx],
            field_group[0],
            use_audio_in_video=False,
            global_context=global_context,
            label_plan=label_plan,
            fields=field_group,
            enable_thinking=enable_thinking,
        )

    if len(chunk_tasks) <= 1 or input_workers <= 1:
        return [_build_one(task) for task in chunk_tasks]
    with ThreadPoolExecutor(max_workers=input_workers) as pool:
        return list(pool.map(_build_one, chunk_tasks))


def _filter_single_tasks(
    results: list[dict],
    field_names: list[str],
    *,
    fields: list[str] | None,
    fields_by_key: dict[str, list[str]] | None,
) -> list[tuple[int, str]]:
    tasks: list[tuple[int, str]] = []
    for field in field_names:
        for item_idx, item in enumerate(results):
            if item_wants_field(item, field, fields_by_key, fields):
                tasks.append((item_idx, field))
    return tasks


def _filter_merged_tasks(
    results: list[dict],
    field_names: list[str],
    *,
    fields: list[str] | None,
    fields_by_key: dict[str, list[str]] | None,
) -> list[tuple[int, list[str]]]:
    if fields is None and fields_by_key is None:
        return [(idx, field_names) for idx in range(len(results))]
    tasks: list[tuple[int, list[str]]] = []
    for item_idx, item in enumerate(results):
        wanted = fields_for_item(item, fields=fields, fields_by_key=fields_by_key)
        if not wanted:
            continue
        group = [f for f in field_names if f in wanted]
        if group:
            tasks.append((item_idx, group))
    return tasks


def cross_validate_with_anchors(item: dict) -> None:
    """Passively record discrepancies between Qwen3-Omni and anchor models.

    Uses emotion2vec (emotion) and pretrained_sed (paralinguistic,
    background_sound) as independent acoustic signals to detect potential
    semantic-leakage inconsistencies.

    IMPORTANT: This function does NOT modify any labels.  Small anchor models
    can have false negatives and should only serve as auxiliary hints, not as
    authoritative correctors.  Discrepancies are recorded in
    item["qwen3omni_anchors"] for downstream auditing.
    """
    import re as _re

    anchors: dict[str, dict] = {}

    # Emotion: record emotion2vec vs Omni discrepancy
    e2v = item.get("_emotion2vec") or {}
    if e2v.get("emotion") and e2v.get("emotion_score") is not None:
        e2v_label = str(e2v["emotion"]).strip().lower()
        e2v_score = float(e2v["emotion_score"])
        is_neutral = any(
            kw in e2v_label for kw in ("中立", "neutral", "平静")
        )
        omni_emotion = str(item.get("emotion", "") or "")
        if is_neutral and e2v_score >= 0.5:
            neutral_indicators = {"不明显", "极弱", "平静", "平淡", "中立", "neutral"}
            if not any(ind in omni_emotion for ind in neutral_indicators):
                intensity_m = _re.search(r"[（(](极弱|较弱|中等|较强|极强)[）)]", omni_emotion)
                if intensity_m and intensity_m.group(1) in {"中等", "较强", "极强"}:
                    anchors["emotion"] = {
                        "anchor_model": "emotion2vec",
                        "anchor_label": e2v["emotion"],
                        "anchor_score": e2v_score,
                        "omni_label": omni_emotion,
                        "discrepancy": f"anchor=neutral vs omni=non-neutral({intensity_m.group(1)})",
                    }

    # Paralinguistic: record pretrained_sed vs Omni discrepancy
    sed = item.get("_pretrained_sed") or {}
    sed_events = sed.get("Paralingustic") or []
    omni_para = str(item.get("paralinguistic", "") or "").strip()
    if omni_para and omni_para != "无":
        sed_labels_concat = " ".join(
            e.get("event_label", "") for e in sed_events
        ).lower()
        para_to_sed = {
            "鼓掌": ["applause", "clap", "hand"],
            "笑声": ["laughter", "laugh", "chuckle"],
            "咳嗽": ["cough"],
            "清嗓": ["cough", "throat"],
            "打喷嚏": ["sneeze"],
            "叹气": ["sigh", "exhalation"],
            "大哭": ["crying", "cry", "sob"],
            "哭声": ["crying", "cry", "sob"],
            "哼唱": ["hum", "singing", "humming"],
            "吹口哨": ["whistle"],
            "呻吟": ["groan", "moan"],
        }
        para_labels = _re.split(r"[、，,;；/｜|]+", omni_para)
        unmatched: list[str] = []
        for label in para_labels:
            label = label.strip()
            if not label:
                continue
            keywords = para_to_sed.get(label)
            if keywords and not any(kw in sed_labels_concat for kw in keywords):
                unmatched.append(label)
        if unmatched:
            anchors["paralinguistic"] = {
                "anchor_model": "pretrained_sed",
                "anchor_events": [e.get("event_label", "") for e in sed_events[:5]],
                "omni_label": omni_para,
                "omni_unmatched_by_sed": unmatched,
                "discrepancy": f"omni labels not detected by SED: {','.join(unmatched)}",
            }

    # Background_sound: record pretrained_sed vs Omni discrepancy
    has_sed_data = item.get("_pretrained_sed") is not None
    bs_events = (sed or {}).get("Backgroundsound") or []
    omni_bs = str(item.get("background_sound", "") or "").strip()
    if omni_bs and omni_bs != "无" and has_sed_data:
        if not bs_events:
            anchors["background_sound"] = {
                "anchor_model": "pretrained_sed",
                "anchor_events": [],
                "omni_label": omni_bs,
                "discrepancy": "anchor=no_background_events vs omni=non-empty",
            }
        else:
            generic_keywords = {
                "background noise", "noise", "speech", " silence", "silence",
                "music", "musical",
            }
            sed_specific = [
                e.get("event_label", "")
                for e in bs_events
                if e.get("event_label", "").strip().lower() not in generic_keywords
            ]
            if sed_specific:
                anchors["background_sound"] = {
                    "anchor_model": "pretrained_sed",
                    "anchor_specific_events": sed_specific[:5],
                    "omni_label": omni_bs,
                    "discrepancy": "SED has specific events; verify Omni consistency",
                }

    if anchors:
        existing = item.get("qwen3omni_anchors")
        if isinstance(existing, dict):
            existing.update(anchors)
        else:
            item["qwen3omni_anchors"] = anchors


def _run_text_refine_pass(
    results: list[dict],
    llm,
    processor,
    SamplingParams,
    host_chunk_size: int,
    input_workers: int,
) -> None:
    """ASR text refinement pre-pass — correct errors in segment text before labeling."""
    # Long MOSS speaker turns can exceed the old short-segment budget.
    configured_budget = os.environ.get("OMNI_TRANSCRIPT_MAX_TOKENS")

    refine_prompt = (
        "你正在审校一段短音频的 ASR 转录文本。你的任务是比对音频和给定的参考转录，"
        "修正其中明显的同音字、近音字、漏字、多字错误，使文本与音频实际口语内容完全一致。\n\n"
        "约束：\n"
        "- 只修正错误，不要改写语气、措辞或添加任何润色。\n"
        "- 如果原文完全正确，原样输出，不要做任何改动。\n"
        "- 只输出修正后的纯文本，不要添加标签、注释、Markdown 或解释。\n"
        "- 文本中的人声副语言标签（如 <笑声>）不属于转录正文，应原样保留。\n\n"
        "参考转录：\n{text}"
    )

    tasks = [(i, item) for i, item in enumerate(results) if item.get("text", "").strip()]
    if not tasks:
        return

    refined = 0
    for chunk_start in tqdm(range(0, len(tasks), host_chunk_size), desc="asr-refine"):
        chunk = tasks[chunk_start : chunk_start + host_chunk_size]
        inputs = []
        for _item_idx, item in chunk:
            prompt_text = refine_prompt.format(text=item["text"])
            conversation = [
                {"role": "system", "content": [{"type": "text", "text": ""}]},
                {"role": "user", "content": [
                    {"type": "audio", "audio": item["wav"]},
                    {"type": "text", "text": prompt_text},
                ]},
            ]
            text = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True, enable_thinking=omni_enable_thinking())
            audio_data, sr = librosa.load(item["wav"], sr=processor.feature_extractor.sampling_rate)
            inputs.append({"prompt": text, "multi_modal_data": {"audio": audio_data}})

        token_lengths = [len(processor.tokenizer.encode(item["text"], add_special_tokens=False)) for _, item in chunk]
        budget = int(configured_budget) if configured_budget else min(8192, max(512, max(token_lengths) * 2 + 128))
        refine_sp = SamplingParams(temperature=0.1, top_p=0.9, max_tokens=budget)
        outputs = llm.generate(inputs, sampling_params=refine_sp)
        for (_item_idx, item), output in zip(chunk, outputs):
            if output.outputs[0].finish_reason == "length":
                raise RuntimeError("Transcript refinement reached its token limit; increase OMNI_TRANSCRIPT_MAX_TOKENS.")
            corrected = output.outputs[0].text.strip().strip('"').strip()
            if corrected and corrected != item["text"]:
                item["text"] = corrected
                item["_text_refined"] = True
                refined += 1

    if refined:
        print(f"  [asr-refine] corrected {refined}/{len(tasks)} segments")


def run_omni_on_records(
    data: list[dict],
    model_path: str = DEFAULT_MODEL_PATH,
    batch_size: int = 4,
    max_model_len: int = 32768,
    gpu_memory_utilization: float | None = None,
    tensor_parallel_size: int = 0,
    max_num_seqs: int | None = None,
    host_chunk: int | None = None,
    seed: int = 1234,
    dataspeech_by_key: dict | None = None,
    vox_by_key: dict | None = None,
    emotion2vec_by_key: dict | None = None,
    pretrained_sed_by_key: dict | None = None,
    global_context: dict | None = None,
    label_plan: dict | None = None,
    llm=None,
    processor=None,
    merge_fields: bool | None = None,
    fields: list[str] | None = None,
    fields_by_key: dict[str, list[str]] | None = None,
) -> list[dict]:
    data = attach_auxiliary_features(data, dataspeech_by_key or {}, vox_by_key or {})
    tp_size = tensor_parallel_size or default_tensor_parallel_size()
    gpu_mem = gpu_memory_utilization if gpu_memory_utilization is not None else omni_gpu_memory_utilization()
    max_seqs = max_num_seqs if max_num_seqs is not None else omni_max_num_seqs()
    host_chunk_size = host_chunk if host_chunk is not None else omni_host_chunk()
    input_workers = omni_input_workers()
    merge_fields = omni_merge_fields_enabled() if merge_fields is None else merge_fields
    subset_mode = fields is not None or fields_by_key is not None
    if subset_mode:
        merge_fields = False
    Qwen3OmniMoeProcessor, LLM, SamplingParams = _load_omni_runtime()
    owns_llm = False
    if llm is None or processor is None:
        print(
            f"Qwen3-Omni: {len(data)} segments, model={model_path}, tp={tp_size}, "
            f"max_num_seqs={max_seqs}, gpu_mem={gpu_mem}, merge_fields={merge_fields}, "
            f"subset={subset_mode}"
        )
        llm = LLM(
            model=model_path,
            trust_remote_code=True,
            gpu_memory_utilization=gpu_mem,
            tensor_parallel_size=tp_size,
            limit_mm_per_prompt={"image": 0, "video": 0, "audio": 1},
            max_num_seqs=max_seqs,
            max_model_len=max_model_len,
            seed=seed,
            moe_backend=omni_moe_backend(),
        )
        processor = Qwen3OmniMoeProcessor.from_pretrained(model_path)
        owns_llm = True
    # 默认 OMNI_ENABLE_THINKING=0:模型直接输出 JSON(~几十 tokens, EOS 即停),
    # max_tokens 只是上限。留大上限以兜底个别仍输出 <think> 的情况
    # (思考模式的 think 实测 2300-2800 tokens, 1024 会把输出截断在 think 内
    #  导致全部落成 DEFAULT_VALUES + missing_field)。
    enable_thinking = omni_enable_thinking()
    sampling_params = SamplingParams(
        temperature=0.2,
        top_p=0.9,
        top_k=20,
        max_tokens=8192 if merge_fields else 4096,
    )

    results = [dict(item) for item in data]

    # ---- ASR text refine pre-pass (before any labeling) ----
    if os.getenv("ASR_REFINE_TEXT", "") == "1":
        _run_text_refine_pass(
            results, llm, processor, SamplingParams,
            host_chunk_size, input_workers,
        )

    try:
        all_requested: list[str] | None = None
        if subset_mode:
            if fields_by_key:
                union: set[str] = set()
                for item in results:
                    resolved = fields_for_item(
                        item, fields=fields, fields_by_key=fields_by_key
                    )
                    if resolved:
                        union.update(resolved)
                all_requested = sorted(union)
            elif fields:
                all_requested = list(fields)
        prior_names, followup_names, language_names, text_names = partition_fields(
            all_requested
        )

        def _apply_field_result(item: dict, field: str, raw_text: str) -> None:
            value, error = normalize_attribute(raw_text, field, item.get("text", ""))
            item[field] = value
            if error:
                errors = item.setdefault("qwen3omni_errors", {})
                errors[field] = error

        def _apply_merged_result(item: dict, field_group: list[str], raw_text: str) -> None:
            try:
                parsed = parse_model_output(raw_text)
            except Exception:
                parsed = {}
            if not isinstance(parsed, dict):
                parsed = {}
            for field in field_group:
                field_raw = parsed.get(field)
                if field_raw is None and len(field_group) == 1:
                    _apply_field_result(item, field, raw_text)
                    continue
                if field_raw is None:
                    value, error = DEFAULT_VALUES[field], "missing_field"
                else:
                    value, error = normalize_attribute(
                        json.dumps({field: field_raw}, ensure_ascii=False),
                        field,
                        item.get("text", ""),
                    )
                item[field] = value
                if error:
                    errors = item.setdefault("qwen3omni_errors", {})
                    errors[field] = error

        def run_single_field_tasks(
            field_names: list[str], desc: str, *, update_speaker_chain: bool = False
        ):
            tasks = _filter_single_tasks(
                results,
                field_names,
                fields=fields,
                fields_by_key=fields_by_key,
            )
            if not tasks:
                return
            for chunk_start in tqdm(
                range(0, len(tasks), host_chunk_size), desc=desc
            ):
                chunk_tasks = tasks[chunk_start : chunk_start + host_chunk_size]
                inputs = _build_chunk_inputs_single(
                    processor,
                    results,
                    chunk_tasks,
                    global_context=global_context,
                    label_plan=label_plan,
                    input_workers=input_workers,
                    enable_thinking=enable_thinking,
                )
                outputs = llm.generate(inputs, sampling_params=sampling_params)
                for (item_idx, field), output in zip(chunk_tasks, outputs):
                    _apply_field_result(
                        results[item_idx], field, output.outputs[0].text
                    )
                    if update_speaker_chain and field in {"accent", "emotion"}:
                        chain_key = _speaker_chain_key(results[item_idx])
                        for later_idx in range(item_idx + 1, len(results)):
                            later = results[later_idx]
                            if _speaker_chain_key(later) != chain_key:
                                continue
                            if field == "accent":
                                later["_prev_accent"] = results[item_idx].get("accent")
                            if field == "emotion":
                                later["_prev_emotion"] = results[item_idx].get("emotion")

        def run_merged_field_tasks(field_names: list[str], desc: str):
            tasks = _filter_merged_tasks(
                results,
                field_names,
                fields=fields,
                fields_by_key=fields_by_key,
            )
            if not tasks:
                return
            for chunk_start in tqdm(
                range(0, len(tasks), host_chunk_size), desc=desc
            ):
                chunk_tasks = tasks[chunk_start : chunk_start + host_chunk_size]
                inputs = _build_chunk_inputs_merged(
                    processor,
                    results,
                    chunk_tasks,
                    global_context=global_context,
                    label_plan=label_plan,
                    input_workers=input_workers,
                    enable_thinking=enable_thinking,
                )
                outputs = llm.generate(inputs, sampling_params=sampling_params)
                for (item_idx, field_group), output in zip(chunk_tasks, outputs):
                    _apply_merged_result(
                        results[item_idx], field_group, output.outputs[0].text
                    )

        if merge_fields:
            run_merged_field_tasks(prior_names, "qwen3omni-priors")
        else:
            run_single_field_tasks(prior_names, "qwen3omni-priors")

        if needs_speaker_history(followup_names):
            speaker_prev: dict = {}
            for item in results:
                chain_key = _speaker_chain_key(item)
                prev = speaker_prev.get(chain_key)
                if prev is not None:
                    if prev.get("accent") and "accent" in followup_names:
                        item["_prev_accent"] = prev["accent"]
                    if prev.get("emotion") and "emotion" in followup_names:
                        item["_prev_emotion"] = prev["emotion"]
                speaker_prev[chain_key] = item

        if merge_fields:
            run_merged_field_tasks(followup_names, "qwen3omni-followups")
        else:
            run_single_field_tasks(
                followup_names,
                "qwen3omni-followups",
                update_speaker_chain=needs_speaker_history(followup_names),
            )

        for item in results:
            item.pop("_prev_accent", None)
            item.pop("_prev_emotion", None)

        if merge_fields:
            run_merged_field_tasks(language_names, "qwen3omni-language")
            run_merged_field_tasks(text_names, "qwen3omni-text-paralanguage")
        else:
            run_single_field_tasks(language_names, "qwen3omni-language")
            run_single_field_tasks(text_names, "qwen3omni-text-paralanguage")

        for item in results:
            cross_validate_with_anchors(item)
            item.pop("_dataspeech", None)
            item.pop("_vox", None)
            item.pop("_emotion2vec", None)
            item.pop("_pretrained_sed", None)
            item.pop("_global_context", None)
            item.pop("_label_plan", None)
            item.pop("_fields_requested", None)
        return results
    finally:
        if owns_llm:
            if omni_keep_warm_between_stages():
                store_warm_engine(
                    llm,
                    processor,
                    model_path=model_path,
                    tensor_parallel_size=tp_size,
                )
            else:
                shutdown_omni_runtime(llm, processor)
        elif omni_keep_warm_between_stages() and llm is not None:
            store_warm_engine(
                llm,
                processor,
                model_path=model_path,
                tensor_parallel_size=tp_size,
            )


def main():
    parser = argparse.ArgumentParser(
        description="Qwen3-Omni short-audio attribute labeling"
    )
    parser.add_argument(
        "--input-jsonl",
        "-i",
        required=True,
        help="Input JSONL with key/wav/text/start/end",
    )
    parser.add_argument("--output-file", "-o", required=True, help="Output JSONL")
    parser.add_argument(
        "--dataspeech-jsonl", help="Optional dataspeech JSONL used as auxiliary priors"
    )
    parser.add_argument(
        "--vox-jsonl",
        help="Optional vox_profile JSONL (accepted for compat; vox priors are no longer fed into prompts)",
    )
    parser.add_argument(
        "--emotion2vec-jsonl", help="Optional emotion2vec JSONL used as auxiliary priors"
    )
    parser.add_argument(
        "--pretrained-sed-jsonl", help="Optional pretrained_sed JSONL used as auxiliary priors"
    )
    parser.add_argument(
        "--model-path", default=DEFAULT_MODEL_PATH, help="Qwen3-Omni model path"
    )
    parser.add_argument(
        "--global-context-json", help="Optional long-audio global context JSON"
    )
    parser.add_argument("--label-plan-json", help="Optional dynamic prompt plan JSON")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=omni_gpu_memory_utilization())
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=0,
        help="vLLM tensor parallel size; 0 selects a Qwen3-Omni-safe default",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--quiet", action="store_true", help="Reduce console logging")
    args = parser.parse_args()
    setup_quiet(args.quiet)

    dataspeech_by_key = load_jsonl_by_key(
        Path(args.dataspeech_jsonl) if args.dataspeech_jsonl else None
    )
    vox_by_key = load_jsonl_by_key(Path(args.vox_jsonl) if args.vox_jsonl else None)
    emotion2vec_by_key = load_jsonl_by_key(
        Path(args.emotion2vec_jsonl) if args.emotion2vec_jsonl else None, key_field="audio_id"
    )
    pretrained_sed_by_key = load_jsonl_by_key(
        Path(args.pretrained_sed_jsonl) if args.pretrained_sed_jsonl else None
    )
    global_context = load_json_object(
        Path(args.global_context_json) if args.global_context_json else None
    )
    label_plan = load_json_object(
        Path(args.label_plan_json) if args.label_plan_json else None
    )
    data = load_jsonl(Path(args.input_jsonl))
    results = run_omni_on_records(
        data,
        model_path=args.model_path,
        batch_size=args.batch_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        seed=args.seed,
        dataspeech_by_key=dataspeech_by_key,
        vox_by_key=vox_by_key,
        emotion2vec_by_key=emotion2vec_by_key,
        pretrained_sed_by_key=pretrained_sed_by_key,
        global_context=global_context,
        label_plan=label_plan,
    )
    write_jsonl(results, Path(args.output_file))
    print(f"Done. Results written to {args.output_file}")


if __name__ == "__main__":
    main()
