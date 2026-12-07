import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.common import read_json, read_jsonl, write_json, write_jsonl
from tools.llm_utils import (
    DEFAULT_OPENAI_BASE_URL,
    create_openai_client,
    parse_json_object,
    request_chat_completion,
)


def _load_jsonl_by_key(input_path: Path | None, key_field: str = "key") -> dict[str, dict]:
    if input_path is None or not input_path.exists():
        return {}
    return {
        str(record.get(key_field, "")): record
        for record in read_jsonl(input_path)
        if record.get(key_field)
    }


def _load_json_object(input_path: Path | None) -> dict:
    if input_path is None or not input_path.exists():
        return {}
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


REVIEWABLE_FIELDS = [
    "language",
    "text_and_paralanguage",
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

DEFAULT_ALLOWED_RELABEL_FIELDS = [
    "background_sound",
    "environment",
    "emotion",
    "accent",
    "tone",
    "rhythm",
    "texture",
    "pronunciation",
    "paralinguistic",
    "language",
    "text_and_paralanguage",
]


def _format_record(record: dict, idx: int) -> str:
    fields = [
        f"idx={idx}",
        f"key={record.get('key', '')}",
        f"speaker_id={record.get('speaker_id', record.get('speaker', ''))}",
        f"start={record.get('start', '')}",
        f"end={record.get('end', '')}",
        f"text={record.get('text', '')}",
    ]
    for field in REVIEWABLE_FIELDS:
        fields.append(f"{field}={record.get(field, '')}")
    return " | ".join(fields)


def _build_review_prompt(records: list[dict]) -> str:
    timeline = "\n".join(
        _format_record(record, idx) for idx, record in enumerate(records)
    )
    allowed = "、".join(DEFAULT_ALLOWED_RELABEL_FIELDS)
    return (
        "你是一名长音频结构化标注复审代理。\n"
        "目标是在最终全局后处理前，审查当前长音频的逐片段结构化标签是否存在真正影响结果质量的明显冲突、幻觉或值得回退重标的问题。\n\n"
        "你要做的不是重新总结，也不是挑出所有小瑕疵，而是决定是否需要进入一个 agentic loop：\n"
        "1. 找出真正重要、且值得处理的问题；\n"
        "2. 判断这些问题是否值得打回音频模型重新获取某些字段；\n"
        "3. 如果值得，明确指出片段 idx/key、建议重标字段、原因；\n"
        "4. 如果不值得，但仍有少量高价值备注，也可记录为‘有问题但无需回退’；\n"
        "5. 如果没有实质问题，则允许直接进入全局后处理。\n\n"
        "判断原则：\n"
        "- 默认偏保守：宁可少报，也不要把可后处理吸收的小问题大量上报。\n"
        "- 只有当问题来自片段级声学标签本身，且重新听该片段有现实机会改善时，才建议回退到 stage 9。\n"
        "- 只有当问题与可听觉字段相关时才允许回退；可回退字段仅限：" + allowed + "。\n"
        "- 不要为了微小措辞差异、粒度差异、可接受的不确定性或风格偏差触发回退。\n"
        "- 不要因为最终 caption / contextual_inference 还没生成就要求回退。\n"
        "- 不要建议重跑整条音频；只允许选择少量具体片段。\n"
        "- 若问题主要属于全局身份命名、speaker 属性投票、一致性保守化、文本摘要风格、后处理润色，则不应回退到 stage 9。\n"
        "- 若发现字段之间存在明显矛盾，但通过全局后处理即可吸收或保守化，也应选择‘有问题但无需回退’，且只保留极少数最有价值的备注。\n"
        "- environment 的保守值优先：若某片段 environment=无，只是没有填写成泛化的‘安静室内/普通室内’，这通常不是问题；除非音频里有清晰、稳定、不可忽略的空间声学证据，否则不要把 environment=无 当成缺陷。\n"
        "- 不要因为多个片段都出现同一种可后处理问题，就逐条重复列出；若确实需要提醒，只保留 1-3 个代表性 issue。\n"
        "- 同一 speaker_id 的 age/gender 波动、accent 字段格式不理想、text_and_paralanguage 与 paralinguistic 的轻微不一致，通常优先视为后处理或一致性修正问题，而不是回退理由。\n"
        "- 只有在你对‘当前标签明显违背可听觉事实’有高把握时，才使用 high severity 或 action=relabel。\n"
        "- 不要仅凭文本语义习惯去否定 language / accent；只有当文本与现有字段出现强冲突，且你认为重新听音频能明显改善时，才建议回退。\n\n"
        "请输出严格 JSON 对象，格式如下：\n"
        "{\n"
        '  "decision": "proceed|relabel|proceed_with_warnings",\n'
        '  "summary": "一句话总结",\n'
        '  "issues": [\n'
        "    {\n"
        '      "idx": 3,\n'
        '      "key": "audio_xxxx_spk1_0003",\n'
        '      "severity": "high|medium|low",\n'
        '      "action": "relabel|keep",\n'
        '      "reason": "问题原因",\n'
        '      "requested_fields": ["paralinguistic", "environment"]\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "约束：\n"
        "- 若 decision=proceed，则 issues 应为空，或最多只包含 1-2 条 action=keep 的低风险备注。\n"
        "- 若 decision=relabel，则 issues 中至少一个 action 必须为 relabel，且 requested_fields 非空。\n"
        "- 若 decision=proceed_with_warnings，则不得包含 action=relabel，且 issues 应尽量少，只保留最重要的 1-3 条备注。\n"
        "- requested_fields 只能来自允许回退字段列表。\n"
        "- 不要把‘environment=无 但也许可以写成安静室内’这类问题列为 issue。\n"
        "- 只输出 JSON，不要输出解释。\n\n"
        "待审查片段：\n"
        f"{timeline}"
    )


def _normalize_review_result(result: dict, records: list[dict]) -> dict:
    key_set = {str(record.get("key", "")) for record in records}
    normalized = {
        "decision": "proceed",
        "summary": str(result.get("summary") or "未发现需要回退的关键问题").strip(),
        "issues": [],
    }
    decision = str(result.get("decision") or "proceed").strip()
    if decision in {"proceed", "relabel", "proceed_with_warnings"}:
        normalized["decision"] = decision

    raw_issues = result.get("issues")
    issues = raw_issues if isinstance(raw_issues, list) else []
    for issue in issues:
        if not isinstance(issue, dict):
            continue
        idx = issue.get("idx")
        key = str(issue.get("key") or "").strip()
        if isinstance(idx, bool):
            idx = None
        if isinstance(idx, (int, float)):
            idx = int(idx)
        else:
            try:
                idx = int(str(idx))
            except (TypeError, ValueError):
                idx = None
        if idx is None and key and key in key_set:
            for i, record in enumerate(records):
                if str(record.get("key", "")) == key:
                    idx = i
                    break
        if idx is None or idx < 0 or idx >= len(records):
            continue
        if not key:
            key = str(records[idx].get("key", ""))
        action = str(issue.get("action") or "keep").strip()
        if action not in {"relabel", "keep"}:
            action = "keep"
        severity = str(issue.get("severity") or "low").strip()
        if severity not in {"high", "medium", "low"}:
            severity = "low"
        requested_fields = issue.get("requested_fields")
        if not isinstance(requested_fields, list):
            requested_fields = []
        requested_fields = [
            str(field).strip()
            for field in requested_fields
            if str(field).strip() in DEFAULT_ALLOWED_RELABEL_FIELDS
        ]
        if action == "relabel" and not requested_fields:
            action = "keep"
        normalized["issues"].append(
            {
                "idx": idx,
                "key": key,
                "severity": severity,
                "action": action,
                "reason": str(issue.get("reason") or "").strip(),
                "requested_fields": requested_fields,
            }
        )

    has_relabel = any(issue["action"] == "relabel" for issue in normalized["issues"])
    if normalized["decision"] == "relabel" and not has_relabel:
        normalized["decision"] = "proceed_with_warnings"
    if normalized["decision"] == "proceed_with_warnings":
        for issue in normalized["issues"]:
            if issue["action"] == "relabel":
                issue["action"] = "keep"
                issue["requested_fields"] = []
    if normalized["decision"] == "proceed" and has_relabel:
        normalized["decision"] = "relabel"
    return normalized


def _apply_relabel(
    records: list[dict], relabel_map: dict[str, list[str]], refreshed: list[dict]
) -> list[dict]:
    refreshed_by_key = {str(item.get("key", "")): item for item in refreshed}
    updated = []
    for record in records:
        item = dict(record)
        key = str(item.get("key", ""))
        fields = relabel_map.get(key, [])
        if key in refreshed_by_key:
            src = refreshed_by_key[key]
            for field in fields:
                if field in src:
                    item[field] = src[field]
            if src.get("qwen3omni_errors"):
                merged_errors = dict(item.get("qwen3omni_errors") or {})
                for field in fields:
                    if field in src["qwen3omni_errors"]:
                        merged_errors[field] = src["qwen3omni_errors"][field]
                    else:
                        merged_errors.pop(field, None)
                if merged_errors:
                    item["qwen3omni_errors"] = merged_errors
                else:
                    item.pop("qwen3omni_errors", None)
        updated.append(item)
    return updated


def _merge_final_records(
    base_records: list[dict], qwen_records: list[dict]
) -> list[dict]:
    by_key = {str(item.get("key", "")): item for item in qwen_records}
    merged = []
    for record in base_records:
        item = dict(record)
        src = by_key.get(str(item.get("key", "")))
        if src:
            for field in REVIEWABLE_FIELDS:
                if field in src:
                    item[field] = src[field]
            if "qwen3omni_errors" in src:
                item["qwen3omni_errors"] = src["qwen3omni_errors"]
        merged.append(item)
    return merged


@dataclass(frozen=True)
class ReviewLoopResources:
    segment_records: list[dict]
    dataspeech_by_key: dict[str, dict]
    vox_by_key: dict[str, dict]
    emotion2vec_by_key: dict[str, dict]
    pretrained_sed_by_key: dict[str, dict]
    global_context: dict
    label_plan: dict


@dataclass(frozen=True)
class OmniRelabelConfig:
    model_path: str
    batch_size: int
    max_model_len: int
    gpu_memory_utilization: float
    tensor_parallel_size: int
    seed: int


def _load_review_loop_resources(
    segments_jsonl: Path,
    dataspeech_jsonl: Path | None,
    vox_jsonl: Path | None,
    emotion2vec_jsonl: Path | None = None,
    pretrained_sed_jsonl: Path | None = None,
    global_context_json: Path | None = None,
    label_plan_json: Path | None = None,
) -> ReviewLoopResources:
    return ReviewLoopResources(
        segment_records=read_jsonl(segments_jsonl),
        dataspeech_by_key=(
            _load_jsonl_by_key(dataspeech_jsonl)
            if dataspeech_jsonl and dataspeech_jsonl.exists()
            else {}
        ),
        vox_by_key=(
            _load_jsonl_by_key(vox_jsonl) if vox_jsonl and vox_jsonl.exists() else {}
        ),
        emotion2vec_by_key=(
            _load_jsonl_by_key(emotion2vec_jsonl, key_field="audio_id")
            if emotion2vec_jsonl and emotion2vec_jsonl.exists()
            else {}
        ),
        pretrained_sed_by_key=(
            _load_jsonl_by_key(pretrained_sed_jsonl)
            if pretrained_sed_jsonl and pretrained_sed_jsonl.exists()
            else {}
        ),
        global_context=(
            _load_json_object(global_context_json)
            if global_context_json and global_context_json.exists()
            else {}
        ),
        label_plan=(
            _load_json_object(label_plan_json)
            if label_plan_json and label_plan_json.exists()
            else {}
        ),
    )


def _review_max_tokens() -> int:
    return max(128, int(os.environ.get("QWEN36_REVIEW_MAX_TOKENS", "1024")))


def _review_token_candidates() -> list[int]:
    first = _review_max_tokens()
    candidates = [first, 512, 256, 128]
    result: list[int] = []
    for value in candidates:
        if value not in result and value <= first:
            result.append(value)
    return result


def _is_context_length_error(exc: Exception) -> bool:
    message = str(exc)
    return "maximum context length" in message or "input_tokens" in message


def _extract_input_tokens(exc: Exception) -> int | None:
    """Extract input_tokens count from a context-length error message."""
    import re
    message = str(exc)
    m = re.search(r'input_tokens[= ]+(\d+)', message)
    if m:
        return int(m.group(1))
    m = re.search(r'prompt contains at least (\d+)', message)
    if m:
        return int(m.group(1))
    return None


def _check_prior_paralinguistic_consistency(
    records: list[dict], pretrained_sed_by_key: dict[str, dict]
) -> list[dict]:
    """Rule-based check: if PretrainedSED has no real paralinguistic events but
    the segment's paralinguistic is not "无", flag for re-labeling.

    "Real" means non-speech events: Paralingustic entries that are NOT
    "Female speech, woman speaking" / "Male speech, man speaking".
    """
    if not pretrained_sed_by_key:
        return []

    SPEECH_LABELS = {
        "Female speech, woman speaking",
        "Male speech, man speaking",
        "Speech",
    }
    issues: list[dict] = []
    for record in records:
        key = str(record.get("key", ""))
        psed = pretrained_sed_by_key.get(key)
        if not psed:
            continue
        para_events = psed.get("Paralingustic") or []
        # Filter out speech-only entries — what remains is real paralinguistic
        real_events = [
            e for e in para_events
            if e.get("event_label", "") not in SPEECH_LABELS
        ]
        if real_events:
            continue  # Prior detected real paralinguistic → ok

        para_field = str(record.get("paralinguistic", "")).strip()
        if para_field and para_field != "无":
            issues.append({
                "key": key,
                "action": "relabel",
                "severity": "medium",
                "field": "paralinguistic",
                "reason": (
                    f"PretrainedSED detected no real paralinguistic events "
                    f"(only speech), but paralinguistic={para_field}"
                ),
                "requested_fields": ["paralinguistic"],
            })
    return issues


def _run_review_round(
    client,
    *,
    model_path: str,
    records: list[dict],
    round_idx: int,
) -> tuple[dict, list[dict]]:
    prompt = _build_review_prompt(records)
    raw = ""
    last_exc: Exception | None = None
    for max_tokens in _review_token_candidates():
        try:
            raw = request_chat_completion(
                client,
                model=model_path,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=0.2,
                top_p=0.9,
            )
            break
        except Exception as exc:
            last_exc = exc
            if not _is_context_length_error(exc) or max_tokens <= 128:
                raise
            input_tok = _extract_input_tokens(exc)
            input_info = f", input_tokens={input_tok}" if input_tok else ""
            print(
                f"  review round {round_idx}: context too long with "
                f"max_tokens={max_tokens}{input_info}; retrying smaller output budget"
            )
    if not raw and last_exc is not None:
        raise last_exc
    normalized = _normalize_review_result(parse_json_object(raw), records)
    normalized["raw_response"] = raw
    normalized["round"] = round_idx
    relabel_issues = [
        issue for issue in normalized["issues"] if issue["action"] == "relabel"
    ]
    normalized["relabel_count"] = len(relabel_issues)
    normalized["relabel_applied"] = False
    return normalized, relabel_issues


def _collect_relabel_targets(
    segment_records: list[dict], relabel_issues: list[dict]
) -> tuple[set[str], dict[str, list[str]], list[dict]]:
    relabel_keys = {issue["key"] for issue in relabel_issues}
    relabel_map = {issue["key"]: issue["requested_fields"] for issue in relabel_issues}
    target_segments = [
        record
        for record in segment_records
        if str(record.get("key", "")) in relabel_keys
    ]
    return relabel_keys, relabel_map, target_segments


def _apply_relabel_round(
    *,
    records: list[dict],
    qwen3omni_jsonl: Path,
    final_json: Path,
    resources: ReviewLoopResources,
    relabel_config: OmniRelabelConfig,
    relabel_map: dict[str, list[str]],
    target_segments: list[dict],
) -> bool:
    if not target_segments:
        return False
    from tools.qwen3omni.field_subset import expand_field_dependencies
    from tools.qwen3omni.infer import run_omni_on_records

    qwen_by_key = {
        str(record.get("key", "")): record
        for record in read_jsonl(qwen3omni_jsonl)
        if record.get("key")
    }
    enriched_segments = []
    fields_by_key: dict[str, list[str]] = {}
    for record in target_segments:
        key = str(record.get("key", ""))
        item = dict(record)
        if key in qwen_by_key:
            for field in REVIEWABLE_FIELDS:
                if field in qwen_by_key[key]:
                    item[field] = qwen_by_key[key][field]
        enriched_segments.append(item)
        fields_by_key[key] = expand_field_dependencies(relabel_map[key])

    refreshed = run_omni_on_records(
        enriched_segments,
        model_path=relabel_config.model_path,
        batch_size=relabel_config.batch_size,
        max_model_len=relabel_config.max_model_len,
        gpu_memory_utilization=relabel_config.gpu_memory_utilization,
        tensor_parallel_size=relabel_config.tensor_parallel_size,
        seed=relabel_config.seed,
        dataspeech_by_key=resources.dataspeech_by_key,
        vox_by_key=resources.vox_by_key,
        emotion2vec_by_key=resources.emotion2vec_by_key,
        pretrained_sed_by_key=resources.pretrained_sed_by_key,
        global_context=resources.global_context,
        label_plan=resources.label_plan,
        fields_by_key=fields_by_key,
    )
    existing_qwen_records = read_jsonl(qwen3omni_jsonl)
    updated_qwen_records = _apply_relabel(existing_qwen_records, relabel_map, refreshed)
    write_jsonl(updated_qwen_records, qwen3omni_jsonl)
    updated_final_records = _merge_final_records(records, updated_qwen_records)
    write_json(updated_final_records, final_json)
    return True


def _build_review_loop_result(
    review_rounds: list[dict], relabel_rounds: int, max_review_rounds: int
) -> dict:
    final_round = (
        review_rounds[-1]
        if review_rounds
        else {
            "decision": "proceed",
            "summary": "未发现需要回退的关键问题",
            "issues": [],
            "round": 0,
            "relabel_count": 0,
            "relabel_applied": False,
        }
    )
    return {
        "decision": final_round["decision"],
        "summary": final_round["summary"],
        "issues": final_round["issues"],
        "total_rounds": len(review_rounds),
        "relabel_rounds": relabel_rounds,
        "max_review_rounds": max_review_rounds,
        "stopped_because": (
            "decision_stabilized"
            if final_round["decision"] != "relabel"
            or not final_round["relabel_applied"]
            else "max_rounds_reached"
        ),
        "rounds": review_rounds,
    }


def _merge_relabel_targets(
    accumulated: dict[str, dict],
    relabel_issues: list[dict],
    round_idx: int,
) -> None:
    """Accumulate relabel targets across review rounds.

    For the same key seen in multiple rounds, requested_fields are unioned
    (preserving order of first occurrence) and the latest reason wins.
    """
    for issue in relabel_issues:
        key = issue["key"]
        entry = accumulated.get(key)
        if entry is None:
            entry = {
                "key": key,
                "requested_fields": [],
                "first_round": round_idx,
                "last_round": round_idx,
                "reasons": [],
            }
            accumulated[key] = entry
        for field in issue.get("requested_fields") or []:
            if field not in entry["requested_fields"]:
                entry["requested_fields"].append(field)
        reason = (issue.get("reason") or "").strip()
        if reason:
            entry["reasons"].append(reason)
        entry["last_round"] = round_idx


def _is_qwen36_server_ready(base_url: str, timeout_s: float = 3.0) -> bool:
    try:
        with urlopen(f"{base_url.rstrip('/')}/models", timeout=timeout_s) as resp:
            return 200 <= getattr(resp, "status", 200) < 300
    except (URLError, OSError, TimeoutError):
        return False


class ManagedQwen36Server:
    def __init__(
        self,
        *,
        base_url: str,
        vllm_bin: str,
        model_path: str,
        port: int,
        log_path: Path,
        tensor_parallel_size: int,
        max_model_len: int,
        gpu_memory_utilization: float,
        max_num_seqs: int,
        start_timeout_s: int,
    ):
        self.base_url = base_url
        self.vllm_bin = vllm_bin
        self.model_path = model_path
        self.port = int(port)
        self.log_path = log_path
        self.tensor_parallel_size = int(tensor_parallel_size)
        self.max_model_len = int(max_model_len)
        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self.max_num_seqs = int(max_num_seqs)
        self.start_timeout_s = max(1, int(start_timeout_s))
        self.process: subprocess.Popen | None = None
        self._log_fp = None

    def start(self):
        if _is_qwen36_server_ready(self.base_url):
            raise RuntimeError(f"Qwen port already in use: {self.base_url}. Choose another QWEN36_SERVER_PORT.")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fp = open(self.log_path, "a", encoding="utf-8")
        cmd = [
            self.vllm_bin,
            "serve",
            self.model_path,
            "--port",
            str(self.port),
            "--tensor-parallel-size",
            str(self.tensor_parallel_size),
            "--max-model-len",
            str(self.max_model_len),
            "--reasoning-parser",
            "qwen3",
            "--gpu-memory-utilization",
            str(self.gpu_memory_utilization),
            "--max-num-seqs",
            str(self.max_num_seqs),
            "--language-model-only",
        ]
        env = os.environ.copy()
        omni_bin = str(Path(self.vllm_bin).resolve().parent)
        env["PATH"] = omni_bin + os.pathsep + env.get("PATH", "")
        env.setdefault("OPENAI_API_KEY", "EMPTY")
        env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        print(
            "  Starting managed Qwen3.6 server "
            f"(tp={self.tensor_parallel_size}, max_model_len={self.max_model_len}, "
            f"gpu_memory_utilization={self.gpu_memory_utilization})"
        )
        self.process = subprocess.Popen(
            cmd,
            stdout=self._log_fp,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        # Release adaptation: register a fallback for exception/normal exits.
        import atexit
        atexit.register(self.stop)
        for _ in range(self.start_timeout_s):
            if _is_qwen36_server_ready(self.base_url):
                print("  Managed Qwen3.6 server ready")
                return
            if self.process.poll() is not None:
                break
            time.sleep(1)
        self.stop()
        raise RuntimeError(
            f"Managed Qwen3.6 server failed to start. See log: {self.log_path}"
        )

    def stop(self, reason: str = "shutdown"):
        proc = self.process
        self.process = None
        if proc:
            print(f"  Stopping managed Qwen3.6 server ({reason})")
            from tools.process_utils import stop_process_group
            stop_process_group(proc)
        if self._log_fp:
            self._log_fp.close()
            self._log_fp = None
        deadline = time.time() + 30
        while time.time() < deadline:
            if not _is_qwen36_server_ready(self.base_url, timeout_s=1.0):
                return
            time.sleep(1)


def stage_qwen36_review_loop(
    segments_jsonl: Path,
    qwen3omni_jsonl: Path,
    final_json: Path,
    review_output_json: Path,
    model_path: str,
    qwen_omni_model: str,
    *,
    dataspeech_jsonl: Path | None = None,
    vox_jsonl: Path | None = None,
    emotion2vec_jsonl: Path | None = None,
    pretrained_sed_jsonl: Path | None = None,
    global_context_json: Path | None = None,
    label_plan_json: Path | None = None,
    qwen_omni_batch_size: int = 4,
    qwen_omni_max_model_len: int = 32768,
    qwen_omni_gpu_memory_utilization: float = 0.5,
    qwen_omni_tensor_parallel_size: int = 0,
    qwen_omni_seed: int = 1234,
    max_review_rounds: int = 2,
    manage_qwen36_server: bool = False,
    qwen36_vllm_bin: str | None = None,
    qwen36_server_port: int = 8000,
    qwen36_server_log: Path | None = None,
    qwen36_tensor_parallel_size: int = 8,
    qwen36_max_model_len: int = 262144,
    qwen36_gpu_memory_utilization: float = 0.6,
    qwen36_phase_c_gpu_memory_utilization: float | None = None,
    qwen36_max_num_seqs: int = 512,
    qwen36_start_timeout_s: int = 600,
    base_url: str | None = None,
    serial_review_relabel: bool = True,
    final_confirm_review: bool = True,
) -> dict:
    """Stage 11: Qwen3.6 review + Qwen3-Omni relabel.

    With ``serial_review_relabel=True`` (default), this runs as three strictly
    serial phases so Qwen3.6 and Qwen3-Omni never coexist on GPU:

      Phase A: review-only loop using Qwen3.6 (no relabel inside).
               Targets requested across rounds are accumulated.
      Phase B: stop the Qwen3.6 server, then run Qwen3-Omni relabel on the
               merged target set in a single pass; explicitly release the
               Omni engine afterwards.
      Phase C (optional): restart Qwen3.6 for one final confirmation review
               on the relabeled records, then stop the server.

    With ``serial_review_relabel=False``, the legacy interleaved behavior is
    kept (start qwen36 -> review -> stop -> omni relabel -> restart qwen36 ...
    every round), preserved for backwards compatibility.
    """
    print("\n[Stage 11] Qwen3.6 review + agentic relabel loop ...")
    resolved_base_url = base_url or os.getenv(
        "OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL
    )
    server_manager = None
    if manage_qwen36_server:
        if not qwen36_vllm_bin:
            raise ValueError("manage_qwen36_server=True requires qwen36_vllm_bin")
        server_manager = ManagedQwen36Server(
            base_url=resolved_base_url,
            vllm_bin=qwen36_vllm_bin,
            model_path=model_path,
            port=qwen36_server_port,
            log_path=qwen36_server_log
            or Path(f"/tmp/qwen36_review_loop_{qwen36_server_port}.log"),
            tensor_parallel_size=qwen36_tensor_parallel_size,
            max_model_len=qwen36_max_model_len,
            gpu_memory_utilization=qwen36_gpu_memory_utilization,
            max_num_seqs=qwen36_max_num_seqs,
            start_timeout_s=qwen36_start_timeout_s,
        )

    resources = _load_review_loop_resources(
        segments_jsonl,
        dataspeech_jsonl,
        vox_jsonl,
        emotion2vec_jsonl,
        pretrained_sed_jsonl,
        global_context_json,
        label_plan_json,
    )
    relabel_config = OmniRelabelConfig(
        model_path=qwen_omni_model,
        batch_size=qwen_omni_batch_size,
        max_model_len=qwen_omni_max_model_len,
        gpu_memory_utilization=qwen_omni_gpu_memory_utilization,
        tensor_parallel_size=qwen_omni_tensor_parallel_size,
        seed=qwen_omni_seed,
    )

    review_rounds: list[dict] = []
    relabel_rounds = 0
    max_review_rounds = max(1, int(max_review_rounds))

    if serial_review_relabel:
        # ------------------------------------------------------------
        # Phase A: review-only with Qwen3.6 (no Omni in memory yet)
        # ------------------------------------------------------------
        accumulated: dict[str, dict] = {}
        try:
            if server_manager:
                server_manager.start()
            client = create_openai_client(base_url=resolved_base_url)
            for round_idx in range(1, max_review_rounds + 1):
                records = read_json(final_json)
                normalized, relabel_issues = _run_review_round(
                    client,
                    model_path=model_path,
                    records=records,
                    round_idx=round_idx,
                )
                if normalized["decision"] == "relabel" and relabel_issues:
                    _merge_relabel_targets(accumulated, relabel_issues, round_idx)
                review_rounds.append(normalized)
                if normalized["decision"] != "relabel" or not relabel_issues:
                    break
        finally:
            if server_manager:
                server_manager.stop("after review phase")

        # ------------------------------------------------------------
        # Phase B: Qwen3-Omni relabel (Qwen3.6 already released)
        # ------------------------------------------------------------
        relabel_applied = False
        relabel_map: dict[str, list[str]] = {}
        relabel_keys: set[str] = set()
        if accumulated:
            relabel_map = {
                key: list(entry["requested_fields"])
                for key, entry in accumulated.items()
                if entry["requested_fields"]
            }
            relabel_keys = set(relabel_map.keys())
            target_segments = [
                record
                for record in resources.segment_records
                if str(record.get("key", "")) in relabel_keys
            ]
            if target_segments:
                print(
                    f"  Relabel phase: {len(target_segments)} segments, "
                    f"{sum(len(v) for v in relabel_map.values())} field requests"
                )
                records = read_json(final_json)
                relabel_applied = _apply_relabel_round(
                    records=records,
                    qwen3omni_jsonl=qwen3omni_jsonl,
                    final_json=final_json,
                    resources=resources,
                    relabel_config=relabel_config,
                    relabel_map=relabel_map,
                    target_segments=target_segments,
                )
                if relabel_applied:
                    relabel_rounds = 1
                    for entry in reversed(review_rounds):
                        if entry["decision"] == "relabel":
                            entry["relabel_applied"] = True
                            entry["relabel_keys"] = sorted(relabel_keys)
                            entry["relabel_fields_by_key"] = relabel_map
                            break

        # ------------------------------------------------------------
        # Phase C (optional): one final confirmation review with Qwen3.6
        #
        # Phase C is best-effort. If Qwen3.6 cannot start here (e.g. another
        # process now occupies GPU memory), we keep the Phase A/B results as
        # the final answer instead of crashing.
        # ------------------------------------------------------------
        if relabel_applied and final_confirm_review:
            confirm_round_idx = review_rounds[-1]["round"] + 1 if review_rounds else 1
            phase_c_started = False
            if (
                server_manager
                and qwen36_phase_c_gpu_memory_utilization is not None
                and qwen36_phase_c_gpu_memory_utilization
                != server_manager.gpu_memory_utilization
            ):
                print(
                    f"  Phase C: lowering Qwen3.6 gpu_memory_utilization "
                    f"{server_manager.gpu_memory_utilization} -> "
                    f"{qwen36_phase_c_gpu_memory_utilization}"
                )
                server_manager.gpu_memory_utilization = float(
                    qwen36_phase_c_gpu_memory_utilization
                )
            try:
                if server_manager:
                    server_manager.start()
                phase_c_started = True
                client = create_openai_client(base_url=resolved_base_url)
                records = read_json(final_json)
                normalized, _ = _run_review_round(
                    client,
                    model_path=model_path,
                    records=records,
                    round_idx=confirm_round_idx,
                )
                # Final confirm review never triggers more relabels in the
                # serial flow; downgrade to proceed_with_warnings if needed.
                if normalized["decision"] == "relabel":
                    normalized["decision"] = "proceed_with_warnings"
                    for issue in normalized["issues"]:
                        if issue["action"] == "relabel":
                            issue["action"] = "keep"
                            issue["requested_fields"] = []
                normalized["is_final_confirm"] = True
                review_rounds.append(normalized)
            except Exception as exc:
                print(
                    "  [Phase C] failed to run final confirm review; "
                    f"keeping Phase A/B results as final. error={exc!r}"
                )
            finally:
                if server_manager and phase_c_started:
                    try:
                        server_manager.stop("after final confirm")
                    except Exception as exc:
                        print(f"  [Phase C] server stop raised: {exc!r}")
    else:
        # Legacy interleaved behavior.
        try:
            for round_idx in range(1, max_review_rounds + 1):
                if server_manager:
                    server_manager.start()
                client = create_openai_client(base_url=resolved_base_url)
                records = read_json(final_json)
                normalized, relabel_issues = _run_review_round(
                    client,
                    model_path=model_path,
                    records=records,
                    round_idx=round_idx,
                )

                if normalized["decision"] == "relabel" and relabel_issues:
                    relabel_keys, relabel_map, target_segments = (
                        _collect_relabel_targets(
                            resources.segment_records, relabel_issues
                        )
                    )
                    if target_segments:
                        if server_manager:
                            server_manager.stop("before Omni relabel")
                        if _apply_relabel_round(
                            records=records,
                            qwen3omni_jsonl=qwen3omni_jsonl,
                            final_json=final_json,
                            resources=resources,
                            relabel_config=relabel_config,
                            relabel_map=relabel_map,
                            target_segments=target_segments,
                        ):
                            normalized["relabel_applied"] = True
                            normalized["relabel_keys"] = sorted(relabel_keys)
                            normalized["relabel_fields_by_key"] = relabel_map
                            relabel_rounds += 1

                review_rounds.append(normalized)

                if (
                    normalized["decision"] != "relabel"
                    or not normalized["relabel_applied"]
                ):
                    break
        finally:
            if server_manager:
                server_manager.stop("after review loop")

    result = _build_review_loop_result(review_rounds, relabel_rounds, max_review_rounds)
    result["mode"] = "serial" if serial_review_relabel else "interleaved"
    write_json(result, review_output_json)
    print(f"  Review loop complete -> {review_output_json}")
    return result


# ---------------------------------------------------------------------------
# Manifest-level entry point
#
# The per-audio entry above (stage_qwen36_review_loop) is fine for single jobs
# or legacy callers, but processing a whole manifest one job at a time means
# Qwen3.6 cold-starts up to 2x per audio. For a manifest run we instead share
# Qwen3.6 across all audios in Phase A, share Qwen3-Omni across all audios in
# Phase B, and share Qwen3.6 again in Phase C, so each model cold-starts at
# most once per phase regardless of manifest size.
# ---------------------------------------------------------------------------


@dataclass
class _ReviewJob:
    """State carried across phases for a single audio in a manifest run."""

    key: str
    segments_jsonl: Path
    qwen3omni_jsonl: Path
    final_json: Path
    review_output_json: Path
    resources: ReviewLoopResources
    review_rounds: list[dict]
    accumulated: dict[str, dict]
    relabel_rounds: int = 0
    relabel_applied: bool = False
    relabel_map: dict[str, list[str]] | None = None
    relabel_keys: set[str] | None = None
    checkpoint_mode: str | None = None
    resume_phase_c_only: bool = False
    skip_stage: bool = False


def _phase_a_review_one(
    job: _ReviewJob,
    *,
    client,
    model_path: str,
    max_review_rounds: int,
) -> None:
    """Run review-only rounds for one job using a shared Qwen3.6 client."""
    for round_idx in range(1, max_review_rounds + 1):
        records = read_json(job.final_json)
        normalized, relabel_issues = _run_review_round(
            client,
            model_path=model_path,
            records=records,
            round_idx=round_idx,
        )
        if normalized["decision"] == "relabel" and relabel_issues:
            _merge_relabel_targets(job.accumulated, relabel_issues, round_idx)
        job.review_rounds.append(normalized)
        if normalized["decision"] != "relabel" or not relabel_issues:
            break


def _phase_a_review_one_threadsafe(
    job: _ReviewJob,
    *,
    base_url: str,
    model_path: str,
    max_review_rounds: int,
) -> None:
    """Thread-safe wrapper for Phase A review.

    Each worker thread builds its own OpenAI client so we do not rely on the
    thread-safety properties of the client implementation.
    """
    client = create_openai_client(base_url=base_url)
    _phase_a_review_one(
        job,
        client=client,
        model_path=model_path,
        max_review_rounds=max_review_rounds,
    )


def _review_job_payload(job: _ReviewJob) -> dict:
    parent = job.segments_jsonl.parent
    return {
        "key": job.key,
        "segments_jsonl": str(job.segments_jsonl),
        "qwen3omni_jsonl": str(job.qwen3omni_jsonl),
        "final_json": str(job.final_json),
        "review_output_json": str(job.review_output_json),
        "dataspeech_jsonl": str(parent / "dataspeech.jsonl")
        if (parent / "dataspeech.jsonl").exists()
        else "",
        "vox_jsonl": str(parent / "vox.jsonl") if (parent / "vox.jsonl").exists() else "",
        "emotion2vec_jsonl": str(parent / "emotion2vec.jsonl")
        if (parent / "emotion2vec.jsonl").exists()
        else "",
        "pretrained_sed_jsonl": str(parent / "pretrained_sed.jsonl")
        if (parent / "pretrained_sed.jsonl").exists()
        else "",
        "global_context_json": str(parent / "qwen3omni_global_context.json")
        if (parent / "qwen3omni_global_context.json").exists()
        else "",
        "label_plan_json": str(parent / "qwen36_label_plan.json")
        if (parent / "qwen36_label_plan.json").exists()
        else "",
        "accumulated": job.accumulated,
        "review_rounds": job.review_rounds,
    }


def _review_job_from_payload(payload: dict) -> _ReviewJob:
    resources = _load_review_loop_resources(
        Path(payload["segments_jsonl"]),
        Path(payload["dataspeech_jsonl"]) if payload.get("dataspeech_jsonl") else None,
        Path(payload["vox_jsonl"]) if payload.get("vox_jsonl") else None,
        Path(payload["emotion2vec_jsonl"]) if payload.get("emotion2vec_jsonl") else None,
        Path(payload["pretrained_sed_jsonl"]) if payload.get("pretrained_sed_jsonl") else None,
        Path(payload["global_context_json"]) if payload.get("global_context_json") else None,
        Path(payload["label_plan_json"]) if payload.get("label_plan_json") else None,
    )
    return _ReviewJob(
        key=str(payload["key"]),
        segments_jsonl=Path(payload["segments_jsonl"]),
        qwen3omni_jsonl=Path(payload["qwen3omni_jsonl"]),
        final_json=Path(payload["final_json"]),
        review_output_json=Path(payload["review_output_json"]),
        resources=resources,
        review_rounds=list(payload.get("review_rounds") or []),
        accumulated=dict(payload.get("accumulated") or {}),
    )


def _phase_b_relabel_shard_worker(
    gpu_devices: str,
    job_payloads: list[dict],
    relabel_config: OmniRelabelConfig,
) -> int:
    from tools.qwen3omni.replica_pool import set_replica_cuda_devices

    set_replica_cuda_devices(gpu_devices)
    jobs = [_review_job_from_payload(payload) for payload in job_payloads]
    llm, processor, _ = _load_shared_omni_engine(relabel_config)
    try:
        _phase_b_relabel_manifest(
            jobs,
            llm=llm,
            processor=processor,
            relabel_config=relabel_config,
        )
    finally:
        _release_shared_omni_engine(llm, processor)
    return len(jobs)


def _phase_b_relabel_manifest_replicas(
    jobs: list[_ReviewJob],
    *,
    relabel_config: OmniRelabelConfig,
) -> None:
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    from tools.manifest_runtime import split_round_robin
    from tools.qwen3omni.runtime_config import omni_replica_layout

    payloads = [_review_job_payload(job) for job in jobs]
    _, replicas, gpu_groups = omni_replica_layout()
    shard_count = min(replicas, len(payloads))
    shards_payload: list[list[dict]] = [[] for _ in range(shard_count)]
    for idx, payload in enumerate(payloads):
        shards_payload[idx % shard_count].append(payload)

    if len(shards_payload) == 1:
        _phase_b_relabel_shard_worker(gpu_groups[0], shards_payload[0], relabel_config)
        return

    print(
        f"  Phase B data parallel: replicas={shard_count}, "
        f"gpu_groups={gpu_groups[:shard_count]}"
    )
    with ProcessPoolExecutor(
        max_workers=len(shards_payload), mp_context=mp.get_context("spawn")
    ) as executor:
        futures = []
        for shard_idx, shard in enumerate(shards_payload):
            futures.append(
                executor.submit(
                    _phase_b_relabel_shard_worker,
                    gpu_groups[shard_idx],
                    shard,
                    relabel_config,
                )
            )
        for future in futures:
            future.result()


def _phase_b_relabel_manifest(
    jobs: list[_ReviewJob],
    *,
    llm,
    processor,
    relabel_config: OmniRelabelConfig,
) -> None:
    """Relabel all jobs in one merged Omni pass (lossless subset fields)."""
    from tools.qwen3omni.field_subset import expand_field_dependencies
    from tools.qwen3omni.infer import run_omni_on_records

    merged_segments: list[dict] = []
    fields_by_key: dict[str, list[str]] = {}
    dataspeech_by_key: dict[str, dict] = {}
    vox_by_key: dict[str, dict] = {}
    emotion2vec_by_key: dict[str, dict] = {}
    pretrained_sed_by_key: dict[str, dict] = {}
    job_maps: dict[str, dict[str, list[str]]] = {}

    for job in jobs:
        if not job.accumulated:
            continue
        relabel_map = {
            key: list(entry["requested_fields"])
            for key, entry in job.accumulated.items()
            if entry["requested_fields"]
        }
        if not relabel_map:
            continue
        job_maps[job.key] = relabel_map
        qwen_by_key = {
            str(record.get("key", "")): record
            for record in read_jsonl(job.qwen3omni_jsonl)
            if record.get("key")
        }
        for record in job.resources.segment_records:
            key = str(record.get("key", ""))
            if key not in relabel_map:
                continue
            item = dict(record)
            if key in qwen_by_key:
                for field in REVIEWABLE_FIELDS:
                    if field in qwen_by_key[key]:
                        item[field] = qwen_by_key[key][field]
            item["_job_key"] = job.key
            item["_global_context"] = job.resources.global_context
            item["_label_plan"] = job.resources.label_plan
            item["_fields_requested"] = relabel_map[key]
            merged_segments.append(item)
            fields_by_key[key] = expand_field_dependencies(relabel_map[key])
        dataspeech_by_key.update(job.resources.dataspeech_by_key)
        vox_by_key.update(job.resources.vox_by_key)
        emotion2vec_by_key.update(job.resources.emotion2vec_by_key)
        pretrained_sed_by_key.update(job.resources.pretrained_sed_by_key)

    if not merged_segments:
        return

    refreshed = run_omni_on_records(
        merged_segments,
        model_path=relabel_config.model_path,
        batch_size=relabel_config.batch_size,
        max_model_len=relabel_config.max_model_len,
        gpu_memory_utilization=relabel_config.gpu_memory_utilization,
        tensor_parallel_size=relabel_config.tensor_parallel_size,
        seed=relabel_config.seed,
        dataspeech_by_key=dataspeech_by_key,
        vox_by_key=vox_by_key,
        emotion2vec_by_key=emotion2vec_by_key,
        pretrained_sed_by_key=pretrained_sed_by_key,
        llm=llm,
        processor=processor,
        fields_by_key=fields_by_key,
    )
    refreshed_by_key = {str(item.get("key", "")): item for item in refreshed}

    for job in jobs:
        relabel_map = job_maps.get(job.key)
        if not relabel_map:
            continue
        relabel_keys = set(relabel_map.keys())
        shard_refreshed = [
            refreshed_by_key[key] for key in relabel_keys if key in refreshed_by_key
        ]
        if not shard_refreshed:
            continue
        existing_qwen_records = read_jsonl(job.qwen3omni_jsonl)
        updated_qwen_records = _apply_relabel(
            existing_qwen_records, relabel_map, shard_refreshed
        )
        write_jsonl(updated_qwen_records, job.qwen3omni_jsonl)
        base_records = read_json(job.final_json)
        updated_final_records = _merge_final_records(base_records, updated_qwen_records)
        write_json(updated_final_records, job.final_json)

        job.relabel_applied = True
        job.relabel_rounds = 1
        job.relabel_map = relabel_map
        job.relabel_keys = relabel_keys
        for entry in reversed(job.review_rounds):
            if entry["decision"] == "relabel":
                entry["relabel_applied"] = True
                entry["relabel_keys"] = sorted(relabel_keys)
                entry["relabel_fields_by_key"] = relabel_map
                break


def _phase_b_relabel_one(
    job: _ReviewJob,
    *,
    llm,
    processor,
    relabel_config: OmniRelabelConfig,
) -> None:
    """Run Qwen3-Omni relabel for one job, reusing a shared engine."""
    if not job.accumulated:
        return
    relabel_map = {
        key: list(entry["requested_fields"])
        for key, entry in job.accumulated.items()
        if entry["requested_fields"]
    }
    if not relabel_map:
        return
    relabel_keys = set(relabel_map.keys())
    target_segments = [
        record
        for record in job.resources.segment_records
        if str(record.get("key", "")) in relabel_keys
    ]
    if not target_segments:
        return

    from tools.qwen3omni.field_subset import expand_field_dependencies
    from tools.qwen3omni.infer import run_omni_on_records

    qwen_by_key = {
        str(record.get("key", "")): record
        for record in read_jsonl(job.qwen3omni_jsonl)
        if record.get("key")
    }
    enriched_segments = []
    fields_by_key: dict[str, list[str]] = {}
    for record in target_segments:
        key = str(record.get("key", ""))
        item = dict(record)
        if key in qwen_by_key:
            for field in REVIEWABLE_FIELDS:
                if field in qwen_by_key[key]:
                    item[field] = qwen_by_key[key][field]
        enriched_segments.append(item)
        fields_by_key[key] = expand_field_dependencies(relabel_map[key])

    refreshed = run_omni_on_records(
        enriched_segments,
        model_path=relabel_config.model_path,
        batch_size=relabel_config.batch_size,
        max_model_len=relabel_config.max_model_len,
        gpu_memory_utilization=relabel_config.gpu_memory_utilization,
        tensor_parallel_size=relabel_config.tensor_parallel_size,
        seed=relabel_config.seed,
        dataspeech_by_key=job.resources.dataspeech_by_key,
        vox_by_key=job.resources.vox_by_key,
        global_context=job.resources.global_context,
        label_plan=job.resources.label_plan,
        llm=llm,
        processor=processor,
        fields_by_key=relabel_map,
    )
    existing_qwen_records = read_jsonl(job.qwen3omni_jsonl)
    updated_qwen_records = _apply_relabel(existing_qwen_records, relabel_map, refreshed)
    write_jsonl(updated_qwen_records, job.qwen3omni_jsonl)
    base_records = read_json(job.final_json)
    updated_final_records = _merge_final_records(base_records, updated_qwen_records)
    write_json(updated_final_records, job.final_json)

    job.relabel_applied = True
    job.relabel_rounds = 1
    job.relabel_map = relabel_map
    job.relabel_keys = relabel_keys
    for entry in reversed(job.review_rounds):
        if entry["decision"] == "relabel":
            entry["relabel_applied"] = True
            entry["relabel_keys"] = sorted(relabel_keys)
            entry["relabel_fields_by_key"] = relabel_map
            break


def _phase_c_confirm_one(
    job: _ReviewJob,
    *,
    client,
    model_path: str,
) -> None:
    """Run a single final confirm review for one job."""
    confirm_round_idx = job.review_rounds[-1]["round"] + 1 if job.review_rounds else 1
    records = read_json(job.final_json)
    normalized, _ = _run_review_round(
        client,
        model_path=model_path,
        records=records,
        round_idx=confirm_round_idx,
    )
    if normalized["decision"] == "relabel":
        normalized["decision"] = "proceed_with_warnings"
        for issue in normalized["issues"]:
            if issue["action"] == "relabel":
                issue["action"] = "keep"
                issue["requested_fields"] = []
    normalized["is_final_confirm"] = True
    job.review_rounds.append(normalized)


def _phase_c_confirm_one_threadsafe(
    job: _ReviewJob,
    *,
    base_url: str,
    model_path: str,
) -> None:
    """Thread-safe wrapper for Phase C confirm review."""
    client = create_openai_client(base_url=base_url)
    _phase_c_confirm_one(job, client=client, model_path=model_path)


def _run_jobs_parallel(
    jobs: list[_ReviewJob],
    *,
    concurrency: int,
    desc: str,
    worker_fn,
) -> None:
    """Run one independent job function per audio with bounded concurrency."""
    if not jobs:
        return
    concurrency = max(1, int(concurrency))
    if concurrency == 1 or len(jobs) == 1:
        for job in jobs:
            worker_fn(job)
        return

    print(f"  {desc}: running {len(jobs)} jobs with concurrency={concurrency}")
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        future_to_job = {executor.submit(worker_fn, job): job for job in jobs}
        for future in as_completed(future_to_job):
            job = future_to_job[future]
            future.result()


def _load_shared_omni_engine(relabel_config: OmniRelabelConfig):
    """Load a single Qwen3-Omni vLLM engine shared across all jobs."""
    from tools.qwen3omni.infer import (
        _load_omni_runtime,
        default_tensor_parallel_size,
    )
    from tools.qwen3omni.runtime_config import (
        omni_gpu_memory_utilization,
        omni_limit_mm_per_prompt,
        omni_max_num_batched_tokens,
        omni_max_num_seqs,
        omni_moe_backend,
        omni_tensor_parallel_size,
    )
    from tools.qwen3omni.warm_cache import take_warm_engine

    tp_size = relabel_config.tensor_parallel_size or omni_tensor_parallel_size()
    gpu_mem = (
        relabel_config.gpu_memory_utilization
        if relabel_config.gpu_memory_utilization > 0
        else omni_gpu_memory_utilization()
    )
    llm, processor = take_warm_engine(
        model_path=relabel_config.model_path,
        tensor_parallel_size=tp_size,
    )
    if llm is not None and processor is not None:
        return llm, processor, tp_size

    Qwen3OmniMoeProcessor, LLM, _ = _load_omni_runtime()
    max_seqs = omni_max_num_seqs()
    print(
        f"  Loading shared Qwen3-Omni engine: model={relabel_config.model_path}, "
        f"tp={tp_size}, max_num_seqs={max_seqs}"
    )
    llm = LLM(
        model=relabel_config.model_path,
        trust_remote_code=True,
        gpu_memory_utilization=gpu_mem,
        tensor_parallel_size=tp_size,
        limit_mm_per_prompt=omni_limit_mm_per_prompt(),
        max_num_seqs=max_seqs,
        max_num_batched_tokens=omni_max_num_batched_tokens(relabel_config.max_model_len),
        max_model_len=relabel_config.max_model_len,
        seed=relabel_config.seed,
        moe_backend=omni_moe_backend(),
    )
    processor = Qwen3OmniMoeProcessor.from_pretrained(relabel_config.model_path)
    return llm, processor, tp_size


def _release_shared_omni_engine(llm, processor) -> None:
    """Release the shared Qwen3-Omni engine and free CUDA memory."""
    from tools.qwen3omni.infer import shutdown_omni_runtime

    shutdown_omni_runtime(llm, processor)


def _persist_job_results(
    jobs: list["_ReviewJob"],
    *,
    max_review_rounds: int,
    mode: str,
) -> list[dict]:
    """Build and write per-job result dicts to disk.

    Used both as an interim checkpoint after Phase B and as the final write
    after Phase C (which overwrites the Phase B checkpoint). The ``mode``
    string is recorded in each result so downstream tooling can tell whether
    the file represents pre- or post-confirm state.
    """
    results: list[dict] = []
    for job in jobs:
        result = _build_review_loop_result(
            job.review_rounds, job.relabel_rounds, max_review_rounds
        )
        result["mode"] = mode
        try:
            write_json(result, job.review_output_json)
        except Exception as exc:  # pragma: no cover - filesystem errors
            print(
                f"  [persist] {job.key}: failed to write {job.review_output_json}: {exc!r}"
            )
        results.append(result)
    return results


def _load_review_checkpoint(review_output_json: Path) -> dict | None:
    if not review_output_json.exists():
        return None
    try:
        data = read_json(review_output_json)
    except Exception as exc:
        print(f"  [resume] failed to read checkpoint {review_output_json}: {exc!r}")
        return None
    return data if isinstance(data, dict) else None


RESUMEABLE_PHASE_C_MODES = {
    "manifest_serial:phase_b",
    "manifest_serial:phase_c_failed",
    "manifest_serial:phase_c_skipped",
    "manifest_serial:no_confirm",
}


FINALIZED_REVIEW_MODES = {
    "manifest_serial",
}


def _hydrate_job_from_checkpoint(
    job: _ReviewJob,
    checkpoint: dict,
    *,
    final_confirm_review: bool,
) -> str:
    """Hydrate a review job from an existing checkpoint.

    Returns one of:
      - ``fresh``: ignore checkpoint and rerun Phase A/B from scratch
      - ``resume_phase_c``: reuse Phase B checkpoint and only run Phase C
      - ``done``: checkpoint already represents a final result; skip this job
    """
    mode = str(checkpoint.get("mode") or "")
    rounds = checkpoint.get("rounds")
    if not isinstance(rounds, list):
        return "fresh"

    job.review_rounds = rounds
    job.relabel_rounds = int(checkpoint.get("relabel_rounds") or 0)
    job.relabel_applied = job.relabel_rounds > 0 or any(
        bool((entry or {}).get("relabel_applied"))
        for entry in rounds
        if isinstance(entry, dict)
    )
    job.checkpoint_mode = mode or None

    if mode in FINALIZED_REVIEW_MODES:
        job.skip_stage = True
        return "done"

    if (
        mode in RESUMEABLE_PHASE_C_MODES
        and final_confirm_review
        and job.relabel_applied
        and job.review_rounds
    ):
        job.resume_phase_c_only = True
        return "resume_phase_c"

    if mode in RESUMEABLE_PHASE_C_MODES and (
        not final_confirm_review or not job.relabel_applied
    ):
        job.skip_stage = True
        return "done"

    return "fresh"


def _query_gpu_memory() -> list[dict]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []
    rows: list[dict] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        try:
            rows.append(
                {
                    "index": int(parts[0]),
                    "used_mib": int(parts[1]),
                    "free_mib": int(parts[2]),
                    "total_mib": int(parts[3]),
                }
            )
        except ValueError:
            continue
    return rows


def _wait_for_gpu_memory_stabilization(
    gpu_indices: list[int],
    *,
    min_free_ratio: float | None = None,
    timeout_s: int = 60,
    poll_interval_s: float = 2.0,
    stable_polls: int = 3,
) -> None:
    """Wait for CUDA memory to stop changing after a vLLM shutdown.

    vLLM worker processes sometimes return from ``shutdown()`` slightly before
    all child processes / NCCL / CUDA allocations have disappeared. This
    helper waits for the targeted GPUs to stabilize; if ``min_free_ratio`` is
    provided, it exits earlier once every tracked GPU reaches that free-memory
    ratio.
    """
    gpu_indices = sorted(set(int(i) for i in gpu_indices if int(i) >= 0))
    if not gpu_indices:
        return
    deadline = time.time() + max(1, int(timeout_s))
    last_snapshot: tuple[tuple[int, int], ...] | None = None
    stable_count = 0
    while time.time() < deadline:
        rows = _query_gpu_memory()
        tracked = [row for row in rows if row.get("index") in gpu_indices]
        if len(tracked) != len(gpu_indices):
            return
        snapshot = tuple((row["index"], row["used_mib"]) for row in tracked)
        if snapshot == last_snapshot:
            stable_count += 1
        else:
            stable_count = 0
            last_snapshot = snapshot

        if min_free_ratio is not None:
            if all(
                row["total_mib"] > 0
                and (row["free_mib"] / row["total_mib"]) >= min_free_ratio
                for row in tracked
            ):
                print(
                    "  GPU memory recovered enough for next phase: "
                    + ", ".join(
                        f"cuda:{row['index']} free={row['free_mib'] / 1024:.2f}GiB"
                        for row in tracked
                    )
                )
                return

        if stable_count >= max(1, int(stable_polls)):
            print(
                "  GPU memory stabilized after release: "
                + ", ".join(
                    f"cuda:{row['index']} used={row['used_mib'] / 1024:.2f}GiB "
                    f"free={row['free_mib'] / 1024:.2f}GiB"
                    for row in tracked
                )
            )
            return
        time.sleep(max(0.1, float(poll_interval_s)))

    rows = _query_gpu_memory()
    tracked = [row for row in rows if row.get("index") in gpu_indices]
    if tracked:
        print(
            "  Warning: GPU memory did not fully settle before timeout; proceeding with "
            + ", ".join(
                f"cuda:{row['index']} used={row['used_mib'] / 1024:.2f}GiB "
                f"free={row['free_mib'] / 1024:.2f}GiB"
                for row in tracked
            )
        )


def stage_qwen36_review_loop_manifest(
    job_specs: list[dict],
    *,
    model_path: str,
    qwen_omni_model: str,
    qwen_omni_batch_size: int = 4,
    qwen_omni_max_model_len: int = 32768,
    qwen_omni_gpu_memory_utilization: float = 0.5,
    qwen_omni_tensor_parallel_size: int = 0,
    qwen_omni_seed: int = 1234,
    max_review_rounds: int = 2,
    manage_qwen36_server: bool = False,
    qwen36_vllm_bin: str | None = None,
    qwen36_server_port: int = 8000,
    qwen36_server_log: Path | None = None,
    qwen36_tensor_parallel_size: int = 8,
    qwen36_max_model_len: int = 65536,
    qwen36_gpu_memory_utilization: float = 0.85,
    qwen36_phase_c_gpu_memory_utilization: float | None = 0.65,
    qwen36_review_concurrency: int = 16,
    qwen36_max_num_seqs: int = 64,
    qwen36_start_timeout_s: int = 600,
    base_url: str | None = None,
    final_confirm_review: bool = True,
    progress_desc: str = "11_review",
) -> list[dict]:
    """Run Stage 11 across an entire manifest with one cold start per phase.

    ``job_specs`` is a list of dicts. Each dict must have these keys:
        - key (str): identifier used in logs
        - segments_jsonl (Path)
        - qwen3omni_jsonl (Path)
        - final_json (Path)
        - review_output_json (Path)
        - dataspeech_jsonl (Path | None)
        - vox_jsonl (Path | None)
        - global_context_json (Path | None)
        - label_plan_json (Path | None)

    Returns a list of per-job result dicts in the same order as ``job_specs``.
    Each per-job ``review_output_json`` is also written to disk.
    """
    try:
        from tqdm import tqdm  # type: ignore
    except ImportError:  # pragma: no cover

        def tqdm(it, **_kwargs):  # type: ignore
            return it

    print(
        f"\n[Stage 11] manifest review loop: {len(job_specs)} audios, "
        "shared Qwen3.6 + shared Qwen3-Omni"
    )
    resolved_base_url = base_url or os.getenv(
        "OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL
    )
    server_manager = None
    if manage_qwen36_server:
        if not qwen36_vllm_bin:
            raise ValueError("manage_qwen36_server=True requires qwen36_vllm_bin")
        server_manager = ManagedQwen36Server(
            base_url=resolved_base_url,
            vllm_bin=qwen36_vllm_bin,
            model_path=model_path,
            port=qwen36_server_port,
            log_path=qwen36_server_log
            or Path(f"/tmp/qwen36_review_loop_{qwen36_server_port}.log"),
            tensor_parallel_size=qwen36_tensor_parallel_size,
            max_model_len=qwen36_max_model_len,
            gpu_memory_utilization=qwen36_gpu_memory_utilization,
            max_num_seqs=qwen36_max_num_seqs,
            start_timeout_s=qwen36_start_timeout_s,
        )

    relabel_config = OmniRelabelConfig(
        model_path=qwen_omni_model,
        batch_size=qwen_omni_batch_size,
        max_model_len=qwen_omni_max_model_len,
        gpu_memory_utilization=qwen_omni_gpu_memory_utilization,
        tensor_parallel_size=qwen_omni_tensor_parallel_size,
        seed=qwen_omni_seed,
    )
    max_review_rounds = max(1, int(max_review_rounds))

    # Build per-job state objects (load resources once per job) and decide
    # whether each job is fresh, already complete, or resumable from a Phase B
    # checkpoint directly into Phase C.
    jobs: list[_ReviewJob] = []
    fresh_jobs: list[_ReviewJob] = []
    resume_phase_c_jobs: list[_ReviewJob] = []
    done_jobs: list[_ReviewJob] = []
    for spec in job_specs:
        resources = _load_review_loop_resources(
            spec["segments_jsonl"],
            spec.get("dataspeech_jsonl"),
            spec.get("vox_jsonl"),
            spec.get("emotion2vec_jsonl"),
            spec.get("pretrained_sed_jsonl"),
            spec.get("global_context_json"),
            spec.get("label_plan_json"),
        )
        job = _ReviewJob(
            key=str(spec.get("key", "")),
            segments_jsonl=spec["segments_jsonl"],
            qwen3omni_jsonl=spec["qwen3omni_jsonl"],
            final_json=spec["final_json"],
            review_output_json=spec["review_output_json"],
            resources=resources,
            review_rounds=[],
            accumulated={},
        )
        jobs.append(job)

        checkpoint = _load_review_checkpoint(job.review_output_json)
        if checkpoint is None:
            fresh_jobs.append(job)
            continue

        resume_state = _hydrate_job_from_checkpoint(
            job,
            checkpoint,
            final_confirm_review=final_confirm_review,
        )
        if resume_state == "resume_phase_c":
            resume_phase_c_jobs.append(job)
        elif resume_state == "done":
            done_jobs.append(job)
        else:
            fresh_jobs.append(job)

    print(
        f"  Stage 11 plan: fresh={len(fresh_jobs)}, "
        f"resume_phase_c={len(resume_phase_c_jobs)}, done={len(done_jobs)}"
    )

    # ------------------------------------------------------------
    # Phase A: review-only across fresh jobs (Qwen3.6 stays up the whole time)
    # ------------------------------------------------------------
    if fresh_jobs:
        phase_a_failures: list[str] = []
        try:
            if server_manager:
                server_manager.start()

            def _phase_a_worker(job: _ReviewJob) -> None:
                try:
                    _phase_a_review_one_threadsafe(
                        job,
                        base_url=resolved_base_url,
                        model_path=model_path,
                        max_review_rounds=max_review_rounds,
                    )
                except Exception as exc:
                    print(f"  [Phase A] {job.key}: review failed: {exc!r}")
                    phase_a_failures.append(job.key)

            _run_jobs_parallel(
                fresh_jobs,
                concurrency=qwen36_review_concurrency,
                desc=f"{progress_desc}:phase_a_review",
                worker_fn=_phase_a_worker,
            )
        finally:
            if server_manager:
                server_manager.stop("after phase A")

        if phase_a_failures:
            n = len(phase_a_failures)
            print(f"  [Phase A] {n}/{len(fresh_jobs)} jobs FAILED review: {phase_a_failures}")
            # Write failure report alongside the first job's review output
            if job_specs:
                report_path = Path(job_specs[0]["review_output_json"]).parent.parent / "stage11_phase_a_failures.json"
                write_json(
                    {"failed_jobs": phase_a_failures, "total_fresh": len(fresh_jobs),
                     "reason": "context_too_long or API error"},
                    report_path,
                )
                print(f"  [Phase A] failure report: {report_path}")
    else:
        print("  Phase A: all pending jobs already have checkpoints; skipping")

    # ------------------------------------------------------------
    # Rule-based prior-vs-prediction check (runs after Phase A,
    # before Phase B — injects additional relabel targets from
    # PretrainedSED paralinguistic consistency violations)
    # ------------------------------------------------------------
    if os.getenv("REVIEW_CHECK_PRIOR_CONSISTENCY", "1") == "1":
        rule_added = 0
        for job in fresh_jobs:
            records = read_json(job.final_json)
            issues = _check_prior_paralinguistic_consistency(
                records, job.resources.pretrained_sed_by_key
            )
            for issue in issues:
                key = issue["key"]
                entry = job.accumulated.get(key)
                if entry is None:
                    entry = {
                        "key": key,
                        "round": 0,
                        "requested_fields": [],
                    }
                    job.accumulated[key] = entry
                rf = entry.setdefault("requested_fields", [])
                for f in issue.get("requested_fields", []):
                    if f not in rf:
                        rf.append(f)
                rule_added += 1
        if rule_added:
            print(f"  [Rule] prior-consistency check added {rule_added} segment(s) for relabel")

    # ------------------------------------------------------------
    # Phase B: Qwen3-Omni relabel across fresh jobs (engine stays loaded)
    # ------------------------------------------------------------
    jobs_to_relabel = [job for job in fresh_jobs if job.accumulated]
    if jobs_to_relabel:
        total_segments = 0
        total_field_requests = 0
        for job in jobs_to_relabel:
            for entry in job.accumulated.values():
                fields = entry.get("requested_fields") or []
                if fields:
                    total_field_requests += len(fields)
                    total_segments += 1
        print(
            f"  Phase B: {len(jobs_to_relabel)}/{len(fresh_jobs)} fresh audios need relabel, "
            f"~{total_segments} segments, {total_field_requests} field requests"
        )
        llm = None
        processor = None
        omni_tp_size = 0
        try:
            from tools.qwen3omni.runtime_config import phase_b_replicas_enabled

            if phase_b_replicas_enabled():
                _phase_b_relabel_manifest_replicas(
                    jobs_to_relabel,
                    relabel_config=relabel_config,
                )
            else:
                llm, processor, omni_tp_size = _load_shared_omni_engine(relabel_config)
                _phase_b_relabel_manifest(
                    jobs_to_relabel,
                    llm=llm,
                    processor=processor,
                    relabel_config=relabel_config,
                )
        finally:
            if llm is not None:
                _release_shared_omni_engine(llm, processor)
                if omni_tp_size > 0:
                    _wait_for_gpu_memory_stabilization(
                        list(range(omni_tp_size)),
                        min_free_ratio=qwen36_phase_c_gpu_memory_utilization,
                        timeout_s=90,
                        poll_interval_s=2.0,
                        stable_polls=3,
                    )
    else:
        print("  Phase B: no fresh audios require relabel; skipping Qwen3-Omni load")

    # ------------------------------------------------------------
    # Checkpoint after Phase B: persist current review_loop state to disk so a
    # later Phase C failure cannot lose the review_rounds we already have.
    # Phase C, if it runs successfully, will overwrite these files with the
    # post-confirm version. Resume-only jobs already have this checkpoint, so
    # we only need to write fresh jobs here.
    # ------------------------------------------------------------
    if fresh_jobs:
        _persist_job_results(
            fresh_jobs,
            max_review_rounds=max_review_rounds,
            mode="manifest_serial:phase_b",
        )

    # ------------------------------------------------------------
    # Phase C (optional): one final confirm review across audios that relabeled
    #
    # Phase C is purely a sanity check. If Qwen3.6 cannot start here (typically
    # because other GPU jobs are now competing for memory), we degrade
    # gracefully: log the failure, mark mode as ``phase_c_skipped`` and keep
    # the Phase B checkpoint as the final result instead of crashing the whole
    # manifest run. ``qwen36_phase_c_gpu_memory_utilization`` lets us start
    # Phase C with a smaller footprint than Phase A (where we were lucky to
    # have the GPUs to ourselves).
    # ------------------------------------------------------------
    jobs_to_confirm = [
        job for job in (*fresh_jobs, *resume_phase_c_jobs) if job.relabel_applied
    ]
    phase_c_ran = False
    phase_c_error: BaseException | None = None
    phase_c_started = False
    if final_confirm_review and jobs_to_confirm:
        # Apply the Phase-C-specific GPU memory utilization to the managed
        # server before restarting it. Falls back to the Phase A value when
        # ``None`` was passed.
        phase_c_util = (
            qwen36_phase_c_gpu_memory_utilization
            if qwen36_phase_c_gpu_memory_utilization is not None
            else qwen36_gpu_memory_utilization
        )
        if server_manager and phase_c_util != server_manager.gpu_memory_utilization:
            print(
                f"  Phase C: lowering Qwen3.6 gpu_memory_utilization "
                f"{server_manager.gpu_memory_utilization} -> {phase_c_util}"
            )
            server_manager.gpu_memory_utilization = float(phase_c_util)
        try:
            if server_manager:
                server_manager.start()
            phase_c_started = True

            def _phase_c_worker(job: _ReviewJob) -> None:
                try:
                    _phase_c_confirm_one_threadsafe(
                        job,
                        base_url=resolved_base_url,
                        model_path=model_path,
                    )
                except Exception as exc:
                    print(f"  [Phase C] {job.key}: confirm review failed: {exc!r}")

            _run_jobs_parallel(
                jobs_to_confirm,
                concurrency=qwen36_review_concurrency,
                desc=f"{progress_desc}:phase_c_confirm",
                worker_fn=_phase_c_worker,
            )
            phase_c_ran = True
        except Exception as exc:
            phase_c_error = exc
            print(
                "  [Phase C] failed to start Qwen3.6 for final confirm review; "
                f"keeping Phase B results as final. error={exc!r}"
            )
        finally:
            if server_manager and phase_c_started:
                try:
                    server_manager.stop("after phase C")
                except Exception as exc:
                    print(f"  [Phase C] server stop raised: {exc!r}")

    # ------------------------------------------------------------
    # Final write: overwrite the Phase B checkpoint with post-confirm state
    # (or, if Phase C was skipped/failed, mark mode accordingly so callers
    # know the file holds pre-confirm results).
    # ------------------------------------------------------------
    if phase_c_ran:
        final_mode = "manifest_serial"
    elif phase_c_error is not None:
        final_mode = "manifest_serial:phase_c_failed"
    elif final_confirm_review and jobs_to_confirm:
        # Should be unreachable, but keep a label for completeness.
        final_mode = "manifest_serial:phase_c_skipped"
    elif not final_confirm_review:
        final_mode = "manifest_serial:no_confirm"
    else:
        # No relabel happened, so Phase C was a no-op by design.
        final_mode = "manifest_serial"
    active_jobs = [job for job in jobs if not job.skip_stage]
    if active_jobs:
        _persist_job_results(
            active_jobs,
            max_review_rounds=max_review_rounds,
            mode=final_mode,
        )

    # Preserve original ordering in the returned result list. Completed jobs
    # keep their existing on-disk result unchanged; active jobs are re-read
    # from the just-written file so callers receive the exact persisted state.
    results: list[dict] = []
    for job in jobs:
        checkpoint = _load_review_checkpoint(job.review_output_json)
        if checkpoint is not None:
            results.append(checkpoint)
        else:
            results.append(
                _build_review_loop_result(
                    job.review_rounds, job.relabel_rounds, max_review_rounds
                )
            )
    print(
        f"  Manifest review loop done: "
        f"{sum(1 for j in active_jobs if j.relabel_applied) + sum(1 for j in done_jobs if j.relabel_applied)} relabeled, "
        f"{len(jobs)} total, mode={final_mode}, resumed_phase_c={len(resume_phase_c_jobs)}, skipped_done={len(done_jobs)}"
    )
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Qwen3.6 review + agentic relabel loop"
    )
    parser.add_argument("--segments-jsonl", required=True)
    parser.add_argument("--qwen3omni-jsonl", required=True)
    parser.add_argument("--final-json", required=True)
    parser.add_argument("--review-output-json", required=True)
    parser.add_argument(
        "--qwen36-model", default=os.environ.get("QWEN36_MODEL", "Qwen3.6-27B")
    )
    parser.add_argument("--qwen-omni-model", required=True)
    parser.add_argument("--dataspeech-jsonl")
    parser.add_argument("--vox-jsonl")
    parser.add_argument("--emotion2vec-jsonl")
    parser.add_argument("--pretrained-sed-jsonl")
    parser.add_argument("--global-context-json")
    parser.add_argument("--label-plan-json")
    parser.add_argument("--qwen-omni-batch-size", type=int, default=4)
    parser.add_argument("--qwen-omni-max-model-len", type=int, default=32768)
    parser.add_argument("--qwen-omni-gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--qwen-omni-tensor-parallel-size", type=int, default=0)
    parser.add_argument("--qwen-omni-seed", type=int, default=1234)
    parser.add_argument("--max-review-rounds", type=int, default=2)
    parser.add_argument("--manage-qwen36-server", action="store_true")
    parser.add_argument("--qwen36-vllm-bin")
    parser.add_argument("--qwen36-server-port", type=int, default=8000)
    parser.add_argument("--qwen36-server-log")
    parser.add_argument("--qwen36-tensor-parallel-size", type=int, default=8)
    parser.add_argument("--qwen36-max-model-len", type=int, default=262144)
    parser.add_argument("--qwen36-gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--qwen36-max-num-seqs", type=int, default=512)
    parser.add_argument("--qwen36-start-timeout-s", type=int, default=600)
    parser.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
    )
    parser.add_argument(
        "--no-serial-review-relabel",
        action="store_true",
        help="Use legacy interleaved review/relabel within each round (not recommended).",
    )
    parser.add_argument(
        "--no-final-confirm-review",
        action="store_true",
        help="Skip the final confirmation review after Omni relabel (serial mode only).",
    )
    args = parser.parse_args()

    stage_qwen36_review_loop(
        Path(args.segments_jsonl),
        Path(args.qwen3omni_jsonl),
        Path(args.final_json),
        Path(args.review_output_json),
        args.qwen36_model,
        args.qwen_omni_model,
        dataspeech_jsonl=Path(args.dataspeech_jsonl) if args.dataspeech_jsonl else None,
        vox_jsonl=Path(args.vox_jsonl) if args.vox_jsonl else None,
        emotion2vec_jsonl=Path(args.emotion2vec_jsonl) if args.emotion2vec_jsonl else None,
        pretrained_sed_jsonl=Path(args.pretrained_sed_jsonl) if args.pretrained_sed_jsonl else None,
        global_context_json=Path(args.global_context_json)
        if args.global_context_json
        else None,
        label_plan_json=Path(args.label_plan_json) if args.label_plan_json else None,
        qwen_omni_batch_size=args.qwen_omni_batch_size,
        qwen_omni_max_model_len=args.qwen_omni_max_model_len,
        qwen_omni_gpu_memory_utilization=args.qwen_omni_gpu_memory_utilization,
        qwen_omni_tensor_parallel_size=args.qwen_omni_tensor_parallel_size,
        qwen_omni_seed=args.qwen_omni_seed,
        max_review_rounds=args.max_review_rounds,
        manage_qwen36_server=args.manage_qwen36_server,
        qwen36_vllm_bin=args.qwen36_vllm_bin,
        qwen36_server_port=args.qwen36_server_port,
        qwen36_server_log=Path(args.qwen36_server_log)
        if args.qwen36_server_log
        else None,
        qwen36_tensor_parallel_size=args.qwen36_tensor_parallel_size,
        qwen36_max_model_len=args.qwen36_max_model_len,
        qwen36_gpu_memory_utilization=args.qwen36_gpu_memory_utilization,
        qwen36_max_num_seqs=args.qwen36_max_num_seqs,
        qwen36_start_timeout_s=args.qwen36_start_timeout_s,
        base_url=args.base_url,
        serial_review_relabel=not args.no_serial_review_relabel,
        final_confirm_review=not args.no_final_confirm_review,
    )


if __name__ == "__main__":
    main()
