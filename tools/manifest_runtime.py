import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from tools.common import read_jsonl, write_jsonl


@dataclass
class ManifestJob:
    audio: Path
    output_dir: Path
    json_path: str = ""


def load_jobs(manifest: Path, output_root: Path) -> list[ManifestJob]:
    items = json.loads(manifest.read_text(encoding="utf-8"))
    manifest_dir = manifest.parent
    jobs = []
    for item in items:
        audio = Path(item["new_audio_path"])
        if not audio.is_absolute():
            audio = (manifest_dir / audio).resolve()
        json_path = item.get("new_json_path", "")
        if json_path:
            json_file = Path(json_path)
            if not json_file.is_absolute():
                json_file = manifest_dir / json_file
            json_path = str(json_file)
        jobs.append(
            ManifestJob(
                audio=audio,
                output_dir=output_root / audio.stem,
                json_path=json_path,
            )
        )
    return jobs


def split_round_robin(items: list[ManifestJob], parts: int) -> list[list[ManifestJob]]:
    shards = [[] for _ in range(parts)]
    for idx, item in enumerate(items):
        shards[idx % parts].append(item)
    return [shard for shard in shards if shard]


def artifact_ready(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 2


def cleanmel_output_exists(output_path: Path) -> bool:
    # A valid wav is larger than the 44-byte header; this avoids treating empty
    # or interrupted writes as completed work.
    return output_path.exists() and output_path.stat().st_size > 44


def vibevoice_output_exists(job: ManifestJob) -> bool:
    return artifact_ready(job.output_dir / "vibevoice_segments.json")


def append_skip_log(output_root: Path, log_name: str, record: dict) -> None:
    log_path = output_root / log_name
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def append_cleanmel_skip_log(output_root: Path, audio: Path, reason: str) -> None:
    append_skip_log(output_root, "cleanmel_skipped.jsonl", {"audio": str(audio), "reason": reason})


def append_vibevoice_skip_log(output_root: Path, audio: Path, reason: str) -> None:
    append_skip_log(output_root, "vibevoice_skipped.jsonl", {"audio": str(audio), "reason": reason})


def append_manifest_skip_log(output_root: Path, audio: Path, stage: int, reason: str) -> None:
    append_skip_log(
        output_root,
        "manifest_skipped.jsonl",
        {"audio": str(audio), "stage": stage, "reason": reason},
    )


def check_prerequisites(paths: list[tuple[Path, str]]) -> tuple[bool, str]:
    for path, label in paths:
        if not path.exists():
            return False, f"missing_{label}"
        if not artifact_ready(path):
            return False, f"empty_{label}"
    return True, ""


def skip_job(job: ManifestJob, output_root: Path, stage: int, reason: str, pbar=None) -> None:
    append_manifest_skip_log(output_root, job.audio, stage, reason)
    print(f"  skip: {job.audio.name} ({reason})")
    if pbar is not None:
        pbar.update(1)


def collect_segments_jsonl(
    jobs: list[ManifestJob],
    output_root: Path,
    stage: int,
    desc: str,
) -> tuple[Path, Path, dict[str, ManifestJob], int, int]:
    merged_in = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False, encoding="utf-8")
    merged_out = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False, encoding="utf-8")
    merged_in.close()
    merged_out.close()

    key_to_job: dict[str, ManifestJob] = {}
    pending = 0
    skipped = 0
    with open(merged_in.name, "w", encoding="utf-8") as fout:
        for job in tqdm(jobs, desc=desc):
            seg_path = job.output_dir / "segments.jsonl"
            ok, reason = check_prerequisites([(seg_path, "segments_jsonl")])
            if not ok:
                skip_job(job, output_root, stage, reason)
                skipped += 1
                continue
            for record in read_jsonl(seg_path):
                key_to_job[record["key"]] = job
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                pending += 1

    return Path(merged_in.name), Path(merged_out.name), key_to_job, pending, skipped


def scatter_jsonl_by_job(
    jobs: list[ManifestJob],
    output_jsonl: Path,
    key_to_job: dict[str, ManifestJob],
    output_name: str,
) -> None:
    by_job: dict[Path, list[dict]] = {job.output_dir: [] for job in jobs}
    with open(output_jsonl, encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            record = json.loads(line)
            job = key_to_job.get(record["key"])
            if job is not None:
                by_job[job.output_dir].append(record)

    for job in jobs:
        if by_job[job.output_dir]:
            write_jsonl(by_job[job.output_dir], job.output_dir / output_name)


def scatter_omni_results_by_job(
    records: list[dict],
    jobs: list[ManifestJob],
    output_name: str = "qwen3omni.jsonl",
) -> None:
    by_job_key: dict[str, list[dict]] = {job.output_dir.name: [] for job in jobs}
    for record in records:
        job_key = record.get("_job_key")
        cleaned = dict(record)
        cleaned.pop("_job_key", None)
        cleaned.pop("_global_context", None)
        cleaned.pop("_label_plan", None)
        if job_key and job_key in by_job_key:
            by_job_key[job_key].append(cleaned)

    for job in jobs:
        job_records = by_job_key.get(job.output_dir.name, [])
        if job_records:
            write_jsonl(job_records, job.output_dir / output_name)


def collect_labeling_segments(
    jobs: list[ManifestJob],
    output_root: Path,
    stage: int = 9,
    desc: str = "09_qwen3omni_collect",
) -> tuple[list[dict], dict[str, dict], dict[str, dict], dict[str, dict], dict[str, dict], list[ManifestJob], int, int]:
    """Merge segments across jobs for Stage 9, attaching per-job metadata.

    Returns:
        (merged_records, dataspeech_by_key, vox_by_key,
         emotion2vec_by_key, pretrained_sed_by_key,
         runnable_jobs, pending_count, skipped_count)
    """
    merged_records: list[dict] = []
    dataspeech_by_key: dict[str, dict] = {}
    vox_by_key: dict[str, dict] = {}
    emotion2vec_by_key: dict[str, dict] = {}
    pretrained_sed_by_key: dict[str, dict] = {}
    runnable_jobs: list[ManifestJob] = []
    skipped = 0

    for job in tqdm(jobs, desc=desc):
        seg_path = job.output_dir / "segments.jsonl"
        global_context_json = job.output_dir / "qwen3omni_global_context.json"
        label_plan_json = job.output_dir / "qwen36_label_plan.json"
        ok, reason = check_prerequisites(
            [
                (seg_path, "segments_jsonl"),
                (global_context_json, "global_context_json"),
                (label_plan_json, "label_plan_json"),
            ]
        )
        if not ok:
            skip_job(job, output_root, stage, reason)
            skipped += 1
            continue

        runnable_jobs.append(job)
        job_key = job.output_dir.name
        global_context = json.loads(global_context_json.read_text(encoding="utf-8"))
        label_plan = json.loads(label_plan_json.read_text(encoding="utf-8"))

        ds_path = job.output_dir / "dataspeech.jsonl"
        vx_path = job.output_dir / "vox.jsonl"
        emo_path = job.output_dir / "emotion2vec.jsonl"
        psed_path = job.output_dir / "pretrained_sed.jsonl"
        if ds_path.exists():
            for record in read_jsonl(ds_path):
                key = str(record.get("key", ""))
                if key:
                    dataspeech_by_key[key] = record
        if vx_path.exists():
            for record in read_jsonl(vx_path):
                key = str(record.get("key", ""))
                if key:
                    vox_by_key[key] = record
        if emo_path.exists():
            for record in read_jsonl(emo_path):
                key = str(record.get("audio_id", record.get("key", "")))
                if key:
                    emotion2vec_by_key[key] = record
        if psed_path.exists():
            for record in read_jsonl(psed_path):
                key = str(record.get("key", ""))
                if key:
                    pretrained_sed_by_key[key] = record

        for record in read_jsonl(seg_path):
            item = dict(record)
            item["_job_key"] = job_key
            item["_global_context"] = global_context
            item["_label_plan"] = label_plan
            merged_records.append(item)

    return (
        merged_records,
        dataspeech_by_key,
        vox_by_key,
        emotion2vec_by_key,
        pretrained_sed_by_key,
        runnable_jobs,
        len(merged_records),
        skipped,
    )


def cleanup_temp_files(*paths: Path) -> None:
    for path in paths:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
