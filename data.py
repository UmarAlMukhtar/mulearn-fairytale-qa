"""Load the pinned FairytaleQA source splits."""

import hashlib
import json
import random
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

DATASET_REVISION = "b6c76a77359f133f9ee087b65c52a686fada7c15"
SOURCE_URL = f"https://huggingface.co/datasets/GEM/FairytaleQA/resolve/{DATASET_REVISION}"
SOURCE_SHA256 = {
    "train": "41c17f4b51f52b215af05fdaee66f7f31de24455083c395837565b91f35b50c1",
    "valid": "d14f070e6b11334d054efeb795574833450a41a8d6403c201e1a8cafc2733fd4",
    "test": "8e5fcacea2da0cce61a151074adaf45e6080fd6670be84c44a66eb02388b9e08",
}
SOURCE_COUNTS = {"train": 8548, "valid": 1025, "test": 1007}
MAX_SOURCE_BYTES = 16 * 1024 * 1024


def normalize_record(raw: dict, index: int) -> dict:
    if not isinstance(raw, dict):
        raise ValueError(f"Row {index} must be an object")

    row = {"source_index": index}
    for field in ("story_name", "content", "question"):
        value = raw.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Row {index} requires nonblank text in {field}")
        row[field] = value.strip()

    answers = raw.get("answer")
    if isinstance(answers, str):
        answers = [answers]
    if not isinstance(answers, list) or not answers or any(
        not isinstance(answer, str) or not answer.strip() for answer in answers
    ):
        raise ValueError(f"Row {index} requires nonblank answer text")
    row["answers"] = [answer.strip() for answer in answers]
    return row


def assert_story_disjoint(splits: dict[str, list[dict]]) -> None:
    stories = {
        split: {row["story_name"] for row in rows} for split, rows in splits.items()
    }
    for left, right in combinations(stories, 2):
        overlap = stories[left] & stories[right]
        if overlap:
            raise ValueError(f"{left} and {right} share {len(overlap)} stories")


def _parse_split(split: str, payload: bytes) -> list[dict]:
    if len(payload) > MAX_SOURCE_BYTES:
        raise ValueError(f"{split}.json exceeds the 16 MiB size limit")
    if hashlib.sha256(payload).hexdigest() != SOURCE_SHA256[split]:
        raise ValueError(f"SHA-256 mismatch for {split}.json")

    lines = payload.decode("utf-8").split("\n")
    if lines[-1] == "":
        lines.pop()
    if len(lines) != SOURCE_COUNTS[split]:
        raise ValueError(
            f"{split}.json has {len(lines)} rows, expected {SOURCE_COUNTS[split]}"
        )
    return [normalize_record(json.loads(line), index) for index, line in enumerate(lines)]


def prepare_data(data_dir: Path) -> dict[str, list[dict]]:
    data_dir.mkdir(parents=True, exist_ok=True)
    splits = {}
    for split in SOURCE_COUNTS:
        path = data_dir / f"{split}.json"
        if path.exists():
            with path.open("rb") as cached:
                splits[split] = _parse_split(split, cached.read(MAX_SOURCE_BYTES + 1))
            continue

        with urlopen(f"{SOURCE_URL}/{path.name}", timeout=30) as response:
            payload = response.read(MAX_SOURCE_BYTES + 1)
        splits[split] = _parse_split(split, payload)
        with NamedTemporaryFile(dir=data_dir, suffix=".tmp", delete=False) as download:
            temporary_path = Path(download.name)
            try:
                download.write(payload)
                download.close()
                temporary_path.replace(path)
            finally:
                temporary_path.unlink(missing_ok=True)

    assert_story_disjoint(splits)
    return splits


def select_subset(rows: list[dict], limit: int, seed: int) -> list[dict]:
    if not 1 <= limit <= len(rows):
        raise ValueError(f"limit must be between 1 and {len(rows)}")
    indices = random.Random(seed).sample(range(len(rows)), limit)
    return [rows[index] for index in sorted(indices)]
