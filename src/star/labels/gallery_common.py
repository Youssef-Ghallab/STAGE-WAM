"""Helpers of the few-shot gallery: JSONL reading, demo numbers, raw JPEG bytes from the demos."""


import json
from pathlib import Path


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

def demo_number(name):
    return int(name.removeprefix("demo_"))

def jpeg_bytes(dataset, frame):
    value = dataset[frame]
    return value if isinstance(value, bytes) else value.tobytes()
