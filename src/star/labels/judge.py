"""The phase judge through a vLLM server (OpenAI API): every 4th frame of every LIBERO-Long demo gets a phase 1..K.

Prompt: the few-shot prompt of star.labels.judge_long (K reference pairs, third-person + wrist), then the query pair. Images RGB, resized
to 512 (bicubic) and sent as PNG. Thinking on, reasoning effort medium, temperature 1.0 / top-p 0.95 / top-k 20, at most 4,096 new
tokens; the answer is the first digit after </think>, and its distribution comes from the top-20 logprobs at that position (renormalized
over digits 0..K). The server must run WITHOUT a reasoning parser so that </think> stays in the token stream. Resumable.

  python -m star.labels.judge --frames frames_wrist.jsonl --output DIR --server http://HOST:PORT/v1 --fewshot SEL.json --revision SHA
Writes DIR/labels_shard00_of_01.jsonl and DIR/thinking_shard00_of_01.jsonl.
"""

import argparse
import asyncio
import base64
import hashlib
import io
import json
import math
import os
import time
from pathlib import Path

from star import tasks
from star.labels import judge_long as wrapper

q = wrapper.patch_judge()

DIGITS = [str(d) for d in range(9)]

def image_url(path, resize):
    from PIL import Image
    with Image.open(path) as image:
        image = image.convert("RGB")
        image = image.resize((resize, resize), Image.Resampling.BICUBIC) if resize else image.copy()
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()}}

def build_content(frame, resize):
    """The content list of qwen_phase_judge.make_inputs for v3_fewshot, with images as data URLs."""
    intro, labels, query, question = q.fewshot_parts(frame)
    refs = q._FEWSHOT[frame["task_id"]]
    content = [{"type": "text", "text": intro}]
    for phase, label in enumerate(labels, 1):
        content += [{"type": "text", "text": label}, image_url(refs[phase]["agent_image"], resize), image_url(refs[phase]["wrist_image"], resize)]
    content += [{"type": "text", "text": query}, image_url(frame["agent_image"], resize), image_url(frame["wrist_image"], resize),
                {"type": "text", "text": question}]
    return content

def parse(choice, k):
    """(status, digit, probs over 0..K) from the logprob stream: the first digit token after </think> (the HF driver's rule)."""
    tokens = choice.logprobs.content if choice.logprobs else []
    seen_end = False
    for t in tokens:
        if not seen_end:
            seen_end = "</think>" in t.token
            continue
        if t.token.strip() in DIGITS and t.token.strip() == t.token.strip()[:1]:
            top = {}
            for alt in t.top_logprobs:
                s = alt.token.strip()
                if s in DIGITS and int(s) <= k and s not in top:
                    top[s] = alt.logprob
            z = sum(math.exp(v) for v in top.values())
            probs = [math.exp(top[str(d)]) / z if str(d) in top else 0.0 for d in range(k + 1)] if z > 0 else None
            return ("ok" if probs else "no_answer"), int(t.token.strip()), probs
    return "no_answer", None, None

async def run(args):
    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url=args.server, api_key="none", timeout=3600)
    deadline = time.monotonic() + args.wait_ready
    while True:   # the server loads the model first: wait for it here (the cluster's sbatch filter rejects shell wait loops)
        try:
            model = (await client.models.list()).data[0].id
            break
        except Exception as error:
            if args.server_pid:
                try:
                    os.kill(args.server_pid, 0)
                except OSError:
                    raise SystemExit(f"server process {args.server_pid} exited before it was ready")
            if time.monotonic() > deadline:
                raise SystemExit(f"server not ready after {args.wait_ready} s: {type(error).__name__}")
            await asyncio.sleep(10)
    print(f"[vllm] server ready after {args.wait_ready - (deadline - time.monotonic()):.0f} s", flush=True)
    fewshot_sha = q.load_fewshot(args.fewshot)
    frames = [json.loads(line) for line in Path(args.frames).read_text().splitlines() if line.strip()]
    args.output.mkdir(parents=True, exist_ok=True)
    labels_path, thinking_path = args.output / "labels_shard00_of_01.jsonl", args.output / "thinking_shard00_of_01.jsonl"
    done = {json.loads(line)["sample_id"] for line in labels_path.read_text().splitlines()} if labels_path.exists() else set()
    todo = [f for f in frames if f["sample_id"] not in done]
    print(f"[vllm] {len(frames)} frames, {len(todo)} to do; model {model}", flush=True)
    sem, lock, started = asyncio.Semaphore(args.concurrency), asyncio.Lock(), time.monotonic()
    out, thoughts = labels_path.open("a"), thinking_path.open("a")
    count, failed = 0, []

    async def one(frame):
        nonlocal count
        k = tasks.num_phases(frame["task_id"])
        seed = args.seed + int(hashlib.sha256(frame["sample_id"].encode()).hexdigest()[:8], 16) % (2 ** 31)
        r = None
        async with sem:
            content = await asyncio.to_thread(build_content, frame, args.resize)
            for attempt in range(args.retries + 1):
                try:
                    r = await client.chat.completions.create(
                        model=model, messages=[{"role": "user", "content": content}], max_tokens=args.max_new_tokens,
                        temperature=1.0, top_p=0.95, seed=seed, logprobs=True, top_logprobs=20,
                        extra_body={"top_k": 20, "skip_special_tokens": False,
                                    "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": args.reasoning_effort}})
                    break
                except Exception as error:   # transport or server error: retry with backoff; never record a label for it
                    print(f"[vllm] {frame['sample_id']} attempt {attempt + 1}: {type(error).__name__}: {str(error)[:200]}", flush=True)
                    await asyncio.sleep(min(60, 5 * 2 ** attempt))
        if r is None:
            failed.append(frame["sample_id"])
            return
        choice = r.choices[0]
        status, digit, probs = parse(choice, k)
        forced = 1 + max(range(k), key=lambda i: probs[i + 1]) if probs else 1
        row = {"sample_id": frame["sample_id"], "task_id": frame["task_id"], "episode": frame["episode"], "source_frame": frame["source_frame"],
               "split": frame["split"], "num_phases": k, "answer_status": status, "answer_digit": digit, "qwen_phase_forced": forced,
               "qwen_probs": [round(p, 6) for p in probs] if probs else [1.0] + [0.0] * k,
               "generated_tokens": r.usage.completion_tokens, "prompt_tokens": r.usage.prompt_tokens,
               "hit_token_limit": r.usage.completion_tokens >= args.max_new_tokens, "finish_reason": choice.finish_reason,
               "set": frame.get("set"), "geometry_phase_id": frame.get("geometry_phase_id"), "geometry_progress": frame.get("geometry_progress"),
               "qwen_label": max(range(k + 1), key=lambda i: probs[i]) if probs else 0,
               **q.fewshot_fields(frame, "v3_fewshot"), "fewshot_selection_sha256": fewshot_sha, "prompt_variant": "v3_fewshot",
               "model": args.model_name or model, "model_revision": args.revision, "resize": args.resize, "thinking": True,
               "reasoning_effort": args.reasoning_effort, "max_new_tokens": args.max_new_tokens, "seed": args.seed, "frame_seed": seed,
               "engine": args.engine, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        async with lock:
            out.write(json.dumps(row) + "\n"); out.flush()
            thoughts.write(json.dumps({"sample_id": frame["sample_id"], "text": choice.message.content}) + "\n"); thoughts.flush()
            count += 1
            if count % 10 == 0 or count == len(todo):
                print(f"[vllm] {count}/{len(todo)} in {time.monotonic() - started:.0f} s", flush=True)

    await asyncio.gather(*(one(f) for f in todo))
    print(f"[vllm] done: {count} frames, {count / max(time.monotonic() - started, 1e-9):.2f} frames/s; failed after retries: {len(failed)}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} frames failed after retries (rerun to resume), e.g. {failed[:3]}")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--fewshot", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resize", type=int, default=512)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--reasoning-effort", default="medium")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--wait-ready", type=int, default=0, help="seconds to wait for the server to answer (0 = must answer at once)")
    ap.add_argument("--server-pid", type=int, help="stop waiting if this process exits")
    ap.add_argument("--revision", required=True, help="model revision (recorded; the server loads the local weights)")
    ap.add_argument("--model-name", help="recorded model path (default: the served name)")
    ap.add_argument("--engine", default="vllm", help="recorded engine string, e.g. vllm 0.31.0 tp4")
    asyncio.run(run(ap.parse_args()))

if __name__ == "__main__":
    main()
