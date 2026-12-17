from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import random
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_VLLM_PYTHON = "/data1/lxy/vllm/.venv/bin/python"
DEFAULT_MODEL = "/data1/models/Qwen4-35B-A3B-MXFP6"
DEFAULT_SERVED_NAME = "qwen4-35b-a3b-mxfp6"
DEFAULT_SHAREGPT = "/tmp/ShareGPT_V3_unfiltered_cleaned_split.json"
DEFAULT_WIKI = "/data1/lxy/basalt-synthetic.UdgsId/real-routes/q4_zhwiki.json"
DEFAULT_CSV = "/data/lxy/bench_vllm/records_testset_20260509_full.csv"
CUDAGRAPH_CAPTURE_JSON = (
    '{"prefill_cudagraph_capture_token_sizes":'
    '[1,2,4,8,10,12,14,16,20,24,28,32,40,48,56,64,80,96,112,128,160,192,'
    '224,256,320,384,448,512,640,768,896,1024,1280,1536,1792,2048]}'
)


def _chunk_texts(
    tokenizer,
    texts: list[str],
    chunk_len: int,
    target_chunks: int,
) -> list[list[int]]:
    chunks: list[list[int]] = []
    buf: list[int] = []
    for text in texts:
        if not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        buf.extend(ids)
        while len(buf) >= chunk_len:
            chunks.append(buf[:chunk_len])
            buf = buf[chunk_len:]
            if len(chunks) >= target_chunks:
                return chunks
    if not chunks:
        raise RuntimeError(f"Could not build any {chunk_len}-token chunks")
    return chunks


def build_corpus_chunks(
    tokenizer,
    corpora: list[str],
    chunk_len: int,
    output_len: int,
    target_chunks: int,
    seed: int,
    sharegpt_path: str,
    wiki_path: str,
    csv_path: str,
    csv_fixed_len: bool,
) -> dict[str, list[tuple[list[int], int]]]:
    out: dict[str, list[tuple[list[int], int]]] = {}

    if "en" in corpora:
        rng = random.Random(seed + 11)
        raw = json.loads(Path(sharegpt_path).read_text(encoding="utf-8"))
        rng.shuffle(raw)
        texts: list[str] = []
        for item in raw:
            convs = item.get("conversations") or []
            if not convs:
                continue
            msg = convs[0]
            txt = msg.get("value", "")
            if msg.get("from") != "human" or len(txt) < 140 or not txt.isascii() or len(txt) > 1800:
                continue
            low = txt.lower().split()
            if not any(w in low for w in ("the", "of", "a", "i", "my", "please", "in", "and", "to")):
                continue
            texts.append(txt)
            if len(texts) >= target_chunks * 40:
                break
        out["en"] = [(c, output_len) for c in _chunk_texts(tokenizer, texts, chunk_len, target_chunks)]

    if "wiki" in corpora:
        rng = random.Random(seed + 22)
        wiki = json.loads(Path(wiki_path).read_text(encoding="utf-8"))
        rng.shuffle(wiki)
        texts = [a.get("text", "") for a in wiki]
        out["wiki"] = [(c, output_len) for c in _chunk_texts(tokenizer, texts, chunk_len, target_chunks)]

    if "csv" in corpora:
        rng = random.Random(seed + 33)
        csv.field_size_limit(1 << 27)
        with open(csv_path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        rng.shuffle(rows)
        if csv_fixed_len:
            texts = []
            for row in rows:
                msgs = json.loads(row["input"])
                parts: list[str] = []
                for m in msgs:
                    c = m.get("content", "")
                    if isinstance(c, str):
                        parts.append(c)
                    elif isinstance(c, list):
                        for seg in c:
                            if isinstance(seg, dict) and seg.get("type") == "text":
                                parts.append(seg.get("text", ""))
                if row.get("output"):
                    parts.append(row["output"])
                joined = "\n".join(parts)
                if joined:
                    texts.append(joined)
                if len(texts) >= target_chunks * 3:
                    break
            out["csv"] = [(c, output_len) for c in _chunk_texts(tokenizer, texts, chunk_len, target_chunks)]
        else:
            csv_items: list[tuple[list[int], int]] = []
            for row in rows:
                msgs = json.loads(row["input"])
                if msgs and msgs[-1].get("role") == "assistant":
                    msgs.pop()
                cleaned_msgs = []
                for m in msgs:
                    c = m.get("content", "")
                    if isinstance(c, list):
                        text_parts = [
                            seg.get("text", "")
                            for seg in c
                            if isinstance(seg, dict) and seg.get("type") == "text"
                        ]
                        c = "\n".join(p for p in text_parts if p)
                    if c:
                        cleaned_msgs.append({"role": m["role"], "content": c})
                if not cleaned_msgs:
                    continue
                rendered = tokenizer.apply_chat_template(
                    cleaned_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                in_ids = tokenizer.encode(rendered, add_special_tokens=False)
                out_ids = tokenizer.encode(row.get("output") or "", add_special_tokens=False)
                nat_out = max(16, len(out_ids))
                if in_ids:
                    csv_items.append((in_ids, nat_out))
                if len(csv_items) >= target_chunks:
                    break
            out["csv"] = csv_items

    if "random" in corpora:
        rng = random.Random(seed + 44)
        out["random"] = [
            ([rng.randrange(1, 240000) for _ in range(chunk_len)], output_len)
            for _ in range(target_chunks)
        ]

    return out


def make_prompt_entry(
    corpus_idx: int,
    chunks: list[tuple[list[int], int]],
    repeat_idx: int,
    req_idx: int,
    special_ids: set[int],
) -> tuple[list[int], int]:
    # Prepend one unique non-special token ID so prefix caching never triggers
    # across requests or repeats.
    unique_tok = 1000 + corpus_idx * 4096 + repeat_idx * 512 + req_idx
    while unique_tok in special_ids:
        unique_tok += 1
    chunk, target_out = chunks[(repeat_idx * 128 + req_idx) % len(chunks)]
    return [unique_tok] + chunk, target_out


def wait_for_health(base_root: str, proc: subprocess.Popen, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    health_url = f"{base_root}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(2.0)
    raise TimeoutError(f"vLLM server did not become healthy within {timeout_s}s")


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
        proc.wait(timeout=20)
    except Exception:
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGKILL)
            proc.wait(timeout=10)
        except Exception:
            pass


def launch_vllm_server(args: argparse.Namespace) -> subprocess.Popen:
    env = os.environ.copy()
    if args.gpus:
        env["CUDA_VISIBLE_DEVICES"] = args.gpus
    if args.mxfp6_library:
        env["MXFP6_LIBRARY_PATH"] = os.path.abspath(args.mxfp6_library)

    cmd = [
        args.vllm_python,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--trust-remote-code",
        "--model",
        args.model,
        "--tensor-parallel-size",
        str(args.tp),
        "--max-model-len",
        "32768",
        "--served-model-name",
        args.served_model_name,
        "--max-num-seqs",
        str(max(64, max(args.concurrencies))),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--max-num-batched-tokens",
        "2048",
        "--disable-flashinfer-autotune",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen4",
        "--reasoning-parser",
        "qwen4",
        "--dtype",
        "bfloat16",
        "--attention-config.indexer_kv_dtype",
        "fp8",
        "--kv-cache-dtype",
        "nvfp4",
        "--mamba-ssm-cache-dtype",
        "bfloat16",
        "--language-model-only",
        "-cc",
        CUDAGRAPH_CAPTURE_JSON,
    ]

    log_file = open(args.server_log, "w", encoding="utf-8") if args.server_log else subprocess.DEVNULL
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )
    wait_for_health(f"http://127.0.0.1:{args.port}", proc, args.startup_timeout)
    return proc


async def send_completion(
    session,
    url: str,
    model_name: str,
    prompt_ids: list[int],
    output_len: int,
    expected_input_len: int,
) -> dict:
    payload = {
        "model": model_name,
        "prompt": prompt_ids,
        "max_tokens": output_len,
        "ignore_eos": True,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    ttft: float | None = None
    prompt_tokens = 0
    completion_tokens = 0
    chunk_tokens = 0
    async with session.post(url, json=payload) as resp:
        if resp.status != 200:
            body = await resp.text()
            return {"ok": False, "error": f"HTTP {resp.status}: {body[:300]}"}
        while True:
            raw_line = await resp.content.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            usage = obj.get("usage")
            if usage:
                prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                completion_tokens = int(usage.get("completion_tokens", completion_tokens))
            choices = obj.get("choices") or []
            if choices:
                txt = choices[0].get("text")
                if txt is not None and txt != "":
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunk_tokens += 1
    t_end = time.perf_counter()
    latency = t_end - t0
    if ttft is None:
        ttft = latency
    if completion_tokens == 0:
        completion_tokens = chunk_tokens
    if prompt_tokens == 0:
        prompt_tokens = expected_input_len
    return {
        "ok": True,
        "ttft_s": ttft,
        "latency_s": latency,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


async def run_wave(
    base_root: str,
    model_name: str,
    prompts: list[tuple[list[int], int]],
    concurrency: int,
) -> dict:
    import aiohttp

    url = f"{base_root}/v1/completions"
    connector = aiohttp.TCPConnector(limit=max(256, concurrency * 2))
    timeout = aiohttp.ClientTimeout(total=900)
    sem = asyncio.Semaphore(concurrency)

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        async def bounded(entry: tuple[list[int], int]):
            prompt_ids, target_out = entry
            async with sem:
                return await send_completion(
                    session, url, model_name, prompt_ids, target_out, len(prompt_ids)
                )

        t_start = time.perf_counter()
        results = await asyncio.gather(*(bounded(p) for p in prompts))
        wall_s = time.perf_counter() - t_start

    ok_res = [r for r in results if r["ok"]]
    failed = len(results) - len(ok_res)
    if not ok_res:
        raise RuntimeError(f"All {failed} requests failed; first error: {results[0].get('error')}")
    total_prompt = sum(r["prompt_tokens"] for r in ok_res)
    total_out = sum(r["completion_tokens"] for r in ok_res)
    ttfts_ms = [r["ttft_s"] * 1000.0 for r in ok_res]
    tpots_ms = [
        ((r["latency_s"] - r["ttft_s"]) / max(r["completion_tokens"] - 1, 1)) * 1000.0
        for r in ok_res
    ]
    return {
        "completed": len(ok_res),
        "failed": failed,
        "wall_s": round(wall_s, 4),
        "output_tok_s": round(total_out / wall_s, 2),
        "total_tok_s": round((total_prompt + total_out) / wall_s, 2),
        "mean_ttft_ms": round(statistics.mean(ttfts_ms), 2),
        "p50_ttft_ms": round(statistics.median(ttfts_ms), 2),
        "mean_tpot_ms": round(statistics.mean(tpots_ms), 3),
        "mean_prompt_tokens": round(total_prompt / len(ok_res), 1),
        "mean_output_tokens": round(total_out / len(ok_res), 1),
    }


def emit(record: dict, out_fh) -> None:
    line = json.dumps(record)
    print(line, flush=True)
    if out_fh is not None:
        out_fh.write(line + "\n")
        out_fh.flush()


async def run_benchmark(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True
    )
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    max_c = max(args.concurrencies)
    target_chunks = max(128, max_c * 2) if ("csv" in args.corpora and not args.csv_fixed_len) else max(64, max_c)
    corpus_chunks = build_corpus_chunks(
        tokenizer,
        args.corpora,
        chunk_len=args.input_len - 1,
        output_len=args.output_len,
        target_chunks=target_chunks,
        seed=args.seed,
        sharegpt_path=args.sharegpt_path,
        wiki_path=args.wiki_path,
        csv_path=args.csv_path,
        csv_fixed_len=args.csv_fixed_len,
    )

    if args.dry_run:
        for name in args.corpora:
            items = corpus_chunks[name]
            in_lens = [len(p) + 1 for p, _ in items]
            out_lens = [o for _, o in items]
            p0, o0 = make_prompt_entry(args.corpora.index(name), items, 0, 0, special_ids)
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "corpus": name,
                        "chunks": len(items),
                        "in_tok_min_med_max": [min(in_lens), int(statistics.median(in_lens)), max(in_lens)],
                        "out_tok_min_med_max": [min(out_lens), int(statistics.median(out_lens)), max(out_lens)],
                        "sample_len": len(p0),
                        "sample_out": o0,
                        "first_5_ids": p0[:5],
                    }
                )
            )
        return

    proc: subprocess.Popen | None = None
    out_fh = open(args.output, "w", encoding="utf-8") if args.output else None
    try:
        if args.launch_server:
            proc = launch_vllm_server(args)
            base_root = f"http://127.0.0.1:{args.port}"
        else:
            base_root = args.base_url.rstrip("/")

        # Warmup 2 sequential short requests so server JIT/allocator settles.
        warm_prompts = [
            (make_prompt_entry(0, corpus_chunks[args.corpora[0]], 99, i, special_ids)[0][:256], 16)
            for i in range(2)
        ]
        await run_wave(base_root, args.served_model_name, warm_prompts, 2)

        for corpus_idx, corpus in enumerate(args.corpora):
            chunks = corpus_chunks[corpus]
            variable_csv = corpus == "csv" and not args.csv_fixed_len
            for c in args.concurrencies:
                num_prompts = min(max(c * 2, 4), 128) if variable_csv else c
                repeat_rows: list[dict] = []
                for rep in range(args.repeats):
                    prompts = [
                        make_prompt_entry(corpus_idx, chunks, rep, req_i, special_ids)
                        for req_i in range(num_prompts)
                    ]
                    metrics = await run_wave(
                        base_root,
                        args.served_model_name,
                        prompts,
                        c,
                    )
                    row = {
                        "kind": "repeat",
                        "corpus": corpus,
                        "concurrency": c,
                        "num_prompts": num_prompts,
                        "repeat": rep,
                        "input_len": "natural" if variable_csv else args.input_len,
                        "output_len": "natural" if variable_csv else args.output_len,
                        "library": args.mxfp6_library or "default",
                        **metrics,
                    }
                    emit(row, out_fh)
                    repeat_rows.append(row)

                summary = {
                    "kind": "summary",
                    "corpus": corpus,
                    "concurrency": c,
                    "num_prompts": num_prompts,
                    "repeats": args.repeats,
                    "input_len": "natural" if variable_csv else args.input_len,
                    "output_len": "natural" if variable_csv else args.output_len,
                    "library": args.mxfp6_library or "default",
                    "output_tok_s": round(statistics.median(r["output_tok_s"] for r in repeat_rows), 2),
                    "total_tok_s": round(statistics.median(r["total_tok_s"] for r in repeat_rows), 2),
                    "mean_ttft_ms": round(statistics.median(r["mean_ttft_ms"] for r in repeat_rows), 2),
                    "p50_ttft_ms": round(statistics.median(r["p50_ttft_ms"] for r in repeat_rows), 2),
                    "mean_tpot_ms": round(statistics.median(r["mean_tpot_ms"] for r in repeat_rows), 3),
                    "wall_s": round(statistics.median(r["wall_s"] for r in repeat_rows), 4),
                    "mean_prompt_tokens": round(statistics.median(r["mean_prompt_tokens"] for r in repeat_rows), 1),
                    "mean_output_tokens": round(statistics.median(r["mean_output_tokens"] for r in repeat_rows), 1),
                }
                emit(summary, out_fh)
    finally:
        if out_fh is not None:
            out_fh.close()
        if proc is not None:
            stop_server(proc)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Qwen4 vLLM E2E serving benchmark (3000-in/1000-out).")
    p.add_argument("--launch-server", action="store_true")
    p.add_argument("--base-url", default="http://127.0.0.1:8084")
    p.add_argument("--port", type=int, default=8084)
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.94)
    p.add_argument("--mxfp6-library", default="")
    p.add_argument("--vllm-python", default=DEFAULT_VLLM_PYTHON)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--served-model-name", default=DEFAULT_SERVED_NAME)
    p.add_argument("--server-log", default="")
    p.add_argument("--startup-timeout", type=float, default=300.0)
    p.add_argument("--corpora", nargs="+", default=["en", "wiki", "csv"], choices=["en", "wiki", "csv", "random"])
    p.add_argument("--concurrencies", nargs="+", type=int, default=[1, 4, 8, 16, 32, 64])
    p.add_argument("--input-len", type=int, default=3000)
    p.add_argument("--output-len", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--seed", type=int, default=8317)
    p.add_argument("--sharegpt-path", default=DEFAULT_SHAREGPT)
    p.add_argument("--wiki-path", default=DEFAULT_WIKI)
    p.add_argument("--csv-path", default=DEFAULT_CSV)
    p.add_argument("--csv-fixed-len", action="store_true")
    p.add_argument("--output", default="")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(run_benchmark(parse_args()))
