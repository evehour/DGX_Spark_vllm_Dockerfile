#!/usr/bin/env python3
"""NVMe SSD Read/Write Endurance & Evicted-Prefix TTFT Benchmark for 2x DGX Spark (TP=2).

Measures exact hardware NVMe I/O and Linux VM swap deltas on BOTH Head and Worker nodes
across two regimes in a single deterministic 60-request (~2.4M total input token) run:

  Regime 1 — GPU-Resident Working Set (Phases A + B, 31 requests):
    - Phase A: 16 short one-shot tool/chat requests (~2,048 tokens, < 4K threshold)
    - Phase B: 5 multi-turn active agent sessions x 3 turns (~25K-27K tokens, fitting in GPU KV)
    -> Hardware Snapshot 1 taken after Phase B (`nvme_working_set_head` / `nvme_working_set_worker`).

  Regime 2 — GPU KV Overflow, Evicted Prefix Restoration & Re-Eviction (Phase C, 29 requests):
    - Phase C1: 20 distinct ~67,584-token sessions (~1.35M new tokens, overflowing 1.0 GiB GPU KV)
    - Phase C2: Wave 1 follow-up on 5 earliest GPU-evicted ~67,584-token sessions (evicting sessions 6..10)
    - Phase C3: Wave 2 follow-up on 4 newly-evicted ~67,584-token sessions (9 total evicted ~67.5K prompts,
                matching upstream Issue #4's 9 evicted 67,584-token prompt evaluation + clean re-eviction!)
    -> Hardware Snapshot 2 taken after Phase C (`nvme_total_head` / `nvme_total_worker`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import time
from typing import Any
import urllib.request


def _run_cmd(cmd: str, remote_host: str | None = None) -> str:
    if remote_host:
        full = ["ssh", "-o", "BatchMode=yes", remote_host, cmd]
    else:
        full = ["bash", "-c", cmd]
    return subprocess.check_output(full, text=True, timeout=30).strip()


def snapshot_node(nvme_dev: str, remote_host: str | None = None) -> dict[str, Any]:
    block_name = os.path.basename(nvme_dev)
    py_code = "\n".join(
        [
            "import json, os, subprocess",
            f'stat = open("/sys/block/{block_name}/stat").read().split()',
            'vm = dict(l.split()[:2] for l in open("/proc/vmstat") if l.startswith(("pswpin ", "pswpout ")))',
            'mi = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo") if ":" in l and len(l.split()) >= 2}',
            'ps = os.sysconf("SC_PAGE_SIZE")',
            "sm = {}",
            "try:",
            f'    out = subprocess.check_output(["sudo", "-n", "nvme", "smart-log", "{nvme_dev}", "-o", "json"], text=True, stderr=subprocess.DEVNULL)',
            "    sm = json.loads(out)",
            "except Exception:",
            "    pass",
            "print(json.dumps({",
            '    "read_ios": int(stat[0]), "read_sectors": int(stat[2]),',
            '    "write_ios": int(stat[4]), "write_sectors": int(stat[6]),',
            '    "pswpin_pages": int(vm.get("pswpin", 0)), "pswpout_pages": int(vm.get("pswpout", 0)),',
            '    "page_size": ps,',
            '    "mem_avail_kib": mi.get("MemAvailable", 0),',
            '    "cached_kib": mi.get("Cached", 0),',
            '    "swap_used_kib": mi.get("SwapTotal", 0) - mi.get("SwapFree", 0),',
            '    "smart_data_units_read": int(sm.get("data_units_read", 0)),',
            '    "smart_data_units_written": int(sm.get("data_units_written", 0)),',
            '    "smart_host_read_commands": int(sm.get("host_read_commands", 0)),',
            '    "smart_host_write_commands": int(sm.get("host_write_commands", 0)),',
            "}))",
        ]
    )
    if remote_host:
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", remote_host, "sync && python3 -"],
            input=py_code,
            text=True,
            capture_output=True,
            timeout=30,
            check=True,
        )
    else:
        subprocess.run(["sync"], check=True, timeout=15)
        proc = subprocess.run(
            ["python3", "-"],
            input=py_code,
            text=True,
            capture_output=True,
            timeout=30,
            check=True,
        )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def diff_node(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    ps = int(after["page_size"])
    r_bytes = (after["read_sectors"] - before["read_sectors"]) * 512
    w_bytes = (after["write_sectors"] - before["write_sectors"]) * 512
    # NVMe SMART spec: 1 data unit = 1,000 * 512 bytes = 512,000 bytes
    sm_r_bytes = (
        after["smart_data_units_read"] - before["smart_data_units_read"]
    ) * 512_000
    sm_w_bytes = (
        after["smart_data_units_written"] - before["smart_data_units_written"]
    ) * 512_000
    swap_in_bytes = (after["pswpin_pages"] - before["pswpin_pages"]) * ps
    swap_out_bytes = (after["pswpout_pages"] - before["pswpout_pages"]) * ps
    return {
        "sector_read_mib": round(r_bytes / (1024 * 1024), 2),
        "sector_read_gib": round(r_bytes / (1024**3), 3),
        "sector_read_gb_dec": round(r_bytes / 1_000_000_000, 3),
        "sector_write_mib": round(w_bytes / (1024 * 1024), 2),
        "sector_write_mb_dec": round(w_bytes / 1_000_000, 2),
        "smart_read_gb_dec": round(sm_r_bytes / 1_000_000_000, 3),
        "smart_write_mb_dec": round(sm_w_bytes / 1_000_000, 2),
        "smart_units_written_delta": after["smart_data_units_written"]
        - before["smart_data_units_written"],
        "smart_units_read_delta": after["smart_data_units_read"]
        - before["smart_data_units_read"],
        "swap_in_mib": round(swap_in_bytes / (1024 * 1024), 2),
        "swap_out_mib": round(swap_out_bytes / (1024 * 1024), 2),
        "cached_delta_mib": round(
            (after["cached_kib"] - before["cached_kib"]) / 1024.0, 2
        ),
        "mem_avail_end_gib": round(after["mem_avail_kib"] / (1024 * 1024), 2),
        "swap_used_end_mib": round(after["swap_used_kib"] / 1024.0, 2),
    }


def fetch_metrics(base_url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(f"{base_url}/metrics", timeout=10) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        for line in text.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) >= 2:
                key = parts[0]
                try:
                    val = float(parts[-1])
                except ValueError:
                    continue
                base_name = key.split("{")[0]
                if base_name.endswith("_created"):
                    continue
                if any(
                    w in base_name
                    for w in ("hit", "offload", "preemption", "query", "queries", "store", "load")
                ):
                    out[key] = val
    except Exception:
        pass
    return out


_VOCAB = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
    "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
    "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey", "xray",
    "yankee", "zulu", "spark", "tensor", "kernel", "matrix", "vector", "stream",
]


def build_deterministic_haystack(seed_id: int, target_tokens: int, passkey: str) -> str:
    """Build deterministic non-repetitive prose calibrated to deepseek_v41 (~77.4 tok/line)."""
    num_blocks = max(4, round((target_tokens - 60) / 77.4))
    needle_pos = num_blocks // 3
    chunks: list[str] = [
        f"Session-{seed_id:04d} Architecture Audit Log. Verify exact passkey token on request.\n"
    ]
    state = (seed_id * 1103515245 + 12345) & 0x7FFFFFFF
    for blk in range(num_blocks):
        if blk == needle_pos:
            chunks.append(
                f"\n[CRITICAL RECORD {seed_id}] The verified vault passkey for Session-{seed_id:04d} is {passkey}. Remember {passkey}.\n"
            )
        words: list[str] = [f"[{blk:05d}]"]
        for _ in range(22):
            state = (state * 1103515245 + 12345) & 0x7FFFFFFF
            w = _VOCAB[(state >> 16) % len(_VOCAB)]
            num = (state >> 4) & 0xFFF
            words.append(f"{w}{num}")
        chunks.append(" ".join(words) + ".\n")
    return "".join(chunks)


def stream_chat_request(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 24,
) -> dict[str, Any]:
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"thinking": False},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft: float | None = None
    pieces: list[str] = []
    prompt_tokens = 0
    completion_tokens = 0

    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            evt = json.loads(data_str)
            usage = evt.get("usage")
            if usage:
                prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                completion_tokens = int(usage.get("completion_tokens", completion_tokens))
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    pieces.append(txt)

    total_s = time.perf_counter() - t0
    if ttft is None:
        ttft = total_s
    return {
        "ttft_s": ttft,
        "total_s": total_s,
        "text": "".join(pieces).strip(),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="NVMe Write Endurance & TTFT Benchmark")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--label", default="run")
    parser.add_argument("--nvme-dev", default="/dev/nvme0n1")
    parser.add_argument("--worker-host", default="10.100.32.2")
    parser.add_argument("--short-reqs", type=int, default=16)
    parser.add_argument("--short-tokens", type=int, default=2048)
    parser.add_argument("--resident-sessions", type=int, default=5)
    parser.add_argument("--resident-tokens", type=int, default=24576)
    parser.add_argument("--resident-turns", type=int, default=3)
    parser.add_argument("--long-sessions", type=int, default=20)
    parser.add_argument("--long-tokens", type=int, default=67584)
    parser.add_argument("--wave1-evicted", type=int, default=5)
    parser.add_argument("--wave2-evicted", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    # Warmup 1 tiny request so CUDA graphs / HTTP connections settle before snapshotting
    _ = stream_chat_request(
        args.base_url,
        args.model,
        [{"role": "user", "content": "Reply with OK only."}],
        max_tokens=4,
    )
    time.sleep(2.0)

    head_before = snapshot_node(args.nvme_dev, remote_host=None)
    worker_before = snapshot_node(args.nvme_dev, remote_host=args.worker_host)
    metrics_before = fetch_metrics(args.base_url)
    t_bench_start = time.perf_counter()

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_requests = 0

    # ------------------------------------------------------------------
    # Phase A: Short One-Shot / Tool Queries (< 4K tokens)
    # ------------------------------------------------------------------
    print(
        f"[{args.label}] Phase A: {args.short_reqs} short requests (~{args.short_tokens} tok)...",
        flush=True,
    )
    short_ttfts: list[float] = []

    def _run_short(idx: int) -> dict[str, Any]:
        pk = f"PK-S{idx:03d}-731"
        body = build_deterministic_haystack(1000 + idx, args.short_tokens, pk)
        msgs = [
            {
                "role": "user",
                "content": body
                + f"\nReturn ONLY the passkey for Session-{1000 + idx:04d}.",
            }
        ]
        res = stream_chat_request(args.base_url, args.model, msgs, max_tokens=24)
        res["expected"] = pk
        res["matched"] = pk in res["text"]
        return res

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        short_results = list(ex.map(_run_short, range(args.short_reqs)))

    for r in short_results:
        short_ttfts.append(r["ttft_s"])
        total_prompt_tokens += r["prompt_tokens"]
        total_completion_tokens += r["completion_tokens"]
        total_requests += 1
    short_matches = sum(1 for r in short_results if r["matched"])
    avg_short_tok = sum(r["prompt_tokens"] for r in short_results) // max(
        1, len(short_results)
    )
    print(
        f"  -> Phase A done: avg_prompt={avg_short_tok} tok, "
        f"avg_ttft={sum(short_ttfts)/max(1,len(short_ttfts)):.2f}s, match={short_matches}/{len(short_results)}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Phase B: GPU-Resident Multi-Turn Active Working Set (Fits in GPU KV)
    # ------------------------------------------------------------------
    print(
        f"[{args.label}] Phase B: {args.resident_sessions} GPU-resident sessions x {args.resident_turns} turns (~{args.resident_tokens} tok)...",
        flush=True,
    )
    res_turn1_ttfts: list[float] = []
    res_followup_ttfts: list[float] = []
    res_matches = 0
    res_total = 0

    resident_histories: list[tuple[int, str, list[dict[str, str]]]] = []
    for s in range(args.resident_sessions):
        sid = 2000 + s
        pk = f"PK-R{s:03d}-842"
        hay = build_deterministic_haystack(sid, args.resident_tokens, pk)
        resident_histories.append(
            (
                sid,
                pk,
                [
                    {
                        "role": "user",
                        "content": hay
                        + f"\nReply ONLY with the exact vault passkey for Session-{sid:04d}.",
                    }
                ],
            )
        )

    for turn in range(args.resident_turns):

        def _step_resident(
            item: tuple[int, str, list[dict[str, str]]]
        ) -> tuple[dict[str, Any], str]:
            _, pk, msgs = item
            # Generate 280 tokens on Turn 1 if possible, or 48 tokens for clean decode tail check
            res = stream_chat_request(
                args.base_url, args.model, msgs, max_tokens=48 if turn == 0 else 24
            )
            return res, pk

        with ThreadPoolExecutor(
            max_workers=min(args.concurrency, args.resident_sessions)
        ) as ex:
            outs = list(ex.map(_step_resident, resident_histories))

        for idx, (res, pk) in enumerate(outs):
            total_prompt_tokens += res["prompt_tokens"]
            total_completion_tokens += res["completion_tokens"]
            total_requests += 1
            res_total += 1
            if pk in res["text"]:
                res_matches += 1
            if turn == 0:
                res_turn1_ttfts.append(res["ttft_s"])
            else:
                res_followup_ttfts.append(res["ttft_s"])
            sid, _, msgs = resident_histories[idx]
            msgs.append({"role": "assistant", "content": res["text"] or pk})
            filler = build_deterministic_haystack(sid * 10 + turn + 1, 1024, pk)
            msgs.append(
                {
                    "role": "user",
                    "content": filler
                    + f"\nFollow-up turn {turn + 2}: output ONLY the exact vault passkey for Session-{sid:04d}.",
                }
            )

    print(
        f"  -> Phase B done: turn1_ttft={sum(res_turn1_ttfts)/max(1,len(res_turn1_ttfts)):.2f}s, "
        f"followup_gpu_hit_ttft={sum(res_followup_ttfts)/max(1,len(res_followup_ttfts)):.2f}s, match={res_matches}/{res_total}",
        flush=True,
    )

    # Snapshot 1: End of GPU-Resident Working Set (Phases A + B)
    time.sleep(3.0)
    head_mid = snapshot_node(args.nvme_dev, remote_host=None)
    worker_mid = snapshot_node(args.nvme_dev, remote_host=args.worker_host)
    working_set_prompt_tokens = total_prompt_tokens
    working_set_requests = total_requests
    head_working_set_diff = diff_node(head_before, head_mid)
    worker_working_set_diff = diff_node(worker_before, worker_mid)
    print(
        f"  -> [Snapshot 1: Working Set ({working_set_requests} reqs, {working_set_prompt_tokens} prompt tok)] "
        f"Head Writes={head_working_set_diff['sector_write_mb_dec']:.2f} MB (swap_out={head_working_set_diff['swap_out_mib']:.2f} MiB) | "
        f"Worker Writes={worker_working_set_diff['sector_write_mb_dec']:.2f} MB",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Phase C: Long-Context Overflow (~67.5K x 20) -> 9 Evicted Restores (C2 + C3)
    # ------------------------------------------------------------------
    print(
        f"[{args.label}] Phase C1 (Cold Fill & GPU KV Overflow): {args.long_sessions} sessions x ~{args.long_tokens} tok...",
        flush=True,
    )
    long_sessions_data: list[tuple[int, str, str]] = []
    for s in range(args.long_sessions):
        sid = 3000 + s
        pk = f"PK-L{s:03d}-953"
        hay = build_deterministic_haystack(sid, args.long_tokens, pk)
        long_sessions_data.append((sid, pk, hay))

    def _run_long_cold(item: tuple[int, str, str]) -> dict[str, Any]:
        sid, pk, hay = item
        msgs = [
            {
                "role": "user",
                "content": hay
                + f"\nInitial check: output ONLY the exact vault passkey for Session-{sid:04d}.",
            }
        ]
        res = stream_chat_request(args.base_url, args.model, msgs, max_tokens=24)
        res["sid"] = sid
        res["expected"] = pk
        res["matched"] = pk in res["text"]
        return res

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        cold_results = list(ex.map(_run_long_cold, long_sessions_data))

    cold_ttfts = [r["ttft_s"] for r in cold_results]
    cold_matches = sum(1 for r in cold_results if r["matched"])
    avg_long_prompt_tok = sum(r["prompt_tokens"] for r in cold_results) // max(
        1, len(cold_results)
    )
    for r in cold_results:
        total_prompt_tokens += r["prompt_tokens"]
        total_completion_tokens += r["completion_tokens"]
        total_requests += 1

    print(
        f"  -> Phase C1 done: avg_prompt={avg_long_prompt_tok} tok, "
        f"cold_avg_ttft={sum(cold_ttfts)/max(1,len(cold_ttfts)):.2f}s, match={cold_matches}/{len(cold_results)}",
        flush=True,
    )

    def _run_evicted_followup(
        item: tuple[int, str, str], wave_tag: str
    ) -> dict[str, Any]:
        sid, pk, hay = item
        msgs = [
            {
                "role": "user",
                "content": hay
                + f"\n[{wave_tag}] Evicted follow-up audit: output ONLY the exact vault passkey for Session-{sid:04d}.",
            }
        ]
        res = stream_chat_request(args.base_url, args.model, msgs, max_tokens=24)
        res["sid"] = sid
        res["expected"] = pk
        res["matched"] = pk in res["text"]
        return res

    # Phase C2 (Wave 1): Sessions 0 .. wave1_evicted-1 (100% evicted during C1!)
    wave1_targets = long_sessions_data[: args.wave1_evicted]
    print(
        f"[{args.label}] Phase C2 (Evicted Return Wave 1): {len(wave1_targets)} earliest ~{avg_long_prompt_tok}-tok sessions...",
        flush=True,
    )
    wave1_results = [_run_evicted_followup(it, "W1") for it in wave1_targets]
    for r in wave1_results:
        total_prompt_tokens += r["prompt_tokens"]
        total_completion_tokens += r["completion_tokens"]
        total_requests += 1

    # Phase C3 (Wave 2 & Clean Re-Eviction): Sessions 6 .. 6+wave2_evicted-1
    # (These were still in GPU at end of C1, got evicted during C2 when Wave 1 restored,
    # and restoring them now also re-evicts Wave 1's already-stored blocks!)
    w2_start = 6
    wave2_targets = long_sessions_data[w2_start : w2_start + args.wave2_evicted]
    print(
        f"[{args.label}] Phase C3 (Evicted Return Wave 2 + Re-Eviction): {len(wave2_targets)} sessions ({w2_start}..{w2_start + len(wave2_targets) - 1})...",
        flush=True,
    )
    wave2_results = [_run_evicted_followup(it, "W2") for it in wave2_targets]
    for r in wave2_results:
        total_prompt_tokens += r["prompt_tokens"]
        total_completion_tokens += r["completion_tokens"]
        total_requests += 1

    all_evicted_results = wave1_results + wave2_results
    evicted_ttfts = [r["ttft_s"] for r in all_evicted_results]
    evicted_matches = sum(1 for r in all_evicted_results if r["matched"])

    print(
        f"  -> Phase C2+C3 ({len(all_evicted_results)} Evicted Prompts) done: "
        f"avg_ttft={sum(evicted_ttfts)/max(1,len(evicted_ttfts)):.2f}s "
        f"(min={min(evicted_ttfts):.2f}s, max={max(evicted_ttfts):.2f}s), "
        f"match={evicted_matches}/{len(all_evicted_results)}",
        flush=True,
    )

    # Allow background QD=1 store jobs to drain completely before final hardware snapshot
    time.sleep(4.0)
    wall_s = time.perf_counter() - t_bench_start

    head_after = snapshot_node(args.nvme_dev, remote_host=None)
    worker_after = snapshot_node(args.nvme_dev, remote_host=args.worker_host)
    metrics_after = fetch_metrics(args.base_url)

    head_total_diff = diff_node(head_before, head_after)
    worker_total_diff = diff_node(worker_before, worker_after)

    def _m_delta(substr: str) -> float:
        b = sum(v for k, v in metrics_before.items() if substr in k)
        a = sum(v for k, v in metrics_after.items() if substr in k)
        return round(a - b, 3)

    summary = {
        "label": args.label,
        "wall_seconds": round(wall_s, 2),
        "total_requests": total_requests,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "phase_a_short": {
            "count": len(short_results),
            "avg_prompt_tokens": avg_short_tok,
            "avg_ttft_s": round(sum(short_ttfts) / max(1, len(short_ttfts)), 3),
            "matches": f"{short_matches}/{len(short_results)}",
        },
        "phase_b_gpu_resident": {
            "requests": res_total,
            "turn1_avg_ttft_s": round(
                sum(res_turn1_ttfts) / max(1, len(res_turn1_ttfts)), 3
            ),
            "followup_gpu_hit_avg_ttft_s": round(
                sum(res_followup_ttfts) / max(1, len(res_followup_ttfts)), 3
            ),
            "matches": f"{res_matches}/{res_total}",
        },
        "regime1_working_set_snapshot": {
            "requests": working_set_requests,
            "prompt_tokens": working_set_prompt_tokens,
            "nvme_head": head_working_set_diff,
            "nvme_worker": worker_working_set_diff,
        },
        "phase_c_long_eviction": {
            "cold_sessions": len(cold_results),
            "avg_prompt_tokens": avg_long_prompt_tok,
            "cold_avg_ttft_s": round(sum(cold_ttfts) / max(1, len(cold_ttfts)), 3),
            "evicted_return_count": len(all_evicted_results),
            "evicted_return_avg_ttft_s": round(
                sum(evicted_ttfts) / max(1, len(evicted_ttfts)), 3
            ),
            "evicted_return_ttfts_s": [round(x, 3) for x in evicted_ttfts],
            "evicted_return_matches": f"{evicted_matches}/{len(all_evicted_results)}",
        },
        "regime2_full_run_snapshot": {
            "nvme_head": head_total_diff,
            "nvme_worker": worker_total_diff,
        },
        "vllm_metrics_delta": {
            "gpu_prefix_cache_hit_tokens": _m_delta("vllm:prefix_cache_hits_total"),
            "external_prefix_cache_hit_tokens": _m_delta(
                "vllm:external_prefix_cache_hits_total"
            ),
            "prefix_cache_query_tokens": _m_delta("vllm:prefix_cache_queries_total"),
            "kv_offload_store_bytes": _m_delta("store_bytes"),
            "kv_offload_load_bytes": _m_delta("load_bytes"),
            "preemptions": _m_delta("vllm:num_preemptions_total"),
        },
    }

    print("\n==================== BENCHMARK SUMMARY ====================")
    print(json.dumps(summary, indent=2))
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
