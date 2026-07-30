import argparse
import asyncio
import json
import statistics
import time

import httpx

# Scoring parameters from the contest spec (section 2 - Cach tinh diem)
F_TTFT_MS = 10.0
C_TTFT_MS = 400.0
F_TPOT_MS = 1.0
C_TPOT_MS = 10.0
GAMMA = 2.0
W_TTFT = 0.5


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def score_request(ttft_ms: float | None, tpot_ms: float | None) -> float:
    if ttft_ms is None or tpot_ms is None:
        return 0.0
    s_ttft = clamp((C_TTFT_MS - ttft_ms) / (C_TTFT_MS - F_TTFT_MS), 0, 1) ** GAMMA
    s_tpot = clamp((C_TPOT_MS - tpot_ms) / (C_TPOT_MS - F_TPOT_MS), 0, 1) ** GAMMA
    return W_TTFT * s_ttft + (1 - W_TTFT) * s_tpot


async def run_one_request(client: httpx.AsyncClient, url: str, model: str, prompt: str, max_tokens: int) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
    }
    start = time.perf_counter()
    first_token_time = None
    token_times = []
    try:
        async with client.stream("POST", url, json=payload, timeout=60.0) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[len("data: "):]
                if data.strip() == "[DONE]":
                    break
                chunk = json.loads(data)
                delta = chunk["choices"][0].get("delta", {})
                if delta.get("content"):
                    now = time.perf_counter()
                    if first_token_time is None:
                        first_token_time = now
                    token_times.append(now)
    except (httpx.HTTPError, asyncio.TimeoutError):
        return {"ttft_ms": None, "tpot_ms": None, "num_tokens": 0}

    if first_token_time is None or len(token_times) < 2:
        return {"ttft_ms": None, "tpot_ms": None, "num_tokens": len(token_times)}

    ttft_ms = (first_token_time - start) * 1000
    tpot_ms = (token_times[-1] - first_token_time) / (len(token_times) - 1) * 1000
    return {"ttft_ms": ttft_ms, "tpot_ms": tpot_ms, "num_tokens": len(token_times)}


async def main(args: argparse.Namespace) -> None:
    url = f"{args.base_url.rstrip('/')}/v1/chat/completions"
    prompt = "Explain the concept of prefix caching in LLM inference servers in a few sentences."

    async with httpx.AsyncClient() as client:
        sem = asyncio.Semaphore(args.concurrency)

        async def bound_request():
            async with sem:
                return await run_one_request(client, url, args.model, prompt, args.max_tokens)

        results = await asyncio.gather(*[bound_request() for _ in range(args.num_requests)])

    scores = [score_request(r["ttft_ms"], r["tpot_ms"]) for r in results]
    ers = sum(scores) / len(scores)

    ok = [r for r in results if r["ttft_ms"] is not None]
    failed = len(results) - len(ok)

    print(f"requests: {len(results)}  failed/timeout: {failed}")
    if ok:
        ttfts = [r["ttft_ms"] for r in ok]
        tpots = [r["tpot_ms"] for r in ok]
        print(f"TTFT ms  mean={statistics.mean(ttfts):.1f}  p50={statistics.median(ttfts):.1f}  max={max(ttfts):.1f}")
        print(f"TPOT ms  mean={statistics.mean(tpots):.1f}  p50={statistics.median(tpots):.1f}  max={max(tpots):.1f}")
    print(f"ERS = {ers:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--model", default="LFM2.5-1.2B-Instruct")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--num-requests", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=128)
    asyncio.run(main(parser.parse_args()))
