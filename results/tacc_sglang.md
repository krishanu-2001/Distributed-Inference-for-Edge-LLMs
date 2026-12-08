# Cache-aware routing on real SGLang servers (TACC Lonestar6)

Jobs 3576336 (shared-prefix, 2026-11-11) and 3576244 (MMLU, 2026-11-11), gpu-a100-dev.
Raw outputs: `runs/tacc/job_3576336/`, `runs/tacc/job_3576244/` (not in git).
Machine-readable tables: `tacc_summary.csv`, `tacc_eviction.csv` (this folder).

## Setup

- 4 SGLang 0.5.10 servers, Qwen2.5-0.5B-Instruct, on one node with 3x A100 40GB (servers 0 and 3 share GPU 0); torch 2.9.1+cu129.
- KV cache capped per server with `--max-total-tokens` (about 12 KB per token for this model); `--mem-fraction-static 0.3`, `--context-length 4096`.
- Simulator node caches use the same cap (`node.max_tokens`). Anti-entropy broadcast is on a 2 s timer. Requests go to nodes round-robin and are sent one at a time. Caches are flushed before each run.
- `cache_aware` forwards a request to a peer only if its estimated cache has a strictly longer prefix match. `self` never forwards.

| Workload | Requests | Prompt | Output | KV cap / server | Shared prefixes |
|---|---|---|---|---|---|
| SGLang generated-shared-prefix, uniform | 4,096 | 2,048 shared + 128 unique tokens | 32 | 32,768 | 128 x 2,048 = 262k tokens |
| Same, Zipf group popularity (alpha 1.1) | 4,096 | same | 32 | 32,768 | same |
| MMLU (all subjects) | 13,757 | subject prefix + question | 1 | 6,144 | 57 subjects, ~18.8k tokens |

## Results

Hit rates are SGLang's reported `cached_tokens` / prompt tokens, averaged per request. 0 errors in every run.

| Workload | Policy | Cache hit | Router estimate | Forwarded | Busiest node | Mean latency | p90 latency |
|---|---|---|---|---|---|---|---|
| Shared-prefix, uniform | cache_aware | **34.0%** | 37.9% | 30.0% | 25.9% | **78.2 ms** | 86.7 ms |
| | self | 9.5% | 9.5% | 0% | 25.0% | 86.4 ms | 91.0 ms |
| Shared-prefix, Zipf | cache_aware | **73.2%** | 74.4% | 58.9% | 39.1% | **75.1 ms** | 86.4 ms |
| | self | 48.3% | 48.4% | 0% | 25.0% | 79.7 ms | 89.8 ms |
| MMLU | cache_aware | **70.9%** | 73.6% | 70.9% | 27.9% | **11.5 ms** | 13.4 ms |
| | self | 29.8% | 31.2% | 0% | 25.0% | 12.5 ms | 15.7 ms |

## Eviction analysis

Each run is replayed in processing order with no cache limit, so each server keeps every prefix it has seen. That gives the best hit rate possible for the same routing decisions. Rates here are weighted by prompt tokens, so the MMLU numbers differ from the table above by up to 1.6 points. Regenerate with `python -m src.evict_check <run dirs> --out results/tacc_eviction.csv`.

| Workload | Policy | Uncapped hit | Actual hit | Lost to eviction | Requests affected | Simulator evictions |
|---|---|---|---|---|---|---|
| Shared-prefix, uniform | cache_aware | 82.4% | 34.0% | 48.4 pts | 51.5% | 2,573 |
| | self | 82.4% | 9.5% | **72.9 pts** | 77.4% | 3,627 |
| Shared-prefix, Zipf | cache_aware | 84.4% | 73.2% | 11.2 pts | 11.9% | 1,799 |
| | self | 83.6% | 48.3% | 35.3 pts | 37.5% | 2,239 |
| MMLU | cache_aware | 84.5% | 72.4% | 12.1 pts | 17.6% | 7,188 |
| | self | 83.1% | 35.8% | **47.3 pts** | 63.4% | 7,743 |

"Requests affected" counts requests that lost more than 16 tokens of hits. "Simulator evictions" counts eviction events in the simulator's copy of each server's cache. SGLang's own eviction count was not logged because the servers ran at warning level.

## Findings

1. **Routing gives no benefit without cache pressure.** With no cap, both policies reach 82–85%, because every server eventually holds every prefix. The gap appears only when the cap forces evictions.
2. **Under pressure, routing cuts the hits lost to eviction by 3–4x.** Lost hits fall from 47 to 12 points on MMLU and from 35 to 11 points on Zipf, because each prefix family stays mostly on one server.
3. **Uniform shared-prefix exceeds total capacity.** 262k tokens of shared prompts don't fit in 131k of cache across all servers, so about half the reusable tokens are evicted even with routing. Routing still improves the hit rate 3.6x (9.5% to 34.0%).
4. **Router estimates are accurate.** Router estimates stay within 4 points of SGLang's reported hits, so anti-entropy broadcast keeps the approximate trees close to the real caches.
5. **Latency gains are small (5–10% mean).** With a 0.5B model, prefilling 2k tokens is cheap, and request time is mostly decoding. A larger model or longer prompts would make cache hits save more time.
6. **Load imbalance is a cost.** On Zipf, routing sends 39% of traffic to the busiest node, against 25% without it. The router has no load balancing.

## Caveats

- `results.csv` keeps only the last 100 characters of each prompt and no generated text. `src/evict_check.py` rebuilds full prompts from the request files.
- The simulator counts generated tokens against its cache cap. SGLang frees them after each request.
- Requests are sent one at a time, so there is no queueing or batching.
