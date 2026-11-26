"""Part B / Part F capacity + cost model for the CGPRR single-GPU case.

Every number comes from Exhibits 1-3 of the case pack or from an ASSUMPTION
declared in `A` / `HirrxParams` below.  Re-plan live when the panel changes a number:

    python calc/capacity.py --vram 96 --traffic 1.5 --price 1.0 --cache 0.35 --ctc 1800000
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

GB = 1e9  # decimal GB, used consistently (a 48 GB card = 48e9 bytes)


# ----------------------------------------------------------------- Exhibit 3
@dataclass(frozen=True)
class Model:
    name: str
    params_b: float  # billions of parameters
    layers: int
    kv_heads: int
    head_dim: int
    w4_gb: float
    w8_gb: float
    decode4: float  # single-stream tok/s at 4-bit
    quality: float  # internal score on 300 counselling questions


MODELS: dict[str, Model] = {
    "S": Model("S", 8, 32, 8, 128, 5.2, 8.9, 118, 0.61),
    "M": Model("M", 14, 40, 8, 128, 8.9, 15.4, 74, 0.72),
    "L": Model("L", 32, 64, 8, 128, 19.0, 34.5, 36, 0.81),
    "XL": Model("XL", 70, 80, 8, 128, 40.5, 73.0, 15, 0.84),
}


def kv_bytes_per_token(m: Model, kv_bytes: int) -> int:
    """2 (K and V) x layers x kv_heads x head_dim x bytes per element."""
    return 2 * m.layers * m.kv_heads * m.head_dim * kv_bytes


# --------------------------------------------------------------- assumptions
A: dict = dict(
    vram_gb=48.0,
    overhead=0.10,  # brief: 10% runtime overhead (taken on total VRAM)
    seq_tokens=3500,  # B1 sequence length
    eff_tflops=80.0,  # ASSUMPTION (least sure): sustained prefill = ~45% of ~180 TFLOPS dense FP16
    # Decode is memory-bound: effective bandwidth is CALIBRATED from Exhibit 3 as W(4-bit, GB) x single-stream tok/s.
    prompt_tok=3200,
    out_tok=280,
    turns=6,
    peak_share=0.70,
    window_h=4,
    worst_hour_factor=1.25,  # ASSUMPTION: busiest hour = 1.25 x the 7-11 PM window mean
    chats_normal=1500,
    chats_season=22000,
    chats_result=60000,
    sys_tok=400,
    hist_tok_per_turn=340,  # ASSUMPTIONS for the prefix-cache arithmetic
    retrieved_tok_diet=900,  # ASSUMPTION: reranker keeps top-3 trimmed chunks (raw is ~2,000)
    cache_hit={"normal": 0.25, "season": 0.35, "result": 0.50},  # ASSUMPTION: answer-cache hit rate
    lookup_share=0.45,  # ASSUMPTION: share of remaining turns answered by fact-store lookup, no LLM
    latency_budget_s=7.5,  # TTFT + decode must fit in 7.5 s so that p95 <= 9 s (1.2x p95/mean headroom)
    target_util=0.70,  # planning utilisation ceiling for stable p95
    traffic_mult=1.0,
)


def apply_overrides(a: dict, vram: float | None, traffic: float, cache: float | None, lookup: float | None = None, tflops: float | None = None) -> dict:
    a = dict(a)
    if vram is not None:
        a["vram_gb"] = vram
    a["traffic_mult"] = traffic
    if cache is not None:
        a["cache_hit"] = {k: cache for k in a["cache_hit"]}
    if lookup is not None:
        a["lookup_share"] = lookup
    if tflops is not None:
        a["eff_tflops"] = tflops
    return a


# ------------------------------------------------------------------ Part B1
def b1(a: dict) -> list[dict]:
    rows = []
    usable = a["vram_gb"] * (1 - a["overhead"])
    for key in ("L", "XL"):
        m = MODELS[key]
        for kvb, label in ((2, "16-bit KV"), (1, "8-bit KV")):
            per_tok = kv_bytes_per_token(m, kvb)
            per_seq = per_tok * a["seq_tokens"] / GB
            free = usable - m.w4_gb
            n = int(free // per_seq) if free > 0 else 0
            rows.append(dict(model=key, kv=label, kv_per_tok_B=per_tok, kv_per_tok_KiB=per_tok / 1024,
                             seq_gb=per_seq, usable_gb=usable, weights_gb=m.w4_gb, free_gb=free, n_seq=n))
    return rows


# ------------------------------------------------------------------ Part B2
def worst_hour(a: dict) -> dict[str, dict]:
    out = {}
    for sc, chats in (("normal", a["chats_normal"]), ("season", a["chats_season"]), ("result", a["chats_result"])):
        chats *= a["traffic_mult"]
        req_day = chats * a["turns"]
        window_mean_rps = req_day * a["peak_share"] / (a["window_h"] * 3600)
        rps = window_mean_rps * a["worst_hour_factor"]
        out[sc] = dict(chats=chats, req_day=req_day, window_rps=window_mean_rps, rps=rps,
                       prompt_tps=rps * a["prompt_tok"], out_tps=rps * a["out_tok"], req_hour=rps * 3600)
    return out


def prefix_hit_tokens(a: dict) -> float:
    """System prompt + earlier Q/A turns of the same chat are cacheable; old retrieved chunks are dropped from history."""
    avg_prior_turns = sum(range(a["turns"])) / a["turns"]  # turns 0..5 -> 2.5
    return a["sys_tok"] + avg_prior_turns * a["hist_tok_per_turn"]


def eff_bw(m: Model) -> float:
    return m.w4_gb * m.decode4  # GB/s, calibrated from Exhibit 3


def prefill_rate(m: Model, a: dict) -> float:
    return a["eff_tflops"] * 1e12 / (2 * m.params_b * 1e9)  # tokens/s


def decode_step_s(m: Model, batch: int, ctx: float, weights_gb: float, kvb: int = 1) -> float:
    kv_gb = batch * kv_bytes_per_token(m, kvb) * ctx / GB
    return (weights_gb + kv_gb) / eff_bw(m)


def max_batch(m: Model, a: dict, ctx: float, weights_gb: float, prefill_s: float, kvb: int = 1) -> int:
    """Largest batch that is (i) KV-memory-feasible and (ii) keeps TTFT + decode within the latency budget."""
    usable = a["vram_gb"] * (1 - a["overhead"]) - weights_gb
    best = 0
    for b in range(1, 257):
        if b * kv_bytes_per_token(m, kvb) * ctx / GB > usable:
            break
        t = prefill_s + a["out_tok"] * decode_step_s(m, b, ctx, weights_gb, kvb)
        if t <= a["latency_budget_s"]:
            best = b
    return best


def gpu_seconds_per_llm_request(m: Model, a: dict, lever: bool, weights_gb: float | None = None) -> dict:
    """GPU-seconds one LLM request costs. Prefix caching is ON in both rows; `lever` adds the context diet."""
    w = m.w4_gb if weights_gb is None else weights_gb
    hit = prefix_hit_tokens(a)
    prompt = a["prompt_tok"] if not lever else a["sys_tok"] + 2.5 * a["hist_tok_per_turn"] + a["retrieved_tok_diet"]
    eff_prefill = max(prompt - hit, 0.0)
    t_pre = eff_prefill / prefill_rate(m, a)
    ctx = prompt + a["out_tok"] / 2
    idle_full = t_pre + a["out_tok"] / m.decode4
    b = max_batch(m, a, ctx, w, t_pre)
    if b == 0:
        return dict(ok=False, prompt=prompt, eff_prefill=eff_prefill, t_pre=t_pre, batch=0,
                    t_gpu=float("inf"), idle_ttft=t_pre, idle_full=idle_full)
    step = decode_step_s(m, b, ctx, w)
    t_dec_share = a["out_tok"] * step / b  # GPU-seconds of decode attributable to one request
    return dict(ok=True, prompt=prompt, eff_prefill=eff_prefill, t_pre=t_pre, batch=b, step_ms=step * 1e3,
                per_stream_tps=1 / step, t_dec_share=t_dec_share, t_gpu=t_pre + t_dec_share,
                idle_ttft=t_pre, idle_full=idle_full)


def cards_needed(a: dict) -> list[dict]:
    wh = worst_hour(a)
    rows = []
    for key in ("S", "M", "L", "XL"):
        m = MODELS[key]
        for lever in (False, True):
            g = gpu_seconds_per_llm_request(m, a, lever)
            for sc, d in wh.items():
                share = (1 - a["cache_hit"][sc]) * (1 - a["lookup_share"]) if lever else 1.0
                llm_rps = d["rps"] * share
                load = llm_rps * g["t_gpu"] if g["ok"] else float("inf")
                rows.append(dict(model=key, lever=lever, scenario=sc, rps=d["rps"], llm_rps=llm_rps,
                                 prefill_cards=llm_rps * g["idle_ttft"],
                                 t_gpu=g["t_gpu"], load_cards=load, cards_at_target=load / a["target_util"],
                                 batch=g["batch"], idle_ttft=g["idle_ttft"], idle_full=g["idle_full"]))
    return rows


# ------------------------------------------------------------------ Part B3
@dataclass(frozen=True)
class HirrxParams:
    resumes: int = 240_000
    jobs: int = 3_500
    resume_tok: int = 1_900
    jd_tok: int = 700
    enc_params_b: float = 0.57  # bge-m3 / bge-reranker-v2-m3 class (ASSUMPTION; open-weight)
    enc_eff: float = 0.60  # padding / bucketing loss relative to LLM prefill efficiency (ASSUMPTION)
    topk_rerank: int = 30  # cross-encoder pairs per job
    llm_items: int = 3_500 * 10  # explanations for top-10 per job
    llm_prompt: int = 900  # compact evidence prompt, not the full resume
    llm_out: int = 150
    weekly_new_resumes: int = 4_000
    weekly_new_jobs: int = 500  # ASSUMPTION: ~14% of the 3,500 open jobs churn weekly
    topjobs_per_new_resume: int = 5


def b3(a: dict, h: HirrxParams = HirrxParams()) -> dict:
    enc_rate = a["eff_tflops"] * h.enc_eff * 1e12 / (2 * h.enc_params_b * 1e9)
    embed_tok = h.resumes * h.resume_tok + h.jobs * h.jd_tok
    embed_h = embed_tok / enc_rate / 3600
    pairs = h.jobs * h.topk_rerank
    rerank_tok = pairs * (h.resume_tok + h.jd_tok)
    rerank_h = rerank_tok / enc_rate / 3600
    s = MODELS["S"]
    pre_rate = prefill_rate(s, a)
    llm_pre_h = h.llm_items * h.llm_prompt / pre_rate / 3600
    batch = 32
    step = decode_step_s(s, batch, h.llm_prompt + h.llm_out / 2, s.w4_gb)
    llm_dec_h = h.llm_items * h.llm_out * step / batch / 3600
    llm_h = llm_pre_h + llm_dec_h
    total = embed_h + rerank_h + llm_h
    wk_embed = h.weekly_new_resumes * h.resume_tok / enc_rate / 3600
    wk_pairs = h.weekly_new_resumes * h.topjobs_per_new_resume + h.weekly_new_jobs * h.topk_rerank
    wk_rerank = wk_pairs * (h.resume_tok + h.jd_tok) / enc_rate / 3600
    wk_items = h.weekly_new_resumes * 1 + h.weekly_new_jobs * 10
    wk_llm = wk_items * (h.llm_prompt / pre_rate + h.llm_out * step / batch) / 3600
    scanned = int(h.resumes * 0.30)
    ocr_cpu_h = scanned * 2 * 2.0 / 64 / 3600  # 2 pages x 2 s/page over 64 cores (CPU only, off-GPU)
    return dict(enc_rate=enc_rate, embed_tok=embed_tok, embed_h=embed_h, pairs=pairs, rerank_tok=rerank_tok,
                rerank_h=rerank_h, llm_pre_h=llm_pre_h, llm_dec_h=llm_dec_h, llm_h=llm_h, total_h=total,
                nights_at_6h=total / 6, wk_gpu_h=wk_embed + wk_rerank + wk_llm, wk_embed=wk_embed,
                wk_rerank=wk_rerank, wk_llm=wk_llm, scanned=scanned, ocr_cpu_h=ocr_cpu_h)


# ------------------------------------------------------------------ Part F
def energy_cost(price_kwh: float = 9.80) -> dict:
    """Annual power cost for GPU workstation + dedicated split AC."""
    load_kw, idle_kw, ac_kw = 1.2, 0.35, 0.9  # AC: ASSUMPTION 1.5-ton split, ~60% duty -> 0.9 kW avg electrical
    normal_days, season_days = 365 - 122, 122
    load_h = {"normal": 5.0, "season": 16.0}  # ASSUMPTION: busy GPU hours per day
    per_day = {k: h * load_kw + (24 - h) * idle_kw + ac_kw * 24 for k, h in load_h.items()}
    annual_kwh = normal_days * per_day["normal"] + season_days * per_day["season"]
    return dict(per_day_kwh=per_day, annual_kwh=annual_kwh, annual_inr=annual_kwh * price_kwh)


def annual_chats(a: dict) -> float:
    return (a["chats_normal"] * (365 - 122) + a["chats_season"] * 121 + a["chats_result"]) * a["traffic_mult"]


def tco(a: dict, price_mult: float = 1.0, my_ctc: float = 1_800_000) -> dict:
    """3-year TCO. `my_ctc` is a PLACEHOLDER (18 lakh): replace with the candidate's real CTC."""
    en = energy_cost()
    chats_yr = annual_chats(a)
    resumes_yr = 52 * 4_000
    people_me = 24 * my_ctc / 12  # 12 FTE-months (build + year-1 run), then 50% of two further years
    people_jr = 33 * 55_000  # Apr 2027 -> Dec 2029
    ws, ups, ups_upkeep, gpu2 = 1_480_000, 210_000, 6_500 * 36, 890_000
    repl_reserve = 0.15 * ws  # ASSUMPTION: 15% chance of a major failure in 3 years x workstation cost
    repl_reserve2 = 0.15 * gpu2
    p_in, p_out = 42.0 * price_mult, 170.0 * price_mult
    per_chat_in = a["turns"] * a["prompt_tok"]
    per_chat_out = a["turns"] * a["out_tok"]
    cloud_per_chat = (per_chat_in * p_in + per_chat_out * p_out) / 1e6
    diet = (a["sys_tok"] + 2.5 * a["hist_tok_per_turn"] + a["retrieved_tok_diet"]) / a["prompt_tok"]
    cloud_per_chat_lever = (per_chat_in * diet * p_in + per_chat_out * p_out) / 1e6 * (1 - 0.35) * (1 - a["lookup_share"])
    hirrx_per_resume_cloud = 3 * ((1900 + 700) * p_in + 150 * p_out) / 1e6  # LLM-rank vs 3 shortlisted jobs
    backlog_cloud = 240_000 * hirrx_per_resume_cloud
    cloud_api_3y = 3 * chats_yr * cloud_per_chat + 3 * resumes_yr * hirrx_per_resume_cloud + backlog_cloud
    cloud_api_3y_lever = 3 * chats_yr * cloud_per_chat_lever + 3 * resumes_yr * hirrx_per_resume_cloud + backlog_cloud
    onprem_hw = ws + ups + ups_upkeep + 3 * en["annual_inr"] + repl_reserve
    onprem_1 = onprem_hw + people_me + people_jr
    onprem_hw_2 = onprem_hw + gpu2 + repl_reserve2 + 3 * 0.6 * 12 * 365 * 9.8
    onprem_2 = onprem_hw_2 + people_me + people_jr
    cloud_people = 0.7 * (people_me + people_jr)  # ASSUMPTION: no GPU ops, but same RAG / eval / fairness work
    cloud_total = cloud_api_3y + cloud_people
    cloud_total_lever = cloud_api_3y_lever + cloud_people
    hirrx_units_3y = 3 * resumes_yr + 240_000
    cost_per_1k_chats_onprem = 0.9 * onprem_1 / (3 * chats_yr) * 1000  # ASSUMPTION: 90/10 chat/Hirrx cost split
    cost_per_resume_onprem = 0.1 * onprem_1 / hirrx_units_3y
    onprem_hw_per_1k = 0.9 * (onprem_hw - ws) / (3 * chats_yr) * 1000  # marginal: UPS + upkeep + power + reserve, workstation sunk
    monthly_hw = (ws + ups + repl_reserve) / 36 + ups_upkeep / 36 + en["annual_inr"] / 12
    monthly_hw_excl_sunk = ups / 36 + ups_upkeep / 36 + en["annual_inr"] / 12
    return dict(energy=en, chats_yr=chats_yr, cloud_per_chat=cloud_per_chat, cloud_per_chat_lever=cloud_per_chat_lever,
                hirrx_per_resume_cloud=hirrx_per_resume_cloud, backlog_cloud=backlog_cloud, onprem_hw=onprem_hw,
                onprem_1=onprem_1, onprem_hw_2=onprem_hw_2, onprem_2=onprem_2, people_me=people_me,
                people_jr=people_jr, cloud_api_3y=cloud_api_3y, cloud_api_3y_lever=cloud_api_3y_lever,
                cloud_total=cloud_total, cloud_total_lever=cloud_total_lever,
                cost_per_1k_chats_onprem=cost_per_1k_chats_onprem, cost_per_resume_onprem=cost_per_resume_onprem,
                onprem_hw_per_1k=onprem_hw_per_1k, breakeven_levers=monthly_hw / cloud_per_chat_lever,
                cloud_per_1k_chats=cloud_per_chat * 1000, cloud_per_resume=hirrx_per_resume_cloud,
                breakeven_chats_month=monthly_hw / cloud_per_chat, breakeven_excl_sunk=monthly_hw_excl_sunk / cloud_per_chat,
                onprem_1_excl_sunk=onprem_1 - ws, repl_reserve=repl_reserve, monthly_hw=monthly_hw,
                result_day_cloud_inr=a["chats_result"] * a["traffic_mult"] * cloud_per_chat)


def spare_hours(a: dict) -> dict:
    normal_days = 365 - 122
    hirrx_per_night_h = b3(a)["wk_gpu_h"] / 7
    spare_off = (8.0 - hirrx_per_night_h - 0.5) * normal_days  # 0.5 h/night for model swap + chat tail
    price, occ = 80.0, 0.40  # ASSUMPTION: INR 80/GPU-h (~US$0.95), 40% occupancy
    return dict(spare_h=spare_off, price=price, occupancy=occ, revenue=spare_off * occ * price)


# ------------------------------------------------------------------- report
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vram", type=float, default=None, help="GPU VRAM in GB (default 48)")
    ap.add_argument("--traffic", type=float, default=1.0, help="traffic multiplier on all scenarios")
    ap.add_argument("--price", type=float, default=1.0, help="multiplier on cloud token prices")
    ap.add_argument("--cache", type=float, default=None, help="override answer-cache hit rate for all scenarios")
    ap.add_argument("--lookup", type=float, default=None, help="override lookup share (0..1)")
    ap.add_argument("--tflops", type=float, default=None, help="sustained prefill compute assumption")
    ap.add_argument("--ctc", type=float, default=1_800_000, help="your annual CTC in INR (placeholder: 18 lakh)")
    args = ap.parse_args()
    a = apply_overrides(A, args.vram, args.traffic, args.cache, args.lookup, args.tflops)

    print("=== B1  KV cache and concurrent 3,500-token sequences (4-bit weights) ===")
    for r in b1(a):
        print(f"{r['model']:>2} {r['kv']:>9}: {r['kv_per_tok_B']:>7,} B/token ({r['kv_per_tok_KiB']:.0f} KiB) | "
              f"{r['seq_gb']:.3f} GB/seq | usable {r['usable_gb']:.1f} - weights {r['weights_gb']:.1f} = {r['free_gb']:.1f} GB -> {r['n_seq']} seqs")

    print("\n=== B2  worst-hour load (peak-hour factor %.2f) ===" % a["worst_hour_factor"])
    for sc, d in worst_hour(a).items():
        print(f"{sc:>6}: {d['chats']:>8,.0f} chats -> {d['req_day']:>9,.0f} req/day | window mean {d['window_rps']:.2f} rps | "
              f"WORST HOUR {d['rps']:.2f} rps = {d['req_hour']:,.0f} req/h | prompt {d['prompt_tps']:,.0f} tok/s | output {d['out_tps']:,.0f} tok/s")
    print(f"prefix-cacheable tokens/request: {prefix_hit_tokens(a):.0f} of {a['prompt_tok']}")
    print("prefill capacity (tok/s) at %.0f TFLOP/s: " % a["eff_tflops"] + ", ".join(f"{k}={prefill_rate(m, a):,.0f}" for k, m in MODELS.items()))
    print("calibrated decode bandwidth (GB/s): " + ", ".join(f"{k}={eff_bw(m):.0f}" for k, m in MODELS.items()))
    print("\nmodel plan   scenario | GPU-s/LLM-req | batch | idle TTFT | idle full | load (cards) | cards @70% util")
    for r in cards_needed(a):
        if r["model"] == "XL" and r["lever"]:
            continue
        lv = "levers" if r["lever"] else "raw   "
        print(f"{r['model']:>2} {lv} {r['scenario']:>6} | {r['t_gpu']:>7.2f} | {r['batch']:>3} | {r['idle_ttft']:>5.2f}s | "
              f"{r['idle_full']:>6.1f}s | {r['load_cards']:>7.2f} | {r['cards_at_target']:>6.2f}")

    m = MODELS["M"]
    print("\nModel M weights 4-bit vs 8-bit (levers on): GPU-s per LLM request / feasible batch")
    for w, lab in ((m.w4_gb, "4-bit"), (m.w8_gb, "8-bit")):
        g = gpu_seconds_per_llm_request(m, a, True, weights_gb=w)
        print(f"  M {lab}: {g['t_gpu']:.2f} GPU-s, batch {g['batch']}")
    print("Model L prefill-only load (cards), raw / levers, normal-season-result:")
    for lv in (False, True):
        print("  ", "levers" if lv else "raw   ", [round(r["prefill_cards"], 2) for r in cards_needed(a) if r["model"] == "L" and r["lever"] == lv])

    print("\n=== B3  Hirrx backlog ===")
    for k, v in b3(a).items():
        print(f"{k:>14}: {v:,.2f}")

    print("\n=== F1  3-year TCO (INR) ===")
    t = tco(a, args.price, args.ctc)
    for k, v in t.items():
        if not isinstance(v, dict):
            print(f"{k:>24}: {v:,.2f}")
    print("energy per day kWh:", {k: round(v, 1) for k, v in t["energy"]["per_day_kwh"].items()},
          "annual INR:", round(t["energy"]["annual_inr"]))
    print("\n=== F2 spare GPU hours ===")
    for k, v in spare_hours(a).items():
        print(f"{k:>14}: {v:,.1f}")
    print("\n=== Sensitivity: Model M at 70% planning utilisation ===")
    scenarios = [("base", a)]
    for label, kw in (("cache=0.50", {"cache": .50}), ("lookup=0.60", {"lookup": .60}),
                      ("prefill=60 TFLOP/s", {"tflops": 60.0})):
        scenarios.append((label, apply_overrides(A, args.vram, args.traffic,
                                                   kw.get("cache", args.cache),
                                                   kw.get("lookup", args.lookup),
                                                   kw.get("tflops", args.tflops))))
    for label, scenario in scenarios:
        r = next(x for x in cards_needed(scenario) if x["model"] == "M" and x["lever"] and x["scenario"] == "season")
        print(f"{label:>22}: {r['load_cards']:.2f} saturated cards; {r['cards_at_target']:.2f} at target utilisation")


if __name__ == "__main__":
    main()
