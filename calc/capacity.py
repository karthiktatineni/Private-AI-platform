"""Part B / Part F capacity + cost model for the CGPRR single-GPU case.

Every number comes from Exhibits 1-3 of the case pack or from an ASSUMPTION
declared in `A` / `HirrxParams` below.  Re-plan live when the panel changes a number:

    python calc/capacity.py --vram 96 --traffic 1.5 --price 1.0 --cache 0.35 --ctc 1000000
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path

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
    electricity_price=9.80,
    junior_salary=55_000,
    second_gpu_price=890_000,
    normal_load_h=5.0,
    season_load_h=16.0,
    hours_per_day=24.0,
    days_per_year=365,
    normal_days=243,
    season_days=122,
    load_kw=1.2,
    idle_kw=0.35,
    ac_kw=0.9,
    second_gpu_extra_kw=0.6,
    second_gpu_hours_per_day=12.0,
    cloud_staff_share=0.70,
    explanation_tokens=150,
    weeks_per_year=52,
    days_per_week=7,
    shortlisted_job_calls=3,
    batch_window_start="23:15",
    batch_window_end="06:45",
    batch_window_h=7.5,
    handover_tail_h=0.5,
    cloud_cache_hit=0.35,
    chat_share=0.90,
    resume_backlog=240_000,
    hirrx_jobs=3_500,
    weekly_new_resumes=4_000,
    weekly_new_jobs=500,
    resume_tokens=1_900,
    jd_tokens=700,
    rerank_top_k=30,
    explanations_per_job=10,
    explanation_prompt_tokens=900,
    top_jobs_per_new_resume=5,
    scanned_resume_share=0.30,
    ocr_seconds_per_page=2.0,
    ocr_pages_per_resume=2,
    cpu_cores=64,
    candidate_cost_months=24,
    junior_cost_months=33,
    workstation_price=1_480_000,
    ups_price=210_000,
    ups_upkeep_monthly=6_500,
    cloud_input_price=42.0,
    cloud_output_price=170.0,
    rent_price=80.0,
    rent_occupancy=0.40,
)


def apply_overrides(a: dict, vram: float | None, traffic: float, cache: float | None,
                    lookup: float | None = None, tflops: float | None = None,
                    electricity_price: float | None = None, junior_salary: float | None = None,
                    second_gpu_price: float | None = None) -> dict:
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
    if electricity_price is not None:
        a["electricity_price"] = electricity_price
    if junior_salary is not None:
        a["junior_salary"] = junior_salary
    if second_gpu_price is not None:
        a["second_gpu_price"] = second_gpu_price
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


def vram_sequence_sensitivity(a: dict, alternative_vram_gb: float) -> dict:
    """Return the L 8-bit-KV sequence capacity before and after a VRAM change."""
    alt = dict(a)
    alt["vram_gb"] = alternative_vram_gb
    before = next(row["n_seq"] for row in b1(a) if row["model"] == "L" and row["kv"] == "8-bit KV")
    after = next(row["n_seq"] for row in b1(alt) if row["model"] == "L" and row["kv"] == "8-bit KV")
    return {"before": before, "after": after, "alternative_vram_gb": alternative_vram_gb,
            "scenario": "L 8-bit KV", "unit": "concurrent sequences"}


def sensitivity_targets(a: dict, cloud_price_multiplier: float) -> dict[str, float]:
    """Scale the standard sensitivity alternatives from the active CLI baseline."""
    return {
        "traffic": a["traffic_mult"] * 2.0,
        "price": cloud_price_multiplier * 1.5,
        "electricity_price": a["electricity_price"] * 12.0 / A["electricity_price"],
        "junior_salary": a["junior_salary"] * 65_000 / A["junior_salary"],
        "second_gpu_price": a["second_gpu_price"] * 1_100_000 / A["second_gpu_price"],
    }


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
    resumes: int | None = None
    jobs: int | None = None
    resume_tok: int | None = None
    jd_tok: int | None = None
    enc_params_b: float = 0.57  # bge-m3 / bge-reranker-v2-m3 class (ASSUMPTION; open-weight)
    enc_eff: float = 0.60  # padding / bucketing loss relative to LLM prefill efficiency (ASSUMPTION)
    topk_rerank: int | None = None  # cross-encoder pairs per job
    llm_items: int | None = None  # explanations for top-k per job
    llm_prompt: int | None = None  # compact evidence prompt, not the full resume
    llm_out: int | None = None
    weekly_new_resumes: int | None = None
    weekly_new_jobs: int | None = None
    topjobs_per_new_resume: int | None = None


def b3(a: dict, h: HirrxParams = HirrxParams()) -> dict:
    resumes = a["resume_backlog"] if h.resumes is None else h.resumes
    jobs = a["hirrx_jobs"] if h.jobs is None else h.jobs
    resume_tok = a["resume_tokens"] if h.resume_tok is None else h.resume_tok
    jd_tok = a["jd_tokens"] if h.jd_tok is None else h.jd_tok
    topk_rerank = a["rerank_top_k"] if h.topk_rerank is None else h.topk_rerank
    llm_prompt = a["explanation_prompt_tokens"] if h.llm_prompt is None else h.llm_prompt
    llm_items = jobs * a["explanations_per_job"] if h.llm_items is None else h.llm_items
    llm_out = a["explanation_tokens"] if h.llm_out is None else h.llm_out
    weekly_new_resumes = a["weekly_new_resumes"] if h.weekly_new_resumes is None else h.weekly_new_resumes
    weekly_new_jobs = a["weekly_new_jobs"] if h.weekly_new_jobs is None else h.weekly_new_jobs
    topjobs_per_new_resume = a["top_jobs_per_new_resume"] if h.topjobs_per_new_resume is None else h.topjobs_per_new_resume
    enc_rate = a["eff_tflops"] * h.enc_eff * 1e12 / (2 * h.enc_params_b * 1e9)
    embed_tok = resumes * resume_tok + jobs * jd_tok
    embed_h = embed_tok / enc_rate / 3600
    pairs = jobs * topk_rerank
    rerank_tok = pairs * (resume_tok + jd_tok)
    rerank_h = rerank_tok / enc_rate / 3600
    s = MODELS["S"]
    pre_rate = prefill_rate(s, a)
    llm_pre_h = llm_items * llm_prompt / pre_rate / 3600
    batch = 32
    step = decode_step_s(s, batch, llm_prompt + llm_out / 2, s.w4_gb)
    llm_dec_h = llm_items * llm_out * step / batch / 3600
    llm_h = llm_pre_h + llm_dec_h
    total = embed_h + rerank_h + llm_h
    wk_embed = weekly_new_resumes * resume_tok / enc_rate / 3600
    wk_pairs = weekly_new_resumes * topjobs_per_new_resume + weekly_new_jobs * topk_rerank
    wk_rerank = wk_pairs * (resume_tok + jd_tok) / enc_rate / 3600
    wk_items = weekly_new_resumes + weekly_new_jobs * a["explanations_per_job"]
    wk_llm = wk_items * (llm_prompt / pre_rate + llm_out * step / batch) / 3600
    scanned = int(resumes * a["scanned_resume_share"])
    ocr_cpu_h = scanned * a["ocr_pages_per_resume"] * a["ocr_seconds_per_page"] / a["cpu_cores"] / 3600
    return dict(enc_rate=enc_rate, embed_tok=embed_tok, embed_h=embed_h, pairs=pairs, rerank_tok=rerank_tok,
                rerank_h=rerank_h, llm_pre_h=llm_pre_h, llm_dec_h=llm_dec_h, llm_h=llm_h, total_h=total,
                nights_at_6h=total / 6, wk_gpu_h=wk_embed + wk_rerank + wk_llm, wk_embed=wk_embed,
                wk_rerank=wk_rerank, wk_llm=wk_llm, scanned=scanned, ocr_cpu_h=ocr_cpu_h)


# ------------------------------------------------------------------ Part F
def energy_cost(a: dict = A, price_kwh: float | None = None) -> dict:
    """Annual power cost for GPU workstation + dedicated split AC."""
    electricity_price = a["electricity_price"] if price_kwh is None else price_kwh
    load_kw, idle_kw, ac_kw = a["load_kw"], a["idle_kw"], a["ac_kw"]
    load_h = {"normal": a["normal_load_h"], "season": a["season_load_h"]}
    per_day = {
        key: hours * load_kw + (a["hours_per_day"] - hours) * idle_kw + ac_kw * a["hours_per_day"]
        for key, hours in load_h.items()
    }
    annual_kwh = a["normal_days"] * per_day["normal"] + a["season_days"] * per_day["season"]
    return dict(per_day_kwh=per_day, annual_kwh=annual_kwh, annual_inr=annual_kwh * electricity_price)


def annual_chats(a: dict) -> float:
    return (a["chats_normal"] * a["normal_days"] + a["chats_season"] * (a["season_days"] - 1) + a["chats_result"]) * a["traffic_mult"]


def tco(
    a: dict,
    price_mult: float = 1.0,
    my_ctc: float = 1_000_000,
    electricity_price: float | None = None,
    junior_salary: float | None = None,
    second_gpu_price: float | None = None,
) -> dict:
    """Three-year TCO with explicit expected-CTC and cost-sensitivity inputs."""
    a = dict(a)
    if electricity_price is not None:
        a["electricity_price"] = electricity_price
    if junior_salary is not None:
        a["junior_salary"] = junior_salary
    if second_gpu_price is not None:
        a["second_gpu_price"] = second_gpu_price
    h = HirrxParams()
    en = energy_cost(a)
    chats_yr = annual_chats(a)
    resumes_yr = a["weeks_per_year"] * a["weekly_new_resumes"]
    people_me = a["candidate_cost_months"] * my_ctc / 12
    people_jr = a["junior_cost_months"] * a["junior_salary"]
    ws, ups, ups_upkeep, gpu2 = a["workstation_price"], a["ups_price"], a["ups_upkeep_monthly"] * 36, a["second_gpu_price"]
    repl_reserve = 0.15 * ws
    repl_reserve2 = 0.15 * gpu2
    p_in, p_out = a["cloud_input_price"] * price_mult, a["cloud_output_price"] * price_mult
    per_chat_in = a["turns"] * a["prompt_tok"]
    per_chat_out = a["turns"] * a["out_tok"]
    cloud_per_chat = (per_chat_in * p_in + per_chat_out * p_out) / 1e6
    diet = (a["sys_tok"] + 2.5 * a["hist_tok_per_turn"] + a["retrieved_tok_diet"]) / a["prompt_tok"]
    cloud_per_chat_lever = (per_chat_in * diet * p_in + per_chat_out * p_out) / 1e6 * (1 - a["cloud_cache_hit"]) * (1 - a["lookup_share"])
    hirrx_per_resume_cloud = a["shortlisted_job_calls"] * ((a["resume_tokens"] + a["jd_tokens"]) * p_in + a["explanation_tokens"] * p_out) / 1e6
    backlog_cloud = a["resume_backlog"] * hirrx_per_resume_cloud
    cloud_api_3y = 3 * chats_yr * cloud_per_chat + 3 * resumes_yr * hirrx_per_resume_cloud + backlog_cloud
    cloud_api_3y_lever = 3 * chats_yr * cloud_per_chat_lever + 3 * resumes_yr * hirrx_per_resume_cloud + backlog_cloud
    onprem_hw = ws + ups + ups_upkeep + 3 * en["annual_inr"] + repl_reserve
    onprem_1 = onprem_hw + people_me + people_jr
    onprem_hw_2 = onprem_hw + gpu2 + repl_reserve2 + 3 * a["second_gpu_extra_kw"] * a["second_gpu_hours_per_day"] * a["days_per_year"] * a["electricity_price"]
    onprem_2 = onprem_hw_2 + people_me + people_jr
    cloud_people = a["cloud_staff_share"] * (people_me + people_jr)
    cloud_total = cloud_api_3y + cloud_people
    cloud_total_lever = cloud_api_3y_lever + cloud_people
    resume_units_3y = 3 * resumes_yr + a["resume_backlog"]
    resume_api_3y = 3 * resumes_yr * hirrx_per_resume_cloud + backlog_cloud
    batch = b3(a)
    hirrx_hours_3y = batch["total_h"] + 3 * a["weeks_per_year"] * batch["wk_gpu_h"]
    chat_share = a["chat_share"]
    cost_per_1k_chats_onprem = chat_share * onprem_1 / (3 * chats_yr) * 1000
    cost_per_1k_chats_onprem_2gpu = chat_share * onprem_2 / (3 * chats_yr) * 1000
    cloud_allin_per_1k_chats = {
        "raw": chat_share * cloud_total / (3 * chats_yr) * 1000,
        "with_levers": chat_share * cloud_total_lever / (3 * chats_yr) * 1000,
    }
    cost_per_resume_fully_allocated = {
        "onprem_1_gpu": (1 - chat_share) * onprem_1 / resume_units_3y,
        "onprem_2_gpu": (1 - chat_share) * onprem_2 / resume_units_3y,
        "cloud_raw": (resume_api_3y + (1 - chat_share) * cloud_people) / resume_units_3y,
        "cloud_with_levers": (resume_api_3y + (1 - chat_share) * cloud_people) / resume_units_3y,
    }
    direct_onprem = a["electricity_price"] * a["load_kw"] * hirrx_hours_3y / resume_units_3y
    cost_per_resume_direct_marginal = {
        "onprem_1_gpu": direct_onprem,
        "onprem_2_gpu": direct_onprem,
        "cloud_raw": hirrx_per_resume_cloud,
        "cloud_with_levers": hirrx_per_resume_cloud,
    }
    onprem_hw_per_1k = chat_share * (onprem_hw - ws) / (3 * chats_yr) * 1000
    monthly_hw = (ws + ups + repl_reserve) / 36 + ups_upkeep / 36 + en["annual_inr"] / 12
    monthly_hw_excl_sunk = ups / 36 + ups_upkeep / 36 + en["annual_inr"] / 12
    return dict(
        energy=en, chats_yr=chats_yr, cloud_per_chat=cloud_per_chat, cloud_per_chat_lever=cloud_per_chat_lever,
        hirrx_per_resume_cloud=hirrx_per_resume_cloud, backlog_cloud=backlog_cloud, onprem_hw=onprem_hw,
        onprem_1=onprem_1, onprem_hw_2=onprem_hw_2, onprem_2=onprem_2, people_me=people_me,
        people_jr=people_jr, cloud_api_3y=cloud_api_3y, cloud_api_3y_lever=cloud_api_3y_lever,
        cloud_total=cloud_total, cloud_total_lever=cloud_total_lever,
        cost_per_1k_chats_onprem=cost_per_1k_chats_onprem,
        cost_per_1k_chats_onprem_2gpu=cost_per_1k_chats_onprem_2gpu,
        cloud_allin_per_1k_chats=cloud_allin_per_1k_chats,
        cost_per_resume_onprem=cost_per_resume_fully_allocated["onprem_1_gpu"],
        cost_per_resume_fully_allocated=cost_per_resume_fully_allocated,
        cost_per_resume_direct_marginal=cost_per_resume_direct_marginal,
        resume_units_3y=resume_units_3y, resume_api_3y=resume_api_3y, hirrx_hours_3y=hirrx_hours_3y,
        onprem_hw_per_1k=onprem_hw_per_1k, breakeven_levers=monthly_hw / cloud_per_chat_lever,
        cloud_per_1k_chats=cloud_per_chat * 1000, cloud_per_resume=hirrx_per_resume_cloud,
        breakeven_chats_month=monthly_hw / cloud_per_chat, breakeven_excl_sunk=monthly_hw_excl_sunk / cloud_per_chat,
        onprem_1_excl_sunk=onprem_1 - ws, repl_reserve=repl_reserve, monthly_hw=monthly_hw,
        result_day_cloud_inr=a["chats_result"] * a["traffic_mult"] * cloud_per_chat,
    )


def spare_hours(a: dict) -> dict:
    hirrx_per_night_h = b3(a)["wk_gpu_h"] / a["days_per_week"]
    usable_window = a["batch_window_h"] - a["handover_tail_h"]
    spare_off = (usable_window - hirrx_per_night_h) * a["normal_days"]
    price, occ = a["rent_price"], a["rent_occupancy"]
    return dict(start=a["batch_window_start"], end=a["batch_window_end"],
                batch_window_h=a["batch_window_h"], handover_tail_h=a["handover_tail_h"],
                usable_window_h=usable_window, batch_h_per_night=hirrx_per_night_h,
                spare_h=spare_off, price=price, occupancy=occ, revenue=spare_off * occ * price)


# ------------------------------------------------------------------- report
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vram", type=float, default=None, help="GPU VRAM in GB (default 48)")
    ap.add_argument("--traffic", type=float, default=1.0, help="traffic multiplier on all scenarios")
    ap.add_argument("--price", type=float, default=1.0, help="multiplier on cloud token prices")
    ap.add_argument("--cache", type=float, default=None, help="override answer-cache hit rate for all scenarios")
    ap.add_argument("--lookup", type=float, default=None, help="override lookup share (0..1)")
    ap.add_argument("--tflops", type=float, default=None, help="sustained prefill compute assumption")
    ap.add_argument("--ctc", type=float, default=1_000_000, help="Expected annual CTC for staffing cost, in INR")
    ap.add_argument("--elec", type=float, default=None, help="electricity price in INR/kWh")
    ap.add_argument("--junior", type=float, default=None, help="junior salary in INR/month")
    ap.add_argument("--gpu2-price", type=float, default=None, help="second GPU purchase price in INR")
    args = ap.parse_args()
    a = apply_overrides(A, args.vram, args.traffic, args.cache, args.lookup, args.tflops,
                        args.elec, args.junior, args.gpu2_price)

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
    print("fully allocated cost / resume:", {k: round(v, 6) for k,v in t["cost_per_resume_fully_allocated"].items()})
    print("direct marginal cost / resume:", {k: round(v, 6) for k,v in t["cost_per_resume_direct_marginal"].items()})
    print("cloud all-in INR / 1,000 chats (90% allocated):", {k: round(v, 2) for k,v in t["cloud_allin_per_1k_chats"].items()})
    print("energy per day kWh:", {k: round(v, 1) for k, v in t["energy"]["per_day_kwh"].items()},
          "annual INR:", round(t["energy"]["annual_inr"]))
    print("\n=== F2 spare GPU hours ===")
    print(f"batch window {spare_hours(a)['start']}-{spare_hours(a)['end']}; "
          f"{spare_hours(a)['batch_window_h']:.1f} h less {spare_hours(a)['handover_tail_h']:.1f} h handover")
    for k, v in spare_hours(a).items():
        if isinstance(v,(int,float)):
            print(f"{k:>24}: {v:,.1f}")
    print("\n=== Sensitivity: one input changed at a time ===")
    base_tco = tco(a, args.price, args.ctc)
    targets = sensitivity_targets(a, args.price)
    base_season = next(x for x in cards_needed(a) if x["model"] == "M" and x["lever"] and x["scenario"] == "season")
    base_result = next(x for x in cards_needed(a) if x["model"] == "M" and x["lever"] and x["scenario"] == "result")
    sensitivity = []
    def changed(**changes: float) -> dict:
        out = dict(a)
        out.update(changes)
        return out
    def card_case(name: str, alt: dict, field: str = "season") -> None:
        before = base_season if field == "season" else base_result
        after = next(x for x in cards_needed(alt) if x["model"] == "M" and x["lever"] and x["scenario"] == field)
        sensitivity.append({"name": name, "kind": "capacity", "scenario": field,
                            "before": before["cards_at_target"], "after": after["cards_at_target"],
                            "alternative": alt})
        print(f"{name}: Model M {field} cards @70% {before['cards_at_target']:.2f} -> {after['cards_at_target']:.2f}")
    def tco_case(name: str, **kwargs: float) -> None:
        after = tco(a, args.price, args.ctc, **kwargs)
        sensitivity.append({"name": name, "kind": "tco", "before_1gpu": base_tco["onprem_1"],
                            "after_1gpu": after["onprem_1"], "before_2gpu": base_tco["onprem_2"],
                            "after_2gpu": after["onprem_2"], "alternative": kwargs})
        print(f"{name}: on-prem 1 GPU TCO {base_tco['onprem_1']/100000:.2f}L -> {after['onprem_1']/100000:.2f}L; "
              f"2 GPU {base_tco['onprem_2']/100000:.2f}L -> {after['onprem_2']/100000:.2f}L")
    vram_result = vram_sequence_sensitivity(a, 96)
    sensitivity.append({"name": f"VRAM {a['vram_gb']:.0f}->96 GB L 8-bit sequences",
                        "kind": "sequences", **vram_result})
    print(f"VRAM {a['vram_gb']:.0f}->96 GB: L 8-bit concurrent sequences "
          f"{vram_result['before']} -> {vram_result['after']}")
    card_case(f"Traffic {a['traffic_mult']:.2f}->{targets['traffic']:.2f}x",
              changed(traffic_mult=targets["traffic"]), "result")
    card_case(f"Prefill {a['eff_tflops']:.0f}->60 TFLOP/s", changed(eff_tflops=60.0))
    card_case(f"Season cache {a['cache_hit']['season']:.2f}->0.50", changed(cache_hit={k: (0.50 if k == "season" else v) for k,v in a["cache_hit"].items()}))
    card_case(f"Lookup {a['lookup_share']:.2f}->0.60", changed(lookup_share=0.60))
    price_after = tco(a, targets["price"], args.ctc)
    sensitivity.append({"name": f"cloud price multiplier {args.price:.2f}->{targets['price']:.2f}", "kind": "tco",
                        "before_cloud": base_tco["cloud_total"], "after_cloud": price_after["cloud_total"]})
    print(f"Cloud price {args.price:.2f}->{targets['price']:.2f}x: raw cloud TCO {base_tco['cloud_total']/100000:.2f}L -> {price_after['cloud_total']/100000:.2f}L")
    tco_case(f"Electricity {a['electricity_price']:.2f}->{targets['electricity_price']:.2f} INR/kWh",
             electricity_price=targets["electricity_price"])
    tco_case(f"Junior salary {a['junior_salary']:.0f}->{targets['junior_salary']:.0f} INR/month",
             junior_salary=targets["junior_salary"])
    tco_case(f"Second GPU {a['second_gpu_price']:.0f}->{targets['second_gpu_price']:.0f} INR",
             second_gpu_price=targets["second_gpu_price"])

    def finite(value):
        if isinstance(value, dict):
            return {str(k):finite(v) for k,v in value.items()}
        if isinstance(value, list):
            return [finite(v) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    build = Path(__file__).resolve().parents[1] / "build"
    build.mkdir(exist_ok=True)
    payload = {"assumptions":a,"kv":b1(a),"worst_hour":worst_hour(a),"serving":cards_needed(a),
               "hirrx":b3(a),"tco":tco(a,args.price,args.ctc),"spare":spare_hours(a),
               "sensitivity":sensitivity}
    (build/"capacity.json").write_text(json.dumps(finite(payload),indent=2,sort_keys=True)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
