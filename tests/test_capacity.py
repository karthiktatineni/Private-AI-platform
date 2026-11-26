from __future__ import annotations

import pytest

from calc.capacity import A, b1, b3, sensitivity_targets, spare_hours, tco, vram_sequence_sensitivity


def test_spare_hours_use_stated_overnight_window_and_handover() -> None:
    expected=(A["batch_window_h"]-A["handover_tail_h"]-b3(A)["wk_gpu_h"]/7)*A["normal_days"]
    assert spare_hours(A)["spare_h"]==pytest.approx(expected)


def test_electricity_junior_and_second_gpu_scenarios_change_only_expected_tco() -> None:
    base=tco(A)
    assert tco(A,electricity_price=12)["onprem_1"]>base["onprem_1"]
    assert tco(A,junior_salary=65_000)["onprem_1"]-base["onprem_1"]==pytest.approx(33*10_000)
    assert tco(A,second_gpu_price=1_000_000)["onprem_1"]==base["onprem_1"]
    assert tco(A,second_gpu_price=1_000_000)["onprem_2"]>base["onprem_2"]


def test_resume_cost_bases_are_defined_for_all_four_options() -> None:
    result=tco(A)
    allocated=result["cost_per_resume_fully_allocated"]
    marginal=result["cost_per_resume_direct_marginal"]
    assert set(allocated)=={"onprem_1_gpu","onprem_2_gpu","cloud_raw","cloud_with_levers"}
    assert set(marginal)==set(allocated)
    assert result["resume_units_3y"]==A["resume_backlog"]+3*A["weeks_per_year"]*A["weekly_new_resumes"]
    assert marginal["onprem_1_gpu"]==marginal["onprem_2_gpu"]
    assert marginal["cloud_raw"]==marginal["cloud_with_levers"]

def test_chat_cost_per_thousand_is_reported_for_both_on_prem_options() -> None:
    result=tco(A)
    expected=A["chat_share"]*result["onprem_2"]/(3*result["chats_yr"])*1000
    assert result["cost_per_1k_chats_onprem_2gpu"]==pytest.approx(expected)


def test_vram_sensitivity_reports_concurrent_sequence_capacity() -> None:
    result=vram_sequence_sensitivity(A,96)
    baseline=next(x for x in b1(A) if x["model"]=="L" and x["kv"]=="8-bit KV")
    assert result["before"]==baseline["n_seq"]==52
    assert result["after"]==146


def test_sensitivity_alternatives_replan_from_active_cli_inputs() -> None:
    default=sensitivity_targets(A,1.0)
    assert default=={"traffic":2.0,"price":1.5,"electricity_price":12.0,"junior_salary":65000.0,"second_gpu_price":1100000.0}
    replanned={**A,"traffic_mult":2.0,"electricity_price":12.0,"junior_salary":65000.0,"second_gpu_price":1100000.0}
    alt=sensitivity_targets(replanned,1.5)
    assert alt["traffic"]==4.0
    assert alt["price"]==2.25
    assert alt["electricity_price"]>replanned["electricity_price"]
    assert alt["junior_salary"]>replanned["junior_salary"]
    assert alt["second_gpu_price"]>replanned["second_gpu_price"]
