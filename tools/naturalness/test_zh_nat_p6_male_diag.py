"""Unit tests for Stage P6 male-to-male cloning diagnostic patch helpers."""

from __future__ import annotations

from dataclasses import replace as dc_replace
from types import SimpleNamespace

import numpy as np

from exp_20_pybot_larynx.clone import adapter as _ad
from exp_20_pybot_larynx.clone import hq_refine as _hq
from exp_20_pybot_larynx.clone import xling_profile as _xp
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from tools.naturalness import zh_nat_p6_male_diag as md


def test_ceiling_override_patch_merges_and_restores() -> None:
    orig_val = float(_ad._ceiling_cfg("release")["coral_lsf_xfer"])
    with md._ceiling_override_patch({"coral_lsf_xfer": 0.65, "coral_res_weight": 0.60}):
        patched = _ad._ceiling_cfg("release")
        assert patched["coral_lsf_xfer"] == 0.65
        assert patched["coral_res_weight"] == 0.60
        base = _ad._ceiling_cfg("baseline")
        assert base["coral_lsf_xfer"] != 0.65 if "coral_lsf_xfer" in base else True
    assert float(_ad._ceiling_cfg("release")["coral_lsf_xfer"]) == orig_val


def test_stage1_clone_patch_bypass_keeps_outer_pool(monkeypatch) -> None:
    seen_pools: list[object] = []

    def fake_apply(ctrl, src, tgt, **kwargs):
        seen_pools.append(tgt.voiced_pool)
        out = ctrl.copy()
        return out, None, {"manifold_mode": "v5_lsf_medoid", "strength": kwargs.get("strength", 0.90)}

    monkeypatch.setattr(_xp, "apply_clone_to_control", fake_apply)
    pool_obj = {"pool_hash": "abc", "next_idx": np.arange(200)}

    # Mock dc_replace target as a simple dataclass to test shallow pool stripping cleanly
    from dataclasses import dataclass

    @dataclass
    class DummyProf:
        profile_id: str
        voiced_pool: dict | None
        hnr_median_db: float = 7.5
        bap6_voiced_median: tuple[float, ...] = (0.29, 0.87, 0.94, 0.98, 0.98, 0.98)

    src_dc = DummyProf("src", None)
    tgt_dc = DummyProf("tgt", pool_obj)
    ctrl = LarynxControl(
        f0_hz=np.full(10, 110.0),
        log_env=np.zeros((10, 513)),
        bap=np.full((10, 6), 0.1),
        voiced=np.ones(10, dtype=bool),
    )

    with md._stage1_clone_patch(bypass_coral_vit=True):
        _xp.apply_clone_to_control(ctrl, src_dc, tgt_dc, strength=0.90)
    assert seen_pools == [None]
    assert tgt_dc.voiced_pool is pool_obj

    _xp.apply_clone_to_control(ctrl, src_dc, tgt_dc, strength=0.90)
    assert seen_pools == [None, pool_obj]


def test_skip_refine_hq_patch_returns_ctrl_and_restores(monkeypatch) -> None:
    called: list[str] = []

    def fake_refine(ctrl, *args, **kwargs):
        called.append("real")
        return ctrl, {"skipped": False}

    monkeypatch.setattr(_hq, "refine_hq_control", fake_refine)
    ctrl = LarynxControl(
        f0_hz=np.full(8, 120.0),
        log_env=np.zeros((8, 513)),
        bap=np.full((8, 6), 0.1),
        voiced=np.ones(8, dtype=bool),
    )

    with md._skip_refine_hq_patch():
        out_c, meta = _hq.refine_hq_control(ctrl, None, None, None)
        assert out_c is ctrl
        assert meta == {"skipped": True}
    assert called == []

    _, meta2 = _hq.refine_hq_control(ctrl, None, None, None)
    assert called == ["real"]
    assert meta2 == {"skipped": False}
