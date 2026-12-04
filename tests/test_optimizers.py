"""Unit tests for the SAGION, SAGION+, Sagitta-LMO, and Muon optimizer APIs."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import llm
from analysis.fans_v1 import fans_jax as analysis_fans_jax, fans_v1_jax
from llm import (
    MuonPE5,
    NorMuonPE5,
    OptimizerConfig,
    SAGION,
    SAGIONPlus,
    SagittaLMO,
    aux_adamw_step,
    fans_jax,
    init_aux_state,
    init_matrix_group_state,
    init_sagion_state,
    matrix_shard_step,
    sagion_config,
    sagion_plus_config,
    sagion_update,
    sagitta_lmo_config,
)
from llm import optimizers as llm_opt
from llm.train import build_optimizer_config, parse_args


def test_public_exports_and_aliases() -> None:
    for name in (
        "OptimizerConfig",
        "SAGION",
        "SAGIONPlus",
        "SagittaLMO",
        "MuonPE5",
        "NorMuonPE5",
        "sagion_config",
        "sagion_plus_config",
        "sagitta_lmo_config",
        "init_sagion_state",
        "sagion_update",
        "init_matrix_group_state",
        "matrix_shard_step",
        "fans_jax",
        "aux_adamw_step",
        "init_aux_state",
    ):
        assert hasattr(llm, name), f"llm missing {name}"
        assert hasattr(llm_opt, name), f"llm.optimizers missing {name}"
        assert getattr(llm, name) is getattr(llm_opt, name)

    assert SAGION is sagion_config
    assert SAGIONPlus is sagion_plus_config
    assert SagittaLMO is sagitta_lmo_config
    assert analysis_fans_jax is fans_v1_jax


def test_preset_configs() -> None:
    cfg_sagion = SAGION()
    assert cfg_sagion.opt_type == "sagion"
    assert cfg_sagion.spec_mode == "bandpass"
    assert cfg_sagion.layer_mode == "uniform"
    assert cfg_sagion.post_norm_mode == "none"
    assert cfg_sagion.K == 6
    assert cfg_sagion.c_min == pytest.approx(0.90)
    assert cfg_sagion.c_max == pytest.approx(0.90)
    assert cfg_sagion.c_schedule_mode == "fixed"
    assert cfg_sagion.tilt_power == pytest.approx(0.25)

    cfg_plus = SAGIONPlus()
    assert cfg_plus.opt_type == "sagion"
    assert cfg_plus.spec_mode == "bandpass"
    assert cfg_plus.layer_mode == "role_selective"
    assert cfg_plus.post_norm_mode == "none"
    assert cfg_plus.post_norm_beta2 == pytest.approx(0.95)
    assert cfg_plus.post_norm_pow == pytest.approx(0.50)
    assert cfg_plus.K == 6
    assert cfg_plus.c_min == pytest.approx(0.88)
    assert cfg_plus.c_max == pytest.approx(0.96)
    assert cfg_plus.c_schedule_mode == "fixed"
    assert cfg_plus.tilt_power == pytest.approx(0.25)

    cfg_slmo = SagittaLMO()
    assert cfg_slmo.opt_type == "sagion"
    assert cfg_slmo.spec_mode == "sagitta_lmo"
    assert cfg_slmo.layer_mode == "uniform"
    assert cfg_slmo.post_norm_mode == "none"
    assert cfg_slmo.K == 6
    assert cfg_slmo.c_min == pytest.approx(0.85)
    assert cfg_slmo.c_max == pytest.approx(0.85)

    cfg_muon = MuonPE5()
    assert cfg_muon.opt_type == "muon"
    assert cfg_muon.muon_poly == "polar_express_5"
    assert cfg_muon.post_norm_mode == "none"

    cfg_normuon = NorMuonPE5()
    assert cfg_normuon.opt_type == "muon"
    assert cfg_normuon.muon_poly == "polar_express_5"
    assert cfg_normuon.post_norm_mode == "normuon_row"
    assert cfg_normuon.post_norm_beta2 == pytest.approx(0.95)


@pytest.mark.parametrize("preset_fn", [SAGION, SAGIONPlus, SagittaLMO, MuonPE5, NorMuonPE5])
@pytest.mark.parametrize("shape", [(32, 32), (64, 32), (32, 64)])
def test_single_matrix_sagion_update_shapes_and_jit(preset_fn, shape: tuple[int, int]) -> None:
    cfg = preset_fn(lr=0.02, wd=0.05)
    rng = np.random.default_rng(7)
    W = jnp.asarray(rng.normal(0.0, 0.02, size=shape).astype(np.float32))
    G = jnp.asarray(rng.normal(0.0, 0.1, size=shape).astype(np.float32))

    state = init_sagion_state(shape, cfg)
    assert state["m"].shape == shape
    assert int(state["step"]) == 0

    role_id = 4 if shape[0] != shape[1] else 0
    step_fn = jax.jit(lambda w, g, st: sagion_update(w, g, st, lr=0.02, cfg=cfg, role_id=role_id))

    W_cur = W
    st_cur = state
    for step_idx in range(3):
        W_cur, st_cur, diag = step_fn(W_cur, G * (step_idx + 1.0), st_cur)
        assert W_cur.shape == shape
        assert int(st_cur["step"]) == step_idx + 1
        assert jnp.all(jnp.isfinite(W_cur))
        assert jnp.isfinite(diag["upd_rms"])
        assert jnp.isfinite(diag["polar_frac"])

    assert not np.allclose(np.asarray(W_cur), np.asarray(W))
    if preset_fn is SAGIONPlus and role_id == 4:
        assert "v_row" in st_cur
        assert st_cur["v_row"].shape == (shape[0],)
        assert float(jnp.sum(st_cur["v_row"])) > 0.0


def test_sagion_plus_role_specialization() -> None:
    cfg_plus = SAGIONPlus(lr=0.02, wd=0.0)
    cfg_plus_no_nm = SAGIONPlus(lr=0.02, wd=0.0, post_norm_mode="off")
    rng = np.random.default_rng(123)
    W = jnp.asarray(rng.normal(0.0, 0.02, size=(64, 32)).astype(np.float32))
    G = jnp.asarray(rng.normal(0.0, 0.1, size=(64, 32)).astype(np.float32))
    # Inject strong row anisotropy so MLP NorMuon changes the update cleanly
    G = G.at[0, :].multiply(5.0)

    c_by_role = {}
    for role in (0, 2, 3, 4):
        st = init_sagion_state(W.shape, cfg_plus)
        _, _, diag = sagion_update(W, G, st, lr=0.02, cfg=cfg_plus, role_id=role)
        c_by_role[role] = float(diag["c_t"])

    assert c_by_role[0] == pytest.approx(0.88, abs=1e-5)
    assert c_by_role[2] == pytest.approx(0.92, abs=1e-5)
    assert c_by_role[3] == pytest.approx(0.92, abs=1e-5)
    assert c_by_role[4] == pytest.approx(0.96, abs=1e-5)

    st_nm = init_sagion_state(W.shape, cfg_plus)
    st_off = init_sagion_state(W.shape, cfg_plus_no_nm)
    W_nm, _, _ = sagion_update(W, G, st_nm, lr=0.02, cfg=cfg_plus, role_id=4)
    W_off, _, _ = sagion_update(W, G, st_off, lr=0.02, cfg=cfg_plus_no_nm, role_id=4)
    assert not np.allclose(np.asarray(W_nm), np.asarray(W_off))

    # On attention roles (0..3), SAGIONPlus does not apply NorMuon
    W_qk_nm, _, _ = sagion_update(W, G, init_sagion_state(W.shape, cfg_plus), lr=0.02, cfg=cfg_plus, role_id=0)
    W_qk_off, _, _ = sagion_update(W, G, init_sagion_state(W.shape, cfg_plus_no_nm), lr=0.02, cfg=cfg_plus_no_nm, role_id=0)
    np.testing.assert_allclose(np.asarray(W_qk_nm), np.asarray(W_qk_off), atol=1e-7)


@pytest.mark.parametrize("preset_fn", [SAGION, SAGIONPlus, SagittaLMO, MuonPE5, NorMuonPE5])
def test_zero_gradient_edge_case(preset_fn) -> None:
    rng = np.random.default_rng(99)
    W = jnp.asarray(rng.normal(0.0, 0.05, size=(64, 32)).astype(np.float32))
    G_zero = jnp.zeros_like(W)

    # Zero weight decay + zero gradient -> exact no-op and zero NaNs
    cfg_no_wd = preset_fn(lr=0.02, wd=0.0)
    st0 = init_sagion_state(W.shape, cfg_no_wd)
    W_next, st1, diag = sagion_update(W, G_zero, st0, lr=0.02, cfg=cfg_no_wd, role_id=4)
    np.testing.assert_allclose(np.asarray(W_next), np.asarray(W), atol=1e-7)
    for arr in jax.tree_util.tree_leaves((st1, diag)):
        assert jnp.all(jnp.isfinite(arr))

    # Nonzero weight decay + zero gradient -> pure decoupled decay and zero NaNs
    cfg_wd = preset_fn(lr=0.02, wd=0.05)
    st_wd0 = init_sagion_state(W.shape, cfg_wd)
    W_wd, st_wd1, diag_wd = sagion_update(W, G_zero, st_wd0, lr=0.02, cfg=cfg_wd, role_id=4)
    expected = (1.0 - 0.02 * 0.05) * np.asarray(W)
    np.testing.assert_allclose(np.asarray(W_wd), expected, rtol=1e-6, atol=1e-7)
    for arr in jax.tree_util.tree_leaves((st_wd1, diag_wd)):
        assert jnp.all(jnp.isfinite(arr))


@pytest.mark.parametrize("preset_fn", [SAGION, SAGIONPlus, SagittaLMO, MuonPE5, NorMuonPE5])
def test_matrix_shard_step_with_padding_slot(preset_fn) -> None:
    cfg = preset_fn(lr=0.015, wd=0.05)
    rng = np.random.default_rng(21)

    # Tall MLP-like shard of 4 slots: 3 active roles [4, 5, 6] + 1 padding slot (scale=0.0, role=-1)
    n_mats, m_rows, n_cols = 4, 64, 32
    W_sh = jnp.asarray(rng.normal(0.0, 0.02, size=(n_mats, m_rows, n_cols)).astype(np.float32))
    G_sh = jnp.asarray(rng.normal(0.0, 0.1, size=(n_mats, m_rows, n_cols)).astype(np.float32))
    scales = jnp.array([np.sqrt(2.0), np.sqrt(2.0), np.sqrt(0.5), 0.0], dtype=jnp.float32)
    roles = jnp.array([4, 5, 6, -1], dtype=jnp.int32)

    st_sh = init_matrix_group_state(n_mats, n_cols, m_rows, cfg)
    W_n, next_st, diag = matrix_shard_step(
        W_sh,
        G_sh,
        st_sh,
        scales,
        jnp.asarray(0.015, dtype=jnp.float32),
        jnp.asarray(0, dtype=jnp.int32),
        cfg,
        role_shard=roles,
    )

    assert W_n.shape == W_sh.shape
    assert jnp.all(jnp.isfinite(W_n))
    for i in range(3):
        assert not np.allclose(np.asarray(W_n[i]), np.asarray(W_sh[i]))
    # Padding slot must stay completely unchanged
    np.testing.assert_array_equal(np.asarray(W_n[3]), np.asarray(W_sh[3]))
    np.testing.assert_array_equal(np.asarray(next_st["m"][3]), np.asarray(st_sh["m"][3]))
    assert float(diag["active"][3]) == 0.0


def test_option_aliases() -> None:
    rng = np.random.default_rng(11)
    W_sh = jnp.asarray(rng.normal(0.0, 0.02, size=(4, 64, 32)).astype(np.float32))
    G_sh = jnp.asarray(rng.normal(0.0, 0.1, size=(4, 64, 32)).astype(np.float32))
    scales = jnp.array([1.0, 1.0, 1.0, 1.0], dtype=jnp.float32)
    roles = jnp.array([0, 2, 3, 4], dtype=jnp.int32)

    # step1_selective == role_selective
    cfg_canon = OptimizerConfig(
        opt_type="sagion",
        K=6,
        c_min=0.88,
        c_max=0.96,
        c_schedule_mode="fixed",
        spec_mode="bandpass",
        layer_mode="role_selective",
    )
    cfg_legacy = OptimizerConfig(
        opt_type="sagion",
        K=6,
        c_min=0.88,
        c_max=0.96,
        c_schedule_mode="fixed",
        spec_mode="bandpass",
        layer_mode="step1_selective",
    )
    st_c = init_matrix_group_state(4, 32, 64, cfg_canon)
    st_l = init_matrix_group_state(4, 32, 64, cfg_legacy)
    W_c, nst_c, diag_c = matrix_shard_step(W_sh, G_sh, st_c, scales, jnp.asarray(0.015), jnp.asarray(0), cfg_canon, roles)
    W_l, nst_l, diag_l = matrix_shard_step(W_sh, G_sh, st_l, scales, jnp.asarray(0.015), jnp.asarray(0), cfg_legacy, roles)
    np.testing.assert_allclose(np.asarray(W_c), np.asarray(W_l), atol=1e-7)
    for k in nst_c:
        np.testing.assert_allclose(np.asarray(nst_c[k]), np.asarray(nst_l[k]), atol=1e-7)
    for k in diag_c:
        np.testing.assert_allclose(np.asarray(diag_c[k]), np.asarray(diag_l[k]), atol=1e-7)

    # spec_mode="default" == spec_mode="sagitta_lmo"
    cfg_slmo = OptimizerConfig(opt_type="sagion", K=6, c_min=0.85, c_max=0.85, c_schedule_mode="fixed", spec_mode="sagitta_lmo")
    cfg_def = OptimizerConfig(opt_type="sagion", K=6, c_min=0.85, c_max=0.85, c_schedule_mode="fixed", spec_mode="default")
    W_s1, _, _ = sagion_update(W_sh[0], G_sh[0], init_sagion_state((64, 32), cfg_slmo), 0.015, cfg_slmo)
    W_s2, _, _ = sagion_update(W_sh[0], G_sh[0], init_sagion_state((64, 32), cfg_def), 0.015, cfg_def)
    np.testing.assert_allclose(np.asarray(W_s1), np.asarray(W_s2), atol=1e-7)

    # spec_mode="tilt_pow" == spec_mode="tilt_only"
    cfg_to = OptimizerConfig(opt_type="muon", spec_mode="tilt_only", tilt_power=0.25)
    cfg_tp = OptimizerConfig(opt_type="muon", spec_mode="tilt_pow", tilt_power=0.25)
    W_t1, _, _ = sagion_update(W_sh[0], G_sh[0], init_sagion_state((64, 32), cfg_to), 0.015, cfg_to)
    W_t2, _, _ = sagion_update(W_sh[0], G_sh[0], init_sagion_state((64, 32), cfg_tp), 0.015, cfg_tp)
    np.testing.assert_allclose(np.asarray(W_t1), np.asarray(W_t2), atol=1e-7)

    # opt_type="normuon" matches NorMuonPE5
    cfg_nm_alias = OptimizerConfig(opt_type="normuon", lr=0.015, wd=0.05)
    cfg_nm_preset = NorMuonPE5(lr=0.015, wd=0.05)
    W_na, _, _ = sagion_update(W_sh[0], G_sh[0], init_sagion_state((64, 32), cfg_nm_alias), 0.015, cfg_nm_alias)
    W_np, _, _ = sagion_update(W_sh[0], G_sh[0], init_sagion_state((64, 32), cfg_nm_preset), 0.015, cfg_nm_preset)
    np.testing.assert_allclose(np.asarray(W_na), np.asarray(W_np), atol=1e-7)


def test_train_parse_args_and_presets() -> None:
    # --optimizer sagion
    args_sag = parse_args(["--run-name", "t_sag", "--optimizer", "sagion"])
    assert args_sag.opt_type == "sagion"
    assert args_sag.spec_mode == "bandpass"
    assert args_sag.layer_mode == "uniform"
    assert args_sag.K == 6
    assert args_sag.c_min == pytest.approx(0.90)
    assert args_sag.c_max == pytest.approx(0.90)
    assert args_sag.c_schedule == "fixed"
    assert args_sag.wd == pytest.approx(0.05)
    assert build_optimizer_config(args_sag) == SAGION(total_steps=3840, warmup_steps=192)

    # --optimizer sagion+
    args_plus = parse_args(["--run-name", "t_plus", "--optimizer", "sagion+"])
    assert args_plus.opt_type == "sagion"
    assert args_plus.spec_mode == "bandpass"
    assert args_plus.layer_mode == "role_selective"
    assert args_plus.c_min == pytest.approx(0.88)
    assert args_plus.c_max == pytest.approx(0.96)
    assert build_optimizer_config(args_plus) == SAGIONPlus(total_steps=3840, warmup_steps=192)

    # --optimizer sagitta-lmo
    args_slmo = parse_args(["--run-name", "t_slmo", "--optimizer", "sagitta-lmo"])
    assert args_slmo.spec_mode == "sagitta_lmo"
    assert args_slmo.c_min == pytest.approx(0.85)
    assert build_optimizer_config(args_slmo) == SagittaLMO(total_steps=3840, warmup_steps=192)

    # --optimizer muon and --optimizer normuon
    args_muon = parse_args(["--run-name", "t_muon", "--optimizer", "muon"])
    assert build_optimizer_config(args_muon) == MuonPE5(total_steps=3840, warmup_steps=192)
    args_nm = parse_args(["--run-name", "t_nm", "--optimizer", "normuon"])
    assert build_optimizer_config(args_nm) == NorMuonPE5(total_steps=3840, warmup_steps=192)

    # Explicit overrides on --optimizer
    args_ov = parse_args(["--run-name", "t_ov", "--optimizer", "sagion", "--K", "4", "--lr", "0.012", "--wd", "0.03"])
    assert args_ov.K == 4
    assert args_ov.lr == pytest.approx(0.012)
    assert args_ov.wd == pytest.approx(0.03)
    assert args_ov.spec_mode == "bandpass"

    # Flag combinations with explicit --opt-type and --layer-mode
    args_leg = parse_args([
        "--run-name", "t_leg",
        "--opt-type", "sagion",
        "--spec-mode", "default",
        "--layer-mode", "step1_selective",
    ])
    assert args_leg.optimizer is None
    assert args_leg.K == 4
    assert args_leg.wd == pytest.approx(0.02)
    assert args_leg.c_schedule == "coherence"
    assert args_leg.spec_mode == "default"
    assert args_leg.layer_mode == "step1_selective"

    # Extended --opt-type aliases
    args_ot_plus = parse_args(["--run-name", "t_otp", "--opt-type", "sagion+"])
    assert build_optimizer_config(args_ot_plus) == SAGIONPlus(total_steps=3840, warmup_steps=192)
    args_ot_slmo = parse_args(["--run-name", "t_ots", "--opt-type", "sagitta_lmo"])
    assert build_optimizer_config(args_ot_slmo) == SagittaLMO(total_steps=3840, warmup_steps=192)
    args_ot_nm = parse_args(["--run-name", "t_otn", "--opt-type", "normuon"])
    assert build_optimizer_config(args_ot_nm) == NorMuonPE5(total_steps=3840, warmup_steps=192)

    # Missing both --optimizer and --opt-type fails cleanly
    with pytest.raises(SystemExit):
        parse_args(["--run-name", "t_fail"])
