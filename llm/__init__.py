"""SAGION, SAGION+, and Sagitta-LMO distributed LLM training and optimization package."""

from __future__ import annotations

__all__ = [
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
]

try:
    from llm.optimizers import (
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
except ModuleNotFoundError as _exc:  # Allow CPU PyTorch-only eval scripts (.venv_eval) without JAX
    if _exc.name not in ("jax", "jaxlib"):
        raise
