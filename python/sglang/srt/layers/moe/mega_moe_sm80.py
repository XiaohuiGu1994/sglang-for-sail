# SPDX-License-Identifier: Apache-2.0
"""PPU SM80 INT8 MegaMoE forward path and expert-weight preparation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

if TYPE_CHECKING:
    from deep_gemm import SymmBuffer


SM80_INT8_MMA_TYPE = "int8xint8"


def require_sm80_int8_mega_moe_apis() -> None:
    try:
        import deep_gemm
    except ImportError as exc:
        raise ValueError(
            "--moe-a2a-backend megamoe on PPU SM80 requires the PPU DeepGEMM build"
        ) from exc

    required_apis = (
        "get_symm_buffer_for_mega_moe",
        "mega_moe_pre_dispatch",
        "int8_int8_mega_moe",
        "transform_weights_for_mega_moe",
    )
    missing = [name for name in required_apis if not hasattr(deep_gemm, name)]
    if missing:
        raise ValueError(
            "--moe-a2a-backend megamoe on PPU SM80 requires the INT8 DeepGEMM "
            "entry points; missing: " + ", ".join(missing)
        )


def run_sm80_mega_routed(
    experts,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    buf: SymmBuffer,
    num_tokens: int,
    *,
    hidden_size: int,
    activation: str,
    activation_clamp: Optional[float] = None,
    activation_alpha: Optional[float] = None,
) -> torch.Tensor:
    import deep_gemm

    deep_gemm.mega_moe_pre_dispatch(
        hidden_states.contiguous(),
        topk_ids.contiguous(),
        topk_weights.contiguous(),
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        num_tokens=num_tokens,
        group_size=0,
        mma_type=SM80_INT8_MMA_TYPE,
    )
    y = torch.empty(
        (num_tokens, hidden_size),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    deep_gemm.int8_int8_mega_moe(
        y,
        (experts.w13_weight, experts.w13_weight_scale),
        (experts.w2_weight, experts.w2_weight_scale),
        buf,
        activation=activation,
        activation_clamp=activation_clamp,
        fast_math=True,
        **(
            {"activation_alpha": activation_alpha}
            if activation_alpha is not None
            else {}
        ),
    )
    return y


def build_sm80_mega_moe_experts_weights(experts) -> None:
    if getattr(experts, "_mega_moe_weights_built", False):
        return

    from deep_gemm import transform_weights_for_mega_moe

    l1, l2 = transform_weights_for_mega_moe(
        (experts.w13_weight.data, experts.w13_weight_scale.data.squeeze(-1)),
        (experts.w2_weight.data, experts.w2_weight_scale.data.squeeze(-1)),
    )
    # Keep the packed weights and 2D kernel scales in registered parameters.
    # This in-place packing does not support online checkpoint reloads.
    experts.w13_weight.data = l1[0]
    experts.w13_weight_scale.data = l1[1]
    experts.w2_weight.data = l2[0]
    experts.w2_weight_scale.data = l2[1]
    experts._weight_export_error = (
        "PPU SM80 INT8 MegaMoE uses packed expert weights that cannot be exported."
    )
    experts._derived_weight_cache_error = (
        "Online weight updates are not supported with packed PPU SM80 INT8 "
        "MegaMoE expert weights."
    )
    experts._mega_moe_mma_type = SM80_INT8_MMA_TYPE
    experts._mega_moe_weights_built = True


def validate_sm80_int8_expert_tensor(
    name: str, tensor: torch.Tensor, weight_shape: tuple[int, int], *, is_scale: bool
) -> torch.Tensor:
    """Validate a checkpoint shard before the fused loader can cast or slice it."""
    if is_scale:
        channels = weight_shape[0]
        if tensor.is_floating_point():
            if tensor.shape == (channels,):
                return tensor.unsqueeze(-1)
            if tensor.shape == (channels, 1):
                return tensor
        expected = f"a floating-point channel scale of shape ({channels}, 1)"
    else:
        if tensor.dtype == torch.int8 and tensor.shape == weight_shape:
            return tensor
        expected = f"an INT8 weight of shape {weight_shape}"
    raise ValueError(
        f"PPU SM80 INT8 MegaMoE expected {name} to be {expected}, "
        f"got {tensor.dtype} with shape {tuple(tensor.shape)}."
    )


class SM80Int8ExpertShards:
    """Check all routed checkpoint shards before the EP loader packs local weights."""

    def __init__(self, params, hidden_size, intermediate_size, num_experts):
        self.params = params
        self.gate_shape = (intermediate_size, hidden_size)
        self.num_experts = num_experts
        self.seen = {
            name: set()
            for name in params
            if name.endswith(
                (
                    ".experts.w13_weight",
                    ".experts.w2_weight",
                    ".experts.w13_weight_scale",
                    ".experts.w2_weight_scale",
                )
            )
        }

    def validate(self, name, tensor, expert_id, shard_id):
        if name in self.seen:
            tensor = validate_sm80_int8_expert_tensor(
                name,
                tensor,
                self.gate_shape[::-1] if shard_id == "w2" else self.gate_shape,
                is_scale=name.endswith("_scale"),
            )
            self.seen[name].add((expert_id, shard_id))
        return tensor

    def finish(self):
        for name, shards in self.seen.items():
            expected = self.num_experts * (2 if ".experts.w13_" in name else 1)
            if len(shards) != expected:
                raise ValueError(
                    f"PPU SM80 INT8 MegaMoE checkpoint is missing expert shards "
                    f"for {name}: loaded {len(shards)} of {expected}."
                )
        for name in self.seen:
            if name.endswith(".experts.w13_weight"):
                self.params[name]._sm80_int8_checkpoint_validated = True
