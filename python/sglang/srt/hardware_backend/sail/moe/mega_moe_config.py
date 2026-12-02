"""SAIL MegaMoE 模型解析后的精度、graph 及容量校验。"""

from sglang.srt.hardware_backend.sail.quantization.fp8_mega_moe import (
    CHANNELWISE_FP8_ARCHS,
    MINIMAX_ARCHS,
)


def channelwise_fp8_routed_experts(hf_quant_config: dict) -> bool:
    if hf_quant_config.get("quant_method") != "compressed-tensors":
        return False
    from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
    from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

    quant_config = CompressedTensorsConfig.from_config(hf_quant_config)
    quant_config._add_fused_moe_to_target_scheme_map()
    projection = object.__new__(FusedMoE)
    for prefix in (
        "model.layers.0.mlp.experts.0.",
        "model.language_model.layers.0.mlp.experts.0.",
    ):
        try:
            schemes = [
                quant_config.get_scheme_dict(projection, prefix + name)
                for name in ("gate_proj", "up_proj", "down_proj")
            ]
        except ValueError:
            continue
        if any(scheme is None for scheme in schemes) or any(
            scheme != schemes[0] for scheme in schemes[1:]
        ):
            continue
        weights = schemes[0].get("weights")
        activations = schemes[0].get("input_activations")
        if (
            weights is not None
            and weights.strategy == "channel"
            and weights.type == "float"
            and weights.num_bits == 8
            and activations is not None
            and activations.strategy == "token"
            and activations.type == "float"
            and activations.num_bits == 8
            and activations.dynamic is True
        ):
            return True
    return False


def validate_remote_loading(cfg, remote_instance):
    from sglang.srt.runtime_context import get_platform

    if get_platform().device_sm == 80 and (
        remote_instance or cfg.load_format == "remote_instance"
    ):
        raise ValueError(
            "PPU SM80 INT8 MegaMoE does not support remote instance loading."
        )


def validate_eager(cfg):
    from sglang.srt.model_executor.cuda_graph_config import Backend

    graph = cfg.cuda_graph_config
    if (
        graph is None
        or graph.prefill.backend != Backend.DISABLED
        or graph.decode.backend != Backend.DISABLED
    ):
        raise ValueError(
            "PPU channelwise FP8 MegaMoE requires eager execution; use --disable-cuda-graph."
        )


def validate_resolved_model(cfg, model_config) -> tuple[bool, bool]:
    from sglang.srt.hardware_backend.sail.moe.mega_moe import (
        _require_ppu_mega_moe_deep_gemm_apis,
        require_precision_apis,
    )
    from sglang.srt.runtime_context import get_platform

    sm80_int8 = get_platform().device_sm == 80
    if sm80_int8:
        if not (
            model_config.hf_config.model_type == "deepseek_v41"
            and model_config.quantization == "w8a8_int8"
            and not model_config.is_fp4_experts
        ):
            raise ValueError(
                "--moe-a2a-backend megamoe on PPU SM80 requires DeepSeek-V4.1 "
                "with INT8 experts and --quantization w8a8_int8."
            )
        require_precision_apis("int8xint8")
        return True, False
    arch = model_config.hf_config.architectures[0]
    fp8 = arch in CHANNELWISE_FP8_ARCHS and channelwise_fp8_routed_experts(
        model_config.hf_quant_config
    )
    if fp8:
        if get_platform().device_sm != 89:
            raise ValueError("PPU FP8 MegaMoE requires SM89.")
        validate_eager(cfg)
        require_precision_apis("fp8xfp8")
    else:
        _require_ppu_mega_moe_deep_gemm_apis()
    return False, fp8


def budget_policy(
    model_label, *, require_eager_decode_bound=False, channelwise_fp8=False
):
    minimax = model_label in MINIMAX_ARCHS
    return (
        require_eager_decode_bound or channelwise_fp8 or minimax,
        channelwise_fp8 or minimax,
    )
