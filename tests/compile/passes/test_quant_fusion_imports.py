# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.compilation.passes.fusion.act_quant_fusion import FUSED_OPS as ACT_FUSED_OPS
from vllm.compilation.passes.fusion.matcher_utils import QUANT_OPS as MATCHER_QUANT_OPS
from vllm.compilation.passes.fusion.rms_quant_fusion import (
    FUSED_OPS as RMS_FUSED_OPS,
    FusedRMSQuantKey,
    QUANT_OPS as RMS_QUANT_OPS,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic64Sym,
    kFp8Dynamic128Sym,
)


def test_quant_fusion_imports_guard_missing_block_quant_ops():
    if hasattr(torch.ops._C, "per_token_group_fp8_quant"):
        assert kFp8Dynamic128Sym in MATCHER_QUANT_OPS
        assert kFp8Dynamic64Sym in MATCHER_QUANT_OPS
        assert kFp8Dynamic128Sym in RMS_QUANT_OPS
        assert kFp8Dynamic64Sym in RMS_QUANT_OPS
    else:
        assert kFp8Dynamic128Sym not in MATCHER_QUANT_OPS
        assert kFp8Dynamic64Sym not in MATCHER_QUANT_OPS
        assert kFp8Dynamic128Sym not in RMS_QUANT_OPS
        assert kFp8Dynamic64Sym not in RMS_QUANT_OPS

    if hasattr(torch.ops._C, "silu_and_mul_per_block_quant"):
        assert kFp8Dynamic128Sym in ACT_FUSED_OPS
        assert kFp8Dynamic64Sym in ACT_FUSED_OPS
    else:
        assert kFp8Dynamic128Sym not in ACT_FUSED_OPS
        assert kFp8Dynamic64Sym not in ACT_FUSED_OPS

    block_keys = (
        FusedRMSQuantKey(kFp8Dynamic128Sym, False),
        FusedRMSQuantKey(kFp8Dynamic128Sym, True),
        FusedRMSQuantKey(kFp8Dynamic64Sym, False),
        FusedRMSQuantKey(kFp8Dynamic64Sym, True),
    )
    if hasattr(torch.ops._C, "rms_norm_per_block_quant"):
        assert all(key in RMS_FUSED_OPS for key in block_keys)
    else:
        assert all(key not in RMS_FUSED_OPS for key in block_keys)
