# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
# VPTO register helpers require real A5 device execution.
"""MX32 output projection and HC post for DeepSeek V4.1 Flash."""

from __future__ import annotations

import torch

from quant import MX_GROUP, _quantize_mxfp8_activation, decode_e8m0, pack_mx_b_scale
from hc import hc_post_with_completion
from qkv_proj_rope import golden_rope_interleave as rope_interleave
from gemm import golden_gemm_bf16_via_mxfp8_to_bf16_sequential, golden_mxfp8_linear_grouped_sum


import pypto.language as pl
import pypto.language.distributed as pld

from config import FLASH as M, T_DYN


# model config
LOCAL_H = M.num_attention_heads
LOCAL_O_GROUPS = M.o_groups
LOCAL_O_WIDTH = M.o_groups * M.o_lora_rank
D = M.hidden_size
HEAD_DIM = M.head_dim
O_LORA = M.o_lora_rank
O_GROUP_IN = M.num_attention_heads * M.head_dim // M.o_groups
HC_MULT = M.hc_mult
O_PAD_ROWS = pl.dynamic("O_PAD_ROWS")
O_SCALE_ROWS = pl.dynamic("O_SCALE_ROWS")
WORKERS = 32
PAD_ROWS = 256
HC_POST_STREAM_ROWS = 2048


@pl.jit.inline(auto_scope=False)
def _quant_panel(
    tile_rows: pl.constexpr,
    rounded: pl.Tile[[tile_rows, 128], pl.BF16, pl.Mem.Vec],  # noqa: F821
    valid_rows: pl.Scalar[pl.INDEX],
    quant_bytes: pl.Tile[[tile_rows * 128], pl.INT8, pl.Mem.Vec],  # noqa: F821
    scale_pairs: pl.Tile[[tile_rows * 2], pl.UINT16, pl.Mem.Vec],  # noqa: F821
    row_codes: pl.Tile[[tile_rows * 4], pl.UINT16, pl.Mem.Vec],  # noqa: F821
    compact_tail: pl.constexpr,
    full_panel: pl.constexpr,
):
    flat = pl.reshape(rounded, [tile_rows * 128])
    scale_bytes = pl.reinterpret_view(scale_pairs, pl.UINT8, shape=[tile_rows * 4])
    quant_words = pl.reinterpret_view(quant_bytes, pl.UINT32, shape=[tile_rows * 32])
    if compact_tail:
        scale_blocks = (valid_rows + 15) // 16
    else:
        scale_blocks = tile_rows // 16
    if full_panel:
        pair_count = tile_rows // 2
    else:
        pair_count = (valid_rows + 1) // 2
    with pl.reg_scope(auto_sync=False):
        q_zero_row = pl.reg.broadcast(0, lanes=4, dtype=pl.UINT16)
        # Process two rows as eight independent 32-value MX groups.
        for q_pair in pl.hardware_loop(pair_count):
            q_values = pl.reg.load(flat, offset=q_pair * 256, lanes=256)
            q_bits = pl.reg.interpret_cast(q_values, dtype=pl.UINT16)
            q_wide_mask = pl.reg.full_mask(lanes=256)
            # BF16 magnitude bits encode ceil(log2(amax / 448)) with an E8M0 floor of 105.
            magnitude = pl.reg.bitwise_and(q_bits, pl.reg.broadcast(32767, lanes=256, dtype=pl.UINT16))
            maxima = pl.reg.reduce_max(magnitude, q_wide_mask, group_size=32)
            q_group_mask = pl.reg.full_mask(lanes=8)
            bounded = pl.reg.maximums(maxima, 14433, q_group_mask)
            exponent = pl.reg.sub(bounded, pl.reg.broadcast(993, lanes=8, dtype=pl.UINT16))
            q_group_shared = pl.reg.bitwise_and(exponent, pl.reg.broadcast(32640, lanes=8, dtype=pl.UINT16))
            q_group_bias = pl.reg.broadcast(32512, lanes=8, dtype=pl.UINT16)
            q_group_inverse = pl.reg.sub(q_group_bias, q_group_shared)
            q_wide_inverse = pl.reg.group_broadcast(q_group_inverse, lanes=256)
            q_wide_reciprocal = pl.reg.interpret_cast(q_wide_inverse, dtype=pl.BF16)
            q_wide_scaled = pl.reg.mul(q_values, q_wide_reciprocal)
            q_wide_float = pl.reg.convert(q_wide_scaled, dtype=pl.FP32)
            q_wide_fp8 = pl.reg.convert(q_wide_float, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
            q_wide_words = pl.reg.interpret_cast(q_wide_fp8, dtype=pl.UINT32)
            _q_quant_written = pl.reg.store(quant_words, offset=q_pair * 64, value=q_wide_words)
            q_codes = pl.reg.shift_rights(q_group_shared, 7, q_group_mask)
            _row_written = pl.reg.store(row_codes, offset=q_pair * 8, value=q_codes)
        if not full_panel:
            empty = pl.reg.broadcast(0, lanes=128, dtype=pl.INT8)
            pl.reg.mem_bar("VST_VST")
            # Clear padded rows, including the upper half of an odd final pair.
            for inactive in pl.hardware_loop(scale_blocks * 16 - valid_rows):
                pad_row = valid_rows + inactive
                _padding_written = pl.reg.store(quant_bytes, offset=pad_row * 128, value=empty)
                _scales_padded = pl.reg.store(row_codes, offset=pad_row * 4, value=q_zero_row)
        pl.reg.mem_bar("VST_VLD")
        # Pack the four row codes into the two 16-row scale planes.
        q_lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT16)
        q_mask = pl.reg.full_mask(lanes=64)
        q_row_mask = pl.reg.broadcast(15, lanes=64, dtype=pl.UINT16)
        q_row_id = pl.reg.bitwise_and(q_lane, q_row_mask)
        q_row_offset = pl.reg.shift_lefts(q_row_id, 2, q_mask)
        q_plane_mask = pl.reg.broadcast(16, lanes=64, dtype=pl.UINT16)
        q_plane = pl.reg.bitwise_and(q_lane, q_plane_mask)
        q_plane = pl.reg.shift_rights(q_plane, 3, q_mask)
        q_lo_idx = pl.reg.bitwise_or(q_row_offset, q_plane)
        q_hi_idx = pl.reg.adds(q_lo_idx, 1, q_mask)
        q_valid = pl.reg.active_mask(32, lanes=64)
        for q_block in pl.hardware_loop(scale_blocks):
            q_src = pl.reg.load(row_codes, offset=q_block * 64, lanes=64)
            q_lo = pl.reg.gather_lanes(q_src, q_lo_idx)
            q_hi = pl.reg.gather_lanes(q_src, q_hi_idx)
            q_hi = pl.reg.shift_lefts(q_hi, 8, q_mask)
            q_packed = pl.reg.bitwise_or(q_lo, q_hi)
            _scales_stored = pl.reg.store(scale_pairs, offset=q_block * 32, value=q_packed, mask=q_valid)
    quantized = pl.reshape(quant_bytes, [tile_rows, 128])
    quantized = pl.reinterpret_view(quantized, pl.FP8E4M3FN)
    scale = pl.reshape(scale_bytes, [tile_rows // 16, 128 // 2])
    scale = pl.reinterpret_view(scale, pl.FP8E8M0)
    return quantized, scale


@pl.jit.incore(level=pl.Level.AIC)
def _small_cube(
    x: pl.Tensor, xs: pl.Tensor, wv: pl.Tensor, wvs: pl.Tensor,
    mid: pl.InOut[pl.Tensor], ms: pl.InOut[pl.Tensor], active: pl.Scalar[pl.INDEX],
    wo: pl.Tensor, wos: pl.Tensor, y: pl.Out[pl.Tensor], fused: pl.constexpr,
    run_wv: pl.constexpr, ROWS: pl.constexpr, OB_ROWS: pl.constexpr,
):
    """Issue grouped Wv and O-B. FIX writes BF16 directly to the two vector lanes."""
    worker = pl.tile.get_block_idx()
    if run_wv:
        weight = pl.tensor.view(wv, [LOCAL_O_WIDTH, 4096])
        scales = pl.tensor.view(wvs, [512, 1024])
        mailbox: pl.Tile[[ROWS, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create(
            [ROWS, 128], pl.BF16, target_memory=pl.Mem.Vec
        )
        for panel in pl.range(worker, WORKERS, pl.tile.get_block_num()):
            group = panel // 4
            col = panel * 256
            # ND int16 scale pairs land in L1 in the same byte order as MX_B_NN.
            pairs: pl.Tile[[64, 256], pl.INT16, pl.MemRef("weight_pairs"), pl.Mem.Mat] = pl.load(
                scales, [group * 64, panel % 4 * 256], [64, 256], target_memory=pl.Mem.Mat
            )
            pl.tile.set_validshape(pairs, 64, 256)
            sb: pl.Tile[[128, 256], pl.FP8E8M0, pl.MemRef("weight_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([128, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            for row in pl.range(0, active, ROWS):
                live = pl.min(ROWS, active - row)
                # DeepInfer packs adjacent K32 exponents into one INT16.
                # ND-to-NZ of [K/64, M] produces the MX-A scale bytes in L1.
                xp: pl.Tile[[64, ROWS], pl.INT16, pl.MemRef("x_pairs"), pl.Mem.Mat] = pl.load(
                    xs, [group * 64, row], [64, ROWS], valid_shape=[64, live], target_memory=pl.Mem.Mat
                )
                pl.tile.set_validshape(xp, 64, ROWS)
                sa_read: pl.Tile[[ROWS, 128], pl.FP8E8M0, pl.MemRef("x_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                acc = pl.create_tile([ROWS, 256], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                # Prefetch three K=256 L1 tiles. Each feeds two alternating K=128
                # L0 banks. Only signal reuse when another iteration owns the slot.
                for tick in pl.unroll(19):
                    if tick < 16:
                        write = tick % 3
                        if tick >= 3:
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                        k = tick * 256
                        a_in: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(x, [row, group * 4096 + k], [ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                        pl.tile.set_validshape(a_in, ROWS, 256)
                        b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(weight, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                        pl.tile.set_validshape(b_in, 256, 256)
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                    if tick >= 3:
                        step = tick - 3
                        read = step % 3
                        ks = step * 8
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                        a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        bt = pl.tile.transpose_view(b_read)
                        if step == 15:
                            acc0 = pl.tile.slice(acc, [ROWS, 128], [0, 0])
                            acc1 = pl.tile.slice(acc, [ROWS, 128], [0, 128])
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            left0: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left0"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 0, [ROWS, 128], target_memory=pl.Mem.Left)
                            ls0: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls0"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                            tail_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                            tail_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 0, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            acc0 = pl.matmul_mx_acc(acc0, left0, ls0, tail_right, tail_rs, acc_phase=pl.AccPhase.Partial)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            left1: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left1"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 128, [ROWS, 128], target_memory=pl.Mem.Left)
                            ls1: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls1"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 4, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                            tail_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                            tail_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 0, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            if row > 0 or panel != worker:
                                pl.system.wait_intra_block(2, pipe=pl.PipeType.FIX)
                            acc0 = pl.matmul_mx_acc(acc0, left1, ls1, tail_right, tail_rs, acc_phase=pl.AccPhase.Final)
                            pl.tpush_to_aiv(acc0, split=0, dst=mailbox, aiv_subblockid=0, st_phase=pl.STPhase.Final)
                            pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            tail_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
                            tail_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 128, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            acc1 = pl.matmul_mx_acc(acc1, left0, ls0, tail_right, tail_rs, acc_phase=pl.AccPhase.Partial)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            tail_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
                            tail_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 128, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            if row > 0 or panel != worker:
                                pl.system.wait_intra_block(18, pipe=pl.PipeType.FIX)
                            acc1 = pl.matmul_mx_acc(acc1, left1, ls1, tail_right, tail_rs, acc_phase=pl.AccPhase.Final)
                            pl.tpush_to_aiv(acc1, split=0, dst=mailbox, aiv_subblockid=1, st_phase=pl.STPhase.Final)
                            pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                        else:
                            bank = 0
                            if step * 2 + 0 >= 2:
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                            left: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left0"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 0 * 128, [ROWS, 128], target_memory=pl.Mem.Left)
                            ls: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls0"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 0 * 4, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                            right: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(bt, 0 * 128, 0, [128, 256], target_memory=pl.Mem.Right)
                            rs: pl.Tile[[4, 256], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0 * 4, 0, [4, 256], target_memory=pl.Mem.RightScale)
                            if 0 == 1 and step + 3 < 16:
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            if step * 2 + 0 == 0:
                                acc = pl.matmul_mx(left, ls, right, rs, acc_phase=pl.AccPhase.Partial)
                            else:
                                acc = pl.matmul_mx_acc(acc, left, ls, right, rs, acc_phase=pl.AccPhase.Partial)
                            if step * 2 + 0 + 2 < 32:
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                            bank = 1
                            if step * 2 + 1 >= 2:
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                            left: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left1"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 1 * 128, [ROWS, 128], target_memory=pl.Mem.Left)
                            ls: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls1"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 1 * 4, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                            right: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(bt, 1 * 128, 0, [128, 256], target_memory=pl.Mem.Right)
                            rs: pl.Tile[[4, 256], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 1 * 4, 0, [4, 256], target_memory=pl.Mem.RightScale)
                            if 1 == 1 and step + 3 < 16:
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            if step * 2 + 1 == 0:
                                acc = pl.matmul_mx(left, ls, right, rs, acc_phase=pl.AccPhase.Partial)
                            else:
                                acc = pl.matmul_mx_acc(acc, left, ls, right, rs, acc_phase=pl.AccPhase.Partial)
                            if step * 2 + 1 + 2 < 32:
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                        if step >= 13:
                            if row + ROWS >= active:
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
                                start = (panel + read) % 32 * 256
                                ob_start: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.load(wo, [panel * 160, start], [160, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(ob_start, 160, 256)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 5, core_type=pl.KernelType.AIC)

    if fused or not run_wv:
        for panel in pl.range(worker, WORKERS, pl.tile.get_block_num()):
            col = panel * 160
            # Alias the loaded int16 ob_pairs as a logical E8M0 scale tile in the same L1 slot.
            ob_pairs: pl.Tile[[128, 160], pl.INT16, pl.MemRef("weight_pairs"), pl.Mem.Mat] = pl.load(
                wos, [0, col], [128, 160], target_memory=pl.Mem.Mat
            )
            pl.tile.set_validshape(ob_pairs, 128, 160)
            if fused:
                pl.system.syncall(core_type=pl.KernelType.MIX)
            ob_sb: pl.Tile[[256, 160], pl.FP8E8M0, pl.MemRef("weight_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([256, 160], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            for row in pl.range(0, active, OB_ROWS):
                band = pl.tensor.view(ms, [OB_ROWS // 16, 4096], offsets=[row // 16, 0])
                obs = pl.tensor.view(band, [OB_ROWS, 256], layout=pl.MX_A_ZZ)
                live = pl.min(OB_ROWS, active - row)
                ob_sa_read = pl.load(obs, [0, 0], [OB_ROWS, 256], target_memory=pl.Mem.Mat)
                ob_acc = pl.create_tile([OB_ROWS, 160], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                # Keep the longer O-B loop rolled to limit scalar register pressure.
                for tick in pl.range(35):
                    if tick < 32:
                        write = tick % 3
                        if tick >= 3:
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                        if fused:
                            k = (panel * 256 + tick * 256) % 8192
                        else:
                            k = tick * 256
                        ob_a_in: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(mid, [row, k], [OB_ROWS, 256], target_memory=pl.Mem.Mat)
                        pl.tile.set_validshape(ob_a_in, OB_ROWS, 256)
                        if row > 0 or tick >= 3:
                            ob_b_in: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(wo, [col, k], [160, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_b_in, 160, 256)
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                    if tick >= 3:
                        step = tick - 3
                        read = step % 3
                        if fused:
                            ks = (panel * 8 + step * 8) % 256
                        else:
                            ks = step * 8
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                        ob_a_read: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([OB_ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        ob_b_read: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        ob_bt = pl.tile.transpose_view(ob_b_read)
                        bank = 0
                        if step * 2 + 0 >= 2:
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                        ob_left: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left0"), pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 0 * 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                        ob_ls: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls0"), pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, ks + 0 * 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                        ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(ob_bt, 0 * 128, 0, [128, 160], target_memory=pl.Mem.Right)
                        ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0 * 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                        if 0 == 1 and step + 3 < 32:
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                        if step * 2 + 0 == 0:
                            ob_acc = pl.matmul_mx(ob_left, ob_ls, ob_right, ob_rs)
                        else:
                            ob_acc = pl.matmul_mx_acc(ob_acc, ob_left, ob_ls, ob_right, ob_rs)
                        if step * 2 + 0 + 2 < 64:
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                        bank = 1
                        if step * 2 + 1 >= 2:
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                        ob_left: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left1"), pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 1 * 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                        ob_ls: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls1"), pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, ks + 1 * 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                        ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(ob_bt, 1 * 128, 0, [128, 160], target_memory=pl.Mem.Right)
                        ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 1 * 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                        if 1 == 1 and step + 3 < 32:
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                        if step * 2 + 1 == 0:
                            ob_acc = pl.matmul_mx(ob_left, ob_ls, ob_right, ob_rs)
                        else:
                            ob_acc = pl.matmul_mx_acc(ob_acc, ob_left, ob_ls, ob_right, ob_rs)
                        if step * 2 + 1 + 2 < 64:
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                if panel % 2 == 0:
                    v0 = pl.tile.slice(ob_acc, [OB_ROWS, 128], [0, 0], valid_shape=[live, 128])
                    y = pl.store(v0, [row, col], y)
                    v1 = pl.tile.slice(ob_acc, [OB_ROWS, 32], [0, 128], valid_shape=[live, 32])
                    y = pl.store(v1, [row, col+128], y)
                else:
                    w0 = pl.tile.slice(ob_acc, [OB_ROWS, 32], [0, 0], valid_shape=[live, 32])
                    y = pl.store(w0, [row, col], y)
                    w1 = pl.tile.slice(ob_acc, [OB_ROWS, 128], [0, 32], valid_shape=[live, 128])
                    y = pl.store(w1, [row, col+32], y)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 5, core_type=pl.KernelType.AIC)
        # FIX-to-M protects accumulator reuse, but only FIX-to-S delays task completion.
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
    return y


@pl.jit.incore(level=pl.Level.AIV)
def _small_vector(
    mid: pl.InOut[pl.Tensor], ms: pl.InOut[pl.Tensor], active: pl.Scalar[pl.INDEX],
    fused: pl.constexpr, ROWS: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    worker = pl.tile.get_block_idx()
    lane = pl.tile.get_subblock_idx()
    # FIX addresses peer UB directly. Keep every vector buffer inside
    # one allocation so the mailbox starts at the same base on both cores.
    pool = pl.tile.create([1, ROWS * 198], pl.BF16, target_memory=pl.Mem.Vec)
    mailbox = pl.tile.reshape(pl.tile.slice(pool, [1, ROWS * 128], [0, 0]), [ROWS, 128])
    raw_q = pl.tile.slice(pool, [1, ROWS * 64], [0, ROWS * 128])
    raw_s = pl.tile.slice(pool, [1, ROWS * 2], [0, ROWS * 192])
    raw_c = pl.tile.slice(pool, [1, ROWS * 4], [0, ROWS * 194])
    quant = pl.tile.reinterpret_view(raw_q, pl.INT8, shape=[ROWS * 128])
    pairs = pl.tile.reinterpret_view(raw_s, pl.UINT16, shape=[ROWS * 2])
    codes_tmp = pl.tile.reinterpret_view(raw_c, pl.UINT16, shape=[ROWS * 4])
    for panel in pl.range(worker, WORKERS, pl.tile.get_block_num()):
        for row in pl.range(0, active, ROWS):
            live = pl.min(ROWS, active - row)
            pl.system.wait_intra_block(1, pipe=pl.PipeType.V)
            pl.tile.mark_remote_written(mailbox)
            q, codes = _quant_panel(ROWS, mailbox, live, quant, pairs, codes_tmp, False, False)
            if row + ROWS < active or panel + pl.tile.get_block_num() < WORKERS:
                pl.system.set_intra_block(2, pipe=pl.PipeType.V)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            mid = pl.store(q, [row, panel * 256 + lane * 128], mid)
            ms = pl.store(codes, [row // 16, panel * 128 + lane * 64], ms)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    if fused:
        pl.system.syncall(core_type=pl.KernelType.MIX)
    return mid, ms


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _small_group(
    x: pl.Tensor, xs: pl.Tensor, wv: pl.Tensor, wvs: pl.Tensor,
    mid: pl.InOut[pl.Tensor], ms: pl.InOut[pl.Tensor], active: pl.Scalar[pl.INDEX],
    wo: pl.Tensor, wos: pl.Tensor, y: pl.Out[pl.Tensor], fused: pl.constexpr,
    run_wv: pl.constexpr, ROWS: pl.constexpr, OB_ROWS: pl.constexpr,
):
    y = _small_cube(x, xs, wv, wvs, mid, ms, active, wo, wos, y, fused, run_wv, ROWS, OB_ROWS)
    mid, ms = _small_vector(mid, ms, active, fused, ROWS)
    return mid, ms, y


@pl.jit.inline(auto_scope=False)
def _small_pipeline(x: pl.Tensor, xs: pl.Tensor, wv: pl.Tensor, wvs: pl.Tensor, mid: pl.Tensor, ms: pl.Tensor,
        active: pl.Scalar[pl.INDEX], wo: pl.Tensor, wos: pl.Tensor, y: pl.Tensor, fused: pl.constexpr,
        run_wv: pl.constexpr, deps: pl.Array[1, pl.TASK_ID], dep_count: pl.constexpr,
        ROWS: pl.constexpr, OB_ROWS: pl.constexpr):
    """Requantize grouped Wv panels and optionally consume them in the same mixed launch."""
    with pl.spmd(pl.system.available_cluster_count(), sync_start=fused, name_hint="mx_o_projection",
                 deps=[deps[i] for i in range(dep_count)]) as ready:
        if run_wv:
            mid, ms, y = _small_group(x, xs, wv, wvs, mid, ms, active, wo, wos, y, fused, run_wv, ROWS, OB_ROWS)
        else:
            y = _small_cube(x, xs, wv, wvs, mid, ms, active, wo, wos, y, fused, run_wv, ROWS, OB_ROWS)
    return ready


@pl.jit.incore(level=pl.Level.AIC)
def _large_cube(
    x: pl.Tensor, xs: pl.Tensor, wv: pl.Tensor, wvs: pl.Tensor,
    mid: pl.InOut[pl.Tensor], ms: pl.InOut[pl.Tensor], active: pl.Scalar[pl.INDEX],
    wo: pl.Tensor, wos: pl.Tensor, y: pl.Out[pl.Tensor], fused: pl.constexpr,
    run_wv: pl.constexpr, ROWS: pl.constexpr, OB_ROWS: pl.constexpr,
):
    """Issue grouped Wv and O-B. FIX writes BF16 directly to the two vector lanes."""
    worker = pl.tile.get_block_idx()
    if run_wv:
        weight = pl.tensor.view(wv, [LOCAL_O_WIDTH, 4096])
        scales = pl.tensor.view(wvs, [512, 1024])
        mailbox: pl.Tile[[ROWS, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create(
            [ROWS, 128], pl.BF16, target_memory=pl.Mem.Vec
        )
        for panelid in pl.unroll(1):
            panel = worker
            group = panel // 4
            col = panel * 256
            # ND int16 scale pairs land in L1 in the same byte order as MX_B_NN.
            pairs: pl.Tile[[64, 256], pl.INT16, pl.MemRef("weight_pairs"), pl.Mem.Mat] = pl.load(
                scales, [group * 64, panel % 4 * 256], [64, 256], target_memory=pl.Mem.Mat
            )
            pl.tile.set_validshape(pairs, 64, 256)
            sb: pl.Tile[[128, 256], pl.FP8E8M0, pl.MemRef("weight_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([128, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            for visit in pl.unroll(2):
                row = visit * ROWS
                live = ROWS
                # DeepInfer packs adjacent K32 exponents into one INT16.
                # ND-to-NZ of [K/64, M] produces the MX-A scale bytes in L1.
                if row % (ROWS * 2) == 0:
                    slab = ROWS * 2
                    xp: pl.Tile[[64, ROWS * 2], pl.INT16, pl.MemRef("x_pairs"), pl.Mem.Mat] = pl.load(
                        xs, [group * 64, row], [64, ROWS * 2], valid_shape=[64, slab], target_memory=pl.Mem.Mat
                    )
                    pl.tile.set_validshape(xp, 64, ROWS * 2)
                    if row > 0:
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 4, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 4, core_type=pl.KernelType.AIC)
                sa_read: pl.Tile[[ROWS * 2, 128], pl.FP8E8M0, pl.MemRef("x_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS * 2, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                acc = pl.create_tile([ROWS, 256], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                # Prefetch three K=256 L1 tiles. Each feeds two alternating K=128
                # L0 banks. Only signal reuse when another iteration owns the slot.
                for tick in pl.unroll(19):
                    if tick < 16:
                        if tick >= 3 or row == 0:
                            write = (row // ROWS + tick) % 3
                            if tick >= 3:
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                            k = tick * 256
                            a_in: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(x, [row, group * 4096 + k], [ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(a_in, ROWS, 256)
                            b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(weight, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(b_in, 256, 256)
                            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                    if tick >= 3:
                        step = tick - 3
                        read = (row // ROWS + step) % 3
                        ks = step * 8
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                        a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        bt = pl.tile.transpose_view(b_read)
                        for half in pl.unroll(2):
                            bank = half
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                            left: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("proj_left", slots=2)[bank], pl.Mem.Left] = pl.tile.extract(a_read, 0, half * 128, [ROWS, 128], target_memory=pl.Mem.Left)
                            ls: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("proj_ls", slots=2)[bank], pl.Mem.LeftScale] = pl.tile.extract(sa_read, row % (ROWS * 2), step * 8 + half * 4, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                            right: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(bt, half * 128, 0, [128, 256], target_memory=pl.Mem.Right)
                            rs: pl.Tile[[4, 256], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(sb, ks + half * 4, 0, [4, 256], target_memory=pl.Mem.RightScale)
                            if half == 1 and step + 3 < 16:
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            if step * 2 + half == 0:
                                acc = pl.matmul_mx(left, ls, right, rs)
                            else:
                                acc = pl.matmul_mx_acc(acc, left, ls, right, rs)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                        if step >= 13:
                            if row == ROWS:
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
                                start = (panel + read) % 32 * 256
                                ob_start: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.load(wo, [panel * 160, start], [160, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(ob_start, 160, 256)
                            else:
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
                                next_k = (step - 13) * 256
                                next_live = ROWS
                                next_a: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.load(x, [row+ROWS, group * 4096 + next_k], [ROWS, 256], valid_shape=[next_live, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(next_a, ROWS, 256)
                                next_b: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.load(weight, [col, next_k], [256, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(next_b, 256, 256)
                                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                # The previous panel owns the mailbox until both consumers finish reading.
                if row > 0:
                    pl.system.wait_intra_block(2, pipe=pl.PipeType.FIX)
                    pl.system.wait_intra_block(18, pipe=pl.PipeType.FIX)
                fragment = pl.tile.slice(acc, [ROWS, 128], [0, 0])
                pl.tpush_to_aiv(fragment, split=0, dst=mailbox, aiv_subblockid=0)
                pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                fragment = pl.tile.slice(acc, [ROWS, 128], [0, 128])
                pl.tpush_to_aiv(fragment, split=0, dst=mailbox, aiv_subblockid=1)
                pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 5, core_type=pl.KernelType.AIC)

            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
    if fused or not run_wv:
        for panelid in pl.unroll(1):
            panel = worker
            col = panel * 160
            # Alias the loaded int16 ob_pairs as a logical E8M0 scale tile in the same L1 slot.
            ob_pairs: pl.Tile[[128, 160], pl.INT16, pl.MemRef("weight_pairs"), pl.Mem.Mat] = pl.load(
                wos, [0, col], [128, 160], target_memory=pl.Mem.Mat
            )
            pl.tile.set_validshape(ob_pairs, 128, 160)
            if fused:
                pl.system.wait_intra_block(10, pipe=pl.PipeType.MTE2)
                pl.system.wait_intra_block(26, pipe=pl.PipeType.MTE2)
            ob_sb: pl.Tile[[256, 160], pl.FP8E8M0, pl.MemRef("weight_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([256, 160], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            for obid in pl.unroll(1):
                row = 0
                if row == OB_ROWS:
                    pl.system.wait_intra_block(11, pipe=pl.PipeType.MTE2)
                    pl.system.wait_intra_block(27, pipe=pl.PipeType.MTE2)
                band = pl.tensor.view(ms, [OB_ROWS // 16, 4096], offsets=[row // 16, 0])
                obs = pl.tensor.view(band, [OB_ROWS, 256], layout=pl.MX_A_ZZ)
                live = OB_ROWS
                ob_sa_read: pl.Tile[[OB_ROWS, 256], pl.FP8E8M0, pl.MemRef("x_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, 0], [OB_ROWS, 256], target_memory=pl.Mem.Mat)
                ob_acc = pl.create_tile([OB_ROWS, 160], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                # Keep the longer O-B loop rolled to limit scalar register pressure.
                for tick in pl.range(35):
                    if tick < 32:
                        write = tick % 3
                        if tick >= 3:
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                        if fused:
                            k = (panel * 256 + tick * 256) % 8192
                        else:
                            k = tick * 256
                        ob_a_in: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(mid, [row, k], [OB_ROWS, 256], target_memory=pl.Mem.Mat)
                        pl.tile.set_validshape(ob_a_in, OB_ROWS, 256)
                        if row > 0 or tick >= 3:
                            ob_b_in: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(wo, [col, k], [160, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_b_in, 160, 256)
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                    if tick >= 3:
                        step = tick - 3
                        read = step % 3
                        if fused:
                            ks = (panel * 8 + step * 8) % 256
                        else:
                            ks = step * 8
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                        ob_a_read: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([OB_ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        ob_b_read: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        ob_bt = pl.tile.transpose_view(ob_b_read)
                        for half in pl.unroll(2):
                            bank = half
                            if step * 2 + half >= 2:
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                            ob_left: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("proj_left", slots=2)[bank], pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, half * 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                            ob_ls: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("proj_ls", slots=2)[bank], pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, ks + half * 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                            ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(ob_bt, half * 128, 0, [128, 160], target_memory=pl.Mem.Right)
                            ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + half * 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                            if half == 1 and step + 3 < 32:
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            if step * 2 + half == 0:
                                ob_acc = pl.matmul_mx(ob_left, ob_ls, ob_right, ob_rs)
                            else:
                                ob_acc = pl.matmul_mx_acc(ob_acc, ob_left, ob_ls, ob_right, ob_rs)
                            if step * 2 + half + 2 < 64:
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                if panel % 2 == 0:
                    v0 = pl.tile.slice(ob_acc, [OB_ROWS, 128], [0, 0], valid_shape=[live, 128])
                    y = pl.store(v0, [row, col], y)
                    v1 = pl.tile.slice(ob_acc, [OB_ROWS, 32], [0, 128], valid_shape=[live, 32])
                    y = pl.store(v1, [row, col+128], y)
                else:
                    w0 = pl.tile.slice(ob_acc, [OB_ROWS, 32], [0, 0], valid_shape=[live, 32])
                    y = pl.store(w0, [row, col], y)
                    w1 = pl.tile.slice(ob_acc, [OB_ROWS, 128], [0, 32], valid_shape=[live, 128])
                    y = pl.store(w1, [row, col+32], y)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 5, core_type=pl.KernelType.AIC)
        # FIX-to-M protects accumulator reuse, but only FIX-to-S delays task completion.
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
    return y


@pl.jit.incore(level=pl.Level.AIV)
def _large_vector(
    mid: pl.InOut[pl.Tensor], ms: pl.InOut[pl.Tensor], active: pl.Scalar[pl.INDEX],
    fused: pl.constexpr, ROWS: pl.constexpr, OB_ROWS: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    worker = pl.tile.get_block_idx()
    lane = pl.tile.get_subblock_idx()
    # FIX addresses peer UB directly. Keep every vector buffer inside
    # one allocation so the mailbox starts at the same base on both cores.
    pool = pl.tile.create([1, ROWS * 198], pl.BF16, target_memory=pl.Mem.Vec)
    mailbox = pl.tile.reshape(pl.tile.slice(pool, [1, ROWS * 128], [0, 0]), [ROWS, 128])
    raw_q = pl.tile.slice(pool, [1, ROWS * 64], [0, ROWS * 128])
    raw_s = pl.tile.slice(pool, [1, ROWS * 2], [0, ROWS * 192])
    raw_c = pl.tile.slice(pool, [1, ROWS * 4], [0, ROWS * 194])
    quant = pl.tile.reinterpret_view(raw_q, pl.INT8, shape=[ROWS * 128])
    pairs = pl.tile.reinterpret_view(raw_s, pl.UINT16, shape=[ROWS * 2])
    codes_tmp = pl.tile.reinterpret_view(raw_c, pl.UINT16, shape=[ROWS * 4])
    for panelid in pl.unroll(1):
        panel = worker
        for rr in pl.unroll(2):
            row = rr * ROWS
            live = ROWS
            pl.system.wait_intra_block(1, pipe=pl.PipeType.V)
            pl.tile.mark_remote_written(mailbox)
            q, codes = _quant_panel(ROWS, mailbox, live, quant, pairs, codes_tmp, False, True)
            if row == 0:
                pl.system.set_intra_block(2, pipe=pl.PipeType.V)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            mid = pl.store(q, [row, panel * 256 + lane * 128], mid)
            ms = pl.store(codes, [row // 16, panel * 128 + lane * 64], ms)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            if fused:
                if row == ROWS:
                    pl.system.syncall(core_type=pl.KernelType.AIV)
                    pl.system.set_intra_block(10, pipe=pl.PipeType.MTE3)
    return mid, ms


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _large_group(
    x: pl.Tensor, xs: pl.Tensor, wv: pl.Tensor, wvs: pl.Tensor,
    mid: pl.InOut[pl.Tensor], ms: pl.InOut[pl.Tensor], active: pl.Scalar[pl.INDEX],
    wo: pl.Tensor, wos: pl.Tensor, y: pl.Out[pl.Tensor], fused: pl.constexpr,
    run_wv: pl.constexpr, ROWS: pl.constexpr, OB_ROWS: pl.constexpr,
):
    y = _large_cube(x, xs, wv, wvs, mid, ms, active, wo, wos, y, fused, run_wv, ROWS, OB_ROWS)
    mid, ms = _large_vector(mid, ms, active, fused, ROWS, OB_ROWS)
    return mid, ms, y


@pl.jit.inline(auto_scope=False)
def _large_pipeline(x: pl.Tensor, xs: pl.Tensor, wv: pl.Tensor, wvs: pl.Tensor, mid: pl.Tensor, ms: pl.Tensor,
        active: pl.Scalar[pl.INDEX], wo: pl.Tensor, wos: pl.Tensor, y: pl.Tensor, fused: pl.constexpr,
        run_wv: pl.constexpr, deps: pl.Array[1, pl.TASK_ID], dep_count: pl.constexpr,
        ROWS: pl.constexpr, OB_ROWS: pl.constexpr):
    """Requantize grouped Wv panels and optionally consume them in the same mixed launch."""
    with pl.spmd(pl.system.available_cluster_count(), sync_start=fused, name_hint="mx_o_projection",
                 deps=[deps[i] for i in range(dep_count)]) as ready:
        if run_wv:
            mid, ms, y = _large_group(x, xs, wv, wvs, mid, ms, active, wo, wos, y, fused, run_wv, ROWS, OB_ROWS)
        else:
            y = _large_cube(x, xs, wv, wvs, mid, ms, active, wo, wos, y, fused, run_wv, ROWS, OB_ROWS)
    return ready


@pl.jit.incore(level=pl.Level.AIC)
def _tail_cube(
    x: pl.Tensor, xs: pl.Tensor, wv: pl.Tensor, wvs: pl.Tensor,
    mid: pl.InOut[pl.Tensor], ms: pl.InOut[pl.Tensor], active: pl.Scalar[pl.INDEX],
    wo: pl.Tensor, wos: pl.Tensor, y: pl.Out[pl.Tensor], fused: pl.constexpr,
    run_wv: pl.constexpr, ROWS: pl.constexpr, OB_ROWS: pl.constexpr,
):
    """Issue grouped Wv and O-B. FIX writes BF16 directly to the two vector lanes."""
    worker = pl.tile.get_block_idx()
    if run_wv:
        weight = pl.tensor.view(wv, [LOCAL_O_WIDTH, 4096])
        scales = pl.tensor.view(wvs, [512, 1024])
        mailbox: pl.Tile[[ROWS, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create(
            [ROWS, 128], pl.BF16, target_memory=pl.Mem.Vec
        )
        for panel in pl.range(worker, WORKERS, pl.tile.get_block_num()):
            group = panel // 4
            col = panel * 256
            # ND int16 scale pairs land in L1 in the same byte order as MX_B_NN.
            pairs: pl.Tile[[64, 256], pl.INT16, pl.MemRef("weight_pairs"), pl.Mem.Mat] = pl.load(
                scales, [group * 64, panel % 4 * 256], [64, 256], target_memory=pl.Mem.Mat
            )
            pl.tile.set_validshape(pairs, 64, 256)
            sb: pl.Tile[[128, 256], pl.FP8E8M0, pl.MemRef("weight_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([128, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            for row in pl.range(0, active, ROWS):
                live = pl.min(ROWS, active - row)
                # DeepInfer packs adjacent K32 exponents into one INT16.
                # ND-to-NZ of [K/64, M] produces the MX-A scale bytes in L1.
                xp: pl.Tile[[64, ROWS], pl.INT16, pl.MemRef("x_pairs"), pl.Mem.Mat] = pl.load(
                    xs, [group * 64, row], [64, ROWS], valid_shape=[64, live], target_memory=pl.Mem.Mat
                )
                pl.tile.set_validshape(xp, 64, ROWS)
                sa_read: pl.Tile[[ROWS, 128], pl.FP8E8M0, pl.MemRef("x_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                am = (live + 15) // 16 * 16
                acc_raw: pl.Tile[[ROWS, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc, pl.TileView(compact=pl.CompactMode.normal)] = pl.create_tile([ROWS, 256], dtype=pl.FP32, target_memory=pl.Mem.Acc, compact=True)
                acc = pl.set_validshape(acc_raw, pl.min(am, ROWS), 256)
                # Prefetch three K=256 L1 tiles. Each feeds two alternating K=128
                # L0 banks. Only signal reuse when another iteration owns the slot.
                for tick in pl.unroll(19):
                    if tick < 16:
                        write = tick % 3
                        if tick >= 3:
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                        k = tick * 256
                        a_in: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(x, [row, group * 4096 + k], [ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                        pl.tile.set_validshape(a_in, ROWS, 256)
                        b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(weight, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                        pl.tile.set_validshape(b_in, 256, 256)
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                    if tick >= 3:
                        step = tick - 3
                        read = step % 3
                        ks = step * 8
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                        a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        a_read = pl.set_validshape(a_read, am, 256)
                        bt = pl.tile.transpose_view(b_read)
                        for half in pl.unroll(2):
                            bank = half
                            if step * 2 + half >= 2:
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                            left: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("proj_left", slots=2)[bank], pl.Mem.Left] = pl.tile.extract(a_read, 0, half * 128, [ROWS, 128], target_memory=pl.Mem.Left)
                            ls: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("proj_ls", slots=2)[bank], pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + half * 4, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                            right: pl.Tile[[128, 256], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(bt, half * 128, 0, [128, 256], target_memory=pl.Mem.Right)
                            rs: pl.Tile[[4, 256], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(sb, ks + half * 4, 0, [4, 256], target_memory=pl.Mem.RightScale)
                            if half == 1 and step + 3 < 16:
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            if step * 2 + half == 0:
                                acc: pl.Tile[[ROWS, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc, pl.TileView(valid_shape=[pl.min(am, ROWS), 256], compact=pl.CompactMode.normal)] = pl.matmul_mx(left, ls, right, rs)
                            else:
                                acc: pl.Tile[[ROWS, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc, pl.TileView(valid_shape=[pl.min(am, ROWS), 256], compact=pl.CompactMode.normal)] = pl.matmul_mx_acc(acc, left, ls, right, rs)
                            if step * 2 + half + 2 < 32:
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                        if step >= 13:
                            if row + ROWS >= active:
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
                                start = (panel + read) % 32 * 256
                                ob_start: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.load(wo, [panel * 160, start], [160, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(ob_start, 160, 256)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                # The previous panel owns the mailbox until both consumers finish reading.
                if row > 0 or panel != worker:
                    pl.system.wait_intra_block(2, pipe=pl.PipeType.FIX)
                    pl.system.wait_intra_block(18, pipe=pl.PipeType.FIX)
                pl.tile.set_validshape(acc, am, 256)
                if ROWS >= 16:
                    if am == 16:
                        src_16: pl.Tile[[16, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([16, 256], pl.FP32, target_memory=pl.Mem.Acc)
                        dst_16: pl.Tile[[16, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([16, 128], pl.BF16, target_memory=pl.Mem.Vec)
                        frag_16 = pl.tile.slice(src_16, [16, 128], [0, 0])
                        pl.tpush_to_aiv(frag_16, split=0, dst=dst_16, aiv_subblockid=0)
                        pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                        frag_16 = pl.tile.slice(src_16, [16, 128], [0, 128])
                        pl.tpush_to_aiv(frag_16, split=0, dst=dst_16, aiv_subblockid=1)
                        pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                if ROWS >= 32:
                    if am == 32:
                        src_32: pl.Tile[[32, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([32, 256], pl.FP32, target_memory=pl.Mem.Acc)
                        dst_32: pl.Tile[[32, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([32, 128], pl.BF16, target_memory=pl.Mem.Vec)
                        frag_32 = pl.tile.slice(src_32, [32, 128], [0, 0])
                        pl.tpush_to_aiv(frag_32, split=0, dst=dst_32, aiv_subblockid=0)
                        pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                        frag_32 = pl.tile.slice(src_32, [32, 128], [0, 128])
                        pl.tpush_to_aiv(frag_32, split=0, dst=dst_32, aiv_subblockid=1)
                        pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                if ROWS >= 48:
                    if am == 48:
                        src_48: pl.Tile[[48, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([48, 256], pl.FP32, target_memory=pl.Mem.Acc)
                        dst_48: pl.Tile[[48, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([48, 128], pl.BF16, target_memory=pl.Mem.Vec)
                        frag_48 = pl.tile.slice(src_48, [48, 128], [0, 0])
                        pl.tpush_to_aiv(frag_48, split=0, dst=dst_48, aiv_subblockid=0)
                        pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                        frag_48 = pl.tile.slice(src_48, [48, 128], [0, 128])
                        pl.tpush_to_aiv(frag_48, split=0, dst=dst_48, aiv_subblockid=1)
                        pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                if ROWS >= 64:
                    if am == 64:
                        src_64: pl.Tile[[64, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([64, 256], pl.FP32, target_memory=pl.Mem.Acc)
                        dst_64: pl.Tile[[64, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([64, 128], pl.BF16, target_memory=pl.Mem.Vec)
                        frag_64 = pl.tile.slice(src_64, [64, 128], [0, 0])
                        pl.tpush_to_aiv(frag_64, split=0, dst=dst_64, aiv_subblockid=0)
                        pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                        frag_64 = pl.tile.slice(src_64, [64, 128], [0, 128])
                        pl.tpush_to_aiv(frag_64, split=0, dst=dst_64, aiv_subblockid=1)
                        pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                if ROWS >= 80:
                    if am == 80:
                        src_80: pl.Tile[[80, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([80, 256], pl.FP32, target_memory=pl.Mem.Acc)
                        dst_80: pl.Tile[[80, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([80, 128], pl.BF16, target_memory=pl.Mem.Vec)
                        frag_80 = pl.tile.slice(src_80, [80, 128], [0, 0])
                        pl.tpush_to_aiv(frag_80, split=0, dst=dst_80, aiv_subblockid=0)
                        pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                        frag_80 = pl.tile.slice(src_80, [80, 128], [0, 128])
                        pl.tpush_to_aiv(frag_80, split=0, dst=dst_80, aiv_subblockid=1)
                        pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                if ROWS >= 96:
                    if am == 96:
                        src_96: pl.Tile[[96, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([96, 256], pl.FP32, target_memory=pl.Mem.Acc)
                        dst_96: pl.Tile[[96, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([96, 128], pl.BF16, target_memory=pl.Mem.Vec)
                        frag_96 = pl.tile.slice(src_96, [96, 128], [0, 0])
                        pl.tpush_to_aiv(frag_96, split=0, dst=dst_96, aiv_subblockid=0)
                        pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                        frag_96 = pl.tile.slice(src_96, [96, 128], [0, 128])
                        pl.tpush_to_aiv(frag_96, split=0, dst=dst_96, aiv_subblockid=1)
                        pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                if ROWS >= 112:
                    if am == 112:
                        src_112: pl.Tile[[112, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([112, 256], pl.FP32, target_memory=pl.Mem.Acc)
                        dst_112: pl.Tile[[112, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([112, 128], pl.BF16, target_memory=pl.Mem.Vec)
                        frag_112 = pl.tile.slice(src_112, [112, 128], [0, 0])
                        pl.tpush_to_aiv(frag_112, split=0, dst=dst_112, aiv_subblockid=0)
                        pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                        frag_112 = pl.tile.slice(src_112, [112, 128], [0, 128])
                        pl.tpush_to_aiv(frag_112, split=0, dst=dst_112, aiv_subblockid=1)
                        pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                if ROWS >= 128:
                    if am == 128:
                        src_128: pl.Tile[[128, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([128, 256], pl.FP32, target_memory=pl.Mem.Acc)
                        dst_128: pl.Tile[[128, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([128, 128], pl.BF16, target_memory=pl.Mem.Vec)
                        frag_128 = pl.tile.slice(src_128, [128, 128], [0, 0])
                        pl.tpush_to_aiv(frag_128, split=0, dst=dst_128, aiv_subblockid=0)
                        pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                        frag_128 = pl.tile.slice(src_128, [128, 128], [0, 128])
                        pl.tpush_to_aiv(frag_128, split=0, dst=dst_128, aiv_subblockid=1)
                        pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                if ROWS >= 144:
                    if am == 144:
                        src_144: pl.Tile[[144, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([144, 256], pl.FP32, target_memory=pl.Mem.Acc)
                        dst_144: pl.Tile[[144, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([144, 128], pl.BF16, target_memory=pl.Mem.Vec)
                        frag_144 = pl.tile.slice(src_144, [144, 128], [0, 0])
                        pl.tpush_to_aiv(frag_144, split=0, dst=dst_144, aiv_subblockid=0)
                        pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                        frag_144 = pl.tile.slice(src_144, [144, 128], [0, 128])
                        pl.tpush_to_aiv(frag_144, split=0, dst=dst_144, aiv_subblockid=1)
                        pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                if ROWS >= 160:
                    if am == 160:
                        src_160: pl.Tile[[160, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([160, 256], pl.FP32, target_memory=pl.Mem.Acc)
                        dst_160: pl.Tile[[160, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([160, 128], pl.BF16, target_memory=pl.Mem.Vec)
                        frag_160 = pl.tile.slice(src_160, [160, 128], [0, 0])
                        pl.tpush_to_aiv(frag_160, split=0, dst=dst_160, aiv_subblockid=0)
                        pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                        frag_160 = pl.tile.slice(src_160, [160, 128], [0, 128])
                        pl.tpush_to_aiv(frag_160, split=0, dst=dst_160, aiv_subblockid=1)
                        pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                if ROWS >= 176:
                    if am == 176:
                        src_176: pl.Tile[[176, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([176, 256], pl.FP32, target_memory=pl.Mem.Acc)
                        dst_176: pl.Tile[[176, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([176, 128], pl.BF16, target_memory=pl.Mem.Vec)
                        frag_176 = pl.tile.slice(src_176, [176, 128], [0, 0])
                        pl.tpush_to_aiv(frag_176, split=0, dst=dst_176, aiv_subblockid=0)
                        pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                        frag_176 = pl.tile.slice(src_176, [176, 128], [0, 128])
                        pl.tpush_to_aiv(frag_176, split=0, dst=dst_176, aiv_subblockid=1)
                        pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                if ROWS >= 192:
                    if am == 192:
                        src_192: pl.Tile[[192, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([192, 256], pl.FP32, target_memory=pl.Mem.Acc)
                        dst_192: pl.Tile[[192, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([192, 128], pl.BF16, target_memory=pl.Mem.Vec)
                        frag_192 = pl.tile.slice(src_192, [192, 128], [0, 0])
                        pl.tpush_to_aiv(frag_192, split=0, dst=dst_192, aiv_subblockid=0)
                        pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                        frag_192 = pl.tile.slice(src_192, [192, 128], [0, 128])
                        pl.tpush_to_aiv(frag_192, split=0, dst=dst_192, aiv_subblockid=1)
                        pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                if ROWS >= 208:
                    if am == 208:
                        src_208: pl.Tile[[208, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([208, 256], pl.FP32, target_memory=pl.Mem.Acc)
                        dst_208: pl.Tile[[208, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([208, 128], pl.BF16, target_memory=pl.Mem.Vec)
                        frag_208 = pl.tile.slice(src_208, [208, 128], [0, 0])
                        pl.tpush_to_aiv(frag_208, split=0, dst=dst_208, aiv_subblockid=0)
                        pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                        frag_208 = pl.tile.slice(src_208, [208, 128], [0, 128])
                        pl.tpush_to_aiv(frag_208, split=0, dst=dst_208, aiv_subblockid=1)
                        pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                if ROWS >= 224:
                    if am == 224:
                        src_224: pl.Tile[[224, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([224, 256], pl.FP32, target_memory=pl.Mem.Acc)
                        dst_224: pl.Tile[[224, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([224, 128], pl.BF16, target_memory=pl.Mem.Vec)
                        frag_224 = pl.tile.slice(src_224, [224, 128], [0, 0])
                        pl.tpush_to_aiv(frag_224, split=0, dst=dst_224, aiv_subblockid=0)
                        pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                        frag_224 = pl.tile.slice(src_224, [224, 128], [0, 128])
                        pl.tpush_to_aiv(frag_224, split=0, dst=dst_224, aiv_subblockid=1)
                        pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                if ROWS >= 240:
                    if am == 240:
                        src_240: pl.Tile[[240, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([240, 256], pl.FP32, target_memory=pl.Mem.Acc)
                        dst_240: pl.Tile[[240, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([240, 128], pl.BF16, target_memory=pl.Mem.Vec)
                        frag_240 = pl.tile.slice(src_240, [240, 128], [0, 0])
                        pl.tpush_to_aiv(frag_240, split=0, dst=dst_240, aiv_subblockid=0)
                        pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                        frag_240 = pl.tile.slice(src_240, [240, 128], [0, 128])
                        pl.tpush_to_aiv(frag_240, split=0, dst=dst_240, aiv_subblockid=1)
                        pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                if ROWS >= 256:
                    if am == 256:
                        src_256: pl.Tile[[256, 256], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc] = pl.tile.create([256, 256], pl.FP32, target_memory=pl.Mem.Acc)
                        dst_256: pl.Tile[[256, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create([256, 128], pl.BF16, target_memory=pl.Mem.Vec)
                        frag_256 = pl.tile.slice(src_256, [256, 128], [0, 0])
                        pl.tpush_to_aiv(frag_256, split=0, dst=dst_256, aiv_subblockid=0)
                        pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                        frag_256 = pl.tile.slice(src_256, [256, 128], [0, 128])
                        pl.tpush_to_aiv(frag_256, split=0, dst=dst_256, aiv_subblockid=1)
                        pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 5, core_type=pl.KernelType.AIC)

    if fused or not run_wv:
        for panel in pl.range(worker, WORKERS, pl.tile.get_block_num()):
            col = panel * 160
            # Alias the loaded int16 ob_pairs as a logical E8M0 scale tile in the same L1 slot.
            ob_pairs: pl.Tile[[128, 160], pl.INT16, pl.MemRef("weight_pairs"), pl.Mem.Mat] = pl.load(
                wos, [0, col], [128, 160], target_memory=pl.Mem.Mat
            )
            pl.tile.set_validshape(ob_pairs, 128, 160)
            if fused:
                if active > OB_ROWS:
                    pl.system.wait_intra_block(9, pipe=pl.PipeType.MTE2)
                    pl.system.wait_intra_block(25, pipe=pl.PipeType.MTE2)
                else:
                    pl.system.wait_intra_block(10, pipe=pl.PipeType.MTE2)
                    pl.system.wait_intra_block(26, pipe=pl.PipeType.MTE2)
            ob_sb: pl.Tile[[256, 160], pl.FP8E8M0, pl.MemRef("weight_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([256, 160], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            for row in pl.range(0, active, OB_ROWS):
                band = pl.tensor.view(ms, [OB_ROWS // 16, 4096], offsets=[row // 16, 0])
                obs = pl.tensor.view(band, [OB_ROWS, 256], layout=pl.MX_A_ZZ)
                live = pl.min(OB_ROWS, active - row)
                ob_sa_read: pl.Tile[[OB_ROWS, 256], pl.FP8E8M0, pl.MemRef("x_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, 0], [OB_ROWS, 256], target_memory=pl.Mem.Mat)
                ob_acc_raw: pl.Tile[[OB_ROWS, 160], pl.FP32, pl.MemRef("wv_acc"), pl.Mem.Acc, pl.TileView(compact=pl.CompactMode.normal)] = pl.create_tile([OB_ROWS, 160], dtype=pl.FP32, target_memory=pl.Mem.Acc, compact=True)
                ob_acc = pl.set_validshape(ob_acc_raw, pl.min((live + 15) // 16 * 16, OB_ROWS), 160)
                # Keep the longer O-B loop rolled to limit scalar register pressure.
                if row > 0:
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 4, core_type=pl.KernelType.AIC)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 4, core_type=pl.KernelType.AIC)
                for tick in pl.range(35):
                    if tick < 32 and (row == 0 or tick >= 3):
                        write = (row // OB_ROWS * 32 + tick) % 3
                        if tick >= 3:
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                        if fused:
                            k = (panel * 256 + tick * 256) % 8192
                        else:
                            k = tick * 256
                        ob_a_in: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(mid, [row, k], [OB_ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                        pl.tile.set_validshape(ob_a_in, OB_ROWS, 256)
                        if row > 0 or tick >= 3:
                            ob_b_in: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(wo, [col, k], [160, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_b_in, 160, 256)
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                    if tick >= 3:
                        step = tick - 3
                        read = (row // OB_ROWS * 32 + step) % 3
                        if fused:
                            ks = (panel * 8 + step * 8) % 256
                        else:
                            ks = step * 8
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                        ob_a_read: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([OB_ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        ob_b_read: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                        ob_a_read = pl.set_validshape(ob_a_read, (live + 15) // 16 * 16, 256)
                        ob_bt = pl.tile.transpose_view(ob_b_read)
                        for half in pl.unroll(2):
                            bank = half
                            if step * 2 + half >= 2:
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                            ob_left: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("proj_left", slots=2)[bank], pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, half * 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                            ob_ls: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("proj_ls", slots=2)[bank], pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, ks + half * 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                            ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(ob_bt, half * 128, 0, [128, 160], target_memory=pl.Mem.Right)
                            ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + half * 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                            if half == 1 and step + 3 < 32:
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                            if step * 2 + half == 0:
                                ob_acc = pl.matmul_mx(ob_left, ob_ls, ob_right, ob_rs)
                            else:
                                ob_acc = pl.matmul_mx_acc(ob_acc, ob_left, ob_ls, ob_right, ob_rs)
                            if step * 2 + half + 2 < 64:
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                        if step == 29 and row == 0 and OB_ROWS < active:
                            pl.system.wait_intra_block(10, pipe=pl.PipeType.MTE2)
                            pl.system.wait_intra_block(26, pipe=pl.PipeType.MTE2)
                        if step >= 29 and row + OB_ROWS < active:
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
                            next_k2 = (panel + step - 29) % 32 * 256
                            ob_next_a: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.load(mid, [row + OB_ROWS, next_k2], [OB_ROWS, 256], valid_shape=[pl.min(OB_ROWS, active - row - OB_ROWS), 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_next_a, OB_ROWS, 256)
                            ob_next_b: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.load(wo, [col, next_k2], [160, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_next_b, 160, 256)
                            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                valid = pl.set_validshape(ob_acc, live, 160)
                y = pl.store(valid, [row, col], y)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 5, core_type=pl.KernelType.AIC)
        # FIX-to-M protects accumulator reuse, but only FIX-to-S delays task completion.
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
    return y


@pl.jit.incore(level=pl.Level.AIV)
def _tail_vector(
    mid: pl.InOut[pl.Tensor], ms: pl.InOut[pl.Tensor], active: pl.Scalar[pl.INDEX],
    fused: pl.constexpr, ROWS: pl.constexpr, OB_ROWS: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    worker = pl.tile.get_block_idx()
    lane = pl.tile.get_subblock_idx()
    # FIX addresses peer UB directly. Keep every vector buffer inside
    # one allocation so the mailbox starts at the same base on both cores.
    pool = pl.tile.create([1, ROWS * 198], pl.BF16, target_memory=pl.Mem.Vec)
    mailbox = pl.tile.reshape(pl.tile.slice(pool, [1, ROWS * 128], [0, 0]), [ROWS, 128])
    raw_q = pl.tile.slice(pool, [1, ROWS * 64], [0, ROWS * 128])
    raw_s = pl.tile.slice(pool, [1, ROWS * 2], [0, ROWS * 192])
    raw_c = pl.tile.slice(pool, [1, ROWS * 4], [0, ROWS * 194])
    quant = pl.tile.reinterpret_view(raw_q, pl.INT8, shape=[ROWS * 128])
    pairs = pl.tile.reinterpret_view(raw_s, pl.UINT16, shape=[ROWS * 2])
    codes_tmp = pl.tile.reinterpret_view(raw_c, pl.UINT16, shape=[ROWS * 4])
    for panel in pl.range(worker, WORKERS, pl.tile.get_block_num()):
        for row in pl.range(0, active, ROWS):
            live = pl.min(ROWS, active - row)
            pl.system.wait_intra_block(1, pipe=pl.PipeType.V)
            pl.tile.mark_remote_written(mailbox)
            q, codes = _quant_panel(ROWS, mailbox, live, quant, pairs, codes_tmp, True, False)
            if row + ROWS < active or panel + pl.tile.get_block_num() < WORKERS:
                pl.system.set_intra_block(2, pipe=pl.PipeType.V)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            q_live = pl.set_validshape(q, live, 128)
            s_live = pl.set_validshape(codes, (live + 15) // 16, 64)
            mid = pl.store(q_live, [row, panel * 256 + lane * 128], mid)
            ms = pl.store(s_live, [row // 16, panel * 128 + lane * 64], ms)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            if row + ROWS == OB_ROWS and active > OB_ROWS:
                pl.system.syncall(core_type=pl.KernelType.AIV)
                pl.system.set_intra_block(9, pipe=pl.PipeType.MTE3)
    if fused:
        pl.system.syncall(core_type=pl.KernelType.AIV)
        pl.system.set_intra_block(10, pipe=pl.PipeType.MTE3)
    return mid, ms


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _tail_group(
    x: pl.Tensor, xs: pl.Tensor, wv: pl.Tensor, wvs: pl.Tensor,
    mid: pl.InOut[pl.Tensor], ms: pl.InOut[pl.Tensor], active: pl.Scalar[pl.INDEX],
    wo: pl.Tensor, wos: pl.Tensor, y: pl.Out[pl.Tensor], fused: pl.constexpr,
    run_wv: pl.constexpr, ROWS: pl.constexpr, OB_ROWS: pl.constexpr,
):
    y = _tail_cube(x, xs, wv, wvs, mid, ms, active, wo, wos, y, fused, run_wv, ROWS, OB_ROWS)
    mid, ms = _tail_vector(mid, ms, active, fused, ROWS, OB_ROWS)
    return mid, ms, y


@pl.jit.inline(auto_scope=False)
def _tail_pipeline(x: pl.Tensor, xs: pl.Tensor, wv: pl.Tensor, wvs: pl.Tensor, mid: pl.Tensor, ms: pl.Tensor,
        active: pl.Scalar[pl.INDEX], wo: pl.Tensor, wos: pl.Tensor, y: pl.Tensor, fused: pl.constexpr,
        run_wv: pl.constexpr, deps: pl.Array[1, pl.TASK_ID], dep_count: pl.constexpr,
        ROWS: pl.constexpr, OB_ROWS: pl.constexpr):
    """Requantize grouped Wv panels and optionally consume them in the same mixed launch."""
    with pl.spmd(pl.system.available_cluster_count(), sync_start=fused, name_hint="mx_o_projection",
                 deps=[deps[i] for i in range(dep_count)]) as ready:
        if run_wv:
            mid, ms, y = _tail_group(x, xs, wv, wvs, mid, ms, active, wo, wos, y, fused, run_wv, ROWS, OB_ROWS)
        else:
            y = _tail_cube(x, xs, wv, wvs, mid, ms, active, wo, wos, y, fused, run_wv, ROWS, OB_ROWS)
    return ready


@pl.jit.incore(level=pl.Level.AIC)
def _pre_cube(
    x: pl.Tensor, scale_storage: pl.Tensor, wv: pl.Tensor, wvs: pl.Tensor,
    mid: pl.InOut[pl.Tensor], ms: pl.InOut[pl.Tensor], active: pl.Scalar[pl.INDEX],
    wo: pl.Tensor, wos: pl.Tensor, y: pl.Out[pl.Tensor], fused: pl.constexpr,
    run_wv: pl.constexpr, ROWS: pl.constexpr, OB_ROWS: pl.constexpr,
):
    """Issue grouped Wv and O-B. FIX writes BF16 directly to the two vector lanes."""
    worker = pl.tile.get_block_idx()
    if run_wv:
        xs = pl.tensor.view(scale_storage, [512, pl.tensor.dim(scale_storage, 0) // 512])
        weight = pl.tensor.view(wv, [LOCAL_O_WIDTH, 4096])
        scales = pl.tensor.view(wvs, [512, 1024])
        mailbox: pl.Tile[[ROWS, 128], pl.BF16, pl.MemRef("projection_ub"), pl.Mem.Vec] = pl.tile.create(
            [ROWS, 128], pl.BF16, target_memory=pl.Mem.Vec
        )
        for panel in pl.range(worker, WORKERS, pl.tile.get_block_num()):
            group = panel // 4
            col = panel * 256
            # ND int16 scale pairs land in L1 in the same byte order as MX_B_NN.
            pairs: pl.Tile[[64, 256], pl.INT16, pl.MemRef("weight_pairs"), pl.Mem.Mat] = pl.load(
                scales, [group * 64, panel % 4 * 256], [64, 256], target_memory=pl.Mem.Mat
            )
            pl.tile.set_validshape(pairs, 64, 256)
            sb: pl.Tile[[128, 256], pl.FP8E8M0, pl.MemRef("weight_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([128, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
            pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
            for row in pl.range(0, active, ROWS):
                if (row // ROWS) % 2 == 0:
                    live = pl.min(ROWS, active - row)
                    if live <= 16:
                        tail_mailbox = pl.tile.slice(mailbox, [16, 128], [0, 0])
                        short_acc0 = pl.create_tile([16, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        short_acc1 = pl.create_tile([16, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        # Prefetch three K=256 L1 tiles. Each feeds two alternating K=128
                        # L0 banks. Only signal reuse when another iteration owns the slot.
                        for tick in pl.range(19):
                            if tick < 16:
                                write = (tick + (row // ROWS * 1)) % 3
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                                if tick == 0:
                                    # DeepInfer packs adjacent K32 exponents into one INT16.
                                    # ND-to-NZ of [K/64, M] produces the MX-A scale bytes in L1.
                                    xp: pl.Tile[[64, ROWS], pl.INT16, pl.MemRef("x_pairs0"), pl.Mem.Mat] = pl.load(
                                        xs, [group * 64, row], [64, ROWS], valid_shape=[64, live], target_memory=pl.Mem.Mat
                                    )
                                    pl.tile.set_validshape(xp, 64, ROWS)
                                k = tick * 256
                                a_in: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(x, [row, group * 4096 + k], [ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(a_in, ROWS, 256)
                                b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(weight, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(b_in, 256, 256)
                                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                            if tick >= 3:
                                sa_read: pl.Tile[[ROWS, 128], pl.FP8E8M0, pl.MemRef("x_pairs0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                                step = tick - 3
                                read = (step + (row // ROWS * 1)) % 3
                                ks = step * 8
                                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                                a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                bt = pl.tile.transpose_view(b_read)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                short_left0: pl.Tile[[16, 128], pl.FP8E4M3FN, pl.MemRef("wv_left0"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 0, [16, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                                short_ls0: pl.Tile[[16, 4], pl.FP8E8M0, pl.MemRef("wv_ls0"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 0, [16, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    short_acc0 = pl.matmul_mx(short_left0, short_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    short_acc0 = pl.matmul_mx_acc(short_acc0, short_left0, short_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                short_left1: pl.Tile[[16, 128], pl.FP8E4M3FN, pl.MemRef("wv_left1"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 128, [16, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                                short_ls1: pl.Tile[[16, 4], pl.FP8E8M0, pl.MemRef("wv_ls1"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 4, [16, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(2, pipe=pl.PipeType.FIX)
                                    short_acc0 = pl.matmul_mx_acc(short_acc0, short_left1, short_ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(short_acc0, split=0, dst=tail_mailbox, aiv_subblockid=0, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                                else:
                                    short_acc0 = pl.matmul_mx_acc(short_acc0, short_left1, short_ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    short_acc1 = pl.matmul_mx(short_left0, short_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    short_acc1 = pl.matmul_mx_acc(short_acc1, short_left0, short_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(18, pipe=pl.PipeType.FIX)
                                    short_acc1 = pl.matmul_mx_acc(short_acc1, short_left1, short_ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(short_acc1, split=0, dst=tail_mailbox, aiv_subblockid=1, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                                else:
                                    short_acc1 = pl.matmul_mx_acc(short_acc1, short_left1, short_ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    elif live <= 80:
                        mid_mailbox = pl.tile.slice(mailbox, [80, 128], [0, 0])
                        medium_acc0 = pl.create_tile([80, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        medium_acc1 = pl.create_tile([80, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        # Prefetch three K=256 L1 tiles. Each feeds two alternating K=128
                        # L0 banks. Only signal reuse when another iteration owns the slot.
                        for tick in pl.range(19):
                            if tick < 16:
                                write = (tick + (row // ROWS * 1)) % 3
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                                if tick == 0:
                                    # DeepInfer packs adjacent K32 exponents into one INT16.
                                    # ND-to-NZ of [K/64, M] produces the MX-A scale bytes in L1.
                                    xp: pl.Tile[[64, ROWS], pl.INT16, pl.MemRef("x_pairs0"), pl.Mem.Mat] = pl.load(
                                        xs, [group * 64, row], [64, ROWS], valid_shape=[64, live], target_memory=pl.Mem.Mat
                                    )
                                    pl.tile.set_validshape(xp, 64, ROWS)
                                k = tick * 256
                                a_in: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(x, [row, group * 4096 + k], [ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(a_in, ROWS, 256)
                                b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(weight, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(b_in, 256, 256)
                                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                            if tick >= 3:
                                sa_read: pl.Tile[[ROWS, 128], pl.FP8E8M0, pl.MemRef("x_pairs0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                                step = tick - 3
                                read = (step + (row // ROWS * 1)) % 3
                                ks = step * 8
                                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                                a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                bt = pl.tile.transpose_view(b_read)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                medium_left0: pl.Tile[[80, 128], pl.FP8E4M3FN, pl.MemRef("wv_left0"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 0, [80, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                                medium_ls0: pl.Tile[[80, 4], pl.FP8E8M0, pl.MemRef("wv_ls0"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 0, [80, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    medium_acc0 = pl.matmul_mx(medium_left0, medium_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    medium_acc0 = pl.matmul_mx_acc(medium_acc0, medium_left0, medium_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                medium_left1: pl.Tile[[80, 128], pl.FP8E4M3FN, pl.MemRef("wv_left1"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 128, [80, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                                medium_ls1: pl.Tile[[80, 4], pl.FP8E8M0, pl.MemRef("wv_ls1"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 4, [80, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(2, pipe=pl.PipeType.FIX)
                                    medium_acc0 = pl.matmul_mx_acc(medium_acc0, medium_left1, medium_ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(medium_acc0, split=0, dst=mid_mailbox, aiv_subblockid=0, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                                else:
                                    medium_acc0 = pl.matmul_mx_acc(medium_acc0, medium_left1, medium_ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    medium_acc1 = pl.matmul_mx(medium_left0, medium_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    medium_acc1 = pl.matmul_mx_acc(medium_acc1, medium_left0, medium_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(18, pipe=pl.PipeType.FIX)
                                    medium_acc1 = pl.matmul_mx_acc(medium_acc1, medium_left1, medium_ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(medium_acc1, split=0, dst=mid_mailbox, aiv_subblockid=1, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                                else:
                                    medium_acc1 = pl.matmul_mx_acc(medium_acc1, medium_left1, medium_ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    else:
                        acc0 = pl.create_tile([ROWS, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        acc1 = pl.create_tile([ROWS, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        # Prefetch three K=256 L1 tiles. Each feeds two alternating K=128
                        # L0 banks. Only signal reuse when another iteration owns the slot.
                        for tick in pl.range(19):
                            if tick < 16:
                                write = (tick + (row // ROWS * 1)) % 3
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                                if tick == 0:
                                    # DeepInfer packs adjacent K32 exponents into one INT16.
                                    # ND-to-NZ of [K/64, M] produces the MX-A scale bytes in L1.
                                    xp: pl.Tile[[64, ROWS], pl.INT16, pl.MemRef("x_pairs0"), pl.Mem.Mat] = pl.load(
                                        xs, [group * 64, row], [64, ROWS], valid_shape=[64, live], target_memory=pl.Mem.Mat
                                    )
                                    pl.tile.set_validshape(xp, 64, ROWS)
                                k = tick * 256
                                a_in: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(x, [row, group * 4096 + k], [ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(a_in, ROWS, 256)
                                b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(weight, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(b_in, 256, 256)
                                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                            if tick >= 3:
                                sa_read: pl.Tile[[ROWS, 128], pl.FP8E8M0, pl.MemRef("x_pairs0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                                step = tick - 3
                                read = (step + (row // ROWS * 1)) % 3
                                ks = step * 8
                                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                                a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                bt = pl.tile.transpose_view(b_read)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                left0: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left0"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 0, [ROWS, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                                ls0: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls0"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    acc0 = pl.matmul_mx(left0, ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    acc0 = pl.matmul_mx_acc(acc0, left0, ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                left1: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left1"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 128, [ROWS, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                                ls1: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls1"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 4, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(2, pipe=pl.PipeType.FIX)
                                    acc0 = pl.matmul_mx_acc(acc0, left1, ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(acc0, split=0, dst=mailbox, aiv_subblockid=0, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                                else:
                                    acc0 = pl.matmul_mx_acc(acc0, left1, ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    acc1 = pl.matmul_mx(left0, ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    acc1 = pl.matmul_mx_acc(acc1, left0, ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(18, pipe=pl.PipeType.FIX)
                                    acc1 = pl.matmul_mx_acc(acc1, left1, ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(acc1, split=0, dst=mailbox, aiv_subblockid=1, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                                else:
                                    acc1 = pl.matmul_mx_acc(acc1, left1, ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                else:
                    live = pl.min(ROWS, active - row)
                    if live <= 16:
                        tail_mailbox = pl.tile.slice(mailbox, [16, 128], [0, 0])
                        short_acc0 = pl.create_tile([16, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        short_acc1 = pl.create_tile([16, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        # Prefetch three K=256 L1 tiles. Each feeds two alternating K=128
                        # L0 banks. Only signal reuse when another iteration owns the slot.
                        for tick in pl.range(19):
                            if tick < 16:
                                write = (tick + (row // ROWS * 1)) % 3
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                                if tick == 0:
                                    # DeepInfer packs adjacent K32 exponents into one INT16.
                                    # ND-to-NZ of [K/64, M] produces the MX-A scale bytes in L1.
                                    xp: pl.Tile[[64, ROWS], pl.INT16, pl.MemRef("x_pairs1"), pl.Mem.Mat] = pl.load(
                                        xs, [group * 64, row], [64, ROWS], valid_shape=[64, live], target_memory=pl.Mem.Mat
                                    )
                                    pl.tile.set_validshape(xp, 64, ROWS)
                                k = tick * 256
                                a_in: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(x, [row, group * 4096 + k], [ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(a_in, ROWS, 256)
                                b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(weight, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(b_in, 256, 256)
                                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                            if tick >= 3:
                                sa_read: pl.Tile[[ROWS, 128], pl.FP8E8M0, pl.MemRef("x_pairs1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                                step = tick - 3
                                read = (step + (row // ROWS * 1)) % 3
                                ks = step * 8
                                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                                a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                bt = pl.tile.transpose_view(b_read)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                short_left0: pl.Tile[[16, 128], pl.FP8E4M3FN, pl.MemRef("wv_left0"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 0, [16, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                                short_ls0: pl.Tile[[16, 4], pl.FP8E8M0, pl.MemRef("wv_ls0"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 0, [16, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    short_acc0 = pl.matmul_mx(short_left0, short_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    short_acc0 = pl.matmul_mx_acc(short_acc0, short_left0, short_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                short_left1: pl.Tile[[16, 128], pl.FP8E4M3FN, pl.MemRef("wv_left1"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 128, [16, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                                short_ls1: pl.Tile[[16, 4], pl.FP8E8M0, pl.MemRef("wv_ls1"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 4, [16, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(2, pipe=pl.PipeType.FIX)
                                    short_acc0 = pl.matmul_mx_acc(short_acc0, short_left1, short_ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(short_acc0, split=0, dst=tail_mailbox, aiv_subblockid=0, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                                else:
                                    short_acc0 = pl.matmul_mx_acc(short_acc0, short_left1, short_ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    short_acc1 = pl.matmul_mx(short_left0, short_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    short_acc1 = pl.matmul_mx_acc(short_acc1, short_left0, short_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(18, pipe=pl.PipeType.FIX)
                                    short_acc1 = pl.matmul_mx_acc(short_acc1, short_left1, short_ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(short_acc1, split=0, dst=tail_mailbox, aiv_subblockid=1, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                                else:
                                    short_acc1 = pl.matmul_mx_acc(short_acc1, short_left1, short_ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    elif live <= 80:
                        mid_mailbox = pl.tile.slice(mailbox, [80, 128], [0, 0])
                        medium_acc0 = pl.create_tile([80, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        medium_acc1 = pl.create_tile([80, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        # Prefetch three K=256 L1 tiles. Each feeds two alternating K=128
                        # L0 banks. Only signal reuse when another iteration owns the slot.
                        for tick in pl.range(19):
                            if tick < 16:
                                write = (tick + (row // ROWS * 1)) % 3
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                                if tick == 0:
                                    # DeepInfer packs adjacent K32 exponents into one INT16.
                                    # ND-to-NZ of [K/64, M] produces the MX-A scale bytes in L1.
                                    xp: pl.Tile[[64, ROWS], pl.INT16, pl.MemRef("x_pairs1"), pl.Mem.Mat] = pl.load(
                                        xs, [group * 64, row], [64, ROWS], valid_shape=[64, live], target_memory=pl.Mem.Mat
                                    )
                                    pl.tile.set_validshape(xp, 64, ROWS)
                                k = tick * 256
                                a_in: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(x, [row, group * 4096 + k], [ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(a_in, ROWS, 256)
                                b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(weight, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(b_in, 256, 256)
                                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                            if tick >= 3:
                                sa_read: pl.Tile[[ROWS, 128], pl.FP8E8M0, pl.MemRef("x_pairs1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                                step = tick - 3
                                read = (step + (row // ROWS * 1)) % 3
                                ks = step * 8
                                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                                a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                bt = pl.tile.transpose_view(b_read)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                medium_left0: pl.Tile[[80, 128], pl.FP8E4M3FN, pl.MemRef("wv_left0"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 0, [80, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                                medium_ls0: pl.Tile[[80, 4], pl.FP8E8M0, pl.MemRef("wv_ls0"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 0, [80, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    medium_acc0 = pl.matmul_mx(medium_left0, medium_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    medium_acc0 = pl.matmul_mx_acc(medium_acc0, medium_left0, medium_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                medium_left1: pl.Tile[[80, 128], pl.FP8E4M3FN, pl.MemRef("wv_left1"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 128, [80, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                                medium_ls1: pl.Tile[[80, 4], pl.FP8E8M0, pl.MemRef("wv_ls1"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 4, [80, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(2, pipe=pl.PipeType.FIX)
                                    medium_acc0 = pl.matmul_mx_acc(medium_acc0, medium_left1, medium_ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(medium_acc0, split=0, dst=mid_mailbox, aiv_subblockid=0, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                                else:
                                    medium_acc0 = pl.matmul_mx_acc(medium_acc0, medium_left1, medium_ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    medium_acc1 = pl.matmul_mx(medium_left0, medium_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    medium_acc1 = pl.matmul_mx_acc(medium_acc1, medium_left0, medium_ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(18, pipe=pl.PipeType.FIX)
                                    medium_acc1 = pl.matmul_mx_acc(medium_acc1, medium_left1, medium_ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(medium_acc1, split=0, dst=mid_mailbox, aiv_subblockid=1, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                                else:
                                    medium_acc1 = pl.matmul_mx_acc(medium_acc1, medium_left1, medium_ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    else:
                        acc0 = pl.create_tile([ROWS, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        acc1 = pl.create_tile([ROWS, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        # Prefetch three K=256 L1 tiles. Each feeds two alternating K=128
                        # L0 banks. Only signal reuse when another iteration owns the slot.
                        for tick in pl.range(19):
                            if tick < 16:
                                write = (tick + (row // ROWS * 1)) % 3
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                                if tick == 0:
                                    # DeepInfer packs adjacent K32 exponents into one INT16.
                                    # ND-to-NZ of [K/64, M] produces the MX-A scale bytes in L1.
                                    xp: pl.Tile[[64, ROWS], pl.INT16, pl.MemRef("x_pairs1"), pl.Mem.Mat] = pl.load(
                                        xs, [group * 64, row], [64, ROWS], valid_shape=[64, live], target_memory=pl.Mem.Mat
                                    )
                                    pl.tile.set_validshape(xp, 64, ROWS)
                                k = tick * 256
                                a_in: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(x, [row, group * 4096 + k], [ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(a_in, ROWS, 256)
                                b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(weight, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(b_in, 256, 256)
                                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                            if tick >= 3:
                                sa_read: pl.Tile[[ROWS, 128], pl.FP8E8M0, pl.MemRef("x_pairs1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                                step = tick - 3
                                read = (step + (row // ROWS * 1)) % 3
                                ks = step * 8
                                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                                a_read: pl.Tile[[ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                bt = pl.tile.transpose_view(b_read)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                left0: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left0"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 0, [ROWS, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                                ls0: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls0"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 0, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    acc0 = pl.matmul_mx(left0, ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    acc0 = pl.matmul_mx_acc(acc0, left0, ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                left1: pl.Tile[[ROWS, 128], pl.FP8E4M3FN, pl.MemRef("wv_left1"), pl.Mem.Left] = pl.tile.extract(a_read, 0, 128, [ROWS, 128], target_memory=pl.Mem.Left)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                                ls1: pl.Tile[[ROWS, 4], pl.FP8E8M0, pl.MemRef("wv_ls1"), pl.Mem.LeftScale] = pl.tile.extract(sa_read, 0, step * 8 + 4, [ROWS, 4], target_memory=pl.Mem.LeftScale)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 0, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(2, pipe=pl.PipeType.FIX)
                                    acc0 = pl.matmul_mx_acc(acc0, left1, ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(acc0, split=0, dst=mailbox, aiv_subblockid=0, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(1, pipe=pl.PipeType.FIX)
                                else:
                                    acc0 = pl.matmul_mx_acc(acc0, left1, ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(bt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 0, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                if step == 0:
                                    acc1 = pl.matmul_mx(left0, ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                else:
                                    acc1 = pl.matmul_mx_acc(acc1, left0, ls0, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                                right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(bt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
                                rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(sb, ks + 4, 128, [4, 128], target_memory=pl.Mem.RightScale)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                if step == 15:
                                    if row > 0 or panel != worker:
                                        pl.system.wait_intra_block(18, pipe=pl.PipeType.FIX)
                                    acc1 = pl.matmul_mx_acc(acc1, left1, ls1, right, rs, acc_phase=pl.AccPhase.Final)
                                    pl.tpush_to_aiv(acc1, split=0, dst=mailbox, aiv_subblockid=1, st_phase=pl.STPhase.Final)
                                    pl.system.set_intra_block(17, pipe=pl.PipeType.FIX)
                                else:
                                    acc1 = pl.matmul_mx_acc(acc1, left1, ls1, right, rs, acc_phase=pl.AccPhase.Partial)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
    if fused:
        pl.system.syncall(core_type=pl.KernelType.MIX)
    if fused or not run_wv:
        if ROWS == 128:
            for panel in pl.range(worker, WORKERS, pl.tile.get_block_num()):
                col = panel * 160
                # Alias the loaded int16 ob_pairs as a logical E8M0 scale tile in the same L1 slot.
                ob_pairs: pl.Tile[[128, 160], pl.INT16, pl.MemRef("weight_pairs"), pl.Mem.Mat] = pl.load(
                    wos, [0, col], [128, 160], target_memory=pl.Mem.Mat
                )
                pl.tile.set_validshape(ob_pairs, 128, 160)
                pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIC)
                ob_sb: pl.Tile[[256, 160], pl.FP8E8M0, pl.MemRef("weight_pairs"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([256, 160], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
                for row in pl.range(0, active, OB_ROWS):
                    live = pl.min(OB_ROWS, active - row)
                    if live <= 16:
                        mini_ob_acc = pl.create_tile([16, 160], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        # Keep the longer O-B loop rolled to limit scalar register pressure.
                        for tick in pl.range(35):
                            if tick < 32:
                                if tick == 1:
                                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                                    band = pl.tensor.view(ms, [OB_ROWS // 16, 4096], offsets=[row // 16, 0])
                                    obs = pl.tensor.view(band, [OB_ROWS, 256], layout=pl.MX_A_ZZ)
                                    osa: pl.Tile[[OB_ROWS, 256], pl.FP8E8M0, pl.MemRef("ob_sf"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, 0], [OB_ROWS, 256], target_memory=pl.Mem.Mat)
                                    pl.tile.set_validshape(osa, OB_ROWS, 256)
                                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                                write = (tick + (row // OB_ROWS * 2)) % 3
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                                if fused:
                                    k = (panel * 256 + tick * 256) % 8192
                                else:
                                    k = tick * 256
                                ob_a_in: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(mid, [row, k], [OB_ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(ob_a_in, OB_ROWS, 256)
                                ob_b_in: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(wo, [col, k], [160, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(ob_b_in, 160, 256)
                                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                            if tick >= 3:
                                ob_sa_read: pl.Tile[[OB_ROWS, 256], pl.FP8E8M0, pl.MemRef("ob_sf"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([OB_ROWS, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                                step = tick - 3
                                if tick == 3:
                                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                                read = (step + (row // OB_ROWS * 2)) % 3
                                if fused:
                                    ks = (panel * 8 + step * 8) % 256
                                else:
                                    ks = step * 8
                                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                                ob_a_read: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([OB_ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                ob_b_read: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                ob_bt = pl.tile.transpose_view(ob_b_read)
                                for half in pl.unroll(2):
                                    bank = half
                                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                                    mini_ob_left: pl.Tile[[16, 128], pl.FP8E4M3FN, pl.MemRef("proj_left", slots=2)[bank], pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, half * 128, [16, 128], target_memory=pl.Mem.Left)
                                    ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(ob_bt, half * 128, 0, [128, 160], target_memory=pl.Mem.Right)
                                    mini_ob_ls: pl.Tile[[16, 4], pl.FP8E8M0, pl.MemRef("proj_ls", slots=2)[bank], pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, ks + half * 4, [16, 4], target_memory=pl.Mem.LeftScale)
                                    ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + half * 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                                    if half == 1:
                                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                                    if step * 2 + half == 0:
                                        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                        mini_ob_acc = pl.matmul_mx(mini_ob_left, mini_ob_ls, ob_right, ob_rs)
                                    else:
                                        mini_ob_acc = pl.matmul_mx_acc(mini_ob_acc, mini_ob_left, mini_ob_ls, ob_right, ob_rs)
                                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                        mini_valid = pl.set_validshape(mini_ob_acc, live, 160)
                        y = pl.store(mini_valid, [row, col], y)
                        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                    else:
                        ob_acc = pl.create_tile([OB_ROWS, 160], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        # Keep the longer O-B loop rolled to limit scalar register pressure.
                        for tick in pl.range(35):
                            if tick < 32:
                                if tick == 1:
                                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                                    band = pl.tensor.view(ms, [OB_ROWS // 16, 4096], offsets=[row // 16, 0])
                                    obs = pl.tensor.view(band, [OB_ROWS, 256], layout=pl.MX_A_ZZ)
                                    osa: pl.Tile[[OB_ROWS, 256], pl.FP8E8M0, pl.MemRef("ob_sf"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, 0], [OB_ROWS, 256], target_memory=pl.Mem.Mat)
                                    pl.tile.set_validshape(osa, OB_ROWS, 256)
                                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                                write = (tick + (row // OB_ROWS * 2)) % 3
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                                if fused:
                                    k = (panel * 256 + tick * 256) % 8192
                                else:
                                    k = tick * 256
                                ob_a_in: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(mid, [row, k], [OB_ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(ob_a_in, OB_ROWS, 256)
                                ob_b_in: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(wo, [col, k], [160, 256], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(ob_b_in, 160, 256)
                                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                            if tick >= 3:
                                ob_sa_read: pl.Tile[[OB_ROWS, 256], pl.FP8E8M0, pl.MemRef("ob_sf"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([OB_ROWS, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                                step = tick - 3
                                if tick == 3:
                                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 5, core_type=pl.KernelType.AIC)
                                read = (step + (row // OB_ROWS * 2)) % 3
                                if fused:
                                    ks = (panel * 8 + step * 8) % 256
                                else:
                                    ks = step * 8
                                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                                ob_a_read: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([OB_ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                ob_b_read: pl.Tile[[160, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([160, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                                ob_bt = pl.tile.transpose_view(ob_b_read)
                                for half in pl.unroll(2):
                                    bank = half
                                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                                    ob_left: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("proj_left", slots=2)[bank], pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, half * 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                                    ob_right: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[bank], pl.Mem.Right] = pl.tile.extract(ob_bt, half * 128, 0, [128, 160], target_memory=pl.Mem.Right)
                                    ob_ls: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("proj_ls", slots=2)[bank], pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, ks + half * 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                                    ob_rs: pl.Tile[[4, 160], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[bank], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + half * 4, 0, [4, 160], target_memory=pl.Mem.RightScale)
                                    if half == 1:
                                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, bank, core_type=pl.KernelType.AIC)
                                    if step * 2 + half == 0:
                                        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                                        ob_acc = pl.matmul_mx(ob_left, ob_ls, ob_right, ob_rs)
                                    else:
                                        ob_acc = pl.matmul_mx_acc(ob_acc, ob_left, ob_ls, ob_right, ob_rs)
                                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, bank, core_type=pl.KernelType.AIC)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                        valid = pl.set_validshape(ob_acc, live, 160)
                        y = pl.store(valid, [row, col], y)
                        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 5, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
        else:
            # Stream the two scale halves separately; drain before a short tile
            # switches to a compact accumulator and a masked writeback.
            mt = (active + OB_ROWS - 1) // OB_ROWS
            pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
            for task in pl.range(worker, mt * 20, pl.tile.get_block_num()):
                panel = task % 20
                col = panel * 256
                row = task // 20 * OB_ROWS
                live = pl.min(OB_ROWS, active - row)
                if live < OB_ROWS:
                    pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIC)
                if live == OB_ROWS:
                    ob_acc0 = pl.create_tile([OB_ROWS, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                    ob_acc1 = pl.create_tile([OB_ROWS, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc)

                    # Keep the longer O-B loop rolled to limit scalar register pressure.
                    for local in pl.range(19):
                        tick = 0 + local
                        if local < 16:
                            write = (tick + (task // pl.tile.get_block_num() * 2)) % 3
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                            if local == 0:
                                ob_pairs: pl.Tile[[64, 256], pl.INT16, pl.MemRef("ob_pair_bank0"), pl.Mem.Mat] = pl.load(
                                    wos, [0 * 64, col], [64, 256], target_memory=pl.Mem.Mat
                                )
                                pl.tile.set_validshape(ob_pairs, 64, 256)
                                band = pl.tensor.view(ms, [OB_ROWS // 16, 4096], offsets=[row // 16, 0])
                                obs = pl.tensor.view(band, [OB_ROWS, 256], layout=pl.MX_A_ZZ)
                                osa: pl.Tile[[OB_ROWS, 128], pl.FP8E8M0, pl.MemRef("ob_sf_bank0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, 0 * 128], [OB_ROWS, 128], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(osa, OB_ROWS, 128)
                            if fused:
                                k = (panel * 256 + tick * 256) % 8192
                            else:
                                k = tick * 256
                            ob_a_in: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(mid, [row, k], [OB_ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_a_in, OB_ROWS, 256)
                            ob_b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(wo, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_b_in, 256, 256)
                            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                        if local >= 3:
                            ob_sb: pl.Tile[[128, 256], pl.FP8E8M0, pl.MemRef("ob_pair_bank0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([128, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                            ob_sa_read: pl.Tile[[OB_ROWS, 128], pl.FP8E8M0, pl.MemRef("ob_sf_bank0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([OB_ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                            step = tick - 3
                            read = (step + (task // pl.tile.get_block_num() * 2)) % 3
                            if fused:
                                ks = (panel * 8 + step * 8) % 256
                            else:
                                ks = (local - 3) * 8
                            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                            ob_a_read: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([OB_ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                            ob_b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                            ob_bt = pl.tile.transpose_view(ob_b_read)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            ob_left0: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("obb_left0"), pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 0, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                            ob_ls0: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("obb_ls0"), pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, (local - 3) * 8 + 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0, 0, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            if step == 0:
                                ob_acc0 = pl.matmul_mx(ob_left0, ob_ls0, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            else:
                                ob_acc0 = pl.matmul_mx_acc(ob_acc0, ob_left0, ob_ls0, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            ob_left1: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("obb_left1"), pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                            ob_ls1: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("obb_ls1"), pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, (local - 3) * 8 + 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 0, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            if step == 31:
                                ob_acc0 = pl.matmul_mx_acc(ob_acc0, ob_left1, ob_ls1, ob_right, ob_rs, acc_phase=pl.AccPhase.Final)
                                y = pl.store(ob_acc0, [row, col + 0], y, st_phase=pl.STPhase.Final)
                            else:
                                ob_acc0 = pl.matmul_mx_acc(ob_acc0, ob_left1, ob_ls1, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0, 128, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            if step == 0:
                                ob_acc1 = pl.matmul_mx(ob_left0, ob_ls0, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            else:
                                ob_acc1 = pl.matmul_mx_acc(ob_acc1, ob_left0, ob_ls0, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 128, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            if step == 31:
                                ob_acc1 = pl.matmul_mx_acc(ob_acc1, ob_left1, ob_ls1, ob_right, ob_rs, acc_phase=pl.AccPhase.Final)
                                y = pl.store(ob_acc1, [row, col + 128], y, st_phase=pl.STPhase.Final)
                            else:
                                ob_acc1 = pl.matmul_mx_acc(ob_acc1, ob_left1, ob_ls1, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    for local in pl.range(19):
                        tick = 16 + local
                        if local < 16:
                            write = (tick + (task // pl.tile.get_block_num() * 2)) % 3
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                            if local == 0:
                                ob_pairs: pl.Tile[[64, 256], pl.INT16, pl.MemRef("ob_pair_bank1"), pl.Mem.Mat] = pl.load(
                                    wos, [1 * 64, col], [64, 256], target_memory=pl.Mem.Mat
                                )
                                pl.tile.set_validshape(ob_pairs, 64, 256)
                                band = pl.tensor.view(ms, [OB_ROWS // 16, 4096], offsets=[row // 16, 0])
                                obs = pl.tensor.view(band, [OB_ROWS, 256], layout=pl.MX_A_ZZ)
                                osa: pl.Tile[[OB_ROWS, 128], pl.FP8E8M0, pl.MemRef("ob_sf_bank1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, 1 * 128], [OB_ROWS, 128], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(osa, OB_ROWS, 128)
                            if fused:
                                k = (panel * 256 + tick * 256) % 8192
                            else:
                                k = tick * 256
                            ob_a_in: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(mid, [row, k], [OB_ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_a_in, OB_ROWS, 256)
                            ob_b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(wo, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_b_in, 256, 256)
                            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                        if local >= 3:
                            ob_sb: pl.Tile[[128, 256], pl.FP8E8M0, pl.MemRef("ob_pair_bank1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([128, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                            ob_sa_read: pl.Tile[[OB_ROWS, 128], pl.FP8E8M0, pl.MemRef("ob_sf_bank1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([OB_ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                            step = tick - 3
                            read = (step + (task // pl.tile.get_block_num() * 2)) % 3
                            if fused:
                                ks = (panel * 8 + step * 8) % 256
                            else:
                                ks = (local - 3) * 8
                            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                            ob_a_read: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([OB_ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                            ob_b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                            ob_bt = pl.tile.transpose_view(ob_b_read)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            ob_left0: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("obb_left0"), pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 0, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                            ob_ls0: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("obb_ls0"), pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, (local - 3) * 8 + 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0, 0, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            if step == 0:
                                ob_acc0 = pl.matmul_mx(ob_left0, ob_ls0, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            else:
                                ob_acc0 = pl.matmul_mx_acc(ob_acc0, ob_left0, ob_ls0, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            ob_left1: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("obb_left1"), pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                            ob_ls1: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("obb_ls1"), pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, (local - 3) * 8 + 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 0, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            if step == 31:
                                ob_acc0 = pl.matmul_mx_acc(ob_acc0, ob_left1, ob_ls1, ob_right, ob_rs, acc_phase=pl.AccPhase.Final)
                                y = pl.store(ob_acc0, [row, col + 0], y, st_phase=pl.STPhase.Final)
                            else:
                                ob_acc0 = pl.matmul_mx_acc(ob_acc0, ob_left1, ob_ls1, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0, 128, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            if step == 0:
                                ob_acc1 = pl.matmul_mx(ob_left0, ob_ls0, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            else:
                                ob_acc1 = pl.matmul_mx_acc(ob_acc1, ob_left0, ob_ls0, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 128, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            if step == 31:
                                ob_acc1 = pl.matmul_mx_acc(ob_acc1, ob_left1, ob_ls1, ob_right, ob_rs, acc_phase=pl.AccPhase.Final)
                                y = pl.store(ob_acc1, [row, col + 128], y, st_phase=pl.STPhase.Final)
                            else:
                                ob_acc1 = pl.matmul_mx_acc(ob_acc1, ob_left1, ob_ls1, ob_right, ob_rs, acc_phase=pl.AccPhase.Partial)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                else:
                    short_ob_acc0 = pl.set_validshape(pl.create_tile([OB_ROWS, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc, compact=True), pl.min((live + 15) // 16 * 16, OB_ROWS), 128)
                    short_ob_acc1 = pl.set_validshape(pl.create_tile([OB_ROWS, 128], dtype=pl.FP32, target_memory=pl.Mem.Acc, compact=True), pl.min((live + 15) // 16 * 16, OB_ROWS), 128)

                    # Keep the longer O-B loop rolled to limit scalar register pressure.
                    for local in pl.range(19):
                        tick = 0 + local
                        if local < 16:
                            write = (tick + (task // pl.tile.get_block_num() * 2)) % 3
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                            if local == 0:
                                ob_pairs: pl.Tile[[64, 256], pl.INT16, pl.MemRef("ob_pair_bank0"), pl.Mem.Mat] = pl.load(
                                    wos, [0 * 64, col], [64, 256], target_memory=pl.Mem.Mat
                                )
                                pl.tile.set_validshape(ob_pairs, 64, 256)
                                band = pl.tensor.view(ms, [OB_ROWS // 16, 4096], offsets=[row // 16, 0])
                                obs = pl.tensor.view(band, [OB_ROWS, 256], layout=pl.MX_A_ZZ)
                                osa: pl.Tile[[OB_ROWS, 128], pl.FP8E8M0, pl.MemRef("ob_sf_bank0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, 0 * 128], [OB_ROWS, 128], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(osa, OB_ROWS, 128)
                            if fused:
                                k = (panel * 256 + tick * 256) % 8192
                            else:
                                k = tick * 256
                            ob_a_in: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(mid, [row, k], [OB_ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_a_in, OB_ROWS, 256)
                            ob_b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(wo, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_b_in, 256, 256)
                            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                        if local >= 3:
                            ob_sb: pl.Tile[[128, 256], pl.FP8E8M0, pl.MemRef("ob_pair_bank0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([128, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                            ob_sa_read: pl.Tile[[OB_ROWS, 128], pl.FP8E8M0, pl.MemRef("ob_sf_bank0"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([OB_ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                            step = tick - 3
                            read = (step + (task // pl.tile.get_block_num() * 2)) % 3
                            if fused:
                                ks = (panel * 8 + step * 8) % 256
                            else:
                                ks = (local - 3) * 8
                            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                            ob_a_read: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([OB_ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                            ob_b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                            ob_a_read = pl.set_validshape(ob_a_read, (live + 15) // 16 * 16, 256)
                            ob_bt = pl.tile.transpose_view(ob_b_read)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            short_ob_left0: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("obb_left0"), pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 0, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                            ob_ls0: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("obb_ls0"), pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, (local - 3) * 8 + 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0, 0, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            if step == 0:
                                short_ob_acc0 = pl.matmul_mx(short_ob_left0, ob_ls0, ob_right, ob_rs)
                            else:
                                short_ob_acc0 = pl.matmul_mx_acc(short_ob_acc0, short_ob_left0, ob_ls0, ob_right, ob_rs)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            short_ob_left1: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("obb_left1"), pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                            ob_ls1: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("obb_ls1"), pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, (local - 3) * 8 + 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 0, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            if step == 31:
                                short_ob_acc0 = pl.matmul_mx_acc(short_ob_acc0, short_ob_left1, ob_ls1, ob_right, ob_rs)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                                final0 = pl.set_validshape(short_ob_acc0, live, 128)
                                y = pl.store(final0, [row, col + 0], y)
                                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            else:
                                short_ob_acc0 = pl.matmul_mx_acc(short_ob_acc0, short_ob_left1, ob_ls1, ob_right, ob_rs)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0, 128, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            if step == 0:
                                short_ob_acc1 = pl.matmul_mx(short_ob_left0, ob_ls0, ob_right, ob_rs)
                            else:
                                short_ob_acc1 = pl.matmul_mx_acc(short_ob_acc1, short_ob_left0, ob_ls0, ob_right, ob_rs)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 128, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            if step == 31:
                                short_ob_acc1 = pl.matmul_mx_acc(short_ob_acc1, short_ob_left1, ob_ls1, ob_right, ob_rs)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 1, core_type=pl.KernelType.AIC)
                                final1 = pl.set_validshape(short_ob_acc1, live, 128)
                                y = pl.store(final1, [row, col + 128], y)
                                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 2, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 2, core_type=pl.KernelType.AIC)
                            else:
                                short_ob_acc1 = pl.matmul_mx_acc(short_ob_acc1, short_ob_left1, ob_ls1, ob_right, ob_rs)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                    for local in pl.range(19):
                        tick = 16 + local
                        if local < 16:
                            write = (tick + (task // pl.tile.get_block_num() * 2)) % 3
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write, core_type=pl.KernelType.AIC)
                            if local == 0:
                                ob_pairs: pl.Tile[[64, 256], pl.INT16, pl.MemRef("ob_pair_bank1"), pl.Mem.Mat] = pl.load(
                                    wos, [1 * 64, col], [64, 256], target_memory=pl.Mem.Mat
                                )
                                pl.tile.set_validshape(ob_pairs, 64, 256)
                                band = pl.tensor.view(ms, [OB_ROWS // 16, 4096], offsets=[row // 16, 0])
                                obs = pl.tensor.view(band, [OB_ROWS, 256], layout=pl.MX_A_ZZ)
                                osa: pl.Tile[[OB_ROWS, 128], pl.FP8E8M0, pl.MemRef("ob_sf_bank1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.load(obs, [0, 1 * 128], [OB_ROWS, 128], target_memory=pl.Mem.Mat)
                                pl.tile.set_validshape(osa, OB_ROWS, 128)
                            if fused:
                                k = (panel * 256 + tick * 256) % 8192
                            else:
                                k = tick * 256
                            ob_a_in: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[write], pl.Mem.Mat] = pl.load(mid, [row, k], [OB_ROWS, 256], valid_shape=[live, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_a_in, OB_ROWS, 256)
                            ob_b_in: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[write], pl.Mem.Mat] = pl.load(wo, [col, k], [256, 256], target_memory=pl.Mem.Mat)
                            pl.tile.set_validshape(ob_b_in, 256, 256)
                            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write, core_type=pl.KernelType.AIC)
                        if local >= 3:
                            ob_sb: pl.Tile[[128, 256], pl.FP8E8M0, pl.MemRef("ob_pair_bank1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.col_major, fractal=32)] = pl.tile.create([128, 256], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                            ob_sa_read: pl.Tile[[OB_ROWS, 128], pl.FP8E8M0, pl.MemRef("ob_sf_bank1"), pl.Mem.Mat, pl.TileView(blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.row_major, fractal=32)] = pl.tile.create([OB_ROWS, 128], pl.FP8E8M0, target_memory=pl.Mem.Mat)
                            step = tick - 3
                            read = (step + (task // pl.tile.get_block_num() * 2)) % 3
                            if fused:
                                ks = (panel * 8 + step * 8) % 256
                            else:
                                ks = (local - 3) * 8
                            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read, core_type=pl.KernelType.AIC)
                            ob_a_read: pl.Tile[[OB_ROWS, 256], pl.FP8E4M3FN, pl.MemRef("proj_a", slots=3)[read], pl.Mem.Mat] = pl.tile.create([OB_ROWS, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                            ob_b_read: pl.Tile[[256, 256], pl.FP8E4M3FN, pl.MemRef("proj_b", slots=3)[read], pl.Mem.Mat] = pl.tile.create([256, 256], pl.FP8E4M3FN, target_memory=pl.Mem.Mat)
                            ob_a_read = pl.set_validshape(ob_a_read, (live + 15) // 16 * 16, 256)
                            ob_bt = pl.tile.transpose_view(ob_b_read)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            short_ob_left0: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("obb_left0"), pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 0, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0, 0, [128, 128], target_memory=pl.Mem.Right)
                            ob_ls0: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("obb_ls0"), pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, (local - 3) * 8 + 0, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0, 0, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            if step == 0:
                                short_ob_acc0 = pl.matmul_mx(short_ob_left0, ob_ls0, ob_right, ob_rs)
                            else:
                                short_ob_acc0 = pl.matmul_mx_acc(short_ob_acc0, short_ob_left0, ob_ls0, ob_right, ob_rs)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            short_ob_left1: pl.Tile[[OB_ROWS, 128], pl.FP8E4M3FN, pl.MemRef("obb_left1"), pl.Mem.Left] = pl.tile.extract(ob_a_read, 0, 128, [OB_ROWS, 128], target_memory=pl.Mem.Left)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 128, 0, [128, 128], target_memory=pl.Mem.Right)
                            ob_ls1: pl.Tile[[OB_ROWS, 4], pl.FP8E8M0, pl.MemRef("obb_ls1"), pl.Mem.LeftScale] = pl.tile.extract(ob_sa_read, 0, (local - 3) * 8 + 4, [OB_ROWS, 4], target_memory=pl.Mem.LeftScale)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 0, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            if step == 31:
                                short_ob_acc0 = pl.matmul_mx_acc(short_ob_acc0, short_ob_left1, ob_ls1, ob_right, ob_rs)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
                                final0 = pl.set_validshape(short_ob_acc0, live, 128)
                                y = pl.store(final0, [row, col + 0], y)
                                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            else:
                                short_ob_acc0 = pl.matmul_mx_acc(short_ob_acc0, short_ob_left1, ob_ls1, ob_right, ob_rs)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[0], pl.Mem.Right] = pl.tile.extract(ob_bt, 0, 128, [128, 128], target_memory=pl.Mem.Right)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 0, 128, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                            if step == 0:
                                short_ob_acc1 = pl.matmul_mx(short_ob_left0, ob_ls0, ob_right, ob_rs)
                            else:
                                short_ob_acc1 = pl.matmul_mx_acc(short_ob_acc1, short_ob_left0, ob_ls0, ob_right, ob_rs)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
                            ob_right: pl.Tile[[128, 128], pl.FP8E4M3FN, pl.MemRef("proj_right", slots=2)[1], pl.Mem.Right] = pl.tile.extract(ob_bt, 128, 128, [128, 128], target_memory=pl.Mem.Right)
                            ob_rs: pl.Tile[[4, 128], pl.FP8E8M0, pl.MemRef("proj_rs", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(ob_sb, ks + 4, 128, [4, 128], target_memory=pl.Mem.RightScale)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read, core_type=pl.KernelType.AIC)
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1, core_type=pl.KernelType.AIC)
                            if step == 31:
                                short_ob_acc1 = pl.matmul_mx_acc(short_ob_acc1, short_ob_left1, ob_ls1, ob_right, ob_rs)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 1, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 1, core_type=pl.KernelType.AIC)
                                final1 = pl.set_validshape(short_ob_acc1, live, 128)
                                y = pl.store(final1, [row, col + 128], y)
                                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 2, core_type=pl.KernelType.AIC)
                                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 2, core_type=pl.KernelType.AIC)
                            else:
                                short_ob_acc1 = pl.matmul_mx_acc(short_ob_acc1, short_ob_left1, ob_ls1, ob_right, ob_rs)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
        # FIX-to-M protects accumulator reuse, but only FIX-to-S delays task completion.
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.S, 0, core_type=pl.KernelType.AIC)
    return y


@pl.jit.incore(level=pl.Level.AIV)
def _pre_vector(
    mid: pl.InOut[pl.Tensor], ms: pl.InOut[pl.Tensor], active: pl.Scalar[pl.INDEX],
    fused: pl.constexpr, ROWS: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    worker = pl.tile.get_block_idx()
    lane = pl.tile.get_subblock_idx()
    # FIX addresses peer UB directly. Keep every vector buffer inside
    # one allocation so the mailbox starts at the same base on both cores.
    pool = pl.tile.create([1, ROWS * 198], pl.BF16, target_memory=pl.Mem.Vec)
    mailbox = pl.tile.reshape(pl.tile.slice(pool, [1, ROWS * 128], [0, 0]), [ROWS, 128])
    raw_q = pl.tile.slice(pool, [1, ROWS * 64], [0, ROWS * 128])
    raw_s = pl.tile.slice(pool, [1, ROWS * 2], [0, ROWS * 192])
    raw_c = pl.tile.slice(pool, [1, ROWS * 4], [0, ROWS * 194])
    quant = pl.tile.reinterpret_view(raw_q, pl.INT8, shape=[ROWS * 128])
    pairs = pl.tile.reinterpret_view(raw_s, pl.UINT16, shape=[ROWS * 2])
    codes_tmp = pl.tile.reinterpret_view(raw_c, pl.UINT16, shape=[ROWS * 4])
    for panel in pl.range(worker, WORKERS, pl.tile.get_block_num()):
        for row in pl.range(0, active, ROWS):
            live = pl.min(ROWS, active - row)
            pl.system.wait_intra_block(1, pipe=pl.PipeType.V)
            pl.tile.mark_remote_written(mailbox)
            q, codes = _quant_panel(ROWS, mailbox, live, quant, pairs, codes_tmp, False, False)
            if row + ROWS < active or panel + pl.tile.get_block_num() < WORKERS:
                pl.system.set_intra_block(2, pipe=pl.PipeType.V)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            mid = pl.store(q, [row, panel * 256 + lane * 128], mid)
            ms = pl.store(codes, [row // 16, panel * 128 + lane * 64], ms)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    if fused:
        pl.system.syncall(core_type=pl.KernelType.MIX)
    return mid, ms


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _pre_group(
    x: pl.Tensor, xs: pl.Tensor, wv: pl.Tensor, wvs: pl.Tensor,
    mid: pl.InOut[pl.Tensor], ms: pl.InOut[pl.Tensor], active: pl.Scalar[pl.INDEX],
    wo: pl.Tensor, wos: pl.Tensor, y: pl.Out[pl.Tensor], fused: pl.constexpr,
    run_wv: pl.constexpr, ROWS: pl.constexpr, OB_ROWS: pl.constexpr,
):
    y = _pre_cube(x, xs, wv, wvs, mid, ms, active, wo, wos, y, fused, run_wv, ROWS, OB_ROWS)
    mid, ms = _pre_vector(mid, ms, active, fused, ROWS)
    return mid, ms, y


@pl.jit.inline(auto_scope=False)
def _pre_pipeline(x: pl.Tensor, xs: pl.Tensor, wv: pl.Tensor, wvs: pl.Tensor, mid: pl.Tensor, ms: pl.Tensor,
        active: pl.Scalar[pl.INDEX], wo: pl.Tensor, wos: pl.Tensor, y: pl.Tensor, fused: pl.constexpr,
        run_wv: pl.constexpr, deps: pl.Array[1, pl.TASK_ID], dep_count: pl.constexpr,
        ROWS: pl.constexpr, OB_ROWS: pl.constexpr):
    """Requantize grouped Wv panels and optionally consume them in the same mixed launch."""
    # Different prefill chunks can have different scale pitches. Pass a unit-stride view to the shared Cube kernel.
    scale_storage = pl.reshape(xs, [512 * pl.tensor.dim(xs, 1)])
    with pl.spmd(pl.system.available_cluster_count(), sync_start=fused, name_hint="mx_o_projection",
                 deps=[deps[i] for i in range(dep_count)]) as ready:
        if run_wv:
            mid, ms, y = _pre_group(x, scale_storage, wv, wvs, mid, ms, active, wo, wos, y, fused, run_wv, ROWS, OB_ROWS)
        else:
            y = _pre_cube(x, scale_storage, wv, wvs, mid, ms, active, wo, wos, y, fused, run_wv, ROWS, OB_ROWS)
    return ready


@pl.jit.inline(auto_scope=False)
def _task(x: pl.Tensor, xs: pl.Tensor, wv: pl.Tensor, wvs: pl.Tensor, mid: pl.Tensor, ms: pl.Tensor,
          active: pl.Scalar[pl.INDEX], wo: pl.Tensor, wos: pl.Tensor, y: pl.Tensor, fused: pl.constexpr,
          run_wv: pl.constexpr, deps: pl.Array[1, pl.TASK_ID], dep_count: pl.constexpr):
    # The first AIV rendezvous publishes one O-B row block. Before prefetching
    # the second block the cube waits for all remaining rows to be published.
    # Split the final K step on single-panel decode. M=256 has two full Wv panels.
    # Larger batches overlap O-B with quantization of later Wv panels.
    if fused:
        if active == 64:
            _small_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, True, True, deps, dep_count, 64, 64)
        elif active == 96:
            _small_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, True, True, deps, dep_count, 96, 96)
        elif active == 128:
            _small_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, True, True, deps, dep_count, 128, 128)
        elif active == 192:
            _small_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, True, True, deps, dep_count, 192, 192)
        elif active == 256:
            _large_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, True, True, deps, dep_count, 128, 256)
        elif active > 256:
            if active <= 384 or (active > 512 and active <= 576):
                _tail_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, True, True, deps, dep_count, 192, 192)
            else:
                _tail_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, True, True, deps, dep_count, 256, 256)
        elif active <= 64:
            _tail_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, True, True, deps, dep_count, 64, 64)
        elif active <= 96:
            _tail_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, True, True, deps, dep_count, 96, 96)
        elif active <= 128:
            _tail_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, True, True, deps, dep_count, 128, 128)
        elif (active + 191) // 192 * 192 <= (active + 127) // 128 * 128:
            _tail_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, True, True, deps, dep_count, 192, 192)
        else:
            _tail_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, True, True, deps, dep_count, 128, 256)
    else:
        if run_wv:
            if active <= 512:
                ready = _pre_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, False, run_wv, deps, dep_count, 128, 256)
            else:
                ready = _pre_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, False, run_wv, deps, dep_count, 256, 256)
        else:
            if active <= 1024:
                ready = _pre_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, False, run_wv, deps, dep_count, 128, 256)
            else:
                ready = _pre_pipeline(x, xs, wv, wvs, mid, ms, active, wo, wos, y, False, run_wv, deps, dep_count, 256, 256)
        return ready


@pl.jit.inline(auto_scope=False)
def mx_o_projection(x: pl.Tensor, xs: pl.Tensor, wv: pl.Tensor, wvs: pl.Tensor, wo: pl.Tensor, wos: pl.Tensor,
                    y: pl.Tensor, active_rows: pl.Scalar[pl.INT32], prefill: pl.constexpr):
    """Use a full-cluster barrier only when all 32 producers are co-resident."""
    rows = pl.tensor.dim(y, 0)
    active = pl.cast(active_rows, pl.INDEX)
    padded = (rows + PAD_ROWS - 1) // PAD_ROWS * PAD_ROWS
    mid = pl.create_tensor([padded, LOCAL_O_WIDTH], dtype=pl.FP8E4M3FN)
    ms = pl.create_tensor([padded // 16, LOCAL_O_WIDTH // 2], dtype=pl.FP8E8M0)
    if active > 0:
        if not prefill and pl.system.available_cluster_count() == WORKERS:
            _task(x, xs, wv, wvs, mid, ms, active, wo, wos, y, True, True, None, 0)
        else:
            ready = _task(x, xs, wv, wvs, mid, ms, active, wo, wos, y, False, True, None, 0)
            dep = pl.array.create(1, pl.TASK_ID)
            dep[0] = ready
            _task(x, xs, wv, wvs, mid, ms, active, wo, wos, y, False, False, dep, 1)
    return y


@pl.jit.inline(auto_scope=False)
def mx_o_hc_post(x: pl.Tensor, xs: pl.Tensor, wv: pl.Tensor, wvs: pl.Tensor,
                 wo: pl.Tensor, wos: pl.Tensor, residual: pl.Tensor, post_mix: pl.Tensor,
                 residual_mix: pl.Tensor, output: pl.Tensor, active: pl.Scalar[pl.INT32],
                 prefill: pl.constexpr):
    projected = pl.create_tensor([pl.max(1, active), D], dtype=pl.BF16)
    mx_o_projection(x, xs, wv, wvs, wo, wos, projected, active, prefill)
    # Large prefills touch 160 KiB of FP32 residuals and outputs per row.
    # Stream them without evicting the projection and mixing coefficients.
    valid_rows = pl.cast(active, pl.INDEX)
    if prefill and valid_rows >= HC_POST_STREAM_ROWS:
        output, ready = hc_post_with_completion(
            projected, residual, post_mix, residual_mix, output, deps=None, dep_count=0, valid_rows=valid_rows,
            residual_cache=pl.CachePolicy.NOT_ALLOC_KEEP, output_cache=pl.CachePolicy.NOT_ALLOC_CLEAN,
        )
    else:
        output, ready = hc_post_with_completion(
            projected, residual, post_mix, residual_mix, output, deps=None, dep_count=0, valid_rows=valid_rows,
            residual_cache=pl.CachePolicy.DEFAULT, output_cache=pl.CachePolicy.DEFAULT,
        )
    return output, ready


def grouped_mxfp8_linear(
    grouped: torch.Tensor,
    wo_a: torch.Tensor,
    wo_a_scale: torch.Tensor,
    *,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Evaluate the grouped MXFP8 projection from checkpoint weight rows."""
    wo_a = wo_a.transpose(-1, -2).contiguous()
    weight_scale = decode_e8m0(_weight_codes(wo_a_scale))
    weight_groups = wo_a.float().unflatten(-2, (-1, MX_GROUP))
    result = grouped.new_empty((*grouped.shape[:-1], wo_a.shape[-1]), dtype=output_dtype or grouped.dtype)
    # Bound the independent FP32 dot products to 128 token rows per contraction.
    for start in range(0, grouped.shape[0], 128):
        rows = grouped[start:start + 128]
        activation, activation_scale = _quantize_mxfp8_activation(rows, scale_alg=1)
        partials = torch.einsum("tgmk,gmkr->tgmr", activation.float(), weight_groups)
        partials = partials * activation_scale.unsqueeze(-1) * weight_scale.unsqueeze(0)
        result[start:start + 128] = partials.sum(dim=2)
    return result


def golden_grouped_output(
    grouped: torch.Tensor, wo_a: torch.Tensor, wo_a_scale: torch.Tensor,
) -> torch.Tensor:
    """Grouped W8A8 MXFP8 output GEMM with one BF16 output cast."""
    return grouped_mxfp8_linear(grouped, wo_a, wo_a_scale, output_dtype=torch.bfloat16)


def golden_o_proj(
    attn_out: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    wo_a: torch.Tensor,
    wo_b: torch.Tensor,
    wo_b_scale: torch.Tensor | None,
    *,
    wo_a_scale: torch.Tensor,
    output_dtype: torch.dtype | None = None,
    sequential_projection: bool = False,
) -> torch.Tensor:
    wo_b = wo_b.T.contiguous()
    if wo_b_scale is not None:
        wo_b_scale = pack_mx_b_scale(_weight_codes(wo_b_scale))
    rope_dim = cos.shape[-1] * 2
    tail = rope_interleave(attn_out[..., -rope_dim:], cos, sin, inverse=True)
    attn_out = torch.cat((attn_out[..., :-rope_dim], tail), dim=-1)
    groups = wo_a.shape[0]
    grouped = attn_out.flatten(-2).unflatten(-1, (groups, -1))
    latent = golden_grouped_output(grouped, wo_a, wo_a_scale)
    if sequential_projection and wo_b_scale is not None:
        projected = golden_gemm_bf16_via_mxfp8_to_bf16_sequential(latent.flatten(-2), wo_b, wo_b_scale, scale_alg=1)
    else:
        projected = golden_mxfp8_linear_grouped_sum(latent.flatten(-2), wo_b, wo_b_scale, output_dtype=torch.bfloat16, scale_alg=1)
    return projected.to(output_dtype or torch.bfloat16)


def _weight_codes(pairs):
    """Expand two adjacent K32 exponents per INT16 into logical [K/32, N] rows."""
    codes = pairs.transpose(-1, -2).contiguous().view(torch.uint8)
    return codes.transpose(-1, -2).contiguous()


@pl.jit.inline(auto_scope=False)
def retire_prefill_signals(
    completion_anchor: pl.Tensor,
    arrived: pld.DistributedTensor,
    group_base: pl.Scalar[pl.INT32],
    group_rank: pl.Scalar[pl.INT32],
    group_size: pl.constexpr,
):
    """Clear ready and consumed signals at a serialized entry boundary."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_signal_retire", allow_early_resolve=False):
        anchor = pl.read(completion_anchor, [0, 0, 0])
        for peer in pl.range(group_size):
            pld.system.notify(
                arrived, peer=group_base + group_rank, offsets=[peer, 0],
                value=0, op=pld.NotifyOp.Set,
            )
        pl.write(completion_anchor, [0, 0, 0], anchor)
    return completion_anchor


@pl.jit(auto_scope=False)
def o_proj_hc_post_validation(
    payload: pl.Tensor[[O_PAD_ROWS, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    scales: pl.Tensor[[LOCAL_H * (HEAD_DIM // 64), O_SCALE_ROWS], pl.INT16],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    post_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    output: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32]],
    num_tokens: pl.Scalar[pl.INT32],
    prefill: pl.constexpr,
):
    payload.bind_dynamic(0, O_PAD_ROWS)
    scales.bind_dynamic(1, O_SCALE_ROWS)
    residual.bind_dynamic(0, T_DYN)
    post_mix.bind_dynamic(0, T_DYN)
    residual_mix.bind_dynamic(0, T_DYN)
    output.bind_dynamic(0, T_DYN)
    mx_o_hc_post(
        payload, scales, wo_a, wo_a_scale, wo_b, wo_b_scale,
        residual, post_mix, residual_mix, output, num_tokens, prefill,
    )
    return output


def build_o_proj_specs(active_tokens: int, *, pad_to_tile: bool, prefill: bool):
    """Build deterministic output-projection fixtures with padded inactive rows."""
    from golden import ScalarSpec, TensorSpec
    from quant import quantize_o_projection_weight

    tokens = max(16, (active_tokens + 15) // 16 * 16) if pad_to_tile else active_tokens
    padded = max(16, (tokens + 15) // 16 * 16)
    values = {}

    def inputs():
        if not values:
            generator = torch.Generator().manual_seed(17)
            from quant import encode_e8m0
            heads = torch.randn(padded, LOCAL_H, HEAD_DIM, generator=generator).bfloat16()
            # Vary exponents by row: a compact scale-panel stride would reuse another row's codes.
            heads *= torch.exp2((torch.arange(padded) % 5 - 2).float())[:, None, None]
            heads[active_tokens:] = 0
            payload, scale = _quantize_mxfp8_activation(heads, scale_alg=1)
            pairs = encode_e8m0(scale).view(torch.int16).reshape(padded, LOCAL_O_GROUPS, O_GROUP_IN // 64)
            wo_a = torch.randn(LOCAL_O_GROUPS, O_LORA, O_GROUP_IN, generator=generator) / O_GROUP_IN**0.5
            wo_a, wo_a_scale = quantize_o_projection_weight(wo_a.bfloat16())
            wo_b = torch.randn(D, LOCAL_O_WIDTH, generator=generator) / LOCAL_O_WIDTH**0.5
            wo_b, wo_b_scale = quantize_o_projection_weight(wo_b)
            values.update(
                payload=payload.reshape(padded, -1), scales=pairs.reshape(padded, -1).T.contiguous(),
                wo_a=wo_a, wo_a_scale=wo_a_scale, wo_b=wo_b, wo_b_scale=wo_b_scale,
            )
        return values

    shapes = (
        ("payload", [padded, LOCAL_H * HEAD_DIM], torch.float8_e4m3fn),
        ("scales", [LOCAL_H * (HEAD_DIM // 64), padded], torch.int16),
        ("wo_a", [LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], torch.float8_e4m3fn),
        ("wo_a_scale", [LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], torch.int16),
        ("wo_b", [D, LOCAL_O_WIDTH], torch.float8_e4m3fn),
        ("wo_b_scale", [LOCAL_O_WIDTH // 64, D], torch.int16),
    )
    specs = [TensorSpec(name, shape, dtype, init_value=lambda name=name: inputs()[name])
             for name, shape, dtype in shapes]
    return specs + [
        TensorSpec("output", [tokens, D], torch.bfloat16, init_value=13.0),
        ScalarSpec("num_tokens", torch.int32, active_tokens),
    ]


def golden_o_proj_validation(tensors):
    """Project active rows to BF16 and zero inactive rows."""
    active = int(tensors["num_tokens"])
    tensors["output"].zero_()
    if active == 0:
        return
    values = tensors["payload"][:active].float().reshape(active, LOCAL_O_GROUPS, O_GROUP_IN // MX_GROUP, MX_GROUP)
    pairs = tensors["scales"][:, :active].T.contiguous().reshape(active, LOCAL_O_GROUPS, -1)
    scales = decode_e8m0(pairs.view(torch.uint8))
    weight = tensors["wo_a"].transpose(-1, -2).contiguous().float().unflatten(-2, (-1, MX_GROUP))
    weight_scale = decode_e8m0(_weight_codes(tensors["wo_a_scale"]))
    latent = torch.empty(active, LOCAL_O_GROUPS, O_LORA, dtype=torch.bfloat16)
    for start in range(0, active, 128):
        block = slice(start, min(start + 128, active))
        dot = torch.einsum("tgmk,gmkr->tgmr", values[block], weight)
        latent[block] = (dot * scales[block].unsqueeze(-1) * weight_scale).sum(dim=2)
    result = golden_gemm_bf16_via_mxfp8_to_bf16_sequential(
        latent.flatten(1), tensors["wo_b"].T.contiguous(), pack_mx_b_scale(_weight_codes(tensors["wo_b_scale"])), scale_alg=1,
    )
    tensors["output"][:active].copy_(result)


def build_o_proj_hc_post_specs(active_tokens: int, *, pad_to_tile: bool, prefill: bool):
    """Add genuine FP32 HC residuals and mixes to active or padded projection inputs."""
    from golden import ScalarSpec, TensorSpec

    specs = build_o_proj_specs(active_tokens, pad_to_tile=pad_to_tile, prefill=prefill)
    tokens = next(spec.shape[0] for spec in specs if spec.name == "output")
    specs = [spec for spec in specs if spec.name not in ("output", "num_tokens")]
    generator = torch.Generator().manual_seed(29)
    return specs + [
        TensorSpec("residual", [tokens, HC_MULT, D], torch.float32,
                   init_value=lambda: torch.randn(tokens, HC_MULT, D, generator=generator)),
        TensorSpec("post_mix", [tokens, HC_MULT], torch.float32,
                   init_value=lambda: 2 * torch.sigmoid(torch.randn(tokens, HC_MULT, generator=generator))),
        TensorSpec("residual_mix", [tokens, HC_MULT, HC_MULT], torch.float32,
                   init_value=lambda: torch.randn(tokens, HC_MULT, HC_MULT, generator=generator)),
        TensorSpec("output", [tokens, HC_MULT, D], torch.float32, init_value=13.25),
        ScalarSpec("num_tokens", torch.int32, active_tokens),
    ]


def golden_o_proj_hc_post_validation(tensors):
    """Compute independent BF16 output projection followed by FP32 HC mixing."""
    from hc import golden_hc_post

    sublayer = torch.zeros_like(tensors["output"][:, 0, :], dtype=torch.bfloat16)
    projected = dict(tensors, output=sublayer)
    golden_o_proj_validation(projected)
    active = int(tensors["num_tokens"])
    tensors["output"][:active].copy_(golden_hc_post(
        sublayer[:active], tensors["residual"][:active], tensors["post_mix"][:active], tensors["residual_mix"][:active],
    ))


def compare_o_proj_hc_post(actual, expected, *, inputs, compare, **kwargs):
    """Check active rows, the final partial group, and untouched output padding."""

    active = int(inputs["num_tokens"])
    passed, detail = True, "no active rows"
    if active:
        passed, detail = compare(actual[:active], expected[:active], inputs=inputs, **kwargs)
    if passed and active > 128 and active % 128:
        tail = slice(active // 128 * 128, active)
        passed, detail = compare(actual[tail], expected[tail], inputs=inputs, **kwargs)
        if not passed:
            return False, f"final projection rows: {detail}"
    if not torch.equal(actual[active:], expected[active:]):
        return False, "HC post wrote beyond the valid output rows"
    return passed, detail


if __name__ == "__main__":
    import argparse
    import functools
    from golden import ratio_allclose, run

    parser = argparse.ArgumentParser(description="V4.1 MX32 output projection and HC post validation")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--tokens", type=int, help="active rows for a single padded case")
    parser.add_argument("--prefill", action="store_true", help="exercise consecutive Wv and O-B instead of fused decode")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--save-data", action="store_true")
    args = parser.parse_args()
    if args.tokens is not None and args.tokens < 0:
        parser.error("tokens must be nonnegative")
    cases = (
        (0, True, False), (1, True, False), (17, True, False), (72, False, False), (80, False, False),
        (80, False, True), (81, False, False), (129, True, False), (129, True, True),
        (256, False, False), (384, False, False), (1025, False, True),
    )
    if args.tokens is not None:
        cases = ((args.tokens, True, args.prefill),)
    elif args.prefill:
        cases = tuple(case for case in cases if case[2])
    for active, padded, prefill in cases:
        print(f"[O_PROJ] active={active}, padded={padded}, prefill={prefill}, FP32 HC post", flush=True)
        result = run(
            a5_default_runtime="host_build_graph",
            fn=o_proj_hc_post_validation.specialize(num_tokens=pl.RUNTIME, prefill=prefill),
            specs=build_o_proj_hc_post_specs(active, pad_to_tile=padded, prefill=prefill),
            golden_fn=golden_o_proj_hc_post_validation,
            compare_fn={
                "output": functools.partial(compare_o_proj_hc_post, compare=ratio_allclose(atol=1e-2, rtol=1.0 / 128)),
            },
            config={
                "backend_type": args.backend_type, "execution_mode": args.execution_mode, "device_id": args.device,
            },
            compile_only=args.compile_only,
            save_data=args.save_data,
        )
        if not result.passed:
            raise SystemExit(result.error or 1)
