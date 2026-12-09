# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import json
import os
from statistics import median
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.backends import vdnh3_npu
from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNLayout, window_plan
from vllm_omni.diffusion.attention.ops.vdn_eagle_postprocess import (
    EaglePackedOutput,
    eagle_restore_gate,
    plan_eagle_restore,
    postprocess_eagle,
)
from vllm_omni.diffusion.attention.ops.vdn_eagle_preprocess import (
    eagle_grouped_score,
    eagle_pool_blocks,
    eagle_select_mask,
    pack_eagle_qkv,
    plan_eagle_preprocess,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def _reference(q, k, v, window, scale):
    rows = torch.arange(window.used)
    frame = (rows - window.video_start) // window.tokens_per_frame
    global_rows = (rows < window.video_start) | (rows >= window.video_end)
    group = frame // max(1, window.chunk)
    mask = (group[:, None] - group[None, :]).abs() <= window.radius
    mask |= global_rows[:, None] | global_rows[None, :]
    for anchor in window.dense_row_frames:
        mask |= frame[:, None] == anchor
    for anchor in window.dense_column_frames:
        mask |= frame[None, :] == anchor
    inputs = [x[:, : window.used].transpose(1, 2).float() for x in (q, k, v)]
    out = torch.zeros_like(q)
    out[:, : window.used] = F.scaled_dot_product_attention(*inputs, attn_mask=mask, scale=scale).transpose(1, 2)
    return out


def _eagle(query, key, value, **kwargs):
    assert kwargs["q_input_layout"] == kwargs["kv_input_layout"] == "TND"
    assert kwargs["actual_seq_lengths"] == [len(query)]
    assert kwargs["actual_seq_lengths_kv"] == [len(key)]
    assert query.is_contiguous() and key.is_contiguous() and value.is_contiguous()
    mask = kwargs["block_sparse_mask"]
    assert mask.dtype == torch.int8 and mask.shape[:2] == (1, query.shape[1])
    qb, kb = kwargs["block_shape"]
    mask = mask.bool().repeat_interleave(qb, -2).repeat_interleave(kb, -1)[0, :, : len(query), : len(key)]
    q, k, v = (x.transpose(0, 1).float() for x in (query, key, value))
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=kwargs["scale_value"])
    return out.transpose(0, 1).to(query.dtype), None


def _paged_eagle_reference(**kwargs):
    q, k, v = (kwargs[name] for name in ("query", "key", "value"))
    table, masks = kwargs["block_table"], kwargs["block_sparse_mask"]
    q_lengths, kv_lengths = kwargs["actual_seq_lengths"], kwargs["actual_seq_lengths_kv"]
    assert kwargs["q_input_layout"] == "TND" and kwargs["kv_input_layout"] == "NPSD"
    assert kwargs["block_shape"] == [128, 128] and kwargs["num_key_value_heads"] == k.size(0)
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    assert table.dtype == torch.int32 and masks.dtype == torch.int8
    assert len(q_lengths) == len(kv_lengths) == table.size(0) == masks.size(0)
    assert sum(q_lengths) == q.size(0)
    offsets = torch.arange(128, dtype=torch.int32, device=q.device)
    output = []
    for job, (qs, kvs) in enumerate(zip(q.split(q_lengths), kv_lengths, strict=True)):
        qb, kb = (len(qs) + 127) // 128, (kvs + 127) // 128
        assert not masks[job, :, qb:, :].count_nonzero()
        assert not masks[job, :, :, kb:].count_nonzero()
        rows = (table[job, :kb, None] * 128 + offsets).flatten()[:kvs]
        result, _ = _eagle(
            qs,
            k.index_select(1, rows).transpose(0, 1).contiguous(),
            v.index_select(1, rows).transpose(0, 1).contiguous(),
            q_input_layout="TND",
            kv_input_layout="TND",
            actual_seq_lengths=[len(qs)],
            actual_seq_lengths_kv=[kvs],
            block_sparse_mask=masks[job : job + 1, :, :qb, :kb],
            block_shape=[128, 128],
            scale_value=kwargs["scale_value"],
        )
        output.append(result)
    return torch.cat(output), None


def _laser(query, key, value, **kwargs):
    assert kwargs["input_layout"] == "BNSD"
    assert query.size(-2) % 256 == key.size(-2) % 256 == 0
    assert query.size(-1) == key.size(-1) == value.size(-1) == 128
    assert query.is_contiguous() and key.is_contiguous() and value.is_contiguous()
    assert value.dtype == torch.float16 and torch.isfinite(value).all()
    padding = kwargs["pre_tokens"]
    used = key.size(-2) if padding == 2**31 - 1 else key.size(-2) - padding
    out = F.scaled_dot_product_attention(
        query.float(), key[:, :, :used].float(), value[:, :, :used].float(), scale=kwargs["scale_value"]
    )
    return None, out.to(query.dtype)


@pytest.mark.cpu
@pytest.mark.parametrize("provider", ["eagle_bsa", "laser"])
@pytest.mark.parametrize("anchors", ["none", "rows", "columns", "both"])
def test_exact_window_with_global_audio_ref_and_mixed_tail_blocks(monkeypatch, provider, anchors):
    window = VDNLayout(
        used=37,
        text_len=2,
        video_start=5,
        num_frames=7,
        frame_height=1,
        frame_width=4,
        chunk=2,
        radius=0,
        anchor_frames=anchors,
    )
    rng = torch.Generator().manual_seed(0)
    q, k, v = [torch.randn(1, 41, 2, 128, generator=rng).bfloat16() for _ in range(3)]
    ops = SimpleNamespace(eagle_block_sparse_attention=_eagle, laser_attention=_laser)
    monkeypatch.setattr(vdnh3_npu, "_mindie_ops", lambda: ops)
    result = vdnh3_npu.vdn_window_attention_npu(
        q, k, v, window, provider=provider, softmax_scale=0.07, sparsity=0, laser_input_scale=4
    )
    torch.testing.assert_close(result, _reference(q, k, v, window, 0.07), rtol=0.01, atol=0.005)


@pytest.mark.cpu
def test_eagle_rfv3_protects_globals_anchor_and_local_keys_and_prunes(monkeypatch):
    # Each frame and both global segments occupy one aligned block. At frame 4
    # the highest-scoring block is frame 6; the remaining kept blocks have
    # structural protection even though their scores are lower.
    block = 128
    window = VDNLayout(11 * block, 7, block, 9, 1, block, 0, 2, "both")
    q = torch.ones(1, window.used, 1, 128, dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    k[:, window.frame_rows(6)[0] : window.frame_rows(6)[1]] = 2
    v = torch.arange(window.used, dtype=torch.float32)[:, None, None].expand_as(k[0]).unsqueeze(0).bfloat16()
    masks = []

    def capture(query, key, value, **kwargs):
        masks.append(kwargs["block_sparse_mask"])
        return _eagle(query, key, value, **kwargs)

    monkeypatch.setattr(vdnh3_npu, "_mindie_ops", lambda: SimpleNamespace(eagle_block_sparse_attention=capture))
    actual = vdnh3_npu.vdn_window_attention_npu(q, k, v, window, provider="eagle_bsa", softmax_scale=0.07, sparsity=0.9)
    # First and last global+anchor query groups, then frames 1..7.
    assert masks[0].all() and masks[1].all()
    # Frame 4 sees [prefix, frame 0, 2, 3, 4, 5, 6, 8, suffix].
    assert masks[5].flatten().tolist() == [1, 1, 0, 0, 1, 0, 1, 1, 1]
    keep = torch.zeros(window.used, dtype=torch.bool)
    for index in (0, 1, 5, 7, 9, 10):
        keep[index * block : (index + 1) * block] = True
    start, stop = window.frame_rows(4)
    expected = (
        F.scaled_dot_product_attention(
            q[:, start:stop].transpose(1, 2).float(),
            k.transpose(1, 2).float(),
            v.transpose(1, 2).float(),
            attn_mask=keep.reshape(1, -1),
            scale=0.07,
        )
        .transpose(1, 2)
        .bfloat16()
    )
    torch.testing.assert_close(actual[:, start:stop], expected)


@pytest.mark.cpu
@pytest.mark.parametrize("fused_pool", [False, True])
def test_eagle_full_cover_disables_pruning(monkeypatch, fused_pool):
    window = VDNLayout(259, 1, 3, 2, 1, 128, 5, 1)
    q, k, v = [torch.randn(1, 260, 7, 128).bfloat16() for _ in range(3)]
    masks = []

    def capture(query, key, value, **kwargs):
        masks.append(kwargs["block_sparse_mask"])
        return _eagle(query, key, value, **kwargs)

    monkeypatch.setattr(vdnh3_npu, "_mindie_ops", lambda: SimpleNamespace(eagle_block_sparse_attention=capture))
    actual = vdnh3_npu.vdn_window_attention_npu(
        q, k, v, window, provider="eagle_bsa", softmax_scale=0.07, sparsity=0.8, eagle_fused_pool=fused_pool
    )
    assert len(masks) == 1 and masks[0].all()
    torch.testing.assert_close(actual, _reference(q, k, v, window, 0.07))


def _shared_pool_inputs(device, *, paged=False):
    # The same physical page is referenced by two windows and contains a gap.
    # Both Q windows and one of the K pages are shorter than a full block.
    page = torch.cat((torch.arange(61), torch.arange(65, 132)))
    groups = (
        (0, 5, None),
        (5, 135, torch.cat((page, torch.tensor([199, 200])))),
        (135, 201, page),
    )

    def no_protection(keys, start, stop):
        return torch.zeros(((stop - start + 127) // 128, (keys.numel() + 127) // 128), dtype=torch.bool)

    plan = plan_eagle_preprocess(groups, 201, device, no_protection, paged=paged)
    assert plan is not None
    assert plan.q_records.tolist() == [[0, 128], [128, 2], [130, 66]]
    assert plan.k_records.tolist() == [[0, 128], [128, 2]]
    assert plan.block_table[0].tolist() == [0, 1]
    assert plan.block_table[1, 0].item() == 0
    assert plan.score_key_pages.tolist() == [0, 1, 0]

    rng = torch.Generator().manual_seed(11)
    packed = torch.randint(-8, 9, (201, 21, 128), generator=rng).bfloat16()
    q, k, _ = packed.split(7, dim=1)
    expected = torch.stack(
        [
            data[rows].float().mean(dim=0).bfloat16()
            for data, rows in (
                (q, slice(5, 133)),
                (q, slice(133, 135)),
                (q, slice(135, 201)),
                (k, page),
                (k, slice(199, 201)),
            )
        ]
    )
    return packed.to(device).split(7, dim=1), plan, page, expected


@pytest.mark.cpu
@pytest.mark.parametrize("kv_head_major", [False, True])
def test_eagle_pool_reuses_pages_and_excludes_tail_padding(kv_head_major):
    (q, k, v), plan, page, expected = _shared_pool_inputs(torch.device("cpu"))
    q_packed, k_bank, v_bank = pack_eagle_qkv(q, k, v, plan.q_index, plan.k_index, kv_head_major)
    assert k_bank.is_contiguous() and v_bank.is_contiguous()
    kt, vt = (k_bank.transpose(0, 1), v_bank.transpose(0, 1)) if kv_head_major else (k_bank, v_bank)
    assert torch.equal(q_packed, q[5:])
    assert torch.equal(kt[:128], k[page])
    assert torch.equal(vt[128:130], v[199:201])
    assert not torch.count_nonzero(kt[130:]) and not torch.count_nonzero(vt[130:])
    actual = eagle_pool_blocks(q_packed, k_bank, plan.q_records, plan.k_records, kv_head_major)
    torch.testing.assert_close(torch.cat(actual), expected, atol=0, rtol=0)
    torch.library.opcheck(pack_eagle_qkv, (q, k, v, plan.q_index, plan.k_index, kv_head_major))
    torch.library.opcheck(eagle_pool_blocks, (q_packed, k_bank, plan.q_records, plan.k_records, kv_head_major))


@pytest.mark.cpu
@pytest.mark.parametrize("contiguous", [False, True])
def test_eagle_pack_borrows_contiguous_query_span(contiguous):
    (q, k, v), plan, _, _ = _shared_pool_inputs(torch.device("cpu"))
    if contiguous:
        q = q.contiguous()
    assert plan.q_span == slice(5, 201)
    packed = vdnh3_npu._pack_eagle_plan(q, k, v, plan, "torch", True, kv_head_major=True)
    reference = pack_eagle_qkv(q, k, v, plan.q_index, plan.k_index, kv_head_major=True)
    for actual, expected in zip(packed, reference, strict=True):
        assert torch.equal(actual, expected)
    assert (packed[0].untyped_storage().data_ptr() == q.untyped_storage().data_ptr()) is contiguous


@pytest.mark.cpu
def test_eagle_paged_pack_describes_physical_pages_without_reordering():
    (q, k, v), plan, _, _ = _shared_pool_inputs(torch.device("cpu"), paged=True)
    assert plan.k_page_runs.tolist() == [[0, 61, 65, 67], [199, 2, 0, 0]]
    grouped = [(5, 10, torch.tensor([0, 1, 4, 5, 8, 9]))]
    split_plan = plan_eagle_preprocess(
        grouped, 10, q.device, lambda *_: torch.zeros((1, 1), dtype=torch.bool), paged=True
    )
    assert split_plan is not None and split_plan.k_page_runs is None
    args = (q, k, v, plan.q_index, plan.k_index, True)
    actual = pack_eagle_qkv(*args, "triton_page", plan.k_page_runs)
    for packed, expected in zip(actual, pack_eagle_qkv(*args), strict=True):
        assert torch.equal(packed, expected)
    torch.library.opcheck(pack_eagle_qkv, (*args, "triton_page", plan.k_page_runs))


@pytest.mark.cpu
@pytest.mark.parametrize(("kv_head_major", "expand"), [(True, True), (True, False), (False, True)])
def test_eagle_torch_npsd_pack_matches_reference(kv_head_major, expand):
    (q, k, v), plan, _, _ = _shared_pool_inputs(torch.device("cpu"), paged=kv_head_major)
    indices = plan.k_index if expand else plan.k_index[-128:]
    args = (q, k, v, plan.q_index, indices, kv_head_major)
    actual = pack_eagle_qkv(*args, "torch_npsd")
    for packed, expected in zip(actual, pack_eagle_qkv(*args), strict=True):
        assert packed.is_contiguous()
        assert torch.equal(packed.view(torch.int16), expected.view(torch.int16))
    torch.library.opcheck(pack_eagle_qkv, (*args, "torch_npsd"))


@pytest.mark.cpu
def test_eagle_grouped_score_and_mask_counts():
    groups = [0, 2, 1, 2, 0, 0, 2, 1, 1, 1, 2, 4]
    q, k = (torch.tensor(rows, dtype=torch.bfloat16).view(-1, 1, 1) for rows in ([1, 1, 2], [3, 1]))
    table = torch.tensor([[0, 1], [1, 1], [1, 0]], dtype=torch.int32)
    protection = torch.tensor([[[False, True]], [[False, False]], [[False, True]]])
    scores = eagle_grouped_score(q, k, table, groups, 2.0, 5)
    assert scores.tolist() == [6.0, 2.0, 2.0, 2.0, 4.0]
    score_key_pages = torch.tensor([0, 1, 1, 1, 1], dtype=torch.int32)
    gathered_once = eagle_grouped_score(q, k, table, groups, 2.0, 5, score_key_pages)
    assert torch.equal(gathered_once.view(torch.int16), scores.view(torch.int16))
    mask, counts = eagle_select_mask(scores, protection, groups, 1, 0.5)
    # Protection admits the lower-scored key, ties are kept, and even a
    # protected cell outside a job's real key length stays zero.
    assert mask.flatten(2).tolist() == [[[1, 1]], [[1, 1]], [[1, 0]]]
    assert counts.dtype == torch.int32
    assert torch.equal(counts, mask.sum(-1, dtype=torch.int32))
    mask_only, omitted = eagle_select_mask(scores, protection, groups, 1, 0.5, return_counts=False)
    assert omitted is None
    assert torch.equal(mask_only, mask)
    torch.library.opcheck(eagle_grouped_score, (q, k, table, groups, 2.0, 5))
    torch.library.opcheck(eagle_grouped_score, (q, k, table, groups, 2.0, 5, score_key_pages))
    torch.library.opcheck(eagle_select_mask, (scores, protection, groups, 1, 0.5))
    torch.library.opcheck(eagle_select_mask, (scores, protection, groups, 1, 0.5, False))


@hardware_test(res={"npu": "A2"}, num_cards=1)
@pytest.mark.parametrize(
    ("kv_head_major", "backend", "tiled_pool"),
    [
        (False, "triton", False),
        (True, "triton", False),
        (True, "triton_page", False),
        (True, "torch_npsd", False),
        (True, "torch", True),
    ],
)
def test_eagle_pool_npu_matches_reference(monkeypatch, kv_head_major, backend, tiled_pool):
    from vllm.triton_utils import HAS_TRITON

    pytest.importorskip("torch_npu")
    if not HAS_TRITON:
        pytest.skip("Triton Ascend is required")
    monkeypatch.setenv("H3_VDN_EAGLE_POOL_BACKEND", "head" if tiled_pool else "legacy")
    (q, k, v), plan, page, expected = _shared_pool_inputs(torch.device("npu"), paged=kv_head_major)
    packed = pack_eagle_qkv(q, k, v, plan.q_index, plan.k_index, kv_head_major, backend, plan.k_page_runs)
    reference = pack_eagle_qkv(q, k, v, plan.q_index, plan.k_index, kv_head_major, backend="torch")
    for actual, expected_pack in zip(packed, reference, strict=True):
        assert torch.equal(actual.view(torch.int16), expected_pack.view(torch.int16))
    q_packed, k_bank, v_bank = packed
    kt, vt = (k_bank.transpose(0, 1), v_bank.transpose(0, 1)) if kv_head_major else (k_bank, v_bank)
    torch.testing.assert_close(kt[:128].cpu(), k.cpu()[page], atol=0, rtol=0)
    assert not torch.count_nonzero(vt[130:].cpu())
    first = torch.cat(eagle_pool_blocks(q_packed, k_bank, plan.q_records, plan.k_records, kv_head_major))
    torch.testing.assert_close(first.cpu(), expected, atol=0.00390625, rtol=0)
    for _ in range(2):
        actual = torch.cat(eagle_pool_blocks(q_packed, k_bank, plan.q_records, plan.k_records, kv_head_major))
        torch.testing.assert_close(actual, first, atol=0, rtol=0)


@hardware_test(res={"npu": "A2"}, num_cards=1)
def test_eagle_rf_kernels_preserve_bf16_scores_and_masks(monkeypatch):
    from vllm.triton_utils import HAS_TRITON

    from vllm_omni.diffusion.attention.ops.vdn_eagle_rf import (
        eagle_rf_jobs,
        triton_eagle_grouped_score,
        triton_eagle_select,
    )

    pytest.importorskip("torch_npu")
    if not HAS_TRITON:
        pytest.skip("Triton Ascend is required")
    device = torch.device("npu")
    layout = VDNLayout(3604, 16, 40, 11, 18, 18, 2, 1, "both")
    plan = vdnh3_npu._eagle_preprocess_plan(layout, device, paged=True)
    assert plan is not None and plan.full_groups

    rng = torch.Generator().manual_seed(11)
    q_pool, k_pool = (
        (torch.randn((blocks, 7, 128), generator=rng) / 10).to(device, torch.bfloat16)
        for blocks in (len(plan.q_records), len(plan.k_records))
    )
    scale, sparsity = 128**-0.5, 0.8
    jobs = eagle_rf_jobs(tuple(plan.groups), tuple(plan.full_groups), len(plan.windows), sparsity, device)
    reference_scores = eagle_grouped_score(q_pool, k_pool, plan.block_table, plan.groups, scale, plan.score_elements)
    scores = triton_eagle_grouped_score(q_pool, k_pool, plan, jobs, scale)
    assert torch.equal(scores, reference_scores)

    reference_mask, reference_counts = eagle_select_mask(
        reference_scores, plan.protection, plan.groups, 7, sparsity, full_groups=plan.full_groups
    )
    mask, counts = triton_eagle_select(reference_scores, plan, 7, sparsity, True)
    assert counts is not None and reference_counts is not None
    assert torch.equal(mask, reference_mask)
    assert torch.equal(counts, reference_counts)
    monkeypatch.setattr(vdnh3_npu, "eagle_pool_blocks", lambda *_: (q_pool, k_pool))
    for score_flag, select_flag in (("1", "0"), ("0", "1"), ("1", "1")):
        monkeypatch.setenv("H3_VDN_EAGLE_RF_GROUPED_SCORE", score_flag)
        monkeypatch.setenv("H3_VDN_EAGLE_RF_SELECT", select_flag)
        selected = vdnh3_npu._eagle_preprocess_masks(q_pool, k_pool, plan, scale, sparsity, False)
        assert torch.equal(selected, reference_mask)


@hardware_test(res={"npu": "A2"}, num_cards=1)
def test_profile_eagle_preprocessing_on_ref2va_geometry():
    if os.getenv("VLLM_TEST_VDN_G3_PROFILE") != "1":
        pytest.skip("Set VLLM_TEST_VDN_G3_PROFILE=1 to run the 768p shape A/B")
    from vllm.triton_utils import HAS_TRITON

    pytest.importorskip("torch_npu")
    if not HAS_TRITON:
        pytest.skip("Triton Ascend is required")
    device = torch.device("npu")
    window = VDNLayout(82747, 6913, 45451, 37, 24, 42, 5, 1, "both")
    plan = vdnh3_npu._eagle_preprocess_plan(window, device, paged=True)
    assert plan is not None and plan.k_page_runs is not None
    assert plan.q_index.numel() == window.used - 2 * window.tokens_per_frame
    torch.manual_seed(11)
    q, k, v = (torch.randn((window.used, 7, 128), dtype=torch.bfloat16, device=device) for _ in range(3))

    def pack(backend, q_view):
        return vdnh3_npu._pack_eagle_plan(q, k, v, plan, backend, q_view, kv_head_major=True)

    def mask(q_packed, k_bank, _v_bank, *, gather_once=False):
        return vdnh3_npu._eagle_preprocess_masks(
            q_packed, k_bank, plan, 128**-0.5, 0.8, False, kv_head_major=True, gather_once=gather_once
        )

    reference = pack("torch", False)
    reference_mask = mask(*reference)
    for backend, q_view, gather_once in [
        ("torch", False, False),
        ("torch", False, True),
        ("torch", True, False),
        ("torch_npsd", False, False),
        ("torch_npsd", True, False),
        ("triton", False, False),
        ("triton_page", False, False),
        ("triton_page", True, False),
    ]:
        result = pack(backend, q_view)
        for actual, expected in zip(result, reference, strict=True):
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        assert torch.equal(mask(*result, gather_once=gather_once), reference_mask)
        del result
        for _ in range(3):
            mask(*pack(backend, q_view), gather_once=gather_once)
        torch.npu.synchronize()

        events = []
        for _ in range(10):
            start, packed_at, finished = (torch.npu.Event(enable_timing=True) for _ in range(3))
            start.record()
            result = pack(backend, q_view)
            packed_at.record()
            mask(*result, gather_once=gather_once)
            finished.record()
            events.append((start, packed_at, finished))
            del result
        torch.npu.synchronize()
        pack_times = sorted(start.elapsed_time(packed_at) for start, packed_at, _ in events)
        total_times = sorted(start.elapsed_time(finished) for start, _, finished in events)
        print(
            f"{backend=} {q_view=} {gather_once=} pack p50={median(pack_times):.3f} ms p95={pack_times[-1]:.3f} ms "
            f"preprocess p50={median(total_times):.3f} ms p95={total_times[-1]:.3f} ms"
        )


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("paged", "kv_pages", "mask_shape"), [(False, 1740, (15, 40, 279)), (True, 2018, (20, 40, 712))]
)
def test_eagle_shared_plan_covers_k5_ref2va_geometry(paged, kv_pages, mask_shape):
    window = VDNLayout(91030, 0, 18454, 72, 24, 42, 5, 1, "both")
    plan = vdnh3_npu._eagle_preprocess_plan(window, torch.device("cpu"), paged=paged)

    assert plan is not None
    assert len(plan.windows) == mask_shape[0]
    assert (len(plan.q_records), len(plan.k_records)) == (560, kv_pages)
    assert plan.protection.shape == mask_shape
    if paged:
        jobs = window_plan(window, torch.device("cpu"), paged=True)
        assert [(start, stop) for start, stop, keys in jobs if keys is None] == [
            window.frame_rows(0),
            window.frame_rows(window.num_frames - 1),
        ]
        assert sum(plan.full_groups[1::4]) == 5


@pytest.mark.cpu
@pytest.mark.parametrize("gather_once", [False, True])
def test_eagle_fused_pool_matches_window_mask_and_output(monkeypatch, gather_once):
    window = VDNLayout(778, 7, 131, 5, 1, 129, 0, 1, "both")
    rng = torch.Generator().manual_seed(7)
    q, k, v = torch.randint(-8, 9, (1, 780, 21, 128), generator=rng).bfloat16().split(7, dim=2)
    masks = []
    calls = []

    def capture(query, key, value, **kwargs):
        masks.append(kwargs["block_sparse_mask"])
        return _eagle(query, key, value, **kwargs)

    monkeypatch.setattr(vdnh3_npu, "_mindie_ops", lambda: SimpleNamespace(eagle_block_sparse_attention=capture))
    stages = ("pack_eagle_qkv", "eagle_pool_blocks", "eagle_grouped_score", "eagle_select_mask")
    for stage in stages:
        op = getattr(vdnh3_npu, stage)

        def record(*args, stage=stage, op=op, **kwargs):
            calls.append(stage)
            if stage == "eagle_select_mask":
                assert kwargs["return_counts"] is False
            if stage == "eagle_grouped_score":
                assert (args[-1] is not None) is gather_once
            return op(*args, **kwargs)

        monkeypatch.setattr(vdnh3_npu, stage, record)
    kwargs = dict(provider="eagle_bsa", softmax_scale=0.07, sparsity=0.8)
    reference = vdnh3_npu.vdn_window_attention_npu(q, k, v, window, **kwargs)
    num_windows = len(window_plan(window, torch.device("cpu")))
    actual = vdnh3_npu.vdn_window_attention_npu(
        q, k, v, window, eagle_fused_pool=True, eagle_score_gather_once=gather_once, **kwargs
    )
    assert calls == list(stages)
    for actual_mask, ref_mask in zip(masks[num_windows:], masks[:num_windows], strict=True):
        assert torch.equal(actual_mask, ref_mask)
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    assert torch.count_nonzero(actual[:, window.used :]) == 0


@pytest.mark.cpu
@pytest.mark.parametrize("spans", [[(1, 4, False)], [(0, 3, True), (2, 4, False)], [(0, 3, True)]])
def test_eagle_restore_rejects_invalid_ownership(spans):
    with pytest.raises(ValueError, match="Eagle output spans"):
        plan_eagle_restore(spans, 4, torch.device("cpu"))


def _restore_inputs(device, gated):
    spans = [(3, 5, False), (1, 3, True), (5, 7, True), (0, 1, False)]
    plan = plan_eagle_restore(spans, 7, device)
    assert plan.source.tolist() == [2, -1, -2, 0, 1, -3, -4]
    natural = torch.arange(7 * 7 * 128, dtype=torch.float32).view(7, 7, 128).div(-97).bfloat16()
    gate = (torch.arange(70, dtype=torch.float32).view(7, 10).T / 69).bfloat16() if gated else None
    expected = natural if gate is None else natural * gate[:7, :, None]
    expected = F.pad(expected, (0, 0, 0, 0, 0, 3))
    packed = EaglePackedOutput(natural[[3, 4, 0]].to(device), natural[[1, 2, 5, 6]].to(device), plan)
    return packed, gate.to(device) if gate is not None else None, expected


@pytest.mark.cpu
@pytest.mark.parametrize("gated", [False, True])
def test_eagle_postprocess_matches_natural_gating(gated):
    packed, gate, expected = _restore_inputs(torch.device("cpu"), gated)
    result = postprocess_eagle(packed, gate, 10)
    assert torch.equal(result.view(torch.int16), expected.view(torch.int16))
    torch.library.opcheck(eagle_restore_gate, (packed.attended, packed.dense, packed.plan.source, gate, 10))


@hardware_test(res={"npu": "A2"}, num_cards=1)
def test_eagle_postprocess_npu_bitwise_and_async():
    from vllm.triton_utils import HAS_TRITON

    pytest.importorskip("torch_npu")
    if not HAS_TRITON:
        pytest.skip("Triton Ascend is required")
    expected_results = []
    for _ in range(3):
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            packed, gate, expected = _restore_inputs(torch.device("npu"), gated=True)
            result = postprocess_eagle(packed, gate, 10)
            assert packed.plan.verified[(10, 7, 128, tuple(gate.stride()))]
            repeated = postprocess_eagle(packed, gate, 10)
            del packed, gate
        expected_results.append((stream, result, repeated, expected))
    for stream, result, repeated, expected in expected_results:
        stream.synchronize()
        assert torch.equal(result.cpu().view(torch.int16), expected.view(torch.int16))
        assert torch.equal(repeated.cpu().view(torch.int16), expected.view(torch.int16))


@pytest.mark.cpu
@pytest.mark.parametrize("fused_pool,full_cover", [(False, False), (True, False), (False, True)])
def test_eagle_deferred_postprocess_window_dispatch(monkeypatch, fused_pool, full_cover):
    window = VDNLayout(25, 3, 5, 5, 1, 4, 0, 5 if full_cover else 1, "both")
    rng = torch.Generator().manual_seed(3)
    q, k, v = [torch.randn(1, 29, 7, 128, generator=rng).bfloat16() for _ in range(3)]
    gate = torch.rand(29, 7, generator=rng).bfloat16()
    # Explicitly exercise invalid padding gates. They must never affect output.
    gate[window.used :] = torch.nan
    calls = []

    def capture(packed, gate, total):
        calls.append(packed)
        return postprocess_eagle(packed, gate, total)

    monkeypatch.setattr(vdnh3_npu, "_mindie_ops", lambda: SimpleNamespace(eagle_block_sparse_attention=_eagle))
    monkeypatch.setattr(vdnh3_npu, "postprocess_eagle", capture)
    kwargs = dict(provider="eagle_bsa", softmax_scale=0.07, sparsity=0.8, eagle_fused_pool=fused_pool)
    reference = vdnh3_npu.vdn_window_attention_npu(q, k, v, window, **kwargs)
    reference[:, : window.used] *= gate[None, : window.used, :, None]
    actual = vdnh3_npu.vdn_window_attention_npu(
        q, k, v, window, eagle_fused_postprocess=True, vdn_softmax_gate=gate, **kwargs
    )
    assert len(calls) == 1
    assert bool(calls[0].attended.size(0)) is not full_cover
    assert torch.equal(actual.view(torch.int16), reference.view(torch.int16))


def _paged_window_inputs(device):
    # Interior jobs have more visible KV rows than the first and last sparse
    # jobs. Grouping puts the last sparse job before the interior ones.
    window = VDNLayout(1039, 7, 133, 7, 1, 129, 0, 1, "both")
    rng = torch.Generator().manual_seed(8)
    tensors = torch.randint(-2, 3, (1, 1041, 21, 128), generator=rng).bfloat16().to(device)
    return window, tensors.split(7, dim=2)


@pytest.mark.cpu
@pytest.mark.parametrize("sparsity", [0.0, 0.8])
@pytest.mark.parametrize("fused_postprocess", [False, True])
@pytest.mark.parametrize("restore_backend", ["triton", "gather"])
def test_paged_eagle_uses_one_shared_bank_and_restores_grouped_jobs(
    monkeypatch, sparsity, fused_postprocess, restore_backend
):
    monkeypatch.setenv("H3_VDN_EAGLE_POSTPROCESS", restore_backend)
    window, (q, k, v) = _paged_window_inputs(torch.device("cpu"))
    q = q.contiguous()
    plan = vdnh3_npu._eagle_preprocess_plan(window, q.device, True)
    assert plan is not None
    assert tuple(plan.windows) != tuple(sorted(plan.windows))
    assert plan.q_span is None
    assert all(job.key_rows is None for job in plan.windows.values())
    gate = torch.full((q.size(1), 7), 0.25, dtype=q.dtype) if fused_postprocess else None
    ops = SimpleNamespace(eagle_block_sparse_attention=_eagle)
    monkeypatch.setattr(vdnh3_npu, "_mindie_ops", lambda: ops)
    reference = vdnh3_npu.vdn_window_attention_npu(
        q, k, v, window, provider="eagle_bsa", softmax_scale=0.07, sparsity=sparsity
    )
    if gate is not None:
        reference[:, : window.used] *= gate[None, : window.used, :, None]
    paged = Mock(side_effect=_paged_eagle_reference)
    eager = Mock(side_effect=AssertionError("unexpected per-window Eagle invocation"))
    ops.eagle_block_sparse_attention_paged = paged
    ops.eagle_block_sparse_attention = eager

    def exact_flash(query, key, value, scale):
        qh, kh, vh = (tensor.transpose(1, 2).float() for tensor in (query, key, value))
        return F.scaled_dot_product_attention(qh, kh, vh, scale=scale).transpose(1, 2).to(query.dtype)

    flash = Mock(side_effect=exact_flash)
    monkeypatch.setattr(vdnh3_npu, "_flash_window_attention", flash)
    log = Mock()
    monkeypatch.setattr(vdnh3_npu.logger, "info", log)
    calls = Mock()
    calls.attach_mock(paged, "paged")
    calls.attach_mock(flash, "flash")
    with vdnh3_npu.log_eagle_engagement(1):
        actual = vdnh3_npu.vdn_window_attention_npu(
            q,
            k,
            v,
            window,
            provider="eagle_bsa",
            softmax_scale=0.07,
            sparsity=sparsity,
            eagle_paged=True,
            eagle_fused_postprocess=fused_postprocess,
            vdn_softmax_gate=gate,
            eagle_pack_q_view=True,
        )
    expected = {
        "denoise_steps": 1,
        "pack": 1,
        "pool": int(bool(sparsity)),
        "score": int(bool(sparsity)),
        "select": int(bool(sparsity)),
        "paged_bsa": 1,
        "per_window_bsa": 0,
        "restore": int(fused_postprocess or restore_backend == "gather"),
        "paged_fallback": 0,
    }
    if restore_backend == "gather":
        expected["gather_restore"] = 1
        assert [call[0] for call in calls.mock_calls] == ["flash", "flash", "paged"]
    assert json.loads(log.call_args.args[1]) == expected
    assert paged.call_count == 1 and flash.call_count == 2 and eager.call_count == 0
    assert [call.args[0].shape[1] for call in flash.call_args_list] == [window.tokens_per_frame] * 2
    kwargs = paged.call_args.kwargs
    assert kwargs["block_table"] is plan.block_table
    assert kwargs["key"].shape == (7, plan.k_index.numel(), 128)
    assert sum(kwargs["actual_seq_lengths_kv"]) > kwargs["key"].size(1)
    windows = window_plan(window, q.device, paged=True)
    for index, (start, stop, keys) in enumerate(windows):
        if start < window.video_start or start >= window.video_end:
            job = plan.windows[index]
            assert kwargs["actual_seq_lengths_kv"][job.mask_index] == window.used
            global_mask = kwargs["block_sparse_mask"][job.mask_index]
            assert global_mask[:, : job.query_blocks, : job.key_blocks].all()
            assert not global_mask[:, job.query_blocks :].any()
        # Dense Flash and masked Eagle can round differently. Sparse rows
        # use the same reference consumer and must match exactly.
        atol = 0.00390625 if keys is None else 0
        torch.testing.assert_close(actual[:, start:stop], reference[:, start:stop], atol=atol, rtol=0)
    assert not actual[:, window.used :].count_nonzero()


@pytest.mark.cpu
@pytest.mark.parametrize("reason", ["missing", "geometry"])
def test_paged_eagle_falls_back_before_pack(monkeypatch, reason):
    window, (q, k, v) = _paged_window_inputs(torch.device("cpu"))
    eager = Mock(side_effect=_eagle)
    ops = SimpleNamespace(eagle_block_sparse_attention=eager)
    if reason == "geometry":
        ops.eagle_block_sparse_attention_paged = Mock(side_effect=AssertionError("unexpected paged invocation"))
        monkeypatch.setattr(vdnh3_npu, "_eagle_preprocess_plan", lambda *args: None)
    monkeypatch.setattr(vdnh3_npu, "_mindie_ops", lambda: ops)
    pack = Mock(side_effect=AssertionError("unexpected paged pack"))
    monkeypatch.setattr(vdnh3_npu, "pack_eagle_qkv", pack)
    with pytest.raises(RuntimeError, match="paged preflight failed"):
        vdnh3_npu.vdn_window_attention_npu(
            q, k, v, window, provider="eagle_bsa", softmax_scale=0.07, eagle_paged=True, eagle_require_paged=True
        )
    eager.assert_not_called()
    pack.assert_not_called()
    out = vdnh3_npu.vdn_window_attention_npu(
        q, k, v, window, provider="eagle_bsa", softmax_scale=0.07, eagle_paged=True
    )
    pack.assert_not_called()
    assert eager.call_count == len(window_plan(window, q.device))
    torch.testing.assert_close(out, _reference(q, k, v, window, 0.07), atol=0.005, rtol=0.01)


@pytest.mark.cpu
@pytest.mark.parametrize("registration", ["preloaded", "lazy", "schema_only", "missing"])
def test_resolve_paged_eagle_uses_dispatcher_without_python_wrapper(monkeypatch, registration):
    lib = torch.library.Library("vdn_paged_test", "FRAGMENT")
    lib.define("eagle(Tensor query) -> Tensor")
    if registration in ("preloaded", "lazy"):
        lib.impl("eagle", lambda query: query, "PrivateUse1")
    packet = torch.ops.vdn_paged_test.eagle
    namespace = SimpleNamespace()
    if registration in ("preloaded", "schema_only"):
        namespace.eagle_block_sparse_attention_paged = packet
    monkeypatch.setattr(torch.ops, "mindiesd", namespace)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(is_current_stream_capturing=lambda: False, get_device_name=lambda _: "Ascend910B4"),
        raising=False,
    )
    monkeypatch.setattr(vdnh3_npu, "eagle_preprocess_npu_supported", lambda *_: True)

    def load_mindie():
        if registration == "lazy":
            namespace.eagle_block_sparse_attention_paged = packet
        return SimpleNamespace()

    load = Mock(side_effect=load_mindie)
    monkeypatch.setattr(vdnh3_npu, "_mindie_ops", load)
    query = SimpleNamespace(requires_grad=False, device=SimpleNamespace(type="npu"))
    op, reason = vdnh3_npu._resolve_paged_eagle(query, query, query)
    if registration in ("preloaded", "lazy"):
        assert op is packet.default and reason is None
    else:
        assert op is None and "has not registered the NPU kernel" in reason
    assert load.call_count == int(registration in ("lazy", "missing"))


@hardware_test(res={"npu": "A2"}, num_cards=1)
@pytest.mark.parametrize("sparsity", [0.0, 0.8])
def test_paged_eagle_npu_matches_per_window(monkeypatch, sparsity):
    from vllm.triton_utils import HAS_TRITON

    pytest.importorskip("torch_npu")
    ops = pytest.importorskip("mindiesd.layers._custom_ops")
    if not HAS_TRITON or "910B4" not in torch.npu.get_device_name().upper():
        pytest.skip("Paged Eagle requires Triton Ascend and Ascend 910B4")
    window, (q, k, v) = _paged_window_inputs(torch.device("npu"))
    native, reason = vdnh3_npu._resolve_paged_eagle(q, k, v)
    if native is None:
        pytest.skip(reason)
    # Exercise a wheel that exposes the legacy wrapper only.
    monkeypatch.setattr(
        vdnh3_npu, "_mindie_ops", lambda: SimpleNamespace(eagle_block_sparse_attention=ops.eagle_block_sparse_attention)
    )
    paged = Mock(wraps=vdnh3_npu._paged_eagle_window)
    monkeypatch.setattr(vdnh3_npu, "_paged_eagle_window", paged)
    kwargs = dict(provider="eagle_bsa", softmax_scale=0.07, sparsity=sparsity)
    reference = vdnh3_npu.vdn_window_attention_npu(q, k, v, window, **kwargs)
    actual = vdnh3_npu.vdn_window_attention_npu(q, k, v, window, eagle_paged=True, eagle_require_paged=True, **kwargs)
    assert paged.call_count == 1
    assert paged.call_args.args[5] is native
    torch.testing.assert_close(actual.cpu(), reference.cpu(), atol=0.01, rtol=0.01)


@pytest.mark.cpu
def test_laser_recovers_fp16_value_overflow_and_retries_scores(monkeypatch):
    window = VDNLayout(4, 0, 0, 1, 1, 4, 1, 1)
    q = torch.ones(1, 4, 1, 128, dtype=torch.bfloat16)
    v = torch.full_like(q, 2**17)
    scales = []

    def inject_overflow(query, key, value, **kwargs):
        scales.append(kwargs["scale_value"])
        if len(scales) == 1:
            return None, torch.full_like(query, float("nan"))
        return _laser(query, key, value, **kwargs)

    monkeypatch.setattr(vdnh3_npu, "_mindie_ops", lambda: SimpleNamespace(laser_attention=inject_overflow))
    out = vdnh3_npu.vdn_window_attention_npu(q, q, v, window, provider="laser", softmax_scale=0.125)
    assert scales == [0.125, 0.25]
    torch.testing.assert_close(out, v)


@pytest.mark.cpu
def test_laser_persistent_overflow_raises(monkeypatch):
    window = VDNLayout(4, 0, 0, 1, 1, 4, 1, 1)
    q = torch.ones(1, 4, 1, 128, dtype=torch.bfloat16)
    scales = []

    def nonfinite(query, key, value, **kwargs):
        scales.append(kwargs["scale_value"])
        return None, torch.full_like(query, float("nan"))

    monkeypatch.setattr(vdnh3_npu, "_mindie_ops", lambda: SimpleNamespace(laser_attention=nonfinite))
    with pytest.raises(FloatingPointError, match="Laser"):
        vdnh3_npu.vdn_window_attention_npu(
            q, q, q, window, provider="laser", softmax_scale=0.125, laser_input_scale=256
        )
    assert scales == [8192.0, 16384.0, 32768.0]


@pytest.mark.cpu
def test_laser_does_not_reuse_values_across_forwards(monkeypatch):
    window = VDNLayout(4, 0, 0, 1, 1, 4, 1, 1)
    q = torch.ones(1, 6, 1, 128, dtype=torch.bfloat16)
    monkeypatch.setattr(vdnh3_npu, "_mindie_ops", lambda: SimpleNamespace(laser_attention=_laser))

    for fill in (1, 3):
        v = torch.full_like(q, fill)
        v[:, window.used :] = float("nan")
        actual = vdnh3_npu.vdn_window_attention_npu(q, q, v, window, provider="laser", softmax_scale=0.125)
        torch.testing.assert_close(actual[:, : window.used], v[:, : window.used])
        assert not actual[:, window.used :].count_nonzero()

    with pytest.raises(FloatingPointError, match="Laser"):
        vdnh3_npu.vdn_window_attention_npu(q, q, v.fill_(float("inf")), window, provider="laser", softmax_scale=0.125)
