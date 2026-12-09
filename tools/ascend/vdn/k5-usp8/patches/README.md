# MindIE-SD Paged Eagle BSA for K5 Ref2VA

`mindiesd-paged-bsa.patch` applies to MindIE-SD dev at commit
`27f62c0e9a0b8bfbc35fe667e509609f9c10bdfe`. It includes
[MindIE-SD PR 930](https://gitcode.com/Ascend/MindIE-SD/pull/930) and extends
it to accept padded masks for batches of jobs with different logical query
and KV lengths. The kernel ignores selected padding beyond each logical KV
length before reading the page table.

Apply the patch in the pinned MindIE-SD checkout:

```sh
git apply --check /path/to/mindiesd-paged-bsa.patch
git apply /path/to/mindiesd-paged-bsa.patch
```

Build the `eagle_block_sparse_attention` OPP for `ascend910b` and the
MindIE-SD PyTorch plugin against the CANN and PyTorch versions in the inference
container. Install both artifacts, put the rebuilt OPP before older Eagle OPPs
in `ASCEND_CUSTOM_OPP_PATH`, and use the patched MindIE-SD Python package.

Set `vdn_npu_eagle_paged` and `vdn_npu_eagle_require_paged` to `true` in the
`VDNH3_ATTN` DiT attention config. With both anchor frames enabled, K5 Ref2VA
uses FlashAttention for the first and last video frames and one Paged Eagle BSA
call for the five global jobs and fifteen window jobs.
