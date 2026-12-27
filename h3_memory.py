"""Inference-only H3 adapters. Installed in the isolated sample worker only."""
from contextlib import contextmanager


@contextmanager
def _reuse_casts(*layers):
    """Keep weights for a single tiled operation, never across blocks.

    Comfy's --novram otherwise transfers the same matrices from host once per
    tile. Restrict reuse to synchronous transfers in the single worker thread.
    """
    import comfy.ops as ops
    from threading import get_ident
    owner = get_ident()
    original = ops.cast_bias_weight
    casts = {}

    def scoped(module, *args, **kwargs):
        if (get_ident() != owner or module not in layers or hasattr(module, "_v")
                or len(args) > 1 or not kwargs.get("offloadable")):
            return original(module, *args, **kwargs)
        x = args[0] if args else kwargs.get("input")
        if x is None:
            return original(module, *args, **kwargs)
        key = (module, x.dtype, x.device, type(x),
               tuple((k, v) for k, v in kwargs.items() if k != "input"))
        if key not in casts:
            result = original(module, *args, **kwargs)
            stream = result[2]
            if stream is not None and stream[0] is not None:
                return result
            casts[key] = (result[0], result[1], None)
        return casts[key]

    ops.cast_bias_weight = scoped
    try:
        yield
    finally:
        ops.cast_bias_weight = original
        casts.clear()


def _tile_mlp(mlp, rows=8192):
    """The MLP acts independently on each normalized token in the H3 DiT."""
    original = mlp.forward

    def forward(x):
        if x.ndim != 2 or len(x) <= rows:
            return original(x)
        # The block passes a fresh norm2 tensor and never reads it again.
        with _reuse_casts(mlp.fc1, mlp.fc2):
            for tile in x.split(rows):
                tile.copy_(original(tile))
        return x

    mlp.forward = forward


def _tile_attention(attn, rows=4096, heads_per_call=8):
    """Keep full attention over time and space. Split only independent heads.

    The normalized input to H3 attention is private scratch space. After QKV
    projection we can reuse it for out_proj. Never allocate a second full QKV.
    """
    import comfy.ops as ops
    import comfy.model_management as mm
    import comfy.quant_ops as quant
    original = attn.forward

    def forward(x, rope_freqs=None, transformer_options=None):
        if x.ndim != 2 or len(x) < 40000 or rope_freqs is None:
            return original(x, rope_freqs=rope_freqs, transformer_options=transformer_options or {})
        n, heads, dim = len(x), attn.heads, attn.head_dim
        with _reuse_casts(attn.qkv_proj):
            # Materializing the LoRA-adjusted weight temporarily needs more space
            # than the cached cast. Finish that work before allocating full QKV.
            initial = attn.qkv_proj(x[:rows]).view(-1, 3, heads, dim)
            bank = x.new_empty(n, 3, heads, dim)
            bank[:rows].copy_(initial)
            del initial
            for i in range(rows, n, rows):
                bank[i:i + rows].copy_(attn.qkv_proj(x[i:i + rows]).view(-1, 3, heads, dim))
        q, k, v = bank.unbind(1)
        quant.ck.rms_rope_split_half_(
            q.unsqueeze(0), k.unsqueeze(0), rope_freqs,
            mm.cast_to(attn.q_norm.weight, device=x.device),
            mm.cast_to(attn.k_norm.weight, device=x.device),
            epsilon=attn.q_norm.eps, rot_dim=rope_freqs.shape[-3] * 2)
        for i in range(0, heads, heads_per_call):
            group = slice(i, i + heads_per_call)
            # Same scale and all keys for every query, with no attention mask.
            result = ops.scaled_dot_product_attention(*(
                t[:, group].transpose(0, 1).unsqueeze(0) for t in (q, k, v)))
            q[:, group].copy_(result.squeeze(0).transpose(0, 1))
            del result
        with _reuse_casts(attn.out_proj):
            for i in range(0, n, rows):
                y = q[i:i + rows].contiguous().view(-1, heads * dim)
                x[i:i + rows].copy_(attn.out_proj(y))
        return x

    attn.forward = forward


def _sparse(model, state):
    import torch
    import comfy_kitchen as ck
    from comfy_extras import nodes_sparse_attention as sparse
    if not ck.sol_attn_is_available(torch.device("cuda")):
        raise RuntimeError("快速模式需要支持 SOL 的显卡和 comfy-kitchen，请改用标准模式。")
    original = sparse.h3_sparse_attention
    sol = ck.sol_attn_chunked

    def single_pass(chunks, tokens, heads, *args, **kwargs):
        # SOL needs two passes for first-step statistics. A bounded iterable lets
        # the kernel reuse each projected tile instead of running QKV twice.
        if (callable(chunks) and kwargs.get("kmean") is None
                and tokens * heads * 128 * 3 * 2 <= 1800 * 2**20):
            chunks = chunks()
        return sol(chunks, tokens, heads, *args, **kwargs)

    def cached(attn, x, rope_freqs, transformer_options, patch, block_index):
        # Our BasicGuider has one positive branch. Its UUIDs may change on restart.
        # Restore the previous SOL statistics under the current branch's key.
        key = (block_index, x.shape[0], tuple(transformer_options.get("uuids", ())))
        if key not in patch.pooled and block_index in state.sparse:
            previous = state.sparse[block_index]
            if any(t.shape != (attn.heads, attn.head_dim) for t in previous):
                raise ValueError("快速模式断点与当前模型不匹配。请关闭步骤断点后重试。")
            patch.pooled[key] = tuple(t.to(x.device) for t in previous)
        with _reuse_casts(attn.qkv_proj):
            result = original(attn, x, rope_freqs, transformer_options, patch, block_index)
        state.sparse_calls += 1
        if state.saving or block_index in state.sparse:
            if key not in patch.pooled:
                state.saving = False
                print("无法保存当前 SOL 统计信息，后续步骤不再写入断点。", flush=True)
            else:
                state.sparse[block_index] = patch.pooled[key]
        return result

    ck.sol_attn_chunked = single_pass
    sparse.h3_sparse_attention = cached
    blocks = model.model.diffusion_model.blocks
    start = 0.2
    state.sparse_start = float(model.get_model_object("model_sampling").percent_to_sigma(start))
    return sparse.apply_block_sparse_attention(
        model, tau=1.0, topk_ratio=0.0, vsa=False, start_percent=start, end_percent=1.0,
        min_tokens=12288, dense_blocks={0, 1, len(blocks)-2, len(blocks)-1},
        sink_conditioning="exact_kv_and_rows", extra_tokens=256, verbose=True)


def prepare_model(model, recipe, width, height, count, state):
    if width * height > 1344 * 768 and count >= 56:
        print("H3 wide canvas: split independent heads and MLP rows", flush=True)
        import torch

        def release_unused(_block, _args):
            # Wide H3 frames leave little room for the driver and desktop.
            # Drop unused CUDA allocator slabs at attention-mode boundaries
            # and periodically between blocks. Live tensors stay on device.
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        blocks = model.model.diffusion_model.blocks
        for i, block in enumerate(blocks):
            if i in (0, 2, len(blocks) - 2) or (i > 2 and (i - 2) % 12 == 0):
                block.register_forward_pre_hook(release_unused)
            _tile_mlp(block.mlp)
            _tile_attention(block.attn)
    return _sparse(model, state) if recipe.sparse else model
