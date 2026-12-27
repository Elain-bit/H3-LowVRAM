"""Exercise the wide-frame adapter with small CPU projections and mock kernels."""
from types import SimpleNamespace as NS
import sys
import unittest
from unittest.mock import patch

import h3_memory
from render_options import RECIPES

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Optional CPU tensor checks in a PyTorch environment")
class WideFrameTests(unittest.TestCase):
    def test_first_tile_is_used_once_and_remainder_is_preserved(self):
        calls = []
        sizes = []

        def project(x):
            calls.append(len(x))
            return torch.cat([x, 2*x, 3*x], dim=1)

        def attend(q, k, v):
            sizes.append(tuple(q.shape))
            return q + k + v

        ops = NS(scaled_dot_product_attention=attend, cast_bias_weight=None)
        mm = NS(cast_to=lambda w, **kw: w)
        quant = NS(ck=NS(rms_rope_split_half_=lambda *a, **kw: None))
        comfy = NS(ops=ops, model_management=mm, quant_ops=quant)
        modules = {"comfy": comfy, "comfy.ops": ops, "comfy.model_management": mm,
                   "comfy.quant_ops": quant}
        norm = NS(weight=None, eps=1e-6)
        attn = NS(forward=None, heads=3, head_dim=2, q_norm=norm, k_norm=norm,
                  qkv_proj=project, out_proj=lambda x: x + 1)
        x = torch.arange(40003 * 6, dtype=torch.float32).reshape(-1, 6)
        expected = 6*x + 1
        with patch.dict(sys.modules, modules):
            h3_memory._tile_attention(attn, rows=4096, heads_per_call=2)
            result = attn.forward(x, rope_freqs=torch.ones(1, 1, 1))
        self.assertEqual(calls, [4096]*9 + [3139])
        self.assertEqual(sizes, [(1, 2, 40003, 2), (1, 1, 40003, 2)])
        self.assertTrue(torch.equal(result, expected))
        self.assertIsNone(ops.cast_bias_weight)

    def test_trim_hook_boundaries_exclude_small_jobs(self):
        installed = []
        blocks = [NS(mlp=None, attn=None,
                     register_forward_pre_hook=lambda hook, i=i: installed.append(i)) for i in range(50)]
        model = NS(model=NS(diffusion_model=NS(blocks=blocks)))
        with patch.object(h3_memory, "_tile_mlp"), patch.object(h3_memory, "_tile_attention"):
            for w, h, n in ((1344, 768, 124), (1920, 1088, 39)):
                h3_memory.prepare_model(model, RECIPES["standard"], w, h, n, None)
            self.assertFalse(installed)
            h3_memory.prepare_model(model, RECIPES["standard"], 1088, 1920, 124, None)
            self.assertEqual(installed, [0, 2, 14, 26, 38, 48])
