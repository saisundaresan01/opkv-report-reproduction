"""Model-level skew preparation and query/key dimension ranking for OPT."""

from functools import partial
from contextlib import contextmanager
import hashlib
import importlib.util
import os
from pathlib import Path

import torch


@contextmanager
@torch.inference_mode()
def stock_skewed_model(model, weights):
    """Temporarily install stock's folded Q/K weights in sparse OPT layers.

    vLLM uses separate bias and attention scaling; stock folds both into Q.
    The first two dense layers retain their original projections in this pilot.
    """
    layers = model.model.decoder.layers
    if set(weights) != set(range(2, len(layers))):
        raise ValueError("stock-skew pilot requires all sparse-layer weights")
    if getattr(model, "_opkv_stock_skew_active", False):
        raise ValueError("stock-skew model contexts cannot be nested")
    saved = []
    try:
        for layer_id, (wq, wk) in weights.items():
            attn = layers[layer_id].self_attn
            projection = attn.qkv_proj
            width = attn.num_heads * attn.head_dim
            saved.append(
                (
                    projection,
                    projection.weight[: 2 * width].clone(),
                    projection.bias[: 2 * width].clone(),
                    attn.attn.impl,
                    attn.attn.impl.scale,
                )
            )
            projection.weight[:width].copy_(wq[:, :-1])
            projection.bias[:width].copy_(wq[:, -1])
            projection.weight[width : 2 * width].copy_(wk[:, :-1])
            projection.bias[width : 2 * width].copy_(wk[:, -1])
            attn.attn.impl.scale = 1.0
        model._opkv_stock_skew_active = True
        yield
    finally:
        for projection, weight, bias, impl, scale in saved:
            projection.weight[: weight.shape[0]].copy_(weight)
            projection.bias[: bias.shape[0]].copy_(bias)
            impl.scale = scale
        if getattr(model, "_opkv_stock_skew_active", False):
            del model._opkv_stock_skew_active


def rank_query_key(query, key, heads, dim, ratio, query_scale):
    """Rank unscaled Q and K in the same units. Inputs use folded Q scaling."""
    retained = int(dim * ratio)
    if retained < 1:
        raise ValueError("partial ratio retains no head dimensions")
    importance = query.float().abs().div_(query_scale).add_(key.float().abs())
    totals = importance.view(-1, heads, dim).sum(0)
    return torch.argsort(totals, descending=True, stable=True)[:, :retained][None]


@torch.inference_mode()
def prepare_offline_weights(llm, sample, *, weight_heads=False):
    """One prefill per model instance, before installing any request hooks.

    Compute V from the calibration query for each head. Apply V.T to the
    augmented projection weights. Only the selector reads these rotated copies.
    """
    if sample is None:
        if weight_heads:
            raise ValueError("projected value head weights require offline calibration")
        return None, None
    from vllm import SamplingParams

    runner = llm.llm_engine.model_executor.driver_worker.model_runner
    layers = runner.model.model.decoder.layers
    weights, handles, score_errors = {}, [], []
    digest = hashlib.sha256()
    head_weights = {}
    skew_mode = os.getenv("OPKV_SKEW_MODE", "local")
    if skew_mode not in ("local", "stock"):
        raise ValueError("unknown offline skew mode")
    stock_skew = None
    if skew_mode == "stock":
        source = Path(
            "third_party/infinigen/speedup/infinigen/infinigen/skewing_controller.py"
        )
        spec = importlib.util.spec_from_file_location("stock_skew", source)
        stock_skew = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(stock_skew)

    def capture(layer_id, attn, module, args, output):
        heads, dim = attn.num_heads, attn.head_dim
        width = heads * dim
        q = output[0][:, :width].reshape(-1, heads, dim)
        if (
            layer_id in weights
            or q.shape[0] != len(sample["prompt_token_ids"])
            or q.shape[0] < dim
        ):
            raise ValueError("offline skew requires one complete calibration prefill")
        if weight_heads:
            from .head_reduction import projected_value_weights

            values = output[0][:, 2 * width :].reshape(-1, heads, dim)
            head_weights[layer_id] = projected_value_weights(
                values, attn.out_proj.weight
            ).tolist()
        augmented = torch.cat(
            (module.weight[: 2 * width], module.bias[: 2 * width, None]), dim=1
        )
        wq, wk = augmented.chunk(2)

        def rotate(w):
            return torch.bmm(rotations, w.reshape(heads, dim, -1)).reshape(width, -1)

        if stock_skew is None:
            rotations = torch.stack(
                [
                    torch.linalg.svd(head.float(), full_matrices=False)[2]
                    for head in q.unbind(1)
                ]
            ).to(q.dtype)
            digest.update(rotations.contiguous().cpu().numpy().tobytes())
            weights[layer_id] = rotate(wq * attn.scaling), rotate(wk)
        else:
            wq = (wq * attn.scaling).clone()
            wk = wk.clone()
            hidden = args[0]
            aug_hidden = torch.cat((hidden, torch.ones_like(hidden[:, :1])), -1)
            q_stock = torch.nn.functional.linear(aug_hidden, wq).view(1, -1, heads, dim)
            k_stock = torch.nn.functional.linear(aug_hidden, wk).view(1, -1, heads, dim)
            weights[layer_id] = stock_skew.skew(q_stock, k_stock, wq, wk, heads, dim)
            for weight in weights[layer_id]:
                digest.update(weight.contiguous().cpu().numpy().tobytes())
        # Compare full-width dot products on evenly spaced calibration positions,
        # including the folded bias and Q scaling actually used by the plugin.
        stride = max(1, len(q) // 16)
        hidden = args[0][::stride]
        augmented_hidden = torch.cat((hidden, torch.ones_like(hidden[:, :1])), -1)
        q_rot, k_rot = [
            torch.nn.functional.linear(augmented_hidden, w).reshape(-1, heads, dim)
            for w in weights[layer_id]
        ]
        k = output[0][:, width : 2 * width].reshape(-1, heads, dim)

        def scores(q, k):
            return torch.einsum("thd,shd->hts", q.float(), k.float())

        expected = scores(q[::stride] * attn.scaling, k[::stride])
        residual = scores(q_rot, k_rot) - expected
        error = (residual.norm() / expected.norm().clamp_min(1e-12)).item()
        if not error < 0.005:
            raise RuntimeError(
                f"full-width rotated QK mismatch in layer {layer_id}: {error}"
            )
        score_errors.append(error)

    try:
        for i, layer in enumerate(layers[2:], start=2):
            attn = layer.self_attn
            handles.append(
                attn.qkv_proj.register_forward_hook(partial(capture, i, attn))
            )
        outputs = llm.generate(
            [{"prompt_token_ids": sample["prompt_token_ids"]}],
            SamplingParams(
                temperature=0, max_tokens=1, ignore_eos=True, detokenize=False
            ),
            use_tqdm=False,
        )
        if len(outputs) != 1 or set(weights) != set(range(2, len(layers))):
            raise RuntimeError("incomplete offline skew preparation")
    finally:
        for handle in handles:
            handle.remove()
    return weights, dict(
        **({"projected_value_weights": head_weights} if weight_heads else {}),
        source_id=sample["source_id"],
        sample_sha256=sample["token_sha256"],
        **{
            "rotations_sha256"
            if skew_mode == "local"
            else "skewed_weights_sha256": digest.hexdigest()
        },
        layers=len(weights),
        **({"skew_mode": skew_mode} if skew_mode != "local" else {}),
        max_layer_relative_qk_error=max(score_errors),
        weight_bytes=sum(
            t.numel() * t.element_size() for pair in weights.values() for t in pair
        ),
    )
