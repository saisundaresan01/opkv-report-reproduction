"""Development InfiniGen rehearsal plugin for stock vLLM OPT."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import torch

from .query_window import HISTORY, WINDOW_MODES, QueryWindow
from .skew import rank_query_key


def stock_fixed_head_indices(hidden, weight, keys, heads, count):
    """Use stock's head-wise top-k with an explicitly matched count."""
    batch = hidden.shape[0]
    query = torch.nn.functional.linear(hidden, weight)
    query = query.view(batch, 1, heads, -1).permute(0, 2, 1, 3)
    scores = torch.bmm(query.reshape(batch * heads, 1, -1), keys.permute(1, 2, 0))
    return (
        torch.topk(scores.permute(2, 1, 0), count, dim=0)
        .indices.reshape(count, batch, heads)
        .permute(1, 2, 0)
    )


def stock_layer_indices(scores, batch, heads, cap, alpha, count_policy, reduction):
    """Aggregate stock partial attention scores into one ID set per request."""
    if scores.ndim != 3 or scores.shape[:2] != (batch * heads, 1):
        raise ValueError("stock layer scores must have [batch*heads, 1, tokens] shape")
    if count_policy not in ("upstream", "cap") or reduction not in ("mean", "max"):
        raise ValueError("unsupported layer count policy or reduction")
    if count_policy == "cap":
        count = cap
    else:
        threshold = scores.max(dim=-1, keepdim=True).values - alpha
        count = min(
            int((scores > threshold).to(scores.dtype).sum(-1).mean().item()), cap
        )
    probabilities = scores.view(batch, heads, -1).float().softmax(-1)
    layer_scores = (
        probabilities.mean(1) if reduction == "mean" else probabilities.max(1).values
    )
    return torch.argsort(layer_scores, dim=-1, descending=True, stable=True)[:, :count]


class InfiniGenPlugin:
    def __init__(
        self,
        model,
        *,
        alpha=4.0,
        partial_ratio=0.2,
        cap_fraction=0.2,
        fixed_max_kv=None,
        shared_prefill_dimensions=False,
        dimension_rank="query",
        offline_weights=None,
        head_weights=None,
        replay=None,
        aggregation="mean_probabilities",
        count_policy="upstream",
        record_trace=True,
        live_replay_trace=None,
        resident_sketch_layers=None,
        batch_decode_keys=False,
        full_skew_keys=False,
        trace_head_ids=False,
        cache_full_skew_indices=False,
        stock_phase_profile=None,
    ):
        self.live_replay_trace = live_replay_trace
        self.alpha, self.partial_ratio, self.cap_fraction = (
            alpha,
            partial_ratio,
            cap_fraction,
        )
        if fixed_max_kv is not None and (
            type(fixed_max_kv) is not int or fixed_max_kv < 1
        ):
            raise ValueError("fixed max KV must be a positive integer")
        self.fixed_max_kv = fixed_max_kv
        if shared_prefill_dimensions and (
            offline_weights is None or dimension_rank != "query"
        ):
            raise ValueError(
                "shared prefill dimensions require offline weights and query ranking"
            )
        self.shared_prefill_dimensions = shared_prefill_dimensions
        if dimension_rank not in ("query", "query_key"):
            raise ValueError("unknown prefill dimension ranking")
        self.dimension_rank = dimension_rank
        self.offline_weights = offline_weights
        self.states, self.selected, self.handles = {}, {}, []
        self.batch_decode_keys = batch_decode_keys
        self.full_skew_keys = full_skew_keys
        self.full_skew_indices = {}
        self.cache_full_skew_indices = cache_full_skew_indices
        self.full_skew_batch_indices = {}
        self.trace_head_ids = trace_head_ids
        self.stock_phase_profile = stock_phase_profile
        self.head_trace = []
        self.validation_indices = {}
        self.key_storage = {}
        self.query_windows = {}
        self.prefill_tail = {}
        self.step, self.metadata, self.current_layer = None, None, None
        if aggregation not in (
            "mean_probabilities",
            "max_probabilities",
            "mean_logits",
            "max_logits",
            "per_head",
            "stock_per_head",
            "stock_layer_mean",
            "stock_layer_max",
            "projected_probabilities",
            "coverage_probabilities",
            *WINDOW_MODES,
        ):
            raise ValueError("unknown layer aggregation")
        if (aggregation == "projected_probabilities") != (head_weights is not None):
            raise ValueError(
                "projected probabilities require a calibrated weight for every head"
            )
        self.head_weights = (
            {}
            if head_weights is None
            else {
                int(i): torch.tensor(
                    row, device=offline_weights[int(i)][0].device, dtype=torch.float32
                )
                for i, row in head_weights.items()
            }
        )
        self.selected_heads = {}
        self.selection_events = {}
        self.record_selection_events = False
        if count_policy not in ("upstream", "cap"):
            raise ValueError("unknown recall-count policy")
        if aggregation in (
            "stock_per_head",
            "stock_layer_mean",
            "stock_layer_max",
        ) and (
            not shared_prefill_dimensions
            or (
                aggregation == "stock_per_head"
                and (
                    replay is not None or record_trace or live_replay_trace is not None
                )
            )
        ):
            raise ValueError(
                "stock pilot requires shared dimensions and per-head selection without replay or tracing"
            )
        if batch_decode_keys and (
            aggregation != "stock_per_head" or not shared_prefill_dimensions
        ):
            raise ValueError(
                "batched decode keys require the stock selector and shared dimensions"
            )
        if full_skew_keys and (
            aggregation not in ("stock_per_head", "stock_layer_mean", "stock_layer_max")
            or not shared_prefill_dimensions
            or offline_weights is None
            or batch_decode_keys
            or not getattr(model, "_opkv_stock_skew_active", False)
        ):
            raise ValueError(
                "full skew keys require installed skew weights and the stock selector"
            )
        if trace_head_ids and aggregation not in (
            "stock_per_head",
            "stock_layer_mean",
            "stock_layer_max",
        ):
            raise ValueError("head trace requires the stock selector")
        if cache_full_skew_indices and not full_skew_keys:
            raise ValueError("cached indices require full skew keys")
        self.count_policy = count_policy
        self.aggregation = aggregation
        self.replay = replay
        self.replay_cursor = 0
        self.record_trace = record_trace
        self.selection_trace = []
        self.selection_counts = []
        self.selection_digest = hashlib.sha256()
        self.stage_selection = os.getenv("OPKV_STAGE_SELECTION") == "1"
        self.fast_host_indices = os.getenv("OPKV_FAST_HOST_INDICES") == "1"
        self.batched_selector = None
        if os.getenv("OPKV_BATCH_SELECTOR") == "1":
            if (
                aggregation
                not in (
                    "max_probabilities",
                    "mean_probabilities",
                    "max_logits",
                    "mean_logits",
                )
                or full_skew_keys
                or resident_sketch_layers is not None
            ):
                raise ValueError(
                    "batched selector requires standard shared scores and resident sketches"
                )
            from .batched_selector import BatchedSelector

            self.batched_selector = BatchedSelector()
        self.host_selection_buffers = {}
        self.staged_selection = {}
        self.layers = model.model.decoder.layers
        self.resident_sketch_layers = (
            len(self.layers) - 2
            if resident_sketch_layers is None
            else resident_sketch_layers
        )
        if (
            type(self.resident_sketch_layers) is not int
            or not 0 <= self.resident_sketch_layers <= len(self.layers) - 2
        ):
            raise ValueError("resident sketch layers must fit the sparse model")
        if self.full_skew_keys and self.resident_sketch_layers != len(self.layers) - 2:
            raise ValueError("full skew keys require GPU-resident partial-key sketches")
        self.sketch_stage = None
        self.sketch_bytes = dict(prefill_d2h=0, decode_d2h=0, decode_h2d=0)
        self.upstream = {}
        for name in (
            "skewing_controller",
            "partial_weight_generation_controller",
            "kv_selection_controller",
        ):
            path = (
                Path("third_party/infinigen/speedup/infinigen/infinigen") / f"{name}.py"
            )
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.upstream[name] = module

    def begin_step(self, step, metadata):
        self.step, self.metadata = step, metadata
        for key in tuple(self.states):
            if key[0] in step.retired:
                del self.states[key]
                self.key_storage.pop(key, None)
                self.full_skew_indices.pop(key, None)
                self.validation_indices.pop(key, None)
                self.query_windows.pop(key, None)
        self.selected.clear()
        self.selected_heads.clear()
        self.selection_events.clear()
        self.staged_selection.clear()

    def install(self):
        if self.handles:
            raise RuntimeError("plugin is already installed")
        for layer_id, layer in enumerate(self.layers):

            def hook(module, args, kwargs, layer_id=layer_id):
                result = self._before_attention(layer_id, module, kwargs)
                target = layer_id + 1
                if (
                    self.stage_selection
                    and self.step.decode
                    and (2 <= target < len(self.layers))
                ):
                    self._stage_host_selection(target)
                return result

            self.handles.append(
                layer.self_attn.register_forward_pre_hook(hook, with_kwargs=True)
            )
            if self.full_skew_keys and layer_id >= 2:

                def capture(
                    module, args, output, layer_id=layer_id, attention=layer.self_attn
                ):
                    if output[0].ndim == 2:
                        self._capture_full_skew(layer_id, attention, output[0])

                self.handles.append(
                    layer.self_attn.qkv_proj.register_forward_hook(capture)
                )

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.states.clear()
        self.key_storage.clear()
        self.full_skew_indices.clear()
        self.full_skew_batch_indices.clear()
        self.validation_indices.clear()
        self.head_trace.clear()
        self.query_windows.clear()
        self.prefill_tail.clear()
        self.sketch_stage = None
        self.selected.clear()
        self.selected_heads.clear()
        self.selection_events.clear()
        for _, _, _, event in self.staged_selection.values():
            event.synchronize()
        self.staged_selection.clear()
        self.host_selection_buffers.clear()
        if self.batched_selector is not None:
            self.batched_selector.clear()
        self.step = self.metadata = None

    def sketch_allocation(self):
        sizes = dict(gpu=0, host=0, stage=0)
        for storage in self.key_storage.values():
            sizes["gpu" if storage.is_cuda else "host"] += (
                storage.numel() * storage.element_size()
            )
        if self.sketch_stage is not None:
            sizes["stage"] = (
                self.sketch_stage.numel() * self.sketch_stage.element_size()
            )
        if self.query_windows:
            sizes["query_history"] = sum(
                w.buffer.numel() * w.buffer.element_size()
                for w in self.query_windows.values()
            )
        return sizes

    def projection_storage(self):
        """Live unique CUDA storage backing full and per-owner selector weights."""
        seen = set()
        report = {}
        groups = (
            ("offline", (pair for pair in (self.offline_weights or {}).values())),
            ("request_partial", ((q, k) for q, k, _ in self.states.values())),
        )
        for name, pairs in groups:
            size = count = 0
            for pair in pairs:
                for tensor in pair:
                    if tensor is None:
                        continue
                    storage = tensor.untyped_storage()
                    key = (tensor.device, storage.data_ptr())
                    if tensor.is_cuda and key not in seen:
                        seen.add(key)
                        count += 1
                        size += storage.nbytes()
            report[name] = dict(unique_storages=count, bytes=size)
        return report

    def _request_weights(self, module, h, heads, dim):
        skew = self.upstream["skewing_controller"]
        if h.shape[1] < dim:
            raise ValueError("calibration prompt must contain at least head_dim tokens")
        qkv, _ = module.qkv_proj(h)
        q, k, _ = qkv.chunk(3, dim=-1)
        width = heads * dim
        wq = skew.weight_bias_concat(
            module.qkv_proj.weight[:width].clone(),
            module.qkv_proj.bias[:width],
            scaling=True,
            head_dim=dim,
        )
        wk = skew.weight_bias_concat(
            module.qkv_proj.weight[width : 2 * width].clone(),
            module.qkv_proj.bias[width : 2 * width],
        )
        return skew.skew(
            (q * module.scaling).view(1, -1, heads, dim),
            k.view(1, -1, heads, dim),
            wq,
            wk,
            heads,
            dim,
        )

    @torch.inference_mode()
    def _capture_full_skew(self, layer_id, module, qkv):
        """Populate partial KV directly from the actual skewed full projection."""
        heads, dim = module.num_heads, module.head_dim
        query, keys, _ = qkv.chunk(3, -1)
        partial = self.upstream["partial_weight_generation_controller"]
        if self.step.prefill:
            if self.step.decode:
                raise ValueError("full-skew pilot requires a fixed cohort")
            owners = self.step.prefill
            starts = self.metadata.query_start_loc.tolist()
            lengths = [starts[i + 1] - starts[i] for i in range(len(owners))]
            if not lengths or len(set(lengths)) != 1:
                raise ValueError("full-skew pilot requires equal prompt lengths")
            count, batch = lengths[0], len(owners)
            if count > 2048:
                raise ValueError("full-skew prefill exceeds the configured context")
            index = partial.partial_weight_index_generation(
                query[:count].view(1, count, heads * dim),
                heads,
                dim,
                self.partial_ratio,
            ).repeat(batch, 1, 1)
            if self.cache_full_skew_indices:
                self.full_skew_batch_indices[layer_id] = (tuple(owners), index)
            wq, _ = self.offline_weights[layer_id]
            pwq = partial.set_partial_weight(wq, index, heads, dim)
            full_keys = (
                keys.view(batch, count, heads, dim)
                .permute(1, 0, 2, 3)
                .reshape(count, batch * heads, dim)
            )
            sketches = partial.set_partial_cache(full_keys, index, heads, dim).view(
                count, batch, heads, -1
            )
            for row, owner in enumerate(owners):
                shape = (2048, heads, index.shape[-1])
                storage = torch.empty(shape, device=keys.device, dtype=keys.dtype)
                storage[:count].copy_(sketches[:, row])
                self.key_storage[owner, layer_id] = storage
                self.states[owner, layer_id] = (pwq, None, storage[:count])
                self.full_skew_indices[owner, layer_id] = index[row]
                if self.trace_head_ids:
                    self.validation_indices[owner, layer_id] = index[row]
        if self.step.decode:
            owners = self.step.decode
            batch = len(owners)
            if self.cache_full_skew_indices:
                fixed_owners, indices = self.full_skew_batch_indices[layer_id]
                if tuple(owners) != fixed_owners:
                    raise ValueError("cached skew indices require a fixed cohort")
            else:
                indices = torch.stack(
                    [self.full_skew_indices[owner, layer_id] for owner in owners]
                )
            full_keys = keys[self.metadata.num_prefill_tokens :].reshape(
                1, batch * heads, dim
            )
            sketches = partial.set_partial_cache(full_keys, indices, heads, dim).view(
                batch, heads, -1
            )
            for row, owner in enumerate(owners):
                pwq, _, old = self.states[owner, layer_id]
                storage = self.key_storage[owner, layer_id]
                if old.shape[0] >= storage.shape[0]:
                    raise ValueError("partial-key decode exceeds configured context")
                storage[old.shape[0]].copy_(sketches[row])
                self.states[owner, layer_id] = (pwq, None, storage[: old.shape[0] + 1])

    @torch.inference_mode()
    def _before_attention(self, layer_id, module, kwargs):
        if self.step is None:
            raise RuntimeError("plugin requires worker request context")
        self.current_layer = layer_id
        hidden = kwargs["hidden_states"]
        heads, dim = module.num_heads, module.head_dim
        skew = self.upstream["skewing_controller"]
        partial = self.upstream["partial_weight_generation_controller"]
        # Cache keys for this layer are projected from its actual normalized input.
        if layer_id >= 2 and not self.full_skew_keys:
            starts = self.metadata.query_start_loc.tolist() if self.step.prefill else []
            shared_partial = None
            for row, owner in enumerate(self.step.prefill):
                h = hidden[starts[row] : starts[row + 1]][None, :, :]
                if self.offline_weights is None:
                    wq, wk = self._request_weights(module, h, heads, dim)
                else:
                    wq, wk = self.offline_weights[layer_id]
                augmented = skew.reform_hidden_states(h)
                if shared_partial is not None:
                    pwq, pwk, index = shared_partial
                else:
                    query = torch.nn.functional.linear(augmented, wq)
                    if self.dimension_rank == "query":
                        index = partial.partial_weight_index_generation(
                            query, heads, dim, self.partial_ratio
                        )
                    else:
                        key = torch.nn.functional.linear(augmented, wk)
                        index = rank_query_key(
                            query, key, heads, dim, self.partial_ratio, module.scaling
                        )
                    pwq = partial.set_partial_weight(wq, index, heads, dim)
                    pwk = partial.set_partial_weight(wk, index, heads, dim)
                    if self.shared_prefill_dimensions:
                        shared_partial = pwq, pwk, index
                if self.aggregation in WINDOW_MODES:
                    tail = self.prefill_tail.pop((owner, layer_id))
                    past = torch.nn.functional.linear(
                        skew.reform_hidden_states(tail), pwq
                    )
                    self.query_windows[owner, layer_id] = QueryWindow(
                        past.view(-1, heads, index.shape[-1])
                    )
                keys = torch.nn.functional.linear(augmented, pwk).view(
                    -1, heads, index.shape[-1]
                )
                shape = (2048, heads, index.shape[-1])
                if layer_id - 2 < self.resident_sketch_layers:
                    storage = torch.empty(shape, device=keys.device, dtype=keys.dtype)
                else:
                    storage = torch.empty(
                        shape, device="cpu", dtype=keys.dtype, pin_memory=True
                    )
                    if self.sketch_stage is None:
                        self.sketch_stage = torch.empty(
                            shape, device=keys.device, dtype=keys.dtype
                        )
                    self.sketch_bytes["prefill_d2h"] += (
                        keys.numel() * keys.element_size()
                    )
                if keys.shape[0] > storage.shape[0]:
                    raise ValueError(
                        "partial-key prefill exceeds the configured context capacity"
                    )
                storage[: keys.shape[0]].copy_(keys)
                self.key_storage[owner, layer_id] = storage
                self.states[owner, layer_id] = (pwq, pwk, storage[: keys.shape[0]])
                if self.trace_head_ids:
                    self.validation_indices[owner, layer_id] = index[0]
            if self.batched_selector is not None and self.step.prefill:
                self.batched_selector.prepare(
                    layer_id, self.step.prefill, self.states, self.key_storage
                )
            decode_hidden = hidden[self.metadata.num_prefill_tokens :]
            batched_keys = None
            if self.batched_selector is not None and self.step.decode:
                batched_keys = self.batched_selector.project(
                    layer_id,
                    self.step.decode,
                    skew.reform_hidden_states(decode_hidden[:, None, :]),
                    query=False,
                ).view(len(self.step.decode), heads, -1)
            elif self.batch_decode_keys and self.step.decode:
                weights = [
                    self.states[owner, layer_id][1] for owner in self.step.decode
                ]
                if any(weight is not weights[0] for weight in weights[1:]):
                    raise ValueError(
                        "batched decode keys require shared projection weights"
                    )
                batched_keys = torch.nn.functional.linear(
                    skew.reform_hidden_states(decode_hidden[:, None, :]), weights[0]
                ).view(len(weights), heads, -1)
            for row, owner in enumerate(self.step.decode):
                pwq, pwk, keys = self.states[owner, layer_id]
                new = (
                    batched_keys[row]
                    if batched_keys is not None
                    else torch.nn.functional.linear(
                        skew.reform_hidden_states(
                            decode_hidden[row : row + 1, None, :]
                        ),
                        pwk,
                    )
                )
                storage = self.key_storage[owner, layer_id]
                if keys.shape[0] >= storage.shape[0]:
                    raise ValueError("partial-key decode exceeds context capacity")
                storage[keys.shape[0] : keys.shape[0] + 1].copy_(new.view(1, heads, -1))
                if not storage.is_cuda:
                    self.sketch_bytes["decode_d2h"] += new.numel() * new.element_size()
                self.states[owner, layer_id] = (pwq, pwk, storage[: keys.shape[0] + 1])
        # Rehearse the next layer using the current layer's normalized input.
        target = layer_id + 1
        if (
            self.aggregation in WINDOW_MODES
            and 2 <= target < len(self.layers)
            and self.step.prefill
        ):
            starts = self.metadata.query_start_loc.tolist()
            for row, owner in enumerate(self.step.prefill):
                self.prefill_tail[owner, target] = (
                    hidden[
                        max(starts[row], starts[row + 1] - HISTORY) : starts[row + 1]
                    ]
                    .unsqueeze(0)
                    .clone()
                )
        if target < 2 or target >= len(self.layers) or not self.step.decode:
            return
        if self.aggregation in (
            "stock_per_head",
            "stock_layer_mean",
            "stock_layer_max",
        ):
            phase_start = (
                self.stock_phase_profile.begin_gpu("selection")
                if self.stock_phase_profile is not None
                else None
            )
            owners = self.step.decode
            states = [self.states[owner, target] for owner in owners]
            if not self.shared_prefill_dimensions or any(
                state[0] is not states[0][0]
                or state[2].shape != states[0][2].shape
                or not state[2].is_cuda
                for state in states
            ):
                raise ValueError(
                    "stock selector requires a fixed batch with shared dimensions and resident sketches"
                )
            keys = torch.stack([state[2] for state in states], dim=1).flatten(1, 2)
            augmented = skew.reform_hidden_states(
                hidden[self.metadata.num_prefill_tokens :, None, :]
            )
            cap = min(
                self.fixed_max_kv or int(keys.shape[0] * self.cap_fraction),
                keys.shape[0],
            )
            if self.aggregation == "stock_per_head":
                if self.count_policy == "upstream":
                    indices = (
                        self.upstream["kv_selection_controller"]
                        .speculate_attention(
                            augmented, states[0][0], keys, heads, self.alpha, cap
                        )
                        .reshape(-1, len(owners), heads)
                        .permute(1, 2, 0)
                    )
                else:
                    indices = stock_fixed_head_indices(
                        augmented, states[0][0], keys, heads, cap
                    )
            else:
                query = torch.nn.functional.linear(augmented, states[0][0])
                query = query.view(len(owners), 1, heads, -1).permute(0, 2, 1, 3)
                scores = torch.bmm(
                    query.reshape(len(owners) * heads, 1, -1), keys.permute(1, 2, 0)
                )
                layer_ids = stock_layer_indices(
                    scores,
                    len(owners),
                    heads,
                    cap,
                    self.alpha,
                    self.count_policy,
                    "mean" if self.aggregation == "stock_layer_mean" else "max",
                )
                indices = layer_ids[:, None, :].expand(-1, heads, -1)
            if self.stock_phase_profile is not None:
                self.stock_phase_profile.end_gpu("selection", phase_start)
            if self.trace_head_ids:
                self.head_trace.append(indices.cpu())
            for row, owner in enumerate(owners):
                if self.aggregation in ("stock_layer_mean", "stock_layer_max"):
                    ids = layer_ids[row]
                    if self.replay is not None:
                        frame = self.replay[self.replay_cursor]
                        if (
                            frame["layer"] != target
                            or frame["history_tokens"] != keys.shape[0]
                        ):
                            raise RuntimeError(
                                "selection replay disagrees with model execution order"
                            )
                        if self.live_replay_trace is not None:
                            self.live_replay_trace.append(
                                dict(
                                    layer=target,
                                    history_tokens=keys.shape[0],
                                    ids=ids.tolist(),
                                )
                            )
                        ids = torch.tensor(
                            frame["ids"], device=ids.device, dtype=torch.int64
                        )
                    self.replay_cursor += 1
                    if self.record_trace:
                        self.selection_trace.append(
                            dict(
                                layer=target,
                                history_tokens=keys.shape[0],
                                ids=ids.tolist(),
                            )
                        )
                        self.selection_digest.update(
                            json.dumps(
                                [target, ids.tolist()], separators=(",", ":")
                            ).encode()
                        )
                    self.selected[owner, target] = ids
                    self.selected_heads[owner, target] = ids[None, :].expand(heads, -1)
                    self.selection_counts.append(ids.numel())
                else:
                    self.selected_heads[owner, target] = indices[row]
                    self.selection_counts.append(indices.shape[-1])
            if self.record_selection_events:
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream())
                self.selection_events[target] = event
            return
        scores_by_owner = []
        window_scores = {}
        decode_hidden = hidden[self.metadata.num_prefill_tokens :]
        batched_queries = None
        batch_scores = None
        if self.batched_selector is not None:
            length = self.states[self.step.decode[0], target][2].shape[0]
            batch_scores = self.batched_selector.scores(
                target,
                self.step.decode,
                skew.reform_hidden_states(decode_hidden[:, None, :]),
                length,
            )
            scores_by_owner = list(zip(self.step.decode, batch_scores, strict=True))
        elif self.shared_prefill_dimensions and len(self.step.decode) > 1:
            weights = [self.states[owner, target][0] for owner in self.step.decode]
            if all(weight is weights[0] for weight in weights[1:]):
                batched_queries = torch.nn.functional.linear(
                    skew.reform_hidden_states(decode_hidden[:, None, :]), weights[0]
                ).view(len(weights), heads, 1, -1)
        for row, owner in enumerate(self.step.decode if batch_scores is None else ()):
            pwq, _, keys = self.states[owner, target]
            query = (
                batched_queries[row]
                if batched_queries is not None
                else torch.nn.functional.linear(
                    skew.reform_hidden_states(decode_hidden[row : row + 1, None, :]),
                    pwq,
                ).view(heads, 1, -1)
            )
            if not keys.is_cuda:
                # The single staging row is reused in order on the selector stream.
                stage = self.sketch_stage[: keys.shape[0]]
                stage.copy_(keys, non_blocking=True)
                self.sketch_bytes["decode_h2d"] += keys.numel() * keys.element_size()
                keys = stage
            scores = torch.bmm(query, keys.permute(1, 2, 0))[:, 0, :]
            scores_by_owner.append((owner, scores))
            if self.aggregation in WINDOW_MODES:
                latest = scores.float().softmax(-1).amax(0)
                window_scores[owner] = self.query_windows[
                    owner, target
                ].reduce_and_append(keys, query, latest, self.aggregation)
        # Preserve speedup-code count averaging across batch AND heads. Histories
        # may be ragged; each request is capped separately at its configured ratio.
        shared_count = None
        if self.count_policy == "upstream":
            counts = torch.stack(
                [
                    (scores > scores.max(-1, keepdim=True).values - self.alpha)
                    .to(scores.dtype)
                    .sum(-1)
                    for _, scores in scores_by_owner
                ]
            )
            shared_count = int(counts.mean().item())
        batched_ids = None
        if batch_scores is not None:
            cap = (
                min(self.fixed_max_kv, length)
                if self.fixed_max_kv is not None
                else max(1, int(length * self.cap_fraction))
            )
            count = cap if self.count_policy == "cap" else min(shared_count, cap)
            values = batch_scores.float()
            if self.aggregation.endswith("probabilities"):
                values = values.softmax(-1)
            combined = (
                values.mean(1)
                if self.aggregation.startswith("mean")
                else values.max(1).values
            )
            batched_ids = torch.argsort(combined, dim=-1, descending=True, stable=True)[
                :, :count
            ]
        for row, (owner, scores) in enumerate(scores_by_owner):
            cap = (
                min(self.fixed_max_kv, scores.shape[-1])
                if self.fixed_max_kv is not None
                else max(1, int(scores.shape[-1] * self.cap_fraction))
            )
            count = cap if self.count_policy == "cap" else min(shared_count, cap)
            if self.aggregation == "per_head":
                self.selected_heads[owner, target] = torch.argsort(
                    scores, dim=-1, descending=True, stable=True
                )[:, :count]
            if self.aggregation in WINDOW_MODES:
                ids = torch.argsort(window_scores[owner], descending=True, stable=True)[
                    :count
                ]
            elif batched_ids is not None:
                ids = batched_ids[row]
            else:
                ids = self._shared_ids(scores, count, target)
            if self.replay is not None:
                frame = self.replay[self.replay_cursor]
                if (
                    frame["layer"] != target
                    or frame["history_tokens"] != scores.shape[-1]
                ):
                    raise RuntimeError(
                        "selection replay disagrees with model execution order"
                    )
                if self.live_replay_trace is not None:
                    self.live_replay_trace.append(
                        dict(
                            layer=target,
                            history_tokens=scores.shape[-1],
                            ids=ids.tolist(),
                        )
                    )
                ids = torch.tensor(
                    frame["ids"], device=scores.device, dtype=torch.int64
                )
                count = ids.numel()
            self.replay_cursor += 1
            if self.record_trace:
                self.selection_trace.append(
                    {
                        "layer": target,
                        "history_tokens": scores.shape[-1],
                        "ids": ids.tolist(),
                    }
                )
            self.selected[owner, target] = ids
            self.selection_counts.append(count)
            if self.record_trace:
                self.selection_digest.update(
                    json.dumps([target, ids.tolist()], separators=(",", ":")).encode()
                )
        if self.record_selection_events:
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream())
            self.selection_events[target] = event

    def selection_event(self, layer):
        try:
            return self.selection_events[layer]
        except KeyError as exc:
            raise RuntimeError(
                f"layer {layer} selection is not ready for asynchronous recall"
            ) from exc

    def _shared_ids(self, scores, count, target):
        values = scores.float()
        if self.aggregation.endswith("probabilities"):
            values = values.softmax(-1)
        if self.aggregation == "coverage_probabilities":
            from .head_reduction import coverage_selection

            return coverage_selection(values, count)
        if self.aggregation == "projected_probabilities":
            combined = self.head_weights[target] @ values
        elif self.aggregation.startswith("mean"):
            combined = values.mean(0)
        else:
            combined = values.max(0).values
        return torch.argsort(combined, descending=True, stable=True)[:count]

    def _stage_host_selection(self, layer):
        """Publish one pinned D2H copy before the source layer's attention.

        The worker waits for selection, not for the unrelated attention read
        event which still protects its later writes to the GPU staging arena.
        Buffers belong to a layer and are consumed before that layer is reused.
        """
        owners = tuple(self.step.decode)
        rows = [self.selected[owner, layer] for owner in owners]
        sizes = [row.numel() for row in rows]
        packed = torch.cat(rows)
        buffer = self.host_selection_buffers.get(layer)
        if buffer is None or buffer.numel() < packed.numel():
            buffer = torch.empty(
                max(packed.numel(), 2048 * len(owners)),
                dtype=torch.int64,
                pin_memory=True,
            )
            self.host_selection_buffers[layer] = buffer
        buffer[: packed.numel()].copy_(packed, non_blocking=True)
        event = torch.cuda.current_stream().record_event()
        self.staged_selection[layer] = (owners, sizes, buffer, event)

    def host_indices(self, lengths, *, layer=None):
        """Return ascending CPU IDs, including current, for canonical CPU recall.

        Rehearsal still runs on GPU. Copy its compact IDs once instead of making
        a dense device mask and running dynamic nonzero before copying them back.
        Ascending order preserves the existing mask path's packing and trace.
        """
        if len(lengths) != len(self.step.decode):
            raise RuntimeError("selection lengths disagree with request order")
        layer = self.current_layer if layer is None else layer
        staged = None
        if getattr(self, "stage_selection", False) and layer >= 2:
            owners, sizes, buffer, event = self.staged_selection[layer]
            if owners != tuple(self.step.decode):
                raise RuntimeError("staged selection belongs to a different cohort")
            event.synchronize()
            staged = buffer[: sum(sizes)].split(sizes)
        result = []
        for row, (owner, length) in enumerate(
            zip(self.step.decode, lengths, strict=True)
        ):
            if type(length) is not int or length < 1:
                raise ValueError("selection requires positive integer lengths")
            if layer < 2:
                ids = torch.arange(length, dtype=torch.int64)
            else:
                historical = (
                    staged[row]
                    if staged is not None
                    else self.selected[owner, layer].cpu()
                )
                if historical.ndim != 1 or historical.dtype != torch.int64:
                    raise RuntimeError("historical selection must be an int64 vector")
                if getattr(self, "fast_host_indices", False):
                    values = sorted(historical.tolist())
                    if values and (
                        values[0] < 0
                        or values[-1] >= length - 1
                        or any(a >= b for a, b in zip(values, values[1:]))
                    ):
                        raise RuntimeError(
                            "historical selection has invalid or duplicate IDs"
                        )
                    result.append(
                        torch.tensor(values + [length - 1], dtype=torch.int64)
                    )
                    continue
                historical = historical.sort().values
                if historical.numel() and (
                    historical[0].item() < 0
                    or historical[-1].item() >= length - 1
                    or (historical[1:] == historical[:-1]).any().item()
                ):
                    raise RuntimeError(
                        "historical selection has invalid or duplicate IDs"
                    )
                ids = torch.cat([historical, torch.tensor([length - 1])])
            result.append(ids)
        return tuple(result)

    def mask(self, query, tables, lengths, block_size):
        positions = torch.arange(tables.shape[1] * block_size, device=query.device)[
            None, :
        ]
        if self.current_layer < 2:
            return positions < lengths[:, None]
        mask = torch.zeros(
            query.shape[0], positions.shape[1], device=query.device, dtype=torch.bool
        )
        for row, owner in enumerate(self.step.decode):
            ids = self.selected[owner, self.current_layer]
            if (ids >= lengths[row] - 1).any().item():
                raise RuntimeError(
                    "rehearsal selected a token outside historical context"
                )
            mask[row, ids] = True
            mask[row, lengths[row].long() - 1] = True
        return mask
