"""Scoped decode integration for stock vLLM 0.7.2, V0/XFormers/MHA."""

from contextlib import contextmanager
from functools import wraps
from inspect import signature

import torch

from .gpu_reference import masked_paged_attention as reference_attention
from .masked_attention import masked_paged_attention as kernel_attention


@contextmanager
def decode_adapter(
    *,
    backend="triton",
    policy="all",
    verify=False,
    poison_resident=False,
    runner=None,
    plugin=None,
    canonical=None,
    op_pool=None,
    selection_handoff="indices",
    masked_cpu_attention=False,
    history_schedule="legacy",
    active_page_leases=False,
    join_at_attention=False,
    batched_history=False,
    coalesce=False,
    selection_observer=None,
    mask_kernel="triton",
    quality_selection=None,
    fast_stock_bind=False,
    verify_stock_attention=False,
    stock_layer_token_gather=False,
    stock_phase_profile=None,
):
    """Replace decode dispatch for the duration of the context, then restore it.

    Policies all/stride are validation fixtures. Current token is always present.
    No CUDA graphs, distributed workers, GQA, ALiBi or quantized cache support.
    """
    import vllm
    from vllm.attention.ops.paged_attn import PagedAttention

    if vllm.__version__ != "0.7.2":
        raise RuntimeError("adapter requires vLLM 0.7.2")
    if selection_handoff not in ("mask", "indices"):
        raise ValueError("selection handoff must be mask or indices")
    if backend not in (
        "triton",
        "torch",
        "cpu",
        "opkv",
        "head_oracle",
        "stock_per_head",
    ) or policy not in (
        "all",
        "stride",
    ):
        raise ValueError("unsupported backend or validation policy")
    if quality_selection is not None and (
        backend != "cpu"
        or canonical is None
        or plugin is None
        or history_schedule != "legacy"
    ):
        raise ValueError("quality selection requires canonical on-demand CPU recall")
    if poison_resident and backend not in ("cpu", "opkv", "head_oracle"):
        raise ValueError("poisoning is only supported for CPU ownership validation")
    if backend == "opkv" and (op_pool is None or canonical is None):
        raise ValueError("OP recall requires canonical CPU state and a physical pool")
    if canonical is not None and (
        runner is None
        or backend not in ("cpu", "opkv", "head_oracle", "stock_per_head")
    ):
        raise ValueError("canonical CPU capture requires runner and CPU backend")
    if backend == "head_oracle" and (plugin is None or canonical is None or verify):
        raise ValueError(
            "head oracle is only a teacher-quality diagnostic with plugin/canonical state"
        )
    if backend == "stock_per_head" and (
        plugin is None
        or plugin.aggregation
        not in ("stock_per_head", "stock_layer_mean", "stock_layer_max")
        or canonical is None
        or not canonical.capture_current
        or verify
        or poison_resident
        or history_schedule != "legacy"
        or selection_handoff != "indices"
        or selection_observer is not None
        or quality_selection is not None
    ):
        raise ValueError(
            "stock per-head path requires the stock selector and captured current KV"
        )
    if fast_stock_bind and backend != "stock_per_head":
        raise ValueError("fast stock binding is restricted to the stock pilot")
    if verify_stock_attention and backend != "stock_per_head":
        raise ValueError("stock attention verification requires the stock pilot")
    if stock_layer_token_gather and (
        backend != "stock_per_head"
        or plugin.aggregation not in ("stock_layer_mean", "stock_layer_max")
    ):
        raise ValueError("token gather requires shared per-layer selection")
    if stock_phase_profile is not None and backend != "stock_per_head":
        raise ValueError("stock phase profiling requires the stock pilot")
    if masked_cpu_attention and (backend != "cpu" or canonical is None):
        raise ValueError("compact masked attention requires canonical CPU recall")
    if selection_observer is not None and (
        backend != "cpu" or canonical is None or plugin is None
    ):
        raise ValueError(
            "selection diagnostics require a shared CPU selector trajectory"
        )
    sparse_attention = kernel_attention
    if mask_kernel == "native_v1":
        from .native_attention import native_attention, load_native

        if (
            history_schedule == "legacy"
            and backend != "opkv"
            and not masked_cpu_attention
        ):
            raise ValueError(
                "native v1 requires masked sparse pages or historical recall"
            )
        load_native()
        sparse_attention = native_attention
    elif mask_kernel != "triton":
        raise ValueError("unknown sparse mask kernel")
    if batched_history and history_schedule == "legacy":
        raise ValueError("batched history requires a grouped history schedule")
    history = None
    if history_schedule not in (
        "legacy",
        "demand",
        "lookahead",
        "before_ffn",
        "worker",
    ):
        raise ValueError("unknown history recall schedule")
    if join_at_attention and history_schedule != "worker":
        raise ValueError("attention-time join requires the recall worker")
    if active_page_leases and (history_schedule != "worker" or op_pool is None):
        raise ValueError("active-page leases require the OP recall worker")
    if history_schedule != "legacy":
        from .history_recall import HistoryRecall

        if (
            backend not in ("cpu", "opkv")
            or canonical is None
            or plugin is None
            or selection_handoff != "indices"
            or masked_cpu_attention
            or (op_pool is not None and op_pool.movement != "staged")
        ):
            raise ValueError(
                "history recall needs compact ID handoff and staged OP movement"
            )
        history = HistoryRecall(
            canonical,
            plugin,
            op_pool,
            history_schedule,
            batched=batched_history,
            coalesce=coalesce,
            overlap_active_pages=active_page_leases,
            join_at_attention=join_at_attention,
            attention=sparse_attention,
        )
    prefix_mask = None
    stock_stage = None
    original = PagedAttention.forward_decode
    if getattr(original, "_opkv_adapter", False):
        raise RuntimeError("nested decode adapters are unsupported")
    stores = {}
    from .requests import RequestRegistry

    if plugin is not None and runner is None:
        raise ValueError("plugin requires an explicit model runner")
    registry = RequestRegistry()
    current_step = None
    original_execute = runner.execute_model if runner is not None else None
    execute_override = (
        runner.__dict__.get("execute_model") if runner is not None else None
    )
    if runner is not None:

        @wraps(original_execute)
        def execute(model_input, *args, **kwargs):
            nonlocal current_step
            metadata = model_input.attn_metadata
            current_step = registry.begin(
                model_input.request_ids_to_seq_ids or {},
                num_prefills=metadata.num_prefills,
                finished=model_input.finished_requests_ids or (),
            )
            for key in tuple(stores):
                if key[1:] in current_step.retired:
                    del stores[key]
                    stats["retired_stores"] += 1
            if len(current_step.prefill) + len(current_step.decode) != len(
                model_input.seq_lens
            ):
                raise RuntimeError("request ordering disagrees with model input")
            if plugin is not None:
                plugin.begin_step(current_step, metadata)
            if canonical is not None:
                canonical.begin_step(current_step, metadata)
            if op_pool is not None:
                op_pool.retire(current_step.retired)
                op_pool.prepare(
                    (owner, layer)
                    for owner in current_step.prefill
                    for layer in range(2, len(runner.model.model.decoder.layers))
                )
            try:
                return original_execute(model_input, *args, **kwargs)
            finally:
                current_step = None

        runner.execute_model = execute
    call_signature = signature(original)
    stock_parameters = tuple(call_signature.parameters)
    stats = {
        "calls": 0,
        "attention_verified": verify,
        "max_abs_error": 0.0 if verify else None,
        "selected_slots": 0,
        "logical_slots": 0,
        "h2d_recall_bytes": 0,
        "retired_stores": 0,
        "request_identity": runner is not None,
        "poison_resident": poison_resident,
        "backend": backend,
        "policy": policy,
        "selection_handoff": selection_handoff,
    }

    if mask_kernel != "triton":
        stats["mask_kernel"] = mask_kernel
    if masked_cpu_attention:
        stats["compact_masked_rows"] = 0
    if fast_stock_bind:
        stats["fast_stock_bind_calls"] = 0
    if verify_stock_attention:
        stats["stock_verified_layers"] = 0
        stats["stock_max_abs_error"] = 0.0

    @wraps(original)
    def forward(*args, **kwargs):
        nonlocal prefix_mask, stock_stage
        if fast_stock_bind and len(args) == 12 and not kwargs:
            stats["fast_stock_bind_calls"] += 1
            p = dict(zip(stock_parameters[:12], args, strict=True))
            p.update(
                tp_rank=0,
                blocksparse_local_blocks=0,
                blocksparse_vert_stride=0,
                blocksparse_block_size=64,
                blocksparse_head_sliding_step=0,
            )
        else:
            bound = call_signature.bind(*args, **kwargs)
            bound.apply_defaults()
            p = bound.arguments
        query, key, value = p["query"], p["key_cache"], p["value_cache"]
        if p["num_kv_heads"] != query.shape[1] or p["alibi_slopes"] is not None:
            raise ValueError("adapter supports MHA without ALiBi")
        if p["kv_cache_dtype"] != "auto" or p["blocksparse_vert_stride"] > 1:
            raise ValueError("adapter requires unquantized dense cache layout")
        tables, lengths = p["block_tables"], p["seq_lens"]
        host_lengths = None
        if canonical is not None:
            host_lengths = canonical.logical_lengths()
        if backend == "stock_per_head" and canonical.current_layer >= 2:
            owners = current_step.decode
            handoff_start = (
                stock_phase_profile.begin_cpu()
                if stock_phase_profile is not None
                else None
            )
            indices = torch.stack(
                [plugin.selected_heads[o, canonical.current_layer] for o in owners]
            ).cpu()
            if stock_phase_profile is not None:
                stock_phase_profile.end_cpu("id_handoff", handoff_start)
            batch, heads, count = indices.shape
            dim = query.shape[-1]
            if stock_stage is None:
                stock_stage = torch.empty(
                    (2, 416, batch, heads, dim), dtype=query.dtype, pin_memory=True
                )
            if batch != stock_stage.shape[2] or count > stock_stage.shape[1]:
                raise ValueError(
                    "stock pilot requires a fixed batch and at most 416 recalled tokens"
                )
            select_kv = plugin.upstream["kv_selection_controller"].select_kv
            gather_start = (
                stock_phase_profile.begin_cpu()
                if stock_phase_profile is not None
                else None
            )
            for row, owner in enumerate(owners):
                store = canonical.stores[owner, canonical.current_layer]
                if stock_layer_token_gather:
                    selected_k = torch.index_select(store.keys, 0, indices[row, 0])
                    selected_v = torch.index_select(store.values, 0, indices[row, 0])
                else:
                    selected_k, selected_v = select_kv(
                        indices[row].T[:, None, :], store.keys, store.values
                    )
                stock_stage[0, :count, row].copy_(selected_k)
                stock_stage[1, :count, row].copy_(selected_v)
            if stock_phase_profile is not None:
                stock_phase_profile.end_cpu("cpu_gather_and_stage", gather_start)
            transfer_start = (
                stock_phase_profile.begin_gpu("transfer")
                if stock_phase_profile is not None
                else None
            )
            recalled = stock_stage[:, :count].to(query.device, non_blocking=True)
            if stock_phase_profile is not None:
                stock_phase_profile.end_gpu("transfer", transfer_start)
            attention_start = (
                stock_phase_profile.begin_gpu("attention")
                if stock_phase_profile is not None
                else None
            )
            current_k, current_v = canonical.current_kv
            keys = (
                torch.cat((recalled[0], current_k[None]), dim=0)
                .permute(1, 2, 3, 0)
                .reshape(batch * heads, dim, count + 1)
            )
            values = (
                torch.cat((recalled[1], current_v[None]), dim=0)
                .permute(1, 2, 0, 3)
                .reshape(batch * heads, count + 1, dim)
            )
            q = (query * p["scale"]).reshape(batch * heads, 1, dim)
            weights = torch.softmax(torch.bmm(q, keys), dim=-1)
            result = torch.bmm(weights, values).view(batch, heads, dim)
            if stock_phase_profile is not None:
                stock_phase_profile.end_gpu("attention", attention_start)
            if verify_stock_attention and stats["calls"] < len(plugin.layers):
                references = []
                references_fp16 = []
                head_index = torch.arange(heads)[:, None]
                if plugin.aggregation in ("stock_layer_mean", "stock_layer_max"):
                    shared_ids = plugin.host_indices(host_lengths)
                    for row, length in enumerate(host_lengths):
                        expected_ids = torch.cat(
                            (indices[row, 0].sort().values, torch.tensor([length - 1]))
                        )
                        if not torch.equal(shared_ids[row], expected_ids):
                            raise AssertionError(
                                "shared selector handoff differs from attention IDs"
                            )
                for row, owner in enumerate(owners):
                    store = canonical.stores[owner, canonical.current_layer]
                    keys_ref = store.keys[indices[row], head_index].to(query.device)
                    values_ref = store.values[indices[row], head_index].to(query.device)
                    keys_ref = torch.cat((keys_ref, current_k[row, :, None]), dim=1)
                    values_ref = torch.cat((values_ref, current_v[row, :, None]), dim=1)
                    q16 = (query[row] * p["scale"])[:, None, :]
                    logits16 = torch.bmm(q16, keys_ref.transpose(1, 2))
                    references_fp16.append(
                        torch.bmm(logits16.softmax(-1), values_ref)[:, 0]
                    )
                    logits_ref = (
                        torch.einsum("hd,hsd->hs", query[row].float(), keys_ref.float())
                        * p["scale"]
                    )
                    references.append(
                        torch.einsum(
                            "hs,hsd->hd", logits_ref.softmax(-1), values_ref.float()
                        )
                    )
                expected = torch.stack(references)
                error = (result.float() - expected).abs().max().item()
                stats["stock_max_abs_error"] = max(stats["stock_max_abs_error"], error)
                torch.testing.assert_close(
                    result, torch.stack(references_fp16), atol=0.002, rtol=0.002
                )
                stats["stock_verified_layers"] += 1
            stats["calls"] += 1
            stats["selected_slots"] += batch * (count + 1)
            stats["logical_slots"] += sum(host_lengths)
            stats["h2d_recall_bytes"] += recalled.numel() * recalled.element_size()
            return result
        direct = (
            host_lengths is not None
            and plugin is not None
            and selection_handoff == "indices"
        )
        prepared = None
        if history is not None and canonical.current_layer >= 2:
            host_selected, prepared = history.consume(
                canonical.current_layer, host_lengths
            )
        else:
            host_selected = plugin.host_indices(host_lengths) if direct else None
        if not direct or verify:
            if host_lengths is not None:
                lengths = torch.tensor(
                    host_lengths, device=query.device, dtype=torch.int32
                )
                width = (max(host_lengths) + value.shape[-1] - 1) // value.shape[-1]
                mask_tables = torch.zeros(
                    query.shape[0], width, dtype=torch.int32, device=query.device
                )
            else:
                mask_tables = tables
            positions = torch.arange(
                mask_tables.shape[1] * value.shape[-1], device=query.device
            )[None, :]
            valid = positions < lengths[:, None]
            selected = (
                valid
                if policy == "all"
                else valid
                & ((positions % 3 == 0) | (positions == lengths[:, None] - 1))
            )
            if plugin is not None:
                selected = plugin.mask(query, mask_tables, lengths, value.shape[-1])
            if direct:
                for row, ids in enumerate(host_selected):
                    torch.testing.assert_close(
                        ids, selected[row].nonzero().flatten().cpu(), rtol=0, atol=0
                    )
        function = kernel_attention if backend == "triton" else reference_attention
        selected_count = 0
        if backend in ("cpu", "opkv", "head_oracle", "stock_per_head"):
            from .cpu_recall import CPURecallStore

            outputs, expected_cpu = [], []
            batched_result = (
                history.attend_batch(prepared, query, p["scale"], verify)
                if prepared is not None and batched_history
                else None
            )
            for row in range(query.shape[0]):
                length = (
                    host_lengths[row]
                    if host_lengths is not None
                    else int(lengths[row].item())
                )
                if runner is not None:
                    if (
                        current_step is None
                        or len(current_step.decode) != query.shape[0]
                    ):
                        raise RuntimeError(
                            "decode rows have no matching request context"
                        )
                    owner = (key.data_ptr(), *current_step.decode[row])
                else:
                    owner = (key.data_ptr(), int(tables[row, 0].item()))
                if canonical is not None:
                    store = canonical.stores[
                        current_step.decode[row], canonical.current_layer
                    ]
                elif owner not in stores:
                    store = CPURecallStore(
                        capacity=2048,
                        max_recall_tokens=2048,
                        heads=query.shape[1],
                        dim=query.shape[2],
                        block_size=value.shape[-1],
                        dtype=query.dtype,
                        device=query.device,
                    )
                    width = (length + value.shape[-1] - 1) // value.shape[-1]
                    ids = tables[row, :width].long()
                    k = (
                        key[ids]
                        .permute(0, 3, 1, 2, 4)
                        .reshape(-1, query.shape[1], query.shape[2])[:length]
                    )
                    v = (
                        value[ids]
                        .permute(0, 3, 1, 2)
                        .reshape(-1, query.shape[1], query.shape[2])[:length]
                    )
                    store.append(k, v)
                    stores[owner] = store
                else:
                    store = stores[owner]
                    if length != store.count + 1:
                        raise RuntimeError(
                            "CPU validation adapter requires a fixed cohort and one-token decode"
                        )
                    block, offset = divmod(length - 1, value.shape[-1])
                    physical = tables[row, block].long()
                    k = key[physical, :, :, offset, :].reshape(
                        1, query.shape[1], query.shape[2]
                    )
                    v = value[physical, :, :, offset].unsqueeze(0)
                    store.append(k, v)
                selected_ids = (
                    host_selected[row]
                    if direct
                    else selected[row].nonzero().flatten().cpu()
                )
                if quality_selection is not None:
                    selected_ids = quality_selection(
                        query[row],
                        store,
                        selected_ids,
                        canonical.current_layer,
                        current_step.decode[row],
                        p["scale"],
                    )
                selected_count += selected_ids.numel()
                if selection_observer is not None:
                    selection_observer(
                        query[row],
                        store,
                        selected_ids,
                        canonical.current_layer,
                        current_step.decode[row],
                        p["scale"],
                    )
                if batched_result is not None:
                    moved = prepared.moved[row]
                elif prepared is not None:
                    output, moved = history.attend(
                        row, prepared[row], query[row : row + 1], p["scale"], verify
                    )
                    outputs.append(output)
                elif backend == "head_oracle" and canonical.current_layer >= 2:
                    head_ids = plugin.selected_heads[
                        current_step.decode[row], canonical.current_layer
                    ].cpu()
                    current = torch.full(
                        (query.shape[1], 1), store.count - 1, dtype=torch.int64
                    )
                    head_ids = torch.cat([head_ids, current], dim=1)
                    head_index = torch.arange(query.shape[1])[:, None]
                    keys_head = (
                        store.keys[head_ids, head_index].to(query.device).float()
                    )
                    values_head = (
                        store.values[head_ids, head_index].to(query.device).float()
                    )
                    logits_head = (
                        torch.einsum("hd,hsd->hs", query[row].float(), keys_head)
                        * p["scale"]
                    )
                    outputs.append(
                        torch.einsum(
                            "hs,hsd->hd", logits_head.softmax(-1), values_head
                        ).to(query.dtype)[None]
                    )
                    moved = 2 * head_ids.numel() * query.shape[2] * query.element_size()
                elif backend == "opkv" and canonical.current_layer >= 2:
                    kc, vc, table, mask, moved = op_pool.recall(
                        (current_step.decode[row], canonical.current_layer),
                        selected_ids,
                        store,
                    )
                    outputs.append(
                        sparse_attention(
                            query[row : row + 1],
                            kc,
                            vc,
                            table,
                            mask,
                            scale=p["scale"],
                            validate=verify,
                        )
                    )
                else:
                    cache, table, count, moved = store.recall(selected_ids)
                    from vllm.attention.ops.paged_attn import PagedAttention as PA

                    kc, vc = PA.split_kv_cache(cache, query.shape[1], query.shape[2])
                    if masked_cpu_attention and canonical.current_layer >= 2:
                        # Packed recall places all valid slots first. A view into
                        # [True]*capacity + [False]*page_size masks only padding.
                        if prefix_mask is None:
                            prefix_mask = (
                                torch.arange(
                                    store.capacity + store.block_size,
                                    device=query.device,
                                )
                                < store.capacity
                            )
                        n = selected_ids.numel()
                        start = store.capacity - n
                        mask = prefix_mask[
                            start : start + table.numel() * store.block_size
                        ][None]
                        outputs.append(
                            sparse_attention(
                                query[row : row + 1],
                                kc,
                                vc,
                                table,
                                mask,
                                scale=p["scale"],
                                validate=verify,
                            )
                        )
                        stats["compact_masked_rows"] += 1
                    else:
                        compact = dict(p)
                        compact.update(
                            query=query[row : row + 1],
                            key_cache=kc,
                            value_cache=vc,
                            block_tables=table,
                            seq_lens=count,
                            max_seq_len=selected_ids.numel(),
                        )
                        outputs.append(original(**compact))
                if verify:
                    original_keys = store.keys[selected_ids].to(query.device).float()
                    original_values = (
                        store.values[selected_ids].to(query.device).float()
                    )
                    logits = (
                        torch.einsum(
                            "bhd,thd->bht", query[row : row + 1].float(), original_keys
                        )
                        * p["scale"]
                    )
                    expected_cpu.append(
                        torch.einsum(
                            "bht,thd->bhd", logits.softmax(-1), original_values
                        ).to(query.dtype)
                    )
                if poison_resident:
                    width = (length + value.shape[-1] - 1) // value.shape[-1]
                    poisoned = tables[row, :width].long()
                    key[poisoned] = torch.nan
                    value[poisoned] = torch.nan
                stats["h2d_recall_bytes"] += moved
            result = (
                batched_result if batched_result is not None else torch.cat(outputs)
            )
        else:
            options = {"validate": verify} if backend == "triton" else {}
            result = function(
                query, key, value, tables, selected, scale=p["scale"], **options
            )
        if verify:
            if backend in ("cpu", "opkv", "head_oracle"):
                expected = torch.cat(expected_cpu)
            else:
                expected = (
                    original(*args, **kwargs)
                    if policy == "all" and plugin is None
                    else reference_attention(
                        query, key, value, tables, selected, scale=p["scale"]
                    )
                )
            error = (result.float() - expected.float()).abs().max().item()
            stats["max_abs_error"] = max(stats["max_abs_error"], error)
            torch.testing.assert_close(result, expected, atol=0.003, rtol=0.003)
        stats["calls"] += 1
        stats["selected_slots"] += (
            selected_count
            if backend in ("cpu", "opkv", "head_oracle", "stock_per_head")
            else selected.sum().item()
        )
        stats["logical_slots"] += (
            sum(host_lengths) if host_lengths is not None else valid.sum().item()
        )
        if history is not None:
            history.finish_attention()
        return result

    forward._opkv_adapter = True
    PagedAttention.forward_decode = staticmethod(forward)
    try:
        if plugin is not None:
            plugin.install()
        if canonical is not None:
            canonical.install()
        if history is not None:
            history.install()
        yield stats
    finally:
        PagedAttention.forward_decode = staticmethod(original)
        stats["stores_at_exit"] = len(stores)
        stores.clear()
        if history is not None:
            history.close()
            if batched_history:
                stats["sparse_upload_submissions"] = (
                    history.uploads if op_pool is None else op_pool.transfer_submissions
                )
                stats["coalesced_uploads"] = coalesce
                stats["extra_pinned_upload_bytes"] = (
                    history.cpu_stage.numel() * history.cpu_stage.element_size()
                    if history.cpu_stage is not None
                    else 0
                )
                stats["batched_sparse_launches"] = history.batch_launches
            stats["history_recall"] = dict(
                schedule=history_schedule,
                prepared_layers=history.prepared_layers,
                prepared_rows=history.prepared_rows,
            )
        if plugin is not None:
            plugin.close()
        if op_pool is not None:
            stats["op_pool"] = dict(op_pool.stats)
            stats["op_pool_layers"] = {
                layer: dict(counts) for layer, counts in op_pool.layer_stats.items()
            }
            stats["cpu_op_payloads"] = dict(
                enabled=op_pool.cache_cpu_payloads,
                peak_bytes=op_pool.peak_cpu_payload_bytes,
                read_bytes=op_pool.cpu_payload_read_bytes,
                write_bytes=op_pool.cpu_payload_write_bytes,
            )
            stats["op_pool_policy"] = dict(
                hot_reuse=op_pool.hot_reuse,
                forced_demotions=op_pool.forced_demotions,
                eviction_policy=op_pool.eviction_policy,
                fair_share_fraction=op_pool.evictor.fair_share_fraction
                if op_pool.evictor is not None
                else None,
                resident_floor=op_pool.evictor.resident_floor
                if op_pool.evictor is not None
                else None,
                fairness_relaxations=op_pool.evictor.fairness_relaxations
                if op_pool.evictor is not None
                else 0,
            )
            if op_pool.cpu_partition:
                stats["cpu_op_partition"] = dict(
                    capacity_pages=op_pool.cpu_partition.capacity,
                    evictions=op_pool.cpu_partition.evictions,
                    cross_request_evictions=op_pool.cpu_partition.cross_request_evictions,
                )
            if op_pool.full_prefetch:
                stats["full_prefetch_sources"] = dict(op_pool.source_counts)
            if op_pool.ordered_reuse:
                stats["ordered_recall"] = dict(op_pool.ordered_stats)
                stats["op_pool_policy"].update(
                    ordered_reuse=True,
                    aggregate=op_pool.aggregate,
                    retrieval_priority="type_first",
                    ordered_pass=op_pool.ordered_pass,
                )
            op_pool.close()
        if canonical is not None:
            if canonical.async_append:
                stats["async_canonical_append"] = dict(
                    batches=canonical.async_append_batches,
                    bytes=canonical.async_append_bytes,
                )
            stats["canonical_stores_at_exit"] = len(canonical.stores)
            stats["canonical_retired_stores"] = canonical.retired
            stats["native_host_pack_bytes"] = (
                canonical.retired_native_packed_bytes
                + sum(s.native_packed_bytes for s in canonical.stores.values())
            )
            canonical.close()
        stats["stores_after_cleanup"] = 0
        if runner is not None:
            if execute_override is None:
                del runner.execute_model
            else:
                runner.execute_model = execute_override
