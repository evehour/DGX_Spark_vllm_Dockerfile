# SPDX-License-Identifier: Apache-2.0
"""Write-endurance StoreTriggerHandlers for SparkNvmeSlabOffloadingSpec.

Provides two store handlers engineered to minimize NVMe SSD TBW wear while
preserving full hybrid MLA + SlidingWindow prefix restoration on DGX Spark:

1. `OnEvictStoreHandler` (`store_mode="on_evict"`, default):
   - Lazy GPU-eviction spill: newly computed KV blocks are tracked in lightweight
     in-memory shadow bundles (`0` NVMe writes while blocks remain resident in
     vLLM's GPU `BlockPool`).
   - Short-request filter (`min_offload_tokens`, default `4096`): short one-shot
     requests are never tracked or spilled to NVMe.
   - Zero duplicate re-writes: blocks whose `OffloadKey` already resides in
     `SparkNvmeSlabManager` simply refresh LRU order (`0` NVMe writes on repeated
     eviction/restore cycles).
   - True eviction detection on hybrid SWA groups: distinguishes genuine GPU block
     re-allocations from GPU `SlidingWindow` prefix-cache hits.
   - Split urgent/background spill: when any GPU block of a finished prefix bundle
     is about to be overwritten, only the blocks re-allocated in the current step
     are flushed synchronously in `handle_preemptions`, while remaining live
     blocks of that bundle stream asynchronously in the background so the NVMe
     Slab receives a complete, hole-free prefix + SWA tail.

2. `FilteredOnComputeStoreHandler` (`store_mode="on_compute"`):
   - Eager compute-time offload with `prefill_layer_segments` final-segment safety,
     `min_offload_tokens` filtering, and optional `min_observations` admission.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from typing_extensions import override

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import ReqId
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.events import (
    OffloadingEventsTracker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import (
    RequestOffloadState,
    SchedulerOffloadConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.base import (
    StoreJobSink,
    StoreTriggerHandler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.candidates import (
    final_swa_tail_start_chunk,
    select_store_candidates,
)
from vllm.logger import init_logger
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    OffloadKey,
    OffloadPolicy,
    ReqContext,
    RequestOffloadingContext,
    StoreTrigger,
)
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from .spec import SparkNvmeSlabManager

logger = init_logger(__name__)


class _GhostObservationFilter:
    """Bounded LRU ghost table tracking distinct-request observations per OffloadKey."""

    def __init__(self, min_observations: int, max_entries: int = 262_144):
        self.min_observations = max(1, int(min_observations))
        self.max_entries = max(1024, int(max_entries))
        self._seen: OrderedDict[OffloadKey, tuple[int, str]] = OrderedDict()

    def observe_and_admit(self, key: OffloadKey, req_id: str) -> bool:
        if self.min_observations <= 1:
            return True
        entry = self._seen.get(key)
        if entry is None:
            if len(self._seen) >= self.max_entries:
                self._seen.popitem(last=False)
            self._seen[key] = (1, req_id)
            return False
        count, last_req_id = entry
        self._seen.move_to_end(key)
        if last_req_id != req_id:
            count += 1
            self._seen[key] = (count, req_id)
        return count >= self.min_observations

    def clear(self) -> None:
        self._seen.clear()


@dataclass(slots=True)
class _ShadowChunk:
    bundle_id: int
    config_group_idx: int
    chunk_idx: int
    offload_key: OffloadKey
    gpu_block_id: int


@dataclass(slots=True)
class _ShadowBundle:
    bundle_id: int
    origin_req_id: str
    prompt_tokens: int
    max_offloaded_tokens: int = 0
    finished: bool = False
    # Keyed by (config_group_idx, chunk_idx) -> _ShadowChunk
    chunks: dict[tuple[int, int], _ShadowChunk] = field(default_factory=dict)


class OnEvictStoreHandler(StoreTriggerHandler):
    """Lazy GPU-eviction KV store handler (`store_mode="on_evict"`)."""

    trigger = StoreTrigger.ON_COMPUTE

    def __init__(
        self,
        scheduler: Any,
        manager: SparkNvmeSlabManager,
        config: SchedulerOffloadConfig,
        events_tracker: OffloadingEventsTracker,
        *,
        min_offload_tokens: int = 4096,
        min_observations: int = 1,
    ):
        super().__init__(config, events_tracker)
        if config.blocks_per_chunk != 1:
            raise ValueError(
                f"OnEvictStoreHandler requires blocks_per_chunk=1, got {config.blocks_per_chunk}"
            )
        self._scheduler = scheduler
        self._manager = manager
        self.min_offload_tokens = max(0, int(min_offload_tokens))
        self.min_observations = max(1, int(min_observations))
        self._ghost = _GhostObservationFilter(self.min_observations)

        self._next_stored_chunk_idxs: dict[ReqId, list[int]] = {}
        self._active_bundles: dict[ReqId, _ShadowBundle] = {}
        self._detached_bundles: dict[int, _ShadowBundle] = {}
        self._shadow_by_bid: dict[int, list[_ShadowChunk]] = {}

        self._bundle_seq: int = 0
        self._spill_seq: int = 0

        # Telemetry counters
        self.shadow_chunks_recorded: int = 0
        self.skipped_already_stored: int = 0
        self.skipped_short_reqs: int = 0
        self.skipped_ghost_filter: int = 0
        self.bundles_spilled_on_evict: int = 0
        self.urgent_flushed_chunks: int = 0
        self.background_spilled_chunks: int = 0

    @override
    def on_load_scheduled(
        self,
        req_status: RequestOffloadState,
        num_cached_tokens: int,
    ) -> None:
        if req_status.offloading_context.policy != OffloadPolicy.CHUNK_LEVEL:
            return
        self._next_stored_chunk_idxs[req_status.req.request_id] = [
            num_cached_tokens // group_config.tokens_per_chunk
            for group_config in self._config.kv_group_configs
        ]

    @override
    def on_request_removed(self, req_id: ReqId) -> None:
        self._next_stored_chunk_idxs.pop(req_id, None)
        bundle = self._active_bundles.pop(req_id, None)
        if bundle is not None:
            self._seal_or_drop_bundle(bundle)

    @override
    def on_request_restarted(self, req_id: ReqId) -> None:
        self._next_stored_chunk_idxs.pop(req_id, None)
        bundle = self._active_bundles.pop(req_id, None)
        if bundle is not None:
            self._seal_or_drop_bundle(bundle)

    @override
    def reset(self) -> None:
        self._next_stored_chunk_idxs.clear()
        self._active_bundles.clear()
        self._detached_bundles.clear()
        self._shadow_by_bid.clear()
        self._ghost.clear()

    @override
    def first_live_chunk_idx(
        self, req_status: RequestOffloadState, config_group_idx: int
    ) -> int | None:
        next_idxs = self._next_stored_chunk_idxs.get(req_status.req.request_id)
        if next_idxs is None:
            return 0
        tail_start = final_swa_tail_start_chunk(
            self._config, req_status, config_group_idx
        )
        if tail_start is None:
            return next_idxs[config_group_idx]
        return min(next_idxs[config_group_idx], tail_start)

    def _next_idxs(self, req_status: RequestOffloadState) -> list[int]:
        req_id = req_status.req.request_id
        next_idxs = self._next_stored_chunk_idxs.get(req_id)
        if next_idxs is None:
            next_idxs = [0] * len(req_status.group_states)
            self._next_stored_chunk_idxs[req_id] = next_idxs
        return next_idxs

    def _advance_stored_idx(
        self, req_status: RequestOffloadState, num_offloadable_tokens: int
    ) -> None:
        next_idxs = self._next_idxs(req_status)
        for config_group_idx, (group_config, group_state) in enumerate(
            zip(self._config.kv_group_configs, req_status.group_states)
        ):
            next_idxs[config_group_idx] = max(
                next_idxs[config_group_idx],
                req_status.storable_chunks(
                    group_config, group_state, num_offloadable_tokens
                ),
            )

    def _get_or_create_bundle(self, req_status: RequestOffloadState) -> _ShadowBundle:
        req_id = req_status.req.request_id
        bundle = self._active_bundles.get(req_id)
        if bundle is None:
            self._bundle_seq += 1
            bundle = _ShadowBundle(
                bundle_id=self._bundle_seq,
                origin_req_id=req_id,
                prompt_tokens=int(req_status.req.num_prompt_tokens),
            )
            self._active_bundles[req_id] = bundle
        return bundle

    def _unlink_chunk_from_bid(self, chunk: _ShadowChunk) -> None:
        entries = self._shadow_by_bid.get(chunk.gpu_block_id)
        if not entries:
            return
        remaining = [c for c in entries if c is not chunk]
        if remaining:
            self._shadow_by_bid[chunk.gpu_block_id] = remaining
        else:
            del self._shadow_by_bid[chunk.gpu_block_id]

    def _drop_bundle(self, bundle: _ShadowBundle) -> None:
        self._detached_bundles.pop(bundle.bundle_id, None)
        for chunk in bundle.chunks.values():
            self._unlink_chunk_from_bid(chunk)
        bundle.chunks.clear()

    def _bundle_eligible(self, bundle: _ShadowBundle) -> bool:
        effective_tokens = max(bundle.max_offloaded_tokens, bundle.prompt_tokens)
        if self._config.offload_prompt_only:
            effective_tokens = bundle.prompt_tokens
        return effective_tokens >= self.min_offload_tokens

    def _seal_or_drop_bundle(self, bundle: _ShadowBundle) -> None:
        if not bundle.chunks:
            return
        if not self._bundle_eligible(bundle):
            self.skipped_short_reqs += 1
            self._drop_bundle(bundle)
            return
        bundle.finished = True
        self._detached_bundles[bundle.bundle_id] = bundle

    def _record_request_candidates(
        self,
        scheduler_output: SchedulerOutput,
        req_status: RequestOffloadState,
    ) -> None:
        req = req_status.req
        if (
            self._config.offload_prompt_only
            and req.num_prompt_tokens < self.min_offload_tokens
        ):
            num_tokens = req_status.num_offloadable_tokens(req.num_prompt_tokens)
            self._advance_stored_idx(req_status, num_tokens)
            if req.is_finished():
                self.skipped_short_reqs += 1
            return

        candidates = select_store_candidates(
            self._config,
            scheduler_output,
            req_status,
            self._next_idxs(req_status),
        )
        num_offloadable_tokens = candidates.num_offloadable_tokens
        next_idxs = self._next_idxs(req_status)
        for config_group_idx, (_, num_chunks) in enumerate(candidates.group_ranges):
            next_idxs[config_group_idx] = max(next_idxs[config_group_idx], num_chunks)

        if not candidates.keys:
            return

        bundle = self._get_or_create_bundle(req_status)
        bundle.max_offloaded_tokens = max(
            bundle.max_offloaded_tokens, num_offloadable_tokens
        )

        for offload_key, key_chunk in zip(candidates.keys, candidates.key_chunks):
            cfg_g_idx = key_chunk.config_group_idx
            c_idx = key_chunk.chunk_idx
            if self._manager.has_key(offload_key, touch_lru=True):
                self.skipped_already_stored += 1
                prev = bundle.chunks.pop((cfg_g_idx, c_idx), None)
                if prev is not None:
                    self._unlink_chunk_from_bid(prev)
                continue
            if not self._ghost.observe_and_admit(offload_key, req.request_id):
                self.skipped_ghost_filter += 1
                continue
            bid = req_status.group_states[cfg_g_idx].block_ids[c_idx]
            if bid == 0:
                continue
            prev = bundle.chunks.pop((cfg_g_idx, c_idx), None)
            if prev is not None:
                self._unlink_chunk_from_bid(prev)
            sc = _ShadowChunk(
                bundle_id=bundle.bundle_id,
                config_group_idx=cfg_g_idx,
                chunk_idx=c_idx,
                offload_key=offload_key,
                gpu_block_id=bid,
            )
            bundle.chunks[(cfg_g_idx, c_idx)] = sc
            self._shadow_by_bid.setdefault(bid, []).append(sc)
            self.shadow_chunks_recorded += 1

    def _compute_truly_overwritten_bids(
        self,
        scheduler_output: SchedulerOutput,
        req_states: Mapping[ReqId, RequestOffloadState],
    ) -> set[int]:
        allocated = set(self._scheduler._current_batch_allocated_block_ids)
        if not allocated or not self._shadow_by_bid:
            return set()

        candidate_bids = allocated & self._shadow_by_bid.keys()
        if not candidate_bids:
            return set()

        # Filter out SlidingWindow GPU prefix-cache HIT blocks: `_num_prefix_blocks`
        # returns 0 for SlidingWindow groups, placing reused SWA prefix-hit blocks
        # into `_current_batch_allocated_block_ids` even though they hold the exact
        # same hashed OffloadKey and are not overwritten.
        preserved_bids: set[int] = set()
        for new_req in scheduler_output.scheduled_new_reqs or ():
            r_status = req_states.get(new_req.req_id)
            if r_status is None or r_status.num_locally_computed_tokens <= 0:
                continue
            local_hit_tokens = r_status.num_locally_computed_tokens
            for cfg_g_idx, g_cfg in enumerate(self._config.kv_group_configs):
                if g_cfg.sliding_window_size_in_chunks is None:
                    continue
                hit_chunks = local_hit_tokens // g_cfg.tokens_per_chunk
                g_state = r_status.group_states[cfg_g_idx]
                limit = min(hit_chunks, len(g_state.block_ids), len(g_state.offload_keys))
                for c_idx in range(limit):
                    bid = g_state.block_ids[c_idx]
                    if bid == 0 or bid not in candidate_bids:
                        continue
                    hit_key = g_state.offload_keys[c_idx]
                    if any(
                        sc.offload_key == hit_key
                        for sc in self._shadow_by_bid.get(bid, ())
                    ):
                        preserved_bids.add(bid)

        return candidate_bids - preserved_bids

    def _create_spill_req_state(self) -> RequestOffloadState:
        self._spill_seq += 1
        spill_req_id = f"__nvme_evict_spill_{self._spill_seq}__"
        dummy_req = Request(
            request_id=spill_req_id,
            prompt_token_ids=[0],
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
        )
        dummy_req.status = RequestStatus.FINISHED_STOPPED
        req_ctx = ReqContext(req_id=spill_req_id)
        off_ctx = RequestOffloadingContext()
        state = RequestOffloadState(
            config=self._config,
            req=dummy_req,
            req_context=req_ctx,
            offloading_context=off_ctx,
        )
        state.finished_signaled = True
        self._scheduler._req_status[spill_req_id] = state
        return state

    def _emit_chunk_slice(
        self,
        chunks: Iterable[_ShadowChunk],
        sink: StoreJobSink,
        *,
        is_urgent: bool,
    ) -> int:
        # Sort by (config_group_idx, chunk_idx) and deduplicate by OffloadKey.
        dedup: dict[OffloadKey, _ShadowChunk] = {}
        for ch in sorted(chunks, key=lambda c: (c.config_group_idx, c.chunk_idx)):
            if ch.gpu_block_id == 0:
                continue
            if self._manager.has_key(ch.offload_key, touch_lru=True):
                self.skipped_already_stored += 1
                continue
            if ch.offload_key not in dedup:
                dedup[ch.offload_key] = ch

        if not dedup:
            return 0

        ordered_chunks = list(dedup.values())
        offered_keys = [c.offload_key for c in ordered_chunks]
        spill_ctx = ReqContext(req_id="nvme_evict_prepare")
        store_output = sink.prepare_store(offered_keys, spill_ctx)
        if store_output is None or not store_output.keys_to_store:
            return 0

        ordered_keys_to_store = tuple(dict.fromkeys(store_output.keys_to_store))
        keys_set = set(ordered_keys_to_store)
        selected_chunks = [c for c in ordered_chunks if c.offload_key in keys_set]
        if not selected_chunks:
            return 0

        num_groups = len(self._config.kv_group_configs)
        per_group: list[list[_ShadowChunk]] = [[] for _ in range(num_groups)]
        for ch in selected_chunks:
            per_group[ch.config_group_idx].append(ch)

        src_block_ids: list[int] = []
        group_sizes: list[int] = []
        block_indices: list[int] = []
        deferred_fence_bids: list[int] = []

        for g_chunks in per_group:
            group_sizes.append(len(g_chunks))
            block_indices.append(g_chunks[0].chunk_idx if g_chunks else 0)
            for ch in g_chunks:
                src_block_ids.append(ch.gpu_block_id)
                if ch.gpu_block_id != 0:
                    deferred_fence_bids.append(ch.gpu_block_id)

        spill_state = self._create_spill_req_state()
        sink.add_job(
            spill_state.req.request_id,
            ordered_keys_to_store,
            GPULoadStoreSpec(
                src_block_ids,
                group_sizes=group_sizes,
                block_indices=block_indices,
            ),
            store_output.store_spec,
            fenced_block_ids=None,
            deferred_fence_block_ids=deferred_fence_bids,
        )
        if is_urgent:
            self.urgent_flushed_chunks += len(selected_chunks)
        else:
            self.background_spilled_chunks += len(selected_chunks)
        return len(selected_chunks)

    def _process_evictions(
        self,
        overwritten_bids: set[int],
        sink: StoreJobSink,
    ) -> None:
        if not overwritten_bids:
            return

        impacted_detached_ids: set[int] = set()
        running_evicted_chunks: list[_ShadowChunk] = []
        stale_running_chunks: list[_ShadowChunk] = []

        for bid in overwritten_bids:
            for ch in list(self._shadow_by_bid.get(bid, ())):
                if ch.bundle_id in self._detached_bundles:
                    impacted_detached_ids.add(ch.bundle_id)
                else:
                    # Belongs to a still-running request (e.g. an older 8192-boundary
                    # SlidingWindow block freed mid-prefill by remove_skipped_blocks).
                    active_bundle = next(
                        (
                            b
                            for b in self._active_bundles.values()
                            if b.bundle_id == ch.bundle_id
                        ),
                        None,
                    )
                    if active_bundle is not None and self._bundle_eligible(active_bundle):
                        running_evicted_chunks.append(ch)
                    else:
                        stale_running_chunks.append(ch)
                    if active_bundle is not None:
                        active_bundle.chunks.pop(
                            (ch.config_group_idx, ch.chunk_idx), None
                        )
                    self._unlink_chunk_from_bid(ch)

        del stale_running_chunks

        urgent_batch: list[_ShadowChunk] = list(running_evicted_chunks)
        background_batch: list[_ShadowChunk] = []

        for b_id in sorted(impacted_detached_ids):
            bundle = self._detached_bundles.pop(b_id, None)
            if bundle is None:
                continue
            for ch in bundle.chunks.values():
                self._unlink_chunk_from_bid(ch)
                if ch.gpu_block_id in overwritten_bids:
                    urgent_batch.append(ch)
                else:
                    background_batch.append(ch)
            bundle.chunks.clear()
            self.bundles_spilled_on_evict += 1

        if urgent_batch:
            self._emit_chunk_slice(urgent_batch, sink, is_urgent=True)
        if background_batch:
            self._emit_chunk_slice(background_batch, sink, is_urgent=False)

    @override
    def build_store_jobs(
        self,
        scheduler_output: SchedulerOutput,
        req_states: Mapping[ReqId, RequestOffloadState],
        sink: StoreJobSink,
    ) -> None:
        # Step A: Finalize finished requests & detach preempted requests from step <= T-1
        for fin_id in scheduler_output.finished_req_ids or ():
            req_status = req_states.get(fin_id)
            if req_status is not None:
                self._record_request_candidates(scheduler_output, req_status)
            self._next_stored_chunk_idxs.pop(fin_id, None)
            bundle = self._active_bundles.pop(fin_id, None)
            if bundle is not None:
                self._seal_or_drop_bundle(bundle)

        for pre_id in scheduler_output.preempted_req_ids or ():
            self._next_stored_chunk_idxs.pop(pre_id, None)
            bundle = self._active_bundles.pop(pre_id, None)
            if bundle is not None:
                self._seal_or_drop_bundle(bundle)

        # Step B: Spill any finished/detached bundle (or mid-prefill SWA checkpoint)
        # whose GPU block is about to be overwritten in step T.
        overwritten_bids = self._compute_truly_overwritten_bids(
            scheduler_output, req_states
        )
        if overwritten_bids:
            self._process_evictions(overwritten_bids, sink)

        # Step C: Record newly computed chunks for active running requests in step T.
        # Under v2.2 `prefill_layer_segments`, defer recording until `prefill_segment_final`
        # is True so partial-layer KV blocks are never treated as complete.
        if not getattr(scheduler_output, "prefill_segment_final", True):
            return

        finished_set = set(scheduler_output.finished_req_ids or ())
        for req_id in scheduler_output.num_scheduled_tokens:
            if req_id in finished_set:
                continue
            req_status = req_states.get(req_id)
            if req_status is None:
                continue
            self._record_request_candidates(scheduler_output, req_status)
            if req_status.req.is_finished():
                self._next_stored_chunk_idxs.pop(req_id, None)
                bundle = self._active_bundles.pop(req_id, None)
                if bundle is not None:
                    self._seal_or_drop_bundle(bundle)


class FilteredOnComputeStoreHandler(StoreTriggerHandler):
    """Eager compute-time store handler (`store_mode="on_compute"`) with
    `prefill_layer_segments` final-segment safety and optional `min_offload_tokens`."""

    trigger = StoreTrigger.ON_COMPUTE

    def __init__(
        self,
        manager: SparkNvmeSlabManager,
        config: SchedulerOffloadConfig,
        events_tracker: OffloadingEventsTracker,
        *,
        min_offload_tokens: int = 0,
        min_observations: int = 1,
    ):
        super().__init__(config, events_tracker)
        self._manager = manager
        self.min_offload_tokens = max(0, int(min_offload_tokens))
        self.min_observations = max(1, int(min_observations))
        self._ghost = _GhostObservationFilter(self.min_observations)
        self._next_stored_chunk_idxs: dict[ReqId, list[int]] = {}

    @override
    def on_load_scheduled(
        self,
        req_status: RequestOffloadState,
        num_cached_tokens: int,
    ) -> None:
        if req_status.offloading_context.policy != OffloadPolicy.CHUNK_LEVEL:
            return
        self._next_stored_chunk_idxs[req_status.req.request_id] = [
            num_cached_tokens // group_config.tokens_per_chunk
            for group_config in self._config.kv_group_configs
        ]

    @override
    def on_request_removed(self, req_id: ReqId) -> None:
        self._next_stored_chunk_idxs.pop(req_id, None)

    @override
    def on_request_restarted(self, req_id: ReqId) -> None:
        self._next_stored_chunk_idxs.pop(req_id, None)

    @override
    def reset(self) -> None:
        self._next_stored_chunk_idxs.clear()
        self._ghost.clear()

    @override
    def first_live_chunk_idx(
        self, req_status: RequestOffloadState, config_group_idx: int
    ) -> int | None:
        next_idxs = self._next_stored_chunk_idxs.get(req_status.req.request_id)
        if next_idxs is None:
            return 0
        tail_start = final_swa_tail_start_chunk(
            self._config, req_status, config_group_idx
        )
        if tail_start is None:
            return next_idxs[config_group_idx]
        return min(next_idxs[config_group_idx], tail_start)

    def _next_idxs(self, req_status: RequestOffloadState) -> list[int]:
        req_id = req_status.req.request_id
        next_idxs = self._next_stored_chunk_idxs.get(req_id)
        if next_idxs is None:
            next_idxs = [0] * len(req_status.group_states)
            self._next_stored_chunk_idxs[req_id] = next_idxs
        return next_idxs

    def _advance_stored_idx(
        self, req_status: RequestOffloadState, num_offloadable_tokens: int
    ) -> None:
        next_idxs = self._next_idxs(req_status)
        for config_group_idx, (group_config, group_state) in enumerate(
            zip(self._config.kv_group_configs, req_status.group_states)
        ):
            next_idxs[config_group_idx] = max(
                next_idxs[config_group_idx],
                req_status.storable_chunks(
                    group_config, group_state, num_offloadable_tokens
                ),
            )

    @override
    def build_store_jobs(
        self,
        scheduler_output: SchedulerOutput,
        req_states: Mapping[ReqId, RequestOffloadState],
        sink: StoreJobSink,
    ) -> None:
        blocks_per_chunk = self._config.blocks_per_chunk
        seg_final = getattr(scheduler_output, "prefill_segment_final", True)
        req_ids: list[str] = []
        if seg_final:
            req_ids.extend(scheduler_output.num_scheduled_tokens.keys())
        for fin_id in scheduler_output.finished_req_ids or ():
            if fin_id not in scheduler_output.num_scheduled_tokens or not seg_final:
                req_ids.append(fin_id)

        for req_id in req_ids:
            req_status = req_states.get(req_id)
            if req_status is None:
                continue
            req = req_status.req
            if (
                self.min_offload_tokens > 0
                and max(req.num_prompt_tokens, req.num_tokens) < self.min_offload_tokens
            ):
                if self._config.offload_prompt_only or req.is_finished():
                    self._advance_stored_idx(
                        req_status,
                        req_status.num_offloadable_tokens(req.num_computed_tokens),
                    )
                    continue

            candidates = select_store_candidates(
                self._config,
                scheduler_output,
                req_status,
                self._next_idxs(req_status),
            )
            num_offloadable_tokens = candidates.num_offloadable_tokens
            new_offload_keys = [
                k
                for k in candidates.keys
                if self._ghost.observe_and_admit(k, req.request_id)
            ]
            group_store_ranges = candidates.group_ranges

            if not new_offload_keys:
                self._advance_stored_idx(req_status, num_offloadable_tokens)
                continue

            next_idxs = self._next_idxs(req_status)
            store_output = sink.prepare_store(new_offload_keys, req_status.req_context)
            if store_output is None or not store_output.keys_to_store:
                for config_group_idx, (_, num_chunks) in enumerate(group_store_ranges):
                    next_idxs[config_group_idx] = max(
                        next_idxs[config_group_idx], num_chunks
                    )
                continue

            ordered_keys_to_store = tuple(dict.fromkeys(store_output.keys_to_store))
            keys_to_store = set(ordered_keys_to_store)

            group_sizes: list[int] = []
            block_indices: list[int] = []
            src_block_ids: list[int] = []
            fenced_block_ids: list[int] = []
            deferred_fence_block_ids: list[int] = []
            for group_config, group_state, store_range in zip(
                self._config.kv_group_configs,
                req_status.group_states,
                group_store_ranges,
            ):
                is_sliding_window = (
                    group_config.sliding_window_size_in_chunks is not None
                )
                start_chunk_idx, num_chunks = store_range
                block_ids = group_state.block_ids
                num_group_blocks = 0
                start_gpu_block_idx: int | None = None
                for idx, offload_key in enumerate(
                    group_state.offload_keys[start_chunk_idx:num_chunks]
                ):
                    if offload_key not in keys_to_store:
                        continue
                    chunk_idx = start_chunk_idx + idx
                    self._events_tracker.record_store(
                        req, group_config, chunk_idx, offload_key
                    )
                    gpu_block_idx = chunk_idx * blocks_per_chunk
                    if start_gpu_block_idx is None:
                        start_gpu_block_idx = gpu_block_idx
                    for i in range(blocks_per_chunk):
                        block_id = block_ids[gpu_block_idx + i]
                        src_block_ids.append(block_id)
                        num_group_blocks += 1
                        if block_id == 0:
                            continue
                        if is_sliding_window:
                            fenced_block_ids.append(block_id)
                        else:
                            deferred_fence_block_ids.append(block_id)

                group_sizes.append(num_group_blocks)
                block_indices.append(start_gpu_block_idx or 0)

            for config_group_idx, (_, num_chunks) in enumerate(group_store_ranges):
                next_idxs[config_group_idx] = max(
                    next_idxs[config_group_idx], num_chunks
                )

            sink.add_job(
                req_id,
                ordered_keys_to_store,
                GPULoadStoreSpec(
                    src_block_ids,
                    group_sizes=group_sizes,
                    block_indices=block_indices,
                ),
                store_output.store_spec,
                fenced_block_ids=fenced_block_ids or None,
                deferred_fence_block_ids=deferred_fence_block_ids,
            )
