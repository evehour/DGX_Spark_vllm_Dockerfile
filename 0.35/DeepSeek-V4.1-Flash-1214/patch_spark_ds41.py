#!/usr/bin/env python3
"""Apply minimal compatibility patches to spark_ds41 + vLLM for local OffloadingConnector support (v2.2+).

1. spark_ds41/runner/mixin.py:
   Allow `kv_transfer_config` in `_init_sink()` when `kv_connector == "OffloadingConnector"`
   (local prefix-cache offloading only stores committed full blocks and never transfers
   uncommitted draft-zero residual state across disaggregated P/D nodes).
2. spark_ds41/scheduler/mixin.py:
   - Keep local prefix-cache lookup active across all short-prefill and
     layer-segmented prefill scheduling checks when `OffloadingConnector` is attached.
   - Build `OffloadingConnectorMetadata` on intermediate `prefill_layer_segments` steps
     so multi-request (`concurrency >= 2`) layer-segmented prefills never pass `None`
     metadata to `KVConnector.pre_forward()`.
3. vllm/config/vllm.py:
   Exempt local `OffloadingConnector` from the RDMA `expandable_segments:True` guard
   (unlike Nixl/Mooncake `ibv_reg_mr` physical page pinning, `OffloadingConnector` copies
   strictly via CUDA virtual addresses on a `torch.cuda.Stream`, while DGX Spark GB10
   Unified Memory requires `spark_ds41`'s `expandable_segments:True` allocator policy).
4. vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py &
   vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py:
   - Allow an `OffloadingSpec` to supply a custom `StoreTriggerHandler` via
     `spec.create_store_handler(scheduler, config, events_tracker)`.
   - Drain any unqueued `store_jobs` from a non-final `prefill_layer_segments` step
     (which returns before `post_forward` / `wait_for_save`) at the start of the
     next step's `handle_preemptions()` so eviction-triggered background bundle
     spills emitted on Segment 0 are never dropped.
5. Update `.dist-info/RECORD` and `/opt/build-info/ds41/manifest.json` hashes cleanly
   so `uv pip check` and `/opt/ds41/check.py` integrity checks pass.
"""

from __future__ import annotations

import base64
import csv
import hashlib
from importlib.metadata import distribution
import json
from pathlib import Path


def _urlsafe_sha256(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _update_dist_record(dist_name: str, site_root: Path, updated: set[str]) -> None:
    pkg = distribution(dist_name)
    for rel in updated:
        p = site_root / rel
        pycache = p.parent / "__pycache__"
        if pycache.exists():
            for pyc in pycache.glob(f"{p.stem}.cpython-*.pyc"):
                pyc.unlink()

    record_files = [
        f.locate() for f in (pkg.files or []) if str(f).endswith(".dist-info/RECORD")
    ]
    if not record_files:
        return
    record_path = Path(record_files[0])
    if not record_path.exists():
        return
    with record_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))

    new_rows = []
    seen = set()
    for row in rows:
        if row and row[0] in updated:
            p = site_root / row[0]
            raw = p.read_bytes()
            new_rows.append([row[0], _urlsafe_sha256(raw), str(len(raw))])
            seen.add(row[0])
        else:
            new_rows.append(row)
    assert seen == updated, f"Missing RECORD entries in {dist_name}: {updated - seen}"

    with record_path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(new_rows)


def _update_ds41_manifest(site_root: Path, updated: set[str]) -> None:
    manifest_path = Path("/opt/build-info/ds41/manifest.json")
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    changed = False
    for rel in sorted(updated):
        if rel in manifest and isinstance(manifest[rel], list) and manifest[rel]:
            digest = hashlib.sha256((site_root / rel).read_bytes()).hexdigest()
            if manifest[rel][-1] != digest:
                manifest[rel].append(digest)
                changed = True
    if changed:
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )


def main() -> None:
    pkg = distribution("spark-ds41")
    site_root = Path(pkg.locate_file(""))

    runner_rel = "spark_ds41/runner/mixin.py"
    sched_rel = "spark_ds41/scheduler/mixin.py"
    vllm_cfg_rel = "vllm/config/vllm.py"
    offload_sched_rel = (
        "vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py"
    )
    offload_conn_rel = (
        "vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py"
    )

    runner_path = site_root / runner_rel
    sched_path = site_root / sched_rel
    vllm_cfg_path = site_root / vllm_cfg_rel
    offload_sched_path = site_root / offload_sched_rel
    offload_conn_path = site_root / offload_conn_rel

    # 1. spark_ds41/runner/mixin.py
    runner_src = runner_path.read_text(encoding="utf-8")
    target_runner = '("KV transfer", self.vllm_config.kv_transfer_config is not None),'
    replacement_runner = (
        '("KV transfer", self.vllm_config.kv_transfer_config is not None '
        'and getattr(self.vllm_config.kv_transfer_config, "kv_connector", None) '
        '!= "OffloadingConnector"),'
    )
    if replacement_runner not in runner_src:
        if target_runner not in runner_src:
            raise RuntimeError(f"Expected target snippet not found in {runner_path}")
        assert runner_src.count(target_runner) == 1
        runner_src = runner_src.replace(target_runner, replacement_runner, 1)
        compile(runner_src.encode("utf-8"), runner_rel, "exec")
        runner_path.write_text(runner_src, encoding="utf-8")

    # 2. spark_ds41/scheduler/mixin.py (supports both v1 single site and v2.2+ multi-site + layer segments)
    sched_src = sched_path.read_text(encoding="utf-8")
    sched_modified = False
    target_sched = 'lookup = getattr(self, "connector", None) is None and ('
    replacement_sched = (
        'lookup = (getattr(self, "connector", None) is None '
        'or type(getattr(self, "connector", None)).__name__ == "OffloadingConnector") and ('
    )
    if target_sched in sched_src:
        count_sched = sched_src.count(target_sched)
        assert count_sched >= 1
        sched_src = sched_src.replace(target_sched, replacement_sched)
        sched_modified = True
    elif replacement_sched not in sched_src:
        raise RuntimeError(f"Expected lookup snippet not found in {sched_path}")

    target_seg_conn = (
        "        if self.connector is not None and is_final:\n"
        "            meta = self._build_kv_connector_meta(self.connector, scheduler_output)\n"
    )
    replacement_seg_conn = (
        "        if self.connector is not None and (\n"
        '            is_final or type(self.connector).__name__ == "OffloadingConnector"\n'
        "        ):\n"
        "            meta = self._build_kv_connector_meta(self.connector, scheduler_output)\n"
    )
    if target_seg_conn in sched_src:
        assert sched_src.count(target_seg_conn) == 1
        sched_src = sched_src.replace(target_seg_conn, replacement_seg_conn, 1)
        sched_modified = True

    if sched_modified:
        compile(sched_src.encode("utf-8"), sched_rel, "exec")
        sched_path.write_text(sched_src, encoding="utf-8")

    # 3. vllm/config/vllm.py
    vllm_cfg_src = vllm_cfg_path.read_text(encoding="utf-8")
    target_vllm_cfg = (
        '        if "expandable_segments:True" not in os.environ.get(\n'
        '            "PYTORCH_CUDA_ALLOC_CONF", ""\n'
        "        ):\n"
        "            return\n"
        "        if self.model_config is not None and (self.model_config.enable_cumem_allocator):\n"
        "            return"
    )
    replacement_vllm_cfg = (
        '        if "expandable_segments:True" not in os.environ.get(\n'
        '            "PYTORCH_CUDA_ALLOC_CONF", ""\n'
        "        ):\n"
        "            return\n"
        '        if self.kv_transfer_config.kv_connector == "OffloadingConnector":\n'
        "            return\n"
        "        if self.model_config is not None and (self.model_config.enable_cumem_allocator):\n"
        "            return"
    )
    if replacement_vllm_cfg not in vllm_cfg_src:
        if target_vllm_cfg not in vllm_cfg_src:
            raise RuntimeError(f"Expected target snippet not found in {vllm_cfg_path}")
        assert vllm_cfg_src.count(target_vllm_cfg) == 1
        vllm_cfg_src = vllm_cfg_src.replace(target_vllm_cfg, replacement_vllm_cfg, 1)
        compile(vllm_cfg_src.encode("utf-8"), vllm_cfg_rel, "exec")
        vllm_cfg_path.write_text(vllm_cfg_src, encoding="utf-8")

    # 4. vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py
    offload_sched_src = offload_sched_path.read_text(encoding="utf-8")
    target_offload_sched = (
        "        handler_classes: list[type[StoreTriggerHandler]] = []\n"
        "        if self.config.supports_handoff:\n"
        "            handler_classes.append(OnHandoffStoreHandler)\n"
        "        handler_classes.append(OnComputeStoreHandler)\n"
        "        self._store_handlers: dict[StoreTrigger, StoreTriggerHandler] = {\n"
        "            handler_cls.trigger: handler_cls(self.config, self._events_tracker)\n"
        "            for handler_cls in handler_classes\n"
        "        }"
    )
    replacement_offload_sched = (
        '        custom_handler_factory = getattr(spec, "create_store_handler", None)\n'
        "        if callable(custom_handler_factory):\n"
        "            custom_handler = custom_handler_factory(\n"
        "                self, self.config, self._events_tracker\n"
        "            )\n"
        "            self._store_handlers: dict[StoreTrigger, StoreTriggerHandler] = {\n"
        "                custom_handler.trigger: custom_handler\n"
        "            }\n"
        "        else:\n"
        "            handler_classes: list[type[StoreTriggerHandler]] = []\n"
        "            if self.config.supports_handoff:\n"
        "                handler_classes.append(OnHandoffStoreHandler)\n"
        "            handler_classes.append(OnComputeStoreHandler)\n"
        "            self._store_handlers: dict[StoreTrigger, StoreTriggerHandler] = {\n"
        "                handler_cls.trigger: handler_cls(self.config, self._events_tracker)\n"
        "                for handler_cls in handler_classes\n"
        "            }"
    )
    if replacement_offload_sched not in offload_sched_src:
        if target_offload_sched not in offload_sched_src:
            raise RuntimeError(
                f"Expected store_handlers snippet not found in {offload_sched_path}"
            )
        assert offload_sched_src.count(target_offload_sched) == 1
        offload_sched_src = offload_sched_src.replace(
            target_offload_sched, replacement_offload_sched, 1
        )
        compile(offload_sched_src.encode("utf-8"), offload_sched_rel, "exec")
        offload_sched_path.write_text(offload_sched_src, encoding="utf-8")

    # 5. vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py
    offload_conn_src = offload_conn_path.read_text(encoding="utf-8")
    target_offload_conn = (
        "    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata):\n"
        "        assert self.connector_worker is not None\n"
        "        assert isinstance(kv_connector_metadata, OffloadingConnectorMetadata)\n"
        "        self.connector_worker.handle_preemptions(kv_connector_metadata)"
    )
    replacement_offload_conn = (
        "    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata):\n"
        "        assert self.connector_worker is not None\n"
        "        assert isinstance(kv_connector_metadata, OffloadingConnectorMetadata)\n"
        '        prev_meta = getattr(self, "_connector_metadata", None)\n'
        "        if isinstance(prev_meta, OffloadingConnectorMetadata) and prev_meta.store_jobs:\n"
        "            self.connector_worker.prepare_store_kv(prev_meta)\n"
        "            prev_meta.store_jobs.clear()\n"
        "        self.connector_worker.handle_preemptions(kv_connector_metadata)"
    )
    if replacement_offload_conn not in offload_conn_src:
        if target_offload_conn not in offload_conn_src:
            raise RuntimeError(
                f"Expected handle_preemptions snippet not found in {offload_conn_path}"
            )
        assert offload_conn_src.count(target_offload_conn) == 1
        offload_conn_src = offload_conn_src.replace(
            target_offload_conn, replacement_offload_conn, 1
        )
        compile(offload_conn_src.encode("utf-8"), offload_conn_rel, "exec")
        offload_conn_path.write_text(offload_conn_src, encoding="utf-8")

    _update_dist_record("spark-ds41", site_root, {runner_rel, sched_rel})
    _update_dist_record(
        "vllm", site_root, {vllm_cfg_rel, offload_sched_rel, offload_conn_rel}
    )
    _update_ds41_manifest(
        site_root, {vllm_cfg_rel, offload_sched_rel, offload_conn_rel}
    )

    print(
        "PATCH_SPARK_DS41_OK:",
        sorted(
            [
                runner_rel,
                sched_rel,
                vllm_cfg_rel,
                offload_sched_rel,
                offload_conn_rel,
            ]
        ),
    )


if __name__ == "__main__":
    main()
