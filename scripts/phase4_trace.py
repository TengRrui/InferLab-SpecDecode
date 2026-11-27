"""Record one batch-one request as CPU intervals and current-stream CUDA intervals."""

import json
import time
from collections import Counter
from pathlib import Path

import torch

from src.bench_decode import decode


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _storage(tensor):
    storage = tensor.untyped_storage()
    return str(tensor.device), storage.data_ptr(), storage.nbytes()


def _layout(tensors):
    """Report logical tensor size and unique backing storage (including sliced-away KV)."""
    groups, seen = {}, set()
    for tensor in tensors:
        group = groups.setdefault(f"{tensor.device}/{tensor.dtype}",
                                  dict(tensors=0, logical_bytes=0, storage_bytes=0))
        group["tensors"] += 1
        group["logical_bytes"] += tensor.numel() * tensor.element_size()
        if tensor.device.type != "meta":
            device, ptr, size = _storage(tensor)
            if (device, ptr) not in seen:
                group["storage_bytes"] += size
                seen.add((device, ptr))
    return groups


def _weights(model):
    if model is None:
        return None
    return {
        "class": type(model).__name__, "device": str(model.device),
        "device_map": {key: str(value) for key, value in getattr(model, "hf_device_map", {}).items()},
        "parameters": _layout(model.parameters()) if hasattr(model, "parameters") else {},
        "buffers": _layout(model.buffers()) if hasattr(model, "buffers") else {},
    }


def _kv(cache):
    if hasattr(cache, "layers"):
        return {f"{i}.{name}": tensor for i, layer in enumerate(cache.layers)
                for name in ("keys", "values") if torch.is_tensor(tensor := getattr(layer, name, None))}
    return {f"{i}.{name}": tensor for name in ("key_cache", "value_cache")
            for i, tensor in enumerate(getattr(cache, name)) if torch.is_tensor(tensor)}


def _cache(adapter):
    if adapter is None:
        return None
    return {"class": type(adapter.cache).__name__, "length": adapter.cache_length,
            "by_device_dtype": _layout(_kv(adapter.cache).values())}


def _lengths(target, draft):
    return {"target": target.cache_length, "draft": None if draft is None else draft.cache_length}


class _ObservedAdapter:
    """Observe the arguments of the real adapter without retaining any past KV tensors."""

    def __init__(self, adapter, role, trace):
        self.inner, self.role, self.trace = adapter, role, trace

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def _forward(self, op, ids):
        before = self.cache_length
        result = getattr(self.inner, op)(ids)
        row = dict(round=self.trace.round, role=self.role, op=op, input_tokens=len(ids),
                   cache_before=before, cache_after=self.cache_length)
        if op == "append" and not torch.is_tensor(ids):
            row["input_ids"] = list(ids)
        self.trace.forwards.append(row)
        return result

    def prefill(self, ids):
        return self._forward("prefill", ids)

    def append(self, ids):
        return self._forward("append", ids)

    def crop(self, keep):
        inspect_begin = time.perf_counter_ns()
        old_length = self.cache_length
        # Only scalar metadata survives the scan, so old tensors can be freed by crop.
        before = {name: _storage(tensor) for name, tensor in _kv(self.cache).items()}
        model_calls = self.trace.model_calls.get(self.role)
        begin = time.perf_counter_ns()
        self.inner.crop(keep)
        end = time.perf_counter_ns()
        after = {name: _storage(tensor) for name, tensor in _kv(self.cache).items()}
        changed = sorted(name for name in before.keys() | after.keys() if before.get(name) != after.get(name))
        example = next(iter(before), None)
        self.trace.crops.append({
            "round": self.trace.round, "role": self.role, "before_length": old_length, "keep": keep,
            "after_length": self.cache_length, "kv_tensors_compared": len(before),
            "storage_ptr_same": bool(before) and not changed, "changed_tensors": changed,
            "example_tensor": example, "example_storage_before": before.get(example),
            "example_storage_after": after.get(example), "crop_cpu_ms": (end - begin) / 1e6,
            "metadata_cpu_ms": ((begin - inspect_begin) + (time.perf_counter_ns() - end)) / 1e6,
            "model_calls_during_crop": None if model_calls is None else self.trace.model_calls[self.role] - model_calls,
        })


class RequestTrace:
    def __init__(self, target, draft, *, kineto_path=None, kineto_first_round=False):
        self.round = 0
        self.spans, self.rounds, self.transfers, self.forwards, self.crops = [], [], [], [], []
        self.stack = []
        self.models = {"target": target, "draft": draft}
        self.placement = {"models": {role: _weights(model) for role, model in self.models.items()}, "kv": []}
        self.prefill_ids = {}
        self.model_calls = {}
        self.hooks = []
        self.anchors = {}
        self.kineto_path, self.kineto, self.kineto_report = kineto_path, None, None
        self.kineto_first_round = kineto_first_round
        self.completed_kineto = None

    def start(self):
        # Count real top-level model calls as an independent check on crop and adapter dispatch.
        for role, model in self.models.items():
            if model is not None and hasattr(model, "register_forward_pre_hook"):
                self.model_calls[role] = 0
                def count_call(module, args, role=role):
                    self.model_calls[role] += 1
                self.hooks.append(model.register_forward_pre_hook(count_call))
        devices = {str(torch.device(m.device)) for m in self.models.values()
                   if m is not None and torch.device(m.device).type == "cuda"}
        for device in sorted(devices):
            stream = torch.cuda.current_stream(device)
            stream.synchronize()
            event = torch.cuda.Event(enable_timing=True)
            lo = time.perf_counter_ns()
            event.record(stream)
            event.synchronize()
            hi = time.perf_counter_ns()
            self.anchors[str(stream.device)] = (stream, event, (lo + hi) // 2, (hi - lo) / 2000)
        self.origin = time.perf_counter_ns()

    def observe(self, adapter, role):
        return _ObservedAdapter(adapter, role, self)

    def instrument(self, run):
        def measured(dest, name, device, fn, *args, **kwargs):
            interval = self.begin(name, device)
            try:
                return run(dest, name, device, fn, *args, **kwargs)
            finally:
                self.end(interval)
        return measured

    def begin(self, name, device=None):
        if name in ("draft", "verify") and self.kineto_path and self.kineto_report is None:
            self._start_kineto()
        marker = None
        if self.kineto is not None:
            marker = torch.profiler.record_function(f"phase4/round_{self.round}/{name}")
            marker.__enter__()
        stream = None
        if device is not None and torch.device(device).type == "cuda":
            stream = torch.cuda.current_stream(device)
        item = {"name": name, "round": self.round, "device": str(stream.device) if stream is not None else None}
        if stream is not None:
            item["_gpu_begin"] = torch.cuda.Event(enable_timing=True)
            item["_gpu_end"] = torch.cuda.Event(enable_timing=True)
            item["_gpu_begin"].record(stream)
        item["_cpu_begin"] = time.perf_counter_ns()
        self.spans.append(item)
        self.stack.append(name)
        return item, stream, marker

    def end(self, interval):
        item, stream, marker = interval
        end = time.perf_counter_ns()
        if stream is not None:
            item["_gpu_end"].record(stream)
        begin = item.pop("_cpu_begin")
        item.update(cpu_start_ms=(begin - self.origin) / 1e6, cpu_ms=(end - begin) / 1e6)
        self.stack.pop()
        if marker is not None:
            marker.__exit__(None, None, None)

    def readback(self, tensor, method):
        begin = time.perf_counter_ns()
        value = tensor.item() if method == "item" else tensor.tolist()
        end = time.perf_counter_ns()
        self.transfers.append({
            "round": self.round, "stage": self.stack[-1], "method": method, "device": str(tensor.device),
            "direction": "D2H" if tensor.device.type == "cuda" else "host", "dtype": str(tensor.dtype),
            "shape": list(tensor.shape), "elements": tensor.numel(), "bytes": tensor.numel() * tensor.element_size(),
            "cpu_start_ms": (begin - self.origin) / 1e6, "cpu_ms": (end - begin) / 1e6,
        })
        return value

    def cache_snapshot(self, point, target, draft):
        self.placement["kv"].append({"point": point, "round": self.round, "target": _cache(target), "draft": _cache(draft)})

    def prefilled(self, target, draft, target_first, draft_first):
        self.prefill_ids = dict(target_first=target_first, draft_first=draft_first)
        self.cache_snapshot("after_prefill", target, draft)

    def begin_round(self, k, pending, catch_up, remaining, committed, target, draft):
        self.round += 1
        self.rounds.append(dict(round=self.round, previous_k=k, pending_at_start=pending, remaining=remaining,
                                committed_before=committed, draft_catch_up_at_start=list(catch_up),
                                cache_before=_lengths(target, draft)))
        if self.round == 1:
            self.rounds[-1].update(self.prefill_ids)
            if self.kineto_first_round and self.kineto_path:
                # Include an entirely elided first speculative round in the same capture window.
                self._start_kineto()

    def decided(self, decision, k):
        self.end(decision)
        previous = self.rounds[-1]["previous_k"]
        decision[0].update(from_k=previous, to_k=k)
        if k != previous:
            self.spans.append(dict(name="policy_switch", round=self.round, from_k=previous, to_k=k,
                                   device=None, cpu_start_ms=(time.perf_counter_ns() - self.origin) / 1e6, cpu_ms=0.0))

    def before_direct(self, target, draft):
        self.cache_snapshot("before_direct", target, draft)
        self.placement["models_before_direct"] = {role: _weights(model) for role, model in self.models.items()}

    def finish_round(self, step, candidates, block, committed, target, draft, pending):
        self.rounds[-1].update(step, candidates=list(candidates), verification_input_ids=list(block),
                               committed=list(committed), pending_after=pending, cache_after=_lengths(target, draft))
        if self.kineto is not None:
            self._stop_kineto()

    def _start_kineto(self):
        self.kineto_report = dict(round=self.round, status="unavailable")
        if not self.anchors:
            self.kineto_report["reason"] = "Request has no active CUDA model for kernel/memcpy capture."
            return
        if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
            self.kineto_report["reason"] = "PyTorch has no CUDA profiler activity; stage-level events are available."
            return
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        self.kineto_report["activities_requested"] = [a.name for a in activities]
        try:
            profiler = torch.profiler.profile(activities=activities)
            profiler.start()
            self.kineto = profiler
        except RuntimeError as exc:
            self.kineto_report.update(status="unavailable", error=str(exc))

    def _stop_kineto(self):
        profiler, self.kineto = self.kineto, None
        try:
            profiler.stop()
            self.completed_kineto = profiler
        except RuntimeError as exc:
            self.kineto_report.update(status="unavailable", error=str(exc))

    def close(self):
        for hook in self.hooks:
            hook.remove()
        if self.kineto is not None:
            self._stop_kineto()
        if self.completed_kineto is not None:
            try:
                self.completed_kineto.export_chrome_trace(str(self.kineto_path))
                self.kineto_report.update(status="exported", file=self.kineto_path.name)
            except RuntimeError as exc:
                self.kineto_report.update(status="unavailable", error=str(exc))

    def finish(self, result, request):
        for stream, _, _, _ in self.anchors.values():
            stream.synchronize()
        end = time.perf_counter_ns()
        if self.kineto_path is not None and self.kineto_report is None:
            self.kineto_report = dict(status="no_decode_window")
        totals = {}
        for s in self.spans:
            begin, finish = s.pop("_gpu_begin", None), s.pop("_gpu_end", None)
            s.update(cuda_start_ms=None, cuda_ms=None)
            if begin is not None:
                _, anchor, host, _ = self.anchors[s["device"]]
                s.update(cuda_start_ms=(host - self.origin) / 1e6 + anchor.elapsed_time(begin),
                         cuda_ms=begin.elapsed_time(finish))
            row = totals.setdefault(s["name"], dict(count=0, cpu_ms=0.0, cuda_ms=None))
            row["count"] += 1
            row["cpu_ms"] += s["cpu_ms"]
            if s["cuda_ms"] is not None:
                row["cuda_ms"] = (row["cuda_ms"] or 0) + s["cuda_ms"]
        return {
            "request": request, "clock": {
                "cpu": "perf_counter_ns relative to request entry",
                "cuda": "CUDA events on current stream. Start-anchor host midpoint after draining stream. "
                        "Intervals include idle dispatch gaps; nested spans overlap. One terminal stream wait.",
                "anchors": {device: {"host_offset_ms": (host - self.origin) / 1e6, "host_uncertainty_us": width,
                                     "stream": stream.cuda_stream}
                            for device, (stream, _, host, width) in self.anchors.items()},
            },
            "prefill_ids": self.prefill_ids, "rounds": self.rounds, "spans": self.spans, "transfers": self.transfers,
            "forwards": self.forwards, "crops": self.crops, "placement": self.placement, "kineto": self.kineto_report,
            "summary": {"wall_ms": (end - self.origin) / 1e6, "stage_totals": totals,
                        "model_forward_calls": self.model_calls, "output_ids": result["output_ids"],
                        "stop_reason": result["stop_reason"],
                        "d2h_calls_by_stage": dict(Counter(t["stage"] for t in self.transfers if t["direction"] == "D2H"))},
        }


def _chrome(report):
    events = []
    def lane(tid, name):
        events.append(dict(ph="M", pid=1, tid=tid, name="thread_name", args={"name": name}))
    lane(1, "Python request thread (wall)")
    devices = {device: n for n, device in enumerate(report["clock"]["anchors"], start=2)}
    for device, tid in devices.items():
        lane(tid, f"{device} current stream (elapsed between CUDA events)")
    for span in report["spans"]:
        args = {key: span[key] for key in ("round", "from_k", "to_k") if key in span}
        events.append(dict(ph="X", pid=1, tid=1, cat="cpu_stage", name=span["name"], args=args,
                           ts=span["cpu_start_ms"] * 1000, dur=span["cpu_ms"] * 1000))
        if span["cuda_ms"] is not None:
            events.append(dict(ph="X", pid=1, tid=devices[span["device"]], cat="cuda_stream_interval",
                               name=span["name"], args=args, ts=span["cuda_start_ms"] * 1000, dur=span["cuda_ms"] * 1000))
    for t in report["transfers"]:
        events.append(dict(ph="X", pid=1, tid=1, cat="token_id_readback", name=f"{t['stage']}.{t['method']}",
                           args={k: v for k, v in t.items() if k not in ("cpu_start_ms", "cpu_ms")},
                           ts=t["cpu_start_ms"] * 1000, dur=t["cpu_ms"] * 1000))
    return {"traceEvents": events, "displayTimeUnit": "ms"}


def trace_request(target, draft, ids, *, max_new_tokens, eos_ids, k, policy=None, options=None,
                  output_dir, label="request", kineto=False, kineto_first_round=False):
    """Return (decode result, timing report). Kineto normally starts at the first draft/verify.

    kineto_first_round=True selects round 1 even when its model forwards are elided.
    """
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    options = dict(options or {})
    # Reuse the input list for decoding and reporting; any input conversion is outside the timed request.
    if torch.is_tensor(ids):
        ids = ids.squeeze(0) if ids.ndim == 2 and ids.shape[0] == 1 else ids
        if ids.ndim != 1:
            raise ValueError("Expected one flat prompt or a batch of one prompt")
        ids = ids.tolist()
    else:
        ids = list(ids)
    eos_ids = [eos_ids] if isinstance(eos_ids, int) else list(eos_ids or ())
    request = dict(label=label, input_ids=ids, input_tokens=len(ids), max_new_tokens=max_new_tokens,
                   eos_ids=eos_ids, k=k, policy=policy, options=options)
    capture = kineto or kineto_first_round
    if capture:
        request["kineto_window"] = "first_decode_round" if kineto_first_round else "first_draft_or_verify_round"
    trace = RequestTrace(target, draft, kineto_path=(folder / f"{label}.kineto.json.gz" if capture else None),
                         kineto_first_round=kineto_first_round)
    try:
        trace.start()
        result = decode(target, draft, ids, max_new_tokens=max_new_tokens, eos_ids=eos_ids, k=k, policy=policy,
                        trace=trace, **options)
        report = trace.finish(result, request)
    finally:
        trace.close()
    _write(folder / f"{label}.json", report)
    _write(folder / f"{label}.chrome.json", _chrome(report))
    return result, report
