"""Single-owner Qwen worker and bounded request broker for the local SSE service.

Request records, exclusive replayable streams, terminal retention and worst-case
KV admission are adapted from InferLab online/{broker,adapter,resources}.py,
commit 18f4a62fe6cc05da4cc570ba081cda5e33e73528. See third_party/InferLab-LICENSE.
"""
from __future__ import annotations

import os
import threading
import time
import traceback
import uuid
from collections import OrderedDict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field


if hasattr(time, "CLOCK_MONOTONIC_RAW"):
    CLOCK = "CLOCK_MONOTONIC_RAW"

    def wall_time():
        return time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
else:
    CLOCK = "monotonic"
    wall_time = time.monotonic


class ServiceError(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class BackendOOM(RuntimeError):
    """A model forward exhausted memory; its request cache must be dropped."""


@dataclass(frozen=True)
class Limits:
    max_active: int = 8
    max_pending: int = 32
    max_context: int = 4096
    max_output_tokens: int = 128
    kv_budget_tokens: int = 8192
    terminal_retention: int = 64
    timeout_seconds: float = 120

    def __post_init__(self):
        for name in ("max_active", "max_pending", "max_context", "max_output_tokens",
                     "kv_budget_tokens", "terminal_retention"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 < self.timeout_seconds <= 300:
            raise ValueError("timeout_seconds must be in (0, 300]")


@dataclass
class Record:
    request_id: str
    trace_id: str | None
    input_ids: list
    max_tokens: int
    ignore_eos: bool
    arrival: float
    deadline: float
    status: str = "queued"
    engine_entered: float | None = None
    first_scheduled: float | None = None
    cache: object = None
    prompt_cursor: int = 0
    decode_steps: int = 0
    prefill_spans: list = field(default_factory=list)
    token_ids: list = field(default_factory=list)
    token_times: list = field(default_factory=list)
    events: list = field(default_factory=list)
    final: dict | None = None
    cancel_reason: str | None = None
    consumer: bool = False

    @property
    def required_kv_tokens(self):
        # The final emitted token is never an input to another forward.
        return len(self.input_ids) + self.max_tokens - 1


def validate_policy(policy, chunk_size):
    if policy not in ("serial", "interleaved"):
        raise ServiceError(422, "policy must be serial or interleaved")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ServiceError(422, "chunk_size must be a positive integer")


class OnlineBroker:
    def __init__(self, backend, limits, policy="serial", chunk_size=64, *, clock=wall_time):
        validate_policy(policy, chunk_size)
        self.backend, self.limits = backend, limits
        self.policy, self.chunk_size, self.clock = policy, chunk_size, clock
        self.records = OrderedDict()
        self.pending, self.active = deque(), deque()
        self.reserved = self.peak_reserved = 0
        self.changed = threading.Condition()
        self.worker = threading.Thread(target=self._run, name="online8-model")
        self.closing, self.error = False, None

    def start(self):
        self.worker.start()

    def close(self):
        with self.changed:
            self.closing = True
            self.changed.notify_all()
        if self.worker.ident is not None:
            self.worker.join()

    def _parse(self, body):
        if not isinstance(body, dict) or body.keys() - {
            "prompt", "token_ids", "max_tokens", "ignore_eos", "temperature", "timeout_seconds", "trace_id"
        }:
            raise ServiceError(422, "unknown request fields or expected a JSON object")
        prompt, ids = body.get("prompt"), body.get("token_ids")
        if (prompt is None) == (ids is None):
            raise ServiceError(422, "provide exactly one of prompt and token_ids")
        if prompt is not None:
            if not isinstance(prompt, str) or not 1 <= len(prompt) <= 20000:
                raise ServiceError(422, "prompt must contain 1 to 20000 characters")
            try:
                ids = self.backend.encode(prompt)
            except (ValueError, UnicodeError) as exc:
                raise ServiceError(422, f"unable to tokenize prompt: {exc}") from exc
        cap = body.get("max_tokens", min(64, self.limits.max_output_tokens))
        if type(cap) is not int or not 1 <= cap <= self.limits.max_output_tokens:
            raise ServiceError(422, "invalid max_tokens")
        if not isinstance(ids, list) or not ids or len(ids) + cap > self.limits.max_context:
            raise ServiceError(422, "nonempty input plus max_tokens must fit max_context")
        if any(type(i) is not int or not 0 <= i < self.backend.vocab_size for i in ids):
            raise ServiceError(422, "invalid token ID")
        temperature = body.get("temperature", 0)
        if type(temperature) not in (int, float) or temperature != 0:
            raise ServiceError(422, "the greedy worker supports temperature 0")
        eos = body.get("ignore_eos", True)
        if type(eos) is not bool:
            raise ServiceError(422, "ignore_eos must be a boolean")
        timeout = body.get("timeout_seconds")
        if timeout is None:
            timeout = self.limits.timeout_seconds
        if type(timeout) not in (float, int) or not 0 < timeout <= 300:
            raise ServiceError(422, "timeout_seconds must be in (0, 300]")
        trace = body.get("trace_id")
        if trace is not None and (not isinstance(trace, str) or len(trace) > 100):
            raise ServiceError(422, "trace_id must have at most 100 characters")
        return list(ids), cap, eos, timeout, trace

    def submit(self, body):
        arrival = self.clock()
        ids, cap, eos, timeout, trace = self._parse(body)
        with self.changed:
            if self.closing or self.error or not self.worker.is_alive():
                raise ServiceError(503, self.error or "service is not ready")
            limit = self.limits
            if (len(self.pending) >= limit.max_pending or
                    len(self.records) >= limit.terminal_retention + limit.max_active + limit.max_pending):
                raise ServiceError(429, "bounded admission queue is full")
            rid = str(uuid.uuid4())
            rec = Record(rid, trace, ids, cap, eos, arrival, arrival + timeout)
            self.records[rid] = rec
            if rec.required_kv_tokens > limit.kv_budget_tokens:
                self._finish(rec, "capacity_rejected", "request exceeds the configured KV token budget",
                             "kv_capacity")
            else:
                self.pending.append(rid)
            self.changed.notify_all()
            return dict(request_id=rid, status=rec.status, stream_url=f"/requests/{rid}/events",
                        status_url=f"/requests/{rid}", cancel_url=f"/requests/{rid}")

    def _record(self, rid):
        try:
            return self.records[rid]
        except KeyError:
            raise ServiceError(404, "unknown or expired request ID") from None

    def get(self, rid):
        with self.changed:
            rec = self._record(rid)
            if rec.final is not None:
                return rec.final
            return dict(request_id=rid, trace_id=rec.trace_id, status=rec.status, arrival=rec.arrival,
                        engine_entered=rec.engine_entered, first_scheduled=rec.first_scheduled,
                        input_tokens=len(rec.input_ids), output_tokens=len(rec.token_ids),
                        cancel_requested=rec.cancel_reason is not None)

    def cancel(self, rid, reason="client cancellation"):
        with self.changed:
            rec = self._record(rid)
            if rec.final is None and rec.cancel_reason is None:
                rec.cancel_reason = reason
                if rec.engine_entered is None:
                    self._finish(rec, "cancelled", reason)
                self.changed.notify_all()
            return self.get(rid)

    def _prune(self):
        unpinned = [rid for rid, r in self.records.items() if r.final is not None and not r.consumer]
        for rid in unpinned[:-self.limits.terminal_retention]:
            del self.records[rid]

    @contextmanager
    def subscribe(self, rid):
        with self.changed:
            rec = self._record(rid)
            if rec.consumer:
                raise ServiceError(409, "only one active stream consumer is allowed")
            rec.consumer = True
        try:
            yield self._events(rec)
        finally:
            with self.changed:
                rec.consumer = False
                if rec.final is None:
                    self.cancel(rid, "SSE client disconnected")
                self._prune()

    def _events(self, rec):
        cursor = 0
        while True:
            with self.changed:
                self.changed.wait_for(lambda: cursor < len(rec.events), timeout=1)
                batch = rec.events[cursor:]
                cursor += len(batch)
            if not batch:
                yield None  # SSE heartbeat also probes for disconnected clients.
            for event in batch:
                yield event
                if event["type"] == "terminal":
                    return

    def health(self):
        with self.changed:
            alive = self.worker.is_alive()
            read_allocator = getattr(self.backend, "cuda_allocator_stats", None)
            memory = read_allocator() if read_allocator and not self.pending and not self.active else None
            return dict(ready=alive and not self.closing and self.error is None, worker_alive=alive,
                        pid=os.getpid(), cuda_allocator=memory,
                        error=self.error, clock=CLOCK, info=self.backend.info, policy=self.policy,
                        chunk_size=self.chunk_size, max_active=self.limits.max_active,
                        max_pending=self.limits.max_pending, max_context=self.limits.max_context,
                        max_output_tokens=self.limits.max_output_tokens,
                        pending=len(self.pending), active=len(self.active),
                        live=len(self.pending) + len(self.active), retained=len(self.records),
                        reserved_kv_tokens=self.reserved, peak_reserved_kv_tokens=self.peak_reserved,
                        kv_budget_tokens=self.limits.kv_budget_tokens)

    def set_policy(self, body):
        with self.changed:
            if not isinstance(body, dict) or "policy" not in body or body.keys() - {"policy", "chunk_size"}:
                raise ServiceError(422, "provide policy and optionally chunk_size")
            policy, chunk = body["policy"], body.get("chunk_size", self.chunk_size)
            validate_policy(policy, chunk)
            if self.closing or self.error or not self.worker.is_alive():
                raise ServiceError(503, self.error or "service is not ready")
            if self.pending or self.active:
                raise ServiceError(409, "active requests must drain before changing policy")
            reset_peaks = getattr(self.backend, "reset_cuda_peaks", None)
            if reset_peaks:
                reset_peaks()
            self.policy, self.chunk_size, self.peak_reserved = policy, chunk, 0
            return self.health()

    def _admit(self):
        limit = 1 if self.policy == "serial" else self.limits.max_active
        while self.pending and len(self.active) < limit:
            rec = self.records[self.pending[0]]
            if self.reserved + rec.required_kv_tokens > self.limits.kv_budget_tokens:
                break  # Preserve FCFS admission when the head needs another job to release KV.
            self.active.append(self.pending.popleft())
            self.reserved += rec.required_kv_tokens
            self.peak_reserved = max(self.peak_reserved, self.reserved)
            rec.engine_entered, rec.status = self.clock(), "admitted"

    def _finish(self, rec, status, error=None, error_code=None, finish_reason=None):
        rid = rec.request_id
        now = self.clock()
        admitted = rec.engine_entered is not None
        if admitted:
            self.active.remove(rid)
            self.reserved -= rec.required_kv_tokens
        elif rid in self.pending:
            self.pending.remove(rid)
        rec.cache = None
        try:
            text = self.backend.decode(rec.token_ids)
        except (RuntimeError, ValueError, TypeError) as exc:
            status, error, error_code, finish_reason = "error", str(exc), "tokenizer_error", None
            text = None
        rec.status = status
        rec.final = dict(type="terminal", request_id=rid, trace_id=rec.trace_id, status=status,
                         finish_reason=finish_reason or status, error=error, error_code=error_code,
                         arrival=rec.arrival, engine_entered=rec.engine_entered,
                         first_scheduled=rec.first_scheduled, first_token=next(iter(rec.token_times), None),
                         token_times=rec.token_times, completed=now, server_time_raw=now,
                         input_tokens=len(rec.input_ids), output_tokens=len(rec.token_ids),
                         token_ids=rec.token_ids, text=text,
                         max_tokens=rec.max_tokens, policy=self.policy, chunk_size=self.chunk_size,
                         prefill_steps=len(rec.prefill_spans), prefill_spans=rec.prefill_spans,
                         max_prefill_step_tokens=max((s["input_tokens"] for s in rec.prefill_spans), default=0),
                         decode_steps=rec.decode_steps,
                         reserved_kv_tokens=rec.required_kv_tokens if admitted else 0)
        rec.events.append(rec.final)
        self.records.move_to_end(rid)  # Retain the most recent completions, even for old arrivals.
        self._prune()
        self.changed.notify_all()

    def _interrupted(self, rec, now):
        if self.closing or rec.cancel_reason is not None:
            self._finish(rec, "cancelled", rec.cancel_reason or "service shutdown")
            return True
        if now >= rec.deadline:
            self._finish(rec, "timeout", "request deadline exceeded at a model-step boundary")
            return True
        return False

    def _work(self):
        previous = None
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.pending or self.active or self.closing)
                now = self.clock()
                for rid in (*self.pending, *self.active):
                    self._interrupted(self.records[rid], now)
                if self.closing:
                    return
                self._admit()
                if not self.active:
                    continue
                if self.policy == "interleaved" and self.active[0] == previous:
                    self.active.rotate(-1)
                previous = self.active[0]
                rec = self.records[previous]
                prefill = rec.prompt_cursor < len(rec.input_ids)
                if prefill:
                    end = len(rec.input_ids)
                    if self.policy == "interleaved":
                        end = min(end, rec.prompt_cursor + self.chunk_size)
                    ids = rec.input_ids[rec.prompt_cursor:end]
                    emit = end == len(rec.input_ids)
                else:
                    ids, emit = [rec.token_ids[-1]], True
                start = self.clock()
                if rec.first_scheduled is None:
                    rec.first_scheduled = start
            # HTTP admission, SSE flushing and cancellation remain live during the GPU forward.
            oom = None
            try:
                if rec.cache is None:
                    rec.cache = self.backend.new_cache()
                token = self.backend.advance(rec.cache, ids, emit)
            except BackendOOM as exc:
                oom = str(exc)
            stop = self.clock()
            with self.changed:
                if oom is not None:
                    self._finish(rec, "resource_exhausted", oom, "cuda_oom")
                    self.backend.release_after_oom()
                    continue
                if prefill:
                    rec.prefill_spans.append(dict(start=start, end=stop, input_tokens=len(ids)))
                    rec.prompt_cursor = end
                else:
                    rec.decode_steps += 1
                if self._interrupted(rec, stop) or not emit:
                    continue
                rec.status = "generating"
                rec.token_ids.append(token)
                rec.token_times.append(stop)
                rec.events.append(dict(type="token", request_id=rec.request_id, trace_id=rec.trace_id,
                                       ordinal=len(rec.token_ids), token_id=token, server_time_raw=stop,
                                       phase="prefill" if prefill else "decode"))
                eos = not rec.ignore_eos and token in self.backend.eos_ids
                if eos or len(rec.token_ids) >= rec.max_tokens:
                    self._finish(rec, "completed", finish_reason="stop" if eos else "length")
                self.changed.notify_all()

    def _run(self):
        try:
            self._work()
        except Exception as exc:
            traceback.print_exc()
            with self.changed:
                self.error = f"{type(exc).__name__}: {exc}"
                for rid in (*self.pending, *self.active):
                    self._finish(self.records[rid], "error", self.error, "engine_internal")
                self.changed.notify_all()
