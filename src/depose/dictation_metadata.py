"""Bounded, metadata-only completion of socket dictation receipts."""
from collections import deque
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from threading import Condition, Thread
from time import monotonic
from uuid import uuid4

from .adapters.cloud import generation_route
from .cloud import HTTPTransport, inference_transport
from .cloud_attempts import MAX_ATTEMPTS as MAX_DIAGNOSTIC_ATTEMPTS, upstream_metadata
from .cloud_generation import reconcile_stage, valid_generation_id
from .engines import CloudBudget
from .pipeline import usage
from .pipeline.retention import MemorySink
from .pipeline.runner import Runner
from .result import consensus

MAX_QUEUED = 4
MAX_ATTEMPTS = 64
MAX_AGE_SECONDS = 30
STOP_SECONDS = 4


def _digest(identifier):
    return sha256(identifier.encode("ascii")).hexdigest()


@dataclass
class MetadataJob:
    receipt: str
    path: Path
    route: str | None
    models: frozenset
    budget: CloudBudget
    seconds: float
    expires: float

    def complete(self, transport):
        budget = self.budget
        identifiers = {data["response_headers"]["x-generation-id"] for _, data, _ in budget.requests
                       if data["response_headers"]}
        owners = {_digest(identifier) for identifier in identifiers}
        with usage.read_ledger(enriched=False, path=self.path, snapshot=True) as lines:
            for line in lines:
                row = json.loads(line)
                if row.get("dictation_receipt") == self.receipt:
                    break
                owners.difference_update(row.get("dictation_generations", ()))
            else:
                return
        for _, data, _ in budget.requests:
            identifier = data["response_headers"].get("x-generation-id")
            if identifier and _digest(identifier) not in owners:
                data["response_headers"] = {}
        seconds = min(self.seconds, self.expires - monotonic())
        if seconds <= 0 or not owners:
            return
        with inference_transport(transport, HTTPTransport) as connection:
            Runner(MemorySink()).run(reconcile_stage(budget, connection, max_seconds=seconds, metadata_only=True))
        model = consensus(data.get("reported_model") for data, _ in budget.reconciled.values()
                          if data["route"] == self.route and data["status"] == "succeeded")
        fields = {"reported_usd": usage.call_cost(budget).reported_usd,
                  "provider_inference_seconds": usage.inference_seconds(budget),
                  "reported_model": model if model in self.models else None}
        upstream = [attempt for data, _ in budget.reconciled.values() if data["route"] == self.route
                    for attempt in upstream_metadata(data.get("generation", {}).get("metadata") or {})]
        if upstream:
            fields["upstream_attempts"] = upstream[:MAX_DIAGNOSTIC_ATTEMPTS]
        update = {key: value for key, value in fields.items() if value is not None}
        if update:
            usage.complete_dictation(self.path, self.receipt, update)


class MetadataWorker:
    def __init__(self, transport):
        self.transport = transport
        self._jobs = deque()
        self._condition = Condition()
        self._thread = None
        self._closed = False
        self._active_until = 0

    @staticmethod
    def prepare(call, row, models):
        budget = call.budget
        if not budget.requests or len(budget.requests) > MAX_ATTEMPTS:
            return None
        identifiers = set()
        requests = []
        for index, data, ref in budget.requests:
            identifier = data.get("response_headers", {}).get("x-generation-id")
            if generation_route(data["route"]) and valid_generation_id(identifier):
                identifiers.add(_digest(identifier))
            else:
                identifier = None
            summary = {key: data[key] for key in ("route", "attempt_id", "estimated_cost_usd", "status",
                       "dispatched_at_utc", "http_status") if key in data}
            summary["response_headers"] = {"x-generation-id": identifier} if identifier else {}
            requests.append((index, summary, ref))
        if not identifiers:
            return None
        receipt = uuid4().hex
        row.update(dictation_receipt=receipt, dictation_generations=sorted(identifiers))
        snapshot = CloudBudget(requests=requests, reported_costs=budget.reported_costs.copy(),
                               upload_count=budget.upload_count, upload_estimate=budget.upload_estimate,
                               dispatch_costs=budget.dispatch_costs.copy())
        return MetadataJob(receipt, usage._directory(), row.get("route"), frozenset(models), snapshot,
                           call.lookup_seconds, monotonic() + MAX_AGE_SECONDS)

    @property
    def pending(self):
        with self._condition:
            return self._active_until > monotonic() or any(job.expires > monotonic() for job in self._jobs)

    def submit(self, job):
        with self._condition:
            if self._closed or len(self._jobs) >= MAX_QUEUED or not hasattr(self.transport, "generation"):
                return
            if self._thread is None:
                thread = Thread(target=self._run, name="dictation-metadata", daemon=True)
                try:
                    thread.start()
                except (OSError, RuntimeError):
                    return
                self._thread = thread
            self._jobs.append(job)
            self._condition.notify()

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._jobs)
                if not self._jobs:
                    return
                job = self._jobs.popleft()
                self._active_until = job.expires
            try:
                if job.expires > monotonic():
                    job.complete(self.transport)
            except Exception:
                # The durable receipt and exposure reservation already cover this call.
                pass
            finally:
                del job
                with self._condition:
                    self._active_until = 0
                    self._condition.notify_all()

    def finish_pending(self):
        with self._condition:
            self._condition.wait_for(lambda: not self._jobs and not self._active_until,
                                     timeout=MAX_AGE_SECONDS + STOP_SECONDS)

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify()
            thread = self._thread
        if thread is not None:
            thread.join(STOP_SECONDS)
        with self._condition:
            self._jobs.clear()
