from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Sequence

from app.core.logging import get_logger
from app.core import metrics as metrics_core


@dataclass(slots=True, frozen=True)
class PredictLogRecord:
    """Immutable payload captured for each /api/predict invocation."""

    timestamp: datetime
    request_id: str
    client_ip: Optional[str]
    forwarded_for: Optional[str]
    input_sha256: str
    input_preview: Optional[str]
    model_id: Optional[str]
    backend: Optional[str]
    latency_ms: float
    status_code: int
    error_code: Optional[str]
    response_size: int


class PredictLogService:
    """
    Background writer that persists predict log records to newline-delimited JSON files.

    The service exposes an async queue with bounded capacity. Enqueueing is non-blocking;
    when the queue is full records are dropped and a metric is incremented. Records are
    flushed in batches to disk on a configurable interval with daily/size-based rotation.
    """

    DEFAULT_QUEUE_MAXSIZE = 1000
    DEFAULT_MAX_FILE_MB = 50
    DEFAULT_FLUSH_INTERVAL_S = 1.0
    DEFAULT_BATCH_SIZE = 128

    def __init__(
        self,
        directory: Path | str,
        *,
        queue_maxsize: int = DEFAULT_QUEUE_MAXSIZE,
        max_file_mb: int = DEFAULT_MAX_FILE_MB,
        flush_interval_s: float = DEFAULT_FLUSH_INTERVAL_S,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        self._logger = get_logger(__name__)
        self._directory = Path(directory).expanduser()
        self._disabled = False
        try:
            self._directory.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            self._log_disable("create_failed", exc)
        else:
            if not self._directory.is_dir():
                self._log_disable("not_directory")
            elif not os.access(self._directory, os.W_OK | os.X_OK):
                self._log_disable("not_writable")
            else:
                self._directory = self._directory.resolve()
        if self._disabled:
            return

        self._queue_maxsize = max(1, int(queue_maxsize))
        self._max_file_bytes = max(1, int(max_file_mb)) * 1024 * 1024
        self._flush_interval_s = max(0.1, float(flush_interval_s))
        self._batch_size = max(1, int(batch_size))

        self._queue: asyncio.Queue[PredictLogRecord] | None = None
        self._worker: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None

    @property
    def enabled(self) -> bool:
        return not self._disabled

    async def start(self) -> bool:
        if self._disabled:
            return False
        if self._worker is not None and not self._worker.done():
            return True
        if self._queue is None:
            self._queue = asyncio.Queue(maxsize=self._queue_maxsize)
        if self._stop_event is None:
            self._stop_event = asyncio.Event()
        else:
            self._stop_event.clear()
        self._worker = asyncio.create_task(self._writer_loop())
        self._update_queue_depth()
        return True

    async def shutdown(self, timeout_s: float = 5.0) -> None:
        if self._worker is None:
            return
        if self._stop_event is not None:
            self._stop_event.set()
        try:
            await asyncio.wait_for(self._worker, timeout=timeout_s)
        except asyncio.TimeoutError:
            self._worker.cancel()
            try:
                await self._worker
            except Exception:
                pass
        finally:
            self._worker = None
            if self._stop_event is not None:
                self._stop_event = None

    async def enqueue(self, record: PredictLogRecord) -> bool:
        if self._disabled or record is None:
            return False
        if self._queue is None:
            try:
                metrics_core.inc_predict_log_dropped()
            except Exception:
                pass
            return False
        try:
            self._queue.put_nowait(record)
            self._update_queue_depth()
            return True
        except asyncio.QueueFull:
            try:
                metrics_core.inc_predict_log_dropped()
            except Exception:
                pass
            return False

    def _log_disable(self, reason: str, error: Exception | None = None) -> None:
        self._disabled = True
        extra = {
            "event": "predict_log_service_disabled",
            "reason": reason,
            "path": str(self._directory),
        }
        if error is not None:
            extra["error"] = repr(error)
        try:
            self._logger.warning("predict_log_service_disabled", extra=extra)
        except Exception:
            pass

    async def _writer_loop(self) -> None:
        queue = self._queue
        stop_event = self._stop_event
        if queue is None or stop_event is None:
            return
        buffer: list[PredictLogRecord] = []
        try:
            while True:
                if stop_event.is_set() and queue.empty():
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=self._flush_interval_s)
                except asyncio.TimeoutError:
                    if buffer:
                        await self._flush(buffer)
                        buffer.clear()
                    continue

                buffer.append(item)
                queue.task_done()
                self._update_queue_depth()

                if len(buffer) >= self._batch_size:
                    await self._flush(buffer)
                    buffer.clear()
        except asyncio.CancelledError:
            # Attempt to flush buffered records before exiting
            if buffer:
                try:
                    await self._flush(buffer)
                except Exception:
                    pass
            raise
        finally:
            if buffer:
                try:
                    await self._flush(buffer)
                except Exception:
                    pass
            self._update_queue_depth()

    async def _flush(self, records: Sequence[PredictLogRecord]) -> None:
        if not records:
            return
        # Copy to avoid mutation while flushing
        payload = tuple(records)
        try:
            written = await asyncio.to_thread(self._write_batch_sync, payload)
        except Exception as exc:
            self._logger.exception(
                "predict_log_write_failed",
                extra={
                    "event": "predict_log_write_failed",
                    "records": len(payload),
                    "error": repr(exc),
                },
            )
            try:
                metrics_core.inc_predict_log_failed(len(payload))
            except Exception:
                pass
        else:
            if written > 0:
                try:
                    metrics_core.inc_predict_log_written(written)
                except Exception:
                    pass

    def _write_batch_sync(self, records: Sequence[PredictLogRecord]) -> int:
        grouped: Dict[Path, list[str]] = {}
        for record in records:
            target = self._resolve_target_file(record.timestamp)
            grouped.setdefault(target, []).append(self._record_to_json(record))

        written = 0
        for path, lines in grouped.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                for line in lines:
                    fh.write(line)
                    fh.write("\n")
                    written += 1
        return written

    def _resolve_target_file(self, ts: datetime) -> Path:
        date_part = ts.strftime("%Y%m%d")
        base_name = f"predict-log-{date_part}"
        primary = self._directory / f"{base_name}.jsonl"
        if not primary.exists() or primary.stat().st_size < self._max_file_bytes:
            return primary
        idx = 1
        while True:
            candidate = self._directory / f"{base_name}-{idx}.jsonl"
            if not candidate.exists() or candidate.stat().st_size < self._max_file_bytes:
                return candidate
            idx += 1

    def _record_to_json(self, record: PredictLogRecord) -> str:
        payload = {
            "timestamp": record.timestamp.isoformat(timespec="milliseconds"),
            "request_id": record.request_id,
            "client_ip": record.client_ip,
            "forwarded_for": record.forwarded_for,
            "input_sha256": record.input_sha256,
            "input_preview": record.input_preview,
            "model_id": record.model_id,
            "backend": record.backend,
            "latency_ms": round(float(record.latency_ms), 4),
            "status_code": int(record.status_code),
            "error_code": record.error_code,
            "response_size": int(record.response_size),
        }
        return json.dumps(payload, ensure_ascii=False)

    def _update_queue_depth(self) -> None:
        queue = self._queue
        if queue is None:
            return
        try:
            metrics_core.set_predict_log_queue_depth(queue.qsize())
        except Exception:
            pass


__all__ = ["PredictLogRecord", "PredictLogService"]
