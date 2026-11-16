"""Local transaction streaming simulator with deterministic replay and rate control."""

import time
import threading
import logging
from datetime import datetime
from typing import Dict, Any, List, Optional, Callable
import pandas as pd

from fraudgraph.config import settings

logger = logging.getLogger(__name__)


class StreamingSimulator:
    """Simulates real-time chronological transaction ingestion and scoring.

    Supports configurable events/second, pausing, resuming, resetting, and deterministic replay.
    """

    def __init__(
        self,
        event_stream: Optional[pd.DataFrame] = None,
        scoring_callback: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        rate_hz: float = 2.0
    ):
        self.raw_stream = event_stream
        self.scoring_callback = scoring_callback
        self.rate_hz = rate_hz
        self.delay = 1.0 / max(0.1, rate_hz)

        self.current_index = 0
        self.is_running = False
        self.thread: Optional[threading.Thread] = None
        self.total_alerts = 0
        self.last_event_time: Optional[datetime] = None
        self.recent_events_buffer: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    def set_events(self, df: pd.DataFrame):
        with self._lock:
            self.raw_stream = df.sort_values(by="timestamp").reset_index(drop=True)
            self.current_index = 0
            self.total_alerts = 0

    def start(self, rate_hz: Optional[float] = None):
        """Start or resume background replay thread."""
        with self._lock:
            if rate_hz is not None:
                self.rate_hz = rate_hz
                self.delay = 1.0 / max(0.1, rate_hz)

            if self.is_running:
                return

            self.is_running = True
            self.thread = threading.Thread(target=self._run_loop, daemon=True)
            self.thread.start()
            logger.info("Streaming simulator started at %.1f events/second", self.rate_hz)

    def pause(self):
        """Pause the streaming simulator."""
        with self._lock:
            self.is_running = False
            logger.info("Streaming simulator paused at index %d", self.current_index)

    def reset(self):
        """Reset replay state to the beginning."""
        with self._lock:
            self.is_running = False
            self.current_index = 0
            self.total_alerts = 0
            self.recent_events_buffer.clear()
            logger.info("Streaming simulator reset to beginning")

    def _run_loop(self):
        while self.is_running:
            event_to_process = None
            with self._lock:
                if self.raw_stream is None or self.current_index >= len(self.raw_stream):
                    self.is_running = False
                    logger.info("Stream replay reached end of dataset.")
                    break

                row = self.raw_stream.iloc[self.current_index]
                event_to_process = row.to_dict()
                self.current_index += 1

            if event_to_process and self.scoring_callback:
                try:
                    result = self.scoring_callback(event_to_process)
                    with self._lock:
                        self.last_event_time = pd.to_datetime(event_to_process["timestamp"]).to_pydatetime()
                        if result.get("is_flagged"):
                            self.total_alerts += 1
                        self.recent_events_buffer.append({
                            "tx": event_to_process,
                            "result": result
                        })
                        if len(self.recent_events_buffer) > 100:
                            self.recent_events_buffer.pop(0)
                except Exception as e:
                    logger.error("Error scoring streamed transaction: %s", e)

            time.sleep(self.delay)

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            total = len(self.raw_stream) if self.raw_stream is not None else 0
            return {
                "is_running": self.is_running,
                "current_index": self.current_index,
                "total_events": total,
                "playback_speed": self.rate_hz,
                "total_alerts_emitted": self.total_alerts,
                "last_event_time": self.last_event_time
            }


# Singleton instance for API and demo
stream_simulator = StreamingSimulator()
