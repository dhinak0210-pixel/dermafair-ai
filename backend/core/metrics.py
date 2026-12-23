"""Thread-safe in-memory Prometheus metrics counters."""

import threading


class MetricsStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests_total = 0
        self.inference_total = 0
        self.abstentions_total = 0
        self.inference_latency_seconds_sum = 0.0

    def inc_request(self) -> None:
        with self._lock:
            self.requests_total += 1

    def record_inference(self, abstained: bool, latency_sec: float) -> None:
        with self._lock:
            self.inference_total += 1
            if abstained:
                self.abstentions_total += 1
            self.inference_latency_seconds_sum += latency_sec

    def render_prometheus(self) -> str:
        with self._lock:
            return (
                "# HELP dermafair_up Service availability\n"
                "# TYPE dermafair_up gauge\n"
                "dermafair_up 1\n"
                "# HELP dermafair_requests_total Total HTTP requests\n"
                "# TYPE dermafair_requests_total counter\n"
                f"dermafair_requests_total {self.requests_total}\n"
                "# HELP dermafair_inference_total Total inference calls\n"
                "# TYPE dermafair_inference_total counter\n"
                f"dermafair_inference_total {self.inference_total}\n"
                "# HELP dermafair_abstentions_total Total OOD/low-confidence abstentions\n"
                "# TYPE dermafair_abstentions_total counter\n"
                f"dermafair_abstentions_total {self.abstentions_total}\n"
                "# HELP dermafair_inference_latency_seconds_sum Cumulative inference latency\n"
                "# TYPE dermafair_inference_latency_seconds_sum counter\n"
                f"dermafair_inference_latency_seconds_sum {self.inference_latency_seconds_sum:.4f}\n"
            )


metrics_store = MetricsStore()
