class Metrics:
    def __init__(self):
        self.total_requests = 0
        self.success_requests = 0
        self.failed_requests = 0
        self.total_latency_ms = 0.0
        self.max_latency_ms = 0.0

    def record(self, success, latency_ms):
        self.total_requests += 1
        if success:
            self.success_requests += 1
        else:
            self.failed_requests += 1
        self.total_latency_ms += latency_ms
        self.max_latency_ms = max(self.max_latency_ms, latency_ms)

    def snapshot(self):
        avg = 0.0
        if self.total_requests:
            avg = self.total_latency_ms / self.total_requests
        return {
            "total_requests": self.total_requests,
            "success_requests": self.success_requests,
            "failed_requests": self.failed_requests,
            "avg_latency_ms": round(avg, 4),
            "max_latency_ms": round(self.max_latency_ms, 4),
        }

