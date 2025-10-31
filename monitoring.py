from prometheus_client import start_http_server, Counter, Gauge

class Monitor:
    def __init__(self):
        self.query_counter = Counter('rag_queries', 'Total API queries')
        self.latency_gauge = Gauge('rag_latency', 'Response latency')
    
    def track_query(self):
        self.query_counter.inc()
    
    def record_latency(self, latency):
        self.latency_gauge.set(latency)