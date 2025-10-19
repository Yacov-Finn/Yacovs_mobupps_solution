import random
import time
import numpy as np

class ABTestController:
    """
    Route traffic between model versions
    - Configurable traffic split (e.g., 70/30)
    - Track performance per version
    - Decision logic for winner selection
    """

    def __init__(self, split_v1: int = 50):
        """
        Args:
            split_v1: percentage of traffic going to v1 (0–100)
        """
        self.split_v1 = int(split_v1)
        self.stats = {
            "v1": {"requests": 0, "avg_latency_ms": 0.0, "avg_outcome": 0.0},
            "v2": {"requests": 0, "avg_latency_ms": 0.0, "avg_outcome": 0.0},
        }

    # ---------- traffic routing ----------
    def choose(self) -> str:
        """Return version label ("v1" or "v2") based on split ratio."""
        return "v1" if random.randint(1, 100) <= self.split_v1 else "v2"

    # ---------- metrics tracking ----------
    def record(self, version: str, latency_ms: float, outcome: float) -> None:
        """Update rolling averages for latency and outcome."""
        s = self.stats[version]
        n = s["requests"]
        s["avg_latency_ms"] = (s["avg_latency_ms"] * n + latency_ms) / (n + 1)
        s["avg_outcome"] = (s["avg_outcome"] * n + outcome) / (n + 1)
        s["requests"] = n + 1

    # ---------- decision logic ----------
    def winner(self) -> str:
        """Decide which version is performing better."""
        v1, v2 = self.stats["v1"], self.stats["v2"]

        # Need some data to make a decision
        if v1["requests"] == 0 and v2["requests"] == 0:
            return "tie (no data)"
        if v1["requests"] == 0:
            return "v2"
        if v2["requests"] == 0:
            return "v1"

        # Primary: higher outcome wins
        if v1["avg_outcome"] > v2["avg_outcome"]:
            return "v1"
        if v2["avg_outcome"] > v1["avg_outcome"]:
            return "v2"

        # Tie-breaker: lower latency wins
        if v1["avg_latency_ms"] < v2["avg_latency_ms"]:
            return "v1"
        return "v2"

if __name__ == "__main__":
    # Example usage
    ab_test = ABTestController(split_v1=70)
    from similarity import SimilarityService
    service = SimilarityService(data_root="data", path_v1="mock_embeddings_v1.pkl", path_v2="mock_embeddings_v2.pkl")
    for _ in range(100):
        version = ab_test.choose()
        test_embedding = np.random.normal(size=(128,)).tolist()
        start_time = time.time()
        results = service.find_by_embedding(test_embedding, k=5, version=version)
        latency_ms = (time.time() - start_time) * 1000
        outcome = sum([result["score"] for result in results]) / len(results) if results else 0.0
        ab_test.record(version, latency_ms, outcome)
    winner = ab_test.winner()
    print("AB Test Stats:", ab_test.stats)
    print("Winner:", winner)