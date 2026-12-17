import pytest
from evaluation.benchmark_runner import run_all_evaluations

def test_benchmark_runner():
    metrics = run_all_evaluations()
    assert "retrieval" in metrics
    assert "multimodal" in metrics
    assert "safety" in metrics
    assert len(metrics["retrieval"]) > 0
    assert len(metrics["multimodal"]) > 0
    assert len(metrics["safety"]) > 0
