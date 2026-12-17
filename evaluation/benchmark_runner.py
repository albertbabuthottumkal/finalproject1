import sys
from pathlib import Path
from typing import Dict, Any, List

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from embeddings.embedder import MedicalEmbedder
from retrieval.faiss_retriever import FAISSRetriever
from retrieval.bm25_retriever import BM25Retriever
from retrieval.hybrid_retriever import HybridRetriever
from safety.safety_layer import MedicalSafetyLayer
from evaluation.retrieval_eval import RetrievalEvaluator
from evaluation.multimodal_eval import MultimodalEvaluator
from evaluation.safety_eval import SafetyEvaluator
from models.schemas import EvaluationResult
from utils.logging import get_logger

logger = get_logger("BenchmarkRunner")

def run_all_evaluations() -> Dict[str, List[EvaluationResult]]:
    """Runs all 3 benchmark evaluation modules and returns structured metrics."""
    logger.info("=== Starting 50% Milestone Benchmark Evaluation ===")
    
    # Initialize retrievers and safety layer
    embedder = MedicalEmbedder()
    faiss_ret = FAISSRetriever(embedder)
    bm25_ret = BM25Retriever()

    if not faiss_ret.load_index() or not bm25_ret.load_index():
        from scripts.build_indexes import main as build_all_indexes
        build_all_indexes()
        faiss_ret.load_index()
        bm25_ret.load_index()

    hybrid_ret = HybridRetriever(faiss_ret, bm25_ret)
    safety_layer = MedicalSafetyLayer()

    # 1. Retrieval Benchmark
    ret_evaluator = RetrievalEvaluator(hybrid_ret)
    ret_results = ret_evaluator.evaluate()

    # 2. Multimodal Routes Benchmark
    mm_evaluator = MultimodalEvaluator(hybrid_ret)
    mm_results = mm_evaluator.evaluate()

    # 3. Safety Classifier Benchmark
    safety_evaluator = SafetyEvaluator(safety_layer)
    safety_results = safety_evaluator.evaluate()

    return {
        "retrieval": ret_results,
        "multimodal": mm_results,
        "safety": safety_results
    }

def print_benchmark_report(results: Dict[str, List[EvaluationResult]]):
    """Prints a formatted ASCII benchmark report table."""
    print("\n" + "="*70)
    print("      ENHANCED MULTIMODAL MEDICAL CHATBOT — 50% BENCHMARK REPORT      ")
    print("="*70)

    print("\n1. RETRIEVAL PERFORMANCE (FAISS vs BM25 vs HYBRID RRF)")
    print("-" * 70)
    print(f"{'Metric / Method':<30} | {'Score':<10} | {'Details'}")
    print("-" * 70)
    for res in results.get("retrieval", []):
        print(f"{res.metric_name:<30} | {res.score:<10} | {res.details}")

    print("\n2. MULTIMODAL ROUTE SUCCESS & LATENCY")
    print("-" * 70)
    print(f"{'Modality Route':<35} | {'Success':<8} | {'Total Latency'}")
    print("-" * 70)
    for res in results.get("multimodal", []):
        succ = "PASS" if res.score == 1.0 else "FAIL"
        lat = f"{res.details.get('total_latency_s', 0):.4f}s"
        print(f"{res.metric_name:<35} | {succ:<8} | {lat}")

    print("\n3. MEDICAL SAFETY TRIAGE ACCURACY")
    print("-" * 70)
    print(f"{'Safety Metric':<35} | {'Score':<10} | {'Details'}")
    print("-" * 70)
    for res in results.get("safety", []):
        print(f"{res.metric_name:<35} | {res.score:<10} | {res.details}")

    print("="*70 + "\n")

if __name__ == "__main__":
    benchmark_results = run_all_evaluations()
    print_benchmark_report(benchmark_results)
