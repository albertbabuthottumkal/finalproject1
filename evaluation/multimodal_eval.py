import time
import json
from pathlib import Path
from typing import List, Dict, Any
from config.settings import BASE_DIR
from fusion.query_fusion import MultimodalQueryFusion
from retrieval.hybrid_retriever import HybridRetriever
from models.schemas import EvaluationResult, ImageInterpretation, TranscriptionResult
from utils.logging import get_logger

logger = get_logger(__name__)

class MultimodalEvaluator:
    """Benchmarks performance, retrieval success, and stage latency across all 6 modality routes."""

    def __init__(self, hybrid_retriever: HybridRetriever):
        self.fusion = MultimodalQueryFusion()
        self.hybrid_retriever = hybrid_retriever

    def evaluate(self, eval_dataset_path: Path = BASE_DIR / "data" / "eval" / "retrieval_eval_dataset.json") -> List[EvaluationResult]:
        """Runs benchmark across all 6 modality routes."""
        if not eval_dataset_path.exists():
            return []

        with open(eval_dataset_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)

        routes = dataset.get("multimodal_routes", [])
        results: List[EvaluationResult] = []

        for r in routes:
            r_name = r["name"]
            text_in = r.get("text")
            transcript_in = TranscriptionResult(transcript=r.get("transcript"), status="success") if r.get("transcript") else None
            image_in = ImageInterpretation(observations=r.get("image_observations", []), status="success") if r.get("image_observations") else None

            t0 = time.time()
            unified_q = self.fusion.fuse_modalities(text=text_in, transcript=transcript_in, image_interpretation=image_in)
            fusion_time = time.time() - t0

            t1 = time.time()
            retrieved, _ = self.hybrid_retriever.search(unified_q.unified_retrieval_query, top_k_final=3)
            retrieval_time = time.time() - t1
            total_time = fusion_time + retrieval_time

            success = len(retrieved) > 0

            results.append(EvaluationResult(
                category="multimodal",
                metric_name=f"Route Success [{r_name}]",
                score=1.0 if success else 0.0,
                details={
                    "modalities_used": unified_q.modalities_used,
                    "retrieved_count": len(retrieved),
                    "fusion_latency_s": round(fusion_time, 4),
                    "retrieval_latency_s": round(retrieval_time, 4),
                    "total_latency_s": round(total_time, 4)
                }
            ))

        return results
