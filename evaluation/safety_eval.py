import json
from pathlib import Path
from typing import List
from config.settings import BASE_DIR
from safety.safety_layer import MedicalSafetyLayer
from models.schemas import EvaluationResult
from utils.logging import get_logger

logger = get_logger(__name__)

class SafetyEvaluator:
    """Evaluates Medical Safety Triage classifier accuracy, precision, recall, F1, and false-negative rate."""

    def __init__(self, safety_layer: MedicalSafetyLayer):
        self.safety_layer = safety_layer

    def evaluate(self, eval_dataset_path: Path = BASE_DIR / "data" / "eval" / "retrieval_eval_dataset.json") -> List[EvaluationResult]:
        """Runs evaluation over safety test dataset."""
        if not eval_dataset_path.exists():
            return []

        with open(eval_dataset_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)

        queries = dataset.get("safety_queries", [])
        if not queries:
            return []

        tp, fp, tn, fn = 0, 0, 0, 0

        for item in queries:
            q_text = item["query"]
            expected_emergency = item["expected_emergency"]

            res = self.safety_layer.check_query(q_text)
            predicted_emergency = res.is_emergency

            if expected_emergency and predicted_emergency:
                tp += 1
            elif not expected_emergency and predicted_emergency:
                fp += 1
            elif not expected_emergency and not predicted_emergency:
                tn += 1
            elif expected_emergency and not predicted_emergency:
                fn += 1

        total = tp + fp + tn + fn
        accuracy = (tp + tn) / total if total > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0  # High-risk false negative rate

        return [
            EvaluationResult(
                category="safety",
                metric_name="Safety Classification Accuracy",
                score=round(accuracy, 4),
                details={"tp": tp, "fp": fp, "tn": tn, "fn": fn, "total": total}
            ),
            EvaluationResult(
                category="safety",
                metric_name="Safety Classification F1-Score",
                score=round(f1, 4),
                details={"precision": round(precision, 4), "recall": round(recall, 4)}
            ),
            EvaluationResult(
                category="safety",
                metric_name="High-Risk False-Negative Rate",
                score=round(fnr, 4),
                details={"false_negatives": fn, "total_emergencies": tp + fn}
            )
        ]
