from ragas import evaluate
from datasets import Dataset
from typing import List, Dict

class RagasEvaluator:
    """Implements RAGAS metrics for system evaluation"""
    
    @staticmethod
    def evaluate_qa(questions: List[str], answers: List[str], contexts: List[List[str]]):
        dataset = Dataset.from_dict({
            "question": questions,
            "answer": answers,
            "contexts": contexts
        })
        
        return evaluate(
            dataset,
            metrics=["faithfulness", "answer_relevance", "context_recall"]
        )