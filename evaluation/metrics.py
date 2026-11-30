from ragas.metrics.collections import (
    ContextPrecision,
    ContextRecall,
    Faithfulness,
    AnswerRelevancy,
    AnswerCorrectness,
)

from config.schemas import ScoringConfig


def build_metrics(config: ScoringConfig, judge, embeddings):

    registry = {
        "context_precision": lambda: ContextPrecision(
            llm=judge,
        ),
        "context_recall": lambda: ContextRecall(
            llm=judge,
        ),
        "faithfulness": lambda: Faithfulness(
            llm=judge,
        ),
        "answer_relevancy": lambda: AnswerRelevancy(
            llm=judge,
            embeddings=embeddings,
        ),
        "answer_correctness": lambda: AnswerCorrectness(
            llm=judge,
            embeddings=embeddings,
        ),
    }

    return {
        name: registry[name]()
        for name in config.metrics
    }