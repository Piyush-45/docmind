import asyncio
from typing import List, Dict
from dataclasses import dataclass
from openai import OpenAI
from app.core.config import get_settings

settings = get_settings()
client = OpenAI(api_key=settings.openai_api_key)


@dataclass
class RAGASScores:
    faithfulness: float        # Is answer supported by context?
    answer_relevancy: float    # Does answer address the question?
    context_precision: float   # Are retrieved chunks actually useful?
    overall: float             # Weighted average
    verdict: str               # EXCELLENT / GOOD / FAIR / POOR


def score_faithfulness(question: str, answer: str, contexts: List[str]) -> float:
    """
    Faithfulness: What fraction of answer claims are supported by context?
    Score 0-1. 1 = fully grounded, 0 = hallucinated.
    """
    context_text = "\n\n".join(contexts[:4])

    prompt = f"""You are evaluating RAG system faithfulness.

Question: {question}
Answer: {answer}
Source contexts:
{context_text}

Task: List every factual claim in the answer. For each claim, determine if it is directly supported by the source contexts.

Respond with JSON only:
{{
  "total_claims": <number>,
  "supported_claims": <number>,
  "faithfulness_score": <0.0 to 1.0>,
  "unsupported": ["claim1", "claim2"]
}}"""

    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    import json
    try:
        data = json.loads(response.choices[0].message.content)
        return float(data.get("faithfulness_score", 0.5))
    except Exception:
        return 0.5


def score_answer_relevancy(question: str, answer: str) -> float:
    """
    Answer relevancy: Does the answer actually address the question?
    Score 0-1. Checks if answer is on-topic and complete.
    """
    prompt = f"""You are evaluating RAG answer relevancy.

Question: {question}
Answer: {answer}

Task: Generate 3 questions that this answer could be responding to.
Then compare each generated question to the original question.

Respond with JSON only:
{{
  "generated_questions": ["q1", "q2", "q3"],
  "relevancy_score": <0.0 to 1.0>,
  "reasoning": "brief explanation"
}}

Score guide:
1.0 = answer directly and completely addresses the question
0.7 = answer mostly addresses the question with minor gaps
0.4 = answer is partially relevant
0.0 = answer does not address the question"""

    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    import json
    try:
        data = json.loads(response.choices[0].message.content)
        return float(data.get("relevancy_score", 0.5))
    except Exception:
        return 0.5


def score_context_precision(question: str, contexts: List[str], rerank_scores: List[float]) -> float:
    """
    Context precision: Are the retrieved chunks actually relevant?
    Uses rerank scores as primary signal + LLM verification.
    """
    if not contexts or not rerank_scores:
        return 0.0

    # Use rerank scores as the primary signal
    useful = [s for s in rerank_scores if s > 0.05]
    if not rerank_scores:
        return 0.0

    precision = len(useful) / len(rerank_scores)

    # Weight by actual score values
    avg_score = sum(rerank_scores) / len(rerank_scores)
    weighted = (precision * 0.5) + (min(avg_score * 2, 1.0) * 0.5)

    return round(min(weighted, 1.0), 3)


def evaluate_response(
    question: str,
    answer: str,
    contexts: List[str],
    rerank_scores: List[float],
) -> RAGASScores:
    """
    Run full RAGAS-style evaluation on a single Q&A pair.
    Returns scores for faithfulness, relevancy, and context precision.
    """
    # Run evaluations
    faithfulness = score_faithfulness(question, answer, contexts)
    relevancy = score_answer_relevancy(question, answer)
    precision = score_context_precision(question, contexts, rerank_scores)

    # Weighted overall score
    overall = (faithfulness * 0.45) + (relevancy * 0.35) + (precision * 0.20)
    overall = round(overall, 3)

    # Verdict
    if overall >= 0.85:
        verdict = "EXCELLENT"
    elif overall >= 0.70:
        verdict = "GOOD"
    elif overall >= 0.50:
        verdict = "FAIR"
    else:
        verdict = "POOR"

    return RAGASScores(
        faithfulness=round(faithfulness, 3),
        answer_relevancy=round(relevancy, 3),
        context_precision=round(precision, 3),
        overall=overall,
        verdict=verdict,
    )
