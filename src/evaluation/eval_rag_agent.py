from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from configs.settings import BASE_DIR, get_settings
from src.rag.retriever import PolicyRAGRetriever


def evaluate_rag_suite(
    golden_path: Optional[Path] = None, top_k: int = 2
) -> dict[str, object]:
    settings = get_settings()
    qa_file = golden_path or (BASE_DIR / "src" / "evaluation" / "golden_qa.json")
    cases = json.loads(qa_file.read_text(encoding="utf-8"))
    retriever = PolicyRAGRetriever()

    recall_hits = 0
    keyword_scores: list[float] = []
    details: list[dict[str, object]] = []

    for case in cases:
        results = retriever.retrieve(case["query"], top_k=top_k)
        sources = [r["source_file"] for r in results]
        hit = case["expected_source"] in sources
        if hit:
            recall_hits += 1

        combined_text = " ".join(str(r["text"]).lower() for r in results)
        kws = case["expected_keywords"]
        matched = sum(1 for kw in kws if kw.lower() in combined_text)
        kw_cov = matched / max(len(kws), 1)
        keyword_scores.append(kw_cov)

        details.append(
            {
                "id": case["id"],
                "expected_source": case["expected_source"],
                "retrieved_sources": sources,
                "source_recall_hit": hit,
                "keyword_coverage": round(kw_cov, 3),
            }
        )

    report = {
        "total_cases": len(cases),
        "top_k": top_k,
        "avg_context_recall": round(recall_hits / max(len(cases), 1), 3),
        "avg_keyword_coverage": round(sum(keyword_scores) / max(len(keyword_scores), 1), 3),
        "details": details,
    }
    out_file = settings.artifacts_dir / "rag_eval_report.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate_rag_suite(), indent=2))
