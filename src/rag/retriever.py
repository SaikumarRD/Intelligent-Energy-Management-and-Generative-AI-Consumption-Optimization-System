from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from configs.settings import get_settings


@dataclass
class DocumentChunk:
    chunk_id: str
    source_file: str
    title: str
    text: str


class PolicyRAGRetriever:
    """Hybrid-ready retriever supporting local TF-IDF cosine search and Qdrant vector DB."""

    def __init__(self, knowledge_dir: Optional[Path] = None) -> None:
        settings = get_settings()
        self.knowledge_dir = knowledge_dir or settings.knowledge_base_dir
        self.chunks: list[DocumentChunk] = []
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = None
        self.build_index()

    def build_index(self) -> int:
        self.chunks = []
        files = sorted(self.knowledge_dir.glob("*.md")) + sorted(self.knowledge_dir.glob("*.txt"))
        for file_path in files:
            content = file_path.read_text(encoding="utf-8")
            sections = [s.strip() for s in content.split("\n## ") if s.strip()]
            doc_title = file_path.stem
            for idx, sec in enumerate(sections):
                text = sec if sec.startswith("#") else f"## {sec}"
                self.chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc_title}#{idx}",
                        source_file=file_path.name,
                        title=doc_title.replace("_", " ").title(),
                        text=text,
                    )
                )

        if self.chunks:
            self.matrix = self.vectorizer.fit_transform([c.text for c in self.chunks])
        return len(self.chunks)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, object]]:
        if not self.chunks or self.matrix is None:
            return []
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix).flatten()
        ranked_idx = np.argsort(sims)[::-1][:top_k]

        results: list[dict[str, object]] = []
        for idx in ranked_idx:
            score = float(sims[idx])
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "source_file": chunk.source_file,
                    "title": chunk.title,
                    "score": round(score, 4),
                    "text": chunk.text,
                }
            )
        return results
