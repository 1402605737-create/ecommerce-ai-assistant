from typing import Sequence
from langchain_classic.retrievers.document_compressors.base import BaseDocumentCompressor
from langchain_core.documents import Document
from langchain_core.callbacks import Callbacks


class BusinessMetricsCompressor(BaseDocumentCompressor):
    """Re-rank documents based on business metrics (sales volume, profit margin, user rating)."""

    def __init__(
        self,
        sales_weight: float = 0.25,
        profit_weight: float = 0.25,
        rating_weight: float = 0.20,
        conversion_weight: float = 0.15,
        score_weight: float = 0.15,
        top_k: int = 4,
    ):
        self.sales_weight = sales_weight
        self.profit_weight = profit_weight
        self.rating_weight = rating_weight
        self.conversion_weight = conversion_weight
        self.score_weight = score_weight
        self.top_k = top_k

    def _compute_business_score(self, doc: Document) -> float:
        meta = doc.metadata
        monthly_sales = meta.get("monthly_sales", 0) or 0
        profit_margin = meta.get("profit_margin", 0) or 0
        user_rating = meta.get("user_rating", 4.0) or 4.0
        conversion_rate = meta.get("conversion_rate", 0) or 0
        weight_score = meta.get("weight_score", 7.0) or 7.0

        max_sales = 50000
        score = 0.0
        score += self.sales_weight * min(monthly_sales / max_sales, 1.0)
        score += self.profit_weight * profit_margin
        score += self.rating_weight * (user_rating / 5.0)
        score += self.conversion_weight * (conversion_rate / 0.2)
        score += self.score_weight * (weight_score / 10.0)
        return score

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks = None,
    ) -> Sequence[Document]:
        if not documents:
            return list(documents)

        scored = []
        for doc in documents:
            business_score = self._compute_business_score(doc)
            scored.append((doc, business_score))

        scored.sort(key=lambda x: x[1], reverse=True)

        return [doc for doc, _ in scored[:self.top_k]]

    class Config:
        arbitrary_types_allowed = True
