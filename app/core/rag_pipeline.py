"""
RAG Pipeline orchestrator.

Ties together retrieval → reranking → generation into a single
high-level interface used by the API routes.
"""

import logging
import time

from app.core.embedder import Embedder
from app.core.generator import Generator
from app.core.reranker import Reranker
from app.core.vector_store import VectorStore
from app.models.schemas import QueryResponse, SourceReference

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Orchestrates the full RAG pipeline:
    1. Embed the query
    2. Retrieve top-K candidates from vector store
    3. Rerank to top-N
    4. Generate a diagnostic answer using VLM
    """

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        reranker: Reranker,
        generator: Generator,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.reranker = reranker
        self.generator = generator

    async def process_query(
        self,
        query: str,
        manual_filter: str | None = None,
        top_k: int = 5,
    ) -> QueryResponse:
        """
        Process a user query through the full RAG pipeline.

        Args:
            query: Problem description or question from the user.
            manual_filter: Optional manual_id to restrict search scope.
            top_k: Number of top results after reranking.

        Returns:
            QueryResponse with structured diagnosis.
        """
        start_time = time.time()

        logger.info(f"Processing query: {query[:100]}...")

        # ── Step 1: Embed the query ────────────────────────────────────
        logger.debug("Step 1: Embedding query")
        query_embedding = self.embedder.embed_query(query)

        # ── Step 2: Retrieve candidates from vector store ──────────────
        logger.debug("Step 2: Retrieving candidates")
        from app.config import settings

        candidates = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=settings.top_k_retrieval,
            manual_filter=manual_filter,
        )

        if not candidates:
            elapsed = time.time() - start_time
            logger.warning("No candidates found for query")
            return QueryResponse(
                query=query,
                answer=(
                    "I couldn't find any relevant information in the "
                    "indexed manuals for your query. Please ensure that "
                    "the relevant manual has been ingested, or try "
                    "rephrasing your question."
                ),
                possible_issues=[],
                recommended_solutions=[],
                safety_warnings=[],
                sources=[],
                processing_time_seconds=round(elapsed, 2),
            )

        logger.debug(f"Retrieved {len(candidates)} candidates")

        # ── Step 3: Rerank to top-N ────────────────────────────────────
        logger.debug("Step 3: Reranking candidates")
        reranked = self.reranker.rerank(
            query=query,
            chunks=candidates,
            top_n=top_k,
        )
        logger.debug(f"Reranked to {len(reranked)} chunks")

        # ── Step 4: Generate answer with VLM ───────────────────────────
        logger.debug("Step 4: Generating answer")
        generated = await self.generator.generate(
            query=query,
            chunks=reranked,
        )

        # ── Step 5: Build response ─────────────────────────────────────
        sources = [
            SourceReference(
                source_file=rc.chunk.source_file,
                page_number=rc.chunk.page_number,
                section=rc.chunk.section_header,
                content_type=rc.chunk.content_type,
                relevance_score=round(rc.rerank_score or 0.0, 4),
                snippet=rc.chunk.content[:200],
                page_image_path=rc.chunk.page_image_path,
            )
            for rc in reranked
        ]

        elapsed = time.time() - start_time

        response = QueryResponse(
            query=query,
            answer=generated["answer"],
            possible_issues=generated["possible_issues"],
            recommended_solutions=generated["recommended_solutions"],
            safety_warnings=generated["safety_warnings"],
            sources=sources,
            processing_time_seconds=round(elapsed, 2),
        )

        logger.info(
            f"Query processed in {elapsed:.2f}s: "
            f"{len(sources)} sources, "
            f"{len(generated['possible_issues'])} issues identified"
        )

        return response

    async def process_query_stream(
        self,
        query: str,
        manual_filter: str | None = None,
        top_k: int = 5,
    ):
        """
        Process a query with streaming response generation.

        Yields text tokens as the VLM generates them.
        For future UI integration.

        Args:
            query: Problem description or question.
            manual_filter: Optional manual_id filter.
            top_k: Number of top results after reranking.

        Yields:
            String tokens from the VLM.
        """
        # Steps 1-3 are the same (non-streaming)
        query_embedding = self.embedder.embed_query(query)

        from app.config import settings

        candidates = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=settings.top_k_retrieval,
            manual_filter=manual_filter,
        )

        if not candidates:
            yield "No relevant information found in the indexed manuals."
            return

        reranked = self.reranker.rerank(
            query=query,
            chunks=candidates,
            top_n=top_k,
        )

        # Step 4: Stream the generation
        async for token in self.generator.generate_stream(
            query=query,
            chunks=reranked,
        ):
            yield token
