
"""Real PDF-to-Ollama-to-Qdrant integration smoke test."""

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.services.pdf_extractor import extract_pdf_pages
from app.services.embedding_provider import OllamaEmbeddingProvider
from app.services.text_chunker import TextChunker
from app.services.vector_store import QdrantVectorStore
from app.services.evidence_retrieval import EvidenceRetrievalService


PDF_PATH = BACKEND_DIR / "data" / "smoke_test" / "sample-local-pdf-repaired.pdf"
QDRANT_PATH = BACKEND_DIR / "data" / "smoke_test" / "qdrant_index"
DOCUMENT_ID = "smoke-test-speech-pdf"
COLLECTION_NAME = "veridoc_smoke_test"

QUERIES = [
    "What are the three major types of speeches?",
    "What is the purpose of a persuasive speech?",
    "What are the three basic parts of a speech?",
    "What should a speech's closing include?",
]


def main():
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"Sample PDF not found: {PDF_PATH}")

    print("\n1. Extracting PDF...")
    pages = extract_pdf_pages(PDF_PATH.read_bytes())

    expected_pages = {page.page_number for page in pages if page.text.strip()}

    assert len(pages) == 6, f"Expected 6 pages, got {len(pages)}"
    assert expected_pages, "PDF contains no extractable text."

    print(f"   Extracted {len(pages)} pages.")
    print(f"   Non-empty pages: {sorted(expected_pages)}")

    print("\n2. Chunking PDF...")
    chunker = TextChunker()
    chunks = chunker.chunk_pages(DOCUMENT_ID, pages)

    assert chunks, "No chunks were generated."

    chunk_pages = {chunk.page_number for chunk in chunks}
    assert chunk_pages == expected_pages, (
        f"Page mismatch. Expected {expected_pages}, got {chunk_pages}"
    )

    print(f"   Generated {len(chunks)} chunks.")
    print(f"   Page boundaries preserved: {sorted(chunk_pages)}")

    print("\n3. Connecting to Ollama and Qdrant...")

    provider = OllamaEmbeddingProvider()
    vector_store = QdrantVectorStore(
        path=QDRANT_PATH,
        collection_name=COLLECTION_NAME,
        vector_size=settings.embedding_dimensions,
    )

    service = EvidenceRetrievalService(
        embedding_provider=provider,
        vector_store=vector_store,
        text_chunker=chunker,
    )

    try:
        print("\n4. Generating real embeddings and indexing...")
        indexed_count = service.index_pages(DOCUMENT_ID, pages)

        assert indexed_count == len(chunks)
        print(f"   Indexed {indexed_count} chunks.")

        print("\n5. Evaluating semantic retrieval...")

        for query in QUERIES:
            print(f"\n   QUERY: {query}")

            results = service.retrieve(
                query=query,
                top_k=5,
                document_id=DOCUMENT_ID,
            )

            assert results, f"No results returned for query: {query}"

            for rank, result in enumerate(results, start=1):
                print(
                    f"\n   #{rank} | Page {result.page_number} | "
                    f"Chunk {result.chunk_index} | "
                    f"Score {result.score:.4f}"
                )
                print(f"   {result.text}")
    finally:
        service.close()

    print("\n6. Testing persistent storage after reopening Qdrant...")

    reopened_store = QdrantVectorStore(
        path=QDRANT_PATH,
        collection_name=COLLECTION_NAME,
        vector_size=settings.embedding_dimensions,
    )

    reopened_service = EvidenceRetrievalService(
        embedding_provider=provider,
        vector_store=reopened_store,
        text_chunker=chunker,
    )

    try:
        persisted_results = reopened_service.retrieve(
            query=QUERIES[0],
            top_k=5,
            document_id=DOCUMENT_ID,
        )

        assert persisted_results, "No passages recovered after reopening."

        print(
            f"   Recovered {len(persisted_results)} passages "
            "after reopening Qdrant."
        )
        print("   Persistent storage verified.")

    finally:
        reopened_service.close()

    print("\nSUCCESS: All integration smoke tests passed.")


if __name__ == "__main__":
    main()
