
"""
Integration benchmark for DocumentRetriever.

Compares standard similarity retrieval against MMR retrieval
through the application's actual DocumentRetriever interface.

Read-only: does not modify configuration or the vector database.
"""

import time

from src.retriever import DocumentRetriever


QUESTIONS = [
    "Explain the main steps involved in FFT-based filtering of an audio signal.",
    "What is the difference between low-pass and high-pass filters?",
    "How is the inverse FFT used to reconstruct a filtered signal?",
    "Explain how band-pass and stop-band filters work.",
    "How can the quality of audio filtering be evaluated?",
]


def benchmark_strategy(retriever, question, strategy):
    retriever.search_type = strategy

    start = time.perf_counter()
    documents = retriever.retrieve(question)
    elapsed = time.perf_counter() - start

    pages = [
        document.metadata.get("page", "Unknown")
        for document in documents
    ]

    print(f"\nStrategy: {strategy.upper()}")
    print(f"Execution time: {elapsed:.3f} seconds")
    print(f"Retrieved chunks: {len(documents)}")
    print(f"Pages: {pages}")

    for index, document in enumerate(documents, start=1):
        content = document.page_content.strip()

        print(
            f"\nChunk {index} | "
            f"Page {document.metadata.get('page', 'Unknown')} | "
            f"Characters: {len(content)}"
        )
        print(content[:350].replace("\n", " "))

    return {
        "strategy": strategy,
        "elapsed": elapsed,
        "documents": documents,
        "pages": pages,
    }


def main():
    retriever = DocumentRetriever()

    collection_count = retriever.database.get_collection_count()

    if collection_count == 0:
        raise RuntimeError("The vector database is empty.")

    print("=" * 75)
    print("DOCUMENT RETRIEVER INTEGRATION BENCHMARK")
    print("=" * 75)
    print(f"Indexed chunks: {collection_count}")
    print(f"Top K: {retriever.top_k}")
    print(f"Fetch K: {retriever.fetch_k}")
    print(f"MMR lambda: {retriever.mmr_lambda}")

    summaries = []

    for index, question in enumerate(QUESTIONS, start=1):
        print("\n" + "=" * 75)
        print(f"QUESTION {index}: {question}")

        similarity = benchmark_strategy(
            retriever,
            question,
            "similarity",
        )

        mmr = benchmark_strategy(
            retriever,
            question,
            "mmr",
        )

        summaries.append({
            "question": index,
            "similarity_time": similarity["elapsed"],
            "mmr_time": mmr["elapsed"],
            "similarity_pages": similarity["pages"],
            "mmr_pages": mmr["pages"],
        })

    print("\n" + "=" * 75)
    print("FINAL BENCHMARK SUMMARY")
    print("=" * 75)

    for result in summaries:
        print(f"\nQuestion {result['question']}")
        print(
            f"Similarity: {result['similarity_time']:.3f}s | "
            f"Pages: {result['similarity_pages']}"
        )
        print(
            f"MMR:        {result['mmr_time']:.3f}s | "
            f"Pages: {result['mmr_pages']}"
        )

    similarity_average = sum(
        item["similarity_time"] for item in summaries
    ) / len(summaries)

    mmr_average = sum(
        item["mmr_time"] for item in summaries
    ) / len(summaries)

    print("\nAVERAGE EXECUTION TIME")
    print(f"Similarity: {similarity_average:.3f}s")
    print(f"MMR:        {mmr_average:.3f}s")


if __name__ == "__main__":
    main()
