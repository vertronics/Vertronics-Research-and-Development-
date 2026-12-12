from src.vector_database import VectorDatabase


def main():
    database = VectorDatabase()

    questions = [
        "Explain the steps involved in FFT-based filtering of a signal.",
        "What is the capital city of Zambia?",
    ]

    print("\nCHROMADB RELEVANCE DIAGNOSTIC")
    print("=" * 70)

    for question in questions:
        print(f"\nQUESTION: {question}")
        print("-" * 70)

        results = database.vector_store.similarity_search_with_score(
            question,
            k=5,
        )

        for rank, (document, distance) in enumerate(results, start=1):
            source = document.metadata.get("source", "Unknown")
            page = document.metadata.get("page", "Unknown")

            preview = " ".join(document.page_content.split())[:250]

            print(f"\nRank: {rank}")
            print(f"Distance: {distance:.6f}")
            print(f"Source: {source}")
            print(f"Page: {page}")
            print(f"Preview: {preview}")

    print("\nDiagnostic completed.")


if __name__ == "__main__":
    main()