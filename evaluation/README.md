# RAG evaluation

The versioned cases in rag_cases.json are small, deterministic checks for retrieval and citation quality. They are intentionally provider-neutral, so they can be used with Gemini or Ollama results.

Load the dataset:

    python -m scripts.rag_evaluation

Score application results:

    python -m scripts.rag_evaluation --dataset evaluation/rag_cases.json --results evaluation/results.example.json

The results file is an array of objects with this shape:

    {
      "case_id": "eligibility-basics",
      "retrieved_sources": ["handbook.txt#1"],
      "source_documents": [
        {
          "id": "handbook.txt#1",
          "page_content": "Applicants must submit a completed form, proof of identity, and proof of address."
        }
      ],
      "answer": "Applicants must submit a completed form and proof of identity [1].",
      "latency_ms": 120
    }

The command reports retrieval recall, citation precision, groundedness, answer keyword recall, citation status, and average latency. Add new cases when a production failure or an important document workflow is discovered.
