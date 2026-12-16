import json
import csv
import time
from pathlib import Path

from ingestion import create_embeddings
from retrieval import create_llm, generate_answer
from langchain_community.vectorstores import FAISS


# Load evaluation dataset
with open("evaluation_data.json", "r", encoding="utf-8") as file:
    data = json.load(file)


# Use development questions first
questions = [
    item for item in data if item["split"] == "test"
]

if not questions:
    raise ValueError("No development questions found.")


# Load embedding model
embeddings = create_embeddings()

# Load Flask vector store
# index_path = Path("faiss_index/pallets/flask")
index_path = Path("faiss_index/pallets/flask/1500_300")

if not (index_path / "index.faiss").exists():
    raise FileNotFoundError(
        "Process the Flask repository in Streamlit first."
    )

vector_store = FAISS.load_local(
    str(index_path),
    embeddings,
    allow_dangerous_deserialization=True
)

# Initialize LLM
llm = create_llm()


# Initialize evaluation variables
results = []
total_hits = 0
answerable_count = 0
total_time = 0
successful = 0


# Evaluate each question
for item in questions:

    query = item["question"]

    print(f"\nEvaluating Question {item['id']}")
    print(query)

    try:
        start_time = time.perf_counter()

        # Generate answer and retrieve documents
        response, documents = generate_answer(
            query,
            vector_store,
            llm
        )

        # Combine streamed response
        answer = "".join(
            chunk.content
            for chunk in response
            if isinstance(chunk.content, str)
        )

        if not answer.strip():
            raise ValueError("Empty answer received.")

        response_time = time.perf_counter() - start_time

        total_time += response_time
        successful += 1

        # Extract retrieved sources
        retrieved_sources = [
            doc.metadata["source"].replace("\\", "/")
            for doc in documents
        ]

        expected_sources = item["expected_sources"]

        # Calculate retrieval hit
        hit = None

        if item["answerable"]:

            answerable_count += 1

            hit = int(
                any(
                    source in retrieved_sources
                    for source in expected_sources
                )
            )

            total_hits += hit

        # Save result
        results.append({
            "id": item["id"],
            "category": item["category"],
            "question": query,
            "expected_answer": item["expected_answer"],
            "generated_answer": answer,
            "expected_sources": ", ".join(expected_sources),
            "retrieved_sources": ", ".join(retrieved_sources),
            "retrieved_context": "\n\n".join(
                doc.page_content for doc in documents
            ),
            "hit": hit,
            "response_time": round(response_time, 2),
            "accuracy": "",
            "faithfulness": "",
            "hallucination": "",
            "error": ""
        })

        print("Hit:", hit)
        print("Response Time:", round(response_time, 2))

    except Exception as e:

        print("Error:", e)

        results.append({
            "id": item["id"],
            "category": item["category"],
            "question": query,
            "error": str(e)
        })

    # Reduce frequency of API requests
    time.sleep(2)


# Save results to CSV
columns = [
    "id", "category", "question",
    "expected_answer", "generated_answer",
    "expected_sources", "retrieved_sources",
    "retrieved_context", "hit", "response_time",
    "accuracy", "faithfulness", "hallucination",
    "error"
]

with open(
    "evaluation_results.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(file, fieldnames=columns)

    writer.writeheader()
    writer.writerows(results)


# Final metrics
print("\n===== EVALUATION RESULTS =====")

print("Total Questions:", len(questions))
print("Successful Responses:", successful)
print("Failed Responses:", len(questions) - successful)

if answerable_count > 0:

    hit_rate = (total_hits / answerable_count) * 100

    print("Hit Rate@4:", round(hit_rate, 2), "%")

if successful > 0:

    avg_time = total_time / successful

    print("Average Response Time:", round(avg_time, 2), "seconds")

print("Results saved to evaluation_results.csv")