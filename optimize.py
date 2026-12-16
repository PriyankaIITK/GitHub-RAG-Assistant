import json
import csv
import time
import gc

from pathlib import Path

from ingestion import (
    load_documents,
    create_embeddings
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_community.vectorstores import FAISS


# =====================================
# 1. Load evaluation dataset
# =====================================

with open("evaluation_data.json", "r", encoding="utf-8") as file:
    data = json.load(file)


# Use only answerable development questions

questions = [
    item for item in data
    if item["split"] == "dev"
    and item["answerable"]
]

if not questions:
    raise ValueError("No answerable development questions found.")

print("Total evaluation questions:", len(questions))


# =====================================
# 2. Load repository documents
# =====================================

repo_path = Path("repos/pallets/flask")

# Support older repository structure
if not repo_path.exists():
    repo_path = Path("repos/flask")

if not repo_path.exists():
    raise FileNotFoundError("Flask repository not found.")

documents = load_documents(repo_path)

if not documents:
    raise ValueError("No documents found.")

print("Total documents:", len(documents))


# =====================================
# 3. Initialize embedding model
# =====================================

print("Loading embedding model...")

embeddings = create_embeddings()

# Warm up the embedding model
embeddings.embed_query("Flask application")

print("Embedding model loaded!")


# =====================================
# 4. Define experiment configurations
# =====================================

experiments = [

    {
        "name": "Baseline",
        "chunk_size": 1000,
        "overlap": 200,
        "k": 4
    },

    {
        "name": "Experiment 3",
        "chunk_size": 1000,
        "overlap": 200,
        "k": 2
    },

    {
        "name": "Experiment 4",
        "chunk_size": 1000,
        "overlap": 200,
        "k": 6
    },

    {
        "name": "Experiment 1",
        "chunk_size": 500,
        "overlap": 100,
        "k": 4
    },

    {
        "name": "Experiment 2",
        "chunk_size": 1500,
        "overlap": 300,
        "k": 4
    }
]


# =====================================
# 5. Evaluate retrieval performance
# =====================================

def evaluate_retrieval(vector_store, questions, k):

    total_hits = 0
    reciprocal_ranks = []
    retrieval_times = []

    for item in questions:

        query = item["question"]

        expected_sources = [
            source.replace("\\", "/")
            for source in item["expected_sources"]
        ]

        # Start retrieval timer
        start_time = time.perf_counter()

        retrieved_docs = vector_store.similarity_search(
            query,
            k=k
        )

        retrieval_time = time.perf_counter() - start_time

        retrieval_times.append(retrieval_time)

        # Extract source filenames
        retrieved_sources = [
            doc.metadata["source"].replace("\\", "/")
            for doc in retrieved_docs
        ]

        # Calculate reciprocal rank
        reciprocal_rank = 0

        for rank, source in enumerate(
            retrieved_sources,
            start=1
        ):

            if source in expected_sources:

                total_hits += 1

                reciprocal_rank = 1 / rank

                break

        reciprocal_ranks.append(reciprocal_rank)


    # Calculate final metrics

    hit_rate = (
        total_hits / len(questions)
    ) * 100

    mrr = (
        sum(reciprocal_ranks) / len(questions)
    )

    avg_retrieval_time = (
        sum(retrieval_times) / len(questions)
    )

    return (
        round(hit_rate, 2),
        round(mrr, 4),
        round(avg_retrieval_time, 4)
    )


# =====================================
# 6. Run all experiments
# =====================================

results = []

previous_config = None
vector_store = None

for experiment in experiments:

    name = experiment["name"]
    chunk_size = experiment["chunk_size"]
    overlap = experiment["overlap"]
    k = experiment["k"]

    print("\n" + "=" * 50)

    print("Running:", name)
    print("Chunk Size:", chunk_size)
    print("Chunk Overlap:", overlap)
    print("Top K:", k)

    current_config = (chunk_size, overlap)

    # Build new index only when chunk settings change

    if current_config != previous_config:

        if vector_store is not None:
            del vector_store
            gc.collect()

        print("Creating new vector store...")

        start_time = time.perf_counter()

        # Split documents

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            length_function=len
        )

        chunks = splitter.split_documents(documents)

        total_chunks = len(chunks)

        print("Total chunks:", total_chunks)

        # Create FAISS vector store

        vector_store = FAISS.from_documents(
            documents=chunks,
            embedding=embeddings
        )

        indexing_time = round(
            time.perf_counter() - start_time,
            2
        )

        previous_config = current_config

    else:

        print("Reusing existing vector store...")


    # Evaluate current configuration

    hit_rate, mrr, avg_time = evaluate_retrieval(
        vector_store,
        questions,
        k
    )


    # Store results

    results.append({
        "experiment": name,
        "chunk_size": chunk_size,
        "chunk_overlap": overlap,
        "top_k": k,
        "total_chunks": total_chunks,
        "hit_rate": hit_rate,
        "mrr": mrr,
        "avg_retrieval_time": avg_time,
        "indexing_time": indexing_time
    })


    # Display results

    print("Hit Rate:", hit_rate, "%")
    print("MRR:", mrr)
    print("Average Retrieval Time:", avg_time, "seconds")
    print("Indexing Time:", indexing_time, "seconds")


# =====================================
# 7. Save results to CSV
# =====================================

with open(
    "optimization_results.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


# =====================================
# 8. Find best configuration
# =====================================

best_config = max(
    results,
    key=lambda x: (
        x["mrr"],
        x["hit_rate"],
        -x["top_k"],
        -x["avg_retrieval_time"]
    )
)


print("\n" + "=" * 50)
print("BEST CONFIGURATION")
print("=" * 50)

print("Experiment:", best_config["experiment"])

print("Chunk Size:", best_config["chunk_size"])

print("Chunk Overlap:", best_config["chunk_overlap"])

print("Top K:", best_config["top_k"])

print("Hit Rate:", best_config["hit_rate"], "%")

print("MRR:", best_config["mrr"])

print(
    "Retrieval Time:",
    best_config["avg_retrieval_time"],
    "seconds"
)

print("\nResults saved to optimization_results.csv")