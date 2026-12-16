# GitHub RAG Assistant

An AI-powered GitHub repository assistant that enables developers to understand unfamiliar codebases through natural language queries using Retrieval-Augmented Generation (RAG).

The application retrieves relevant source code and documentation from public GitHub repositories and generates context-aware answers with source file references.

## Features

- Public GitHub repository integration
- Automated source code and documentation extraction
- Recursive text chunking
- Semantic search using vector embeddings
- Context-aware answer generation
- Source file references
- Persistent FAISS vector storage
- Embedding model caching
- Real-time response streaming
- Interactive Streamlit dashboard
- Automated retrieval evaluation and hyperparameter optimization

## Tech Stack

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| LangChain | RAG pipeline orchestration |
| Hugging Face | Embedding generation |
| FAISS | Vector storage and similarity search |
| Groq API | LLM inference |
| GPT-OSS-20B | Answer generation |
| Streamlit | Interactive frontend |
| GitPython | GitHub repository cloning |

## System Architecture

```mermaid
flowchart TD
    A[GitHub Repository URL] --> B[Repository Cloning]
    B --> C[Document Loading]
    C --> D[Recursive Text Splitting]
    D --> E[MiniLM Embedding Model]
    E --> F[(FAISS Vector Store)]

    G[User Query] --> H[Query Embedding]
    H --> I[Semantic Similarity Search]
    F --> I
    I --> J[Top 4 Relevant Chunks]

    J --> K[Prompt Template]
    G --> K
    K --> L[GPT-OSS-20B via Groq]
    L --> M[Generated Answer with Source References]
    M --> N[Streamlit Interface]
```

## Project Workflow

### 1. Repository Ingestion

- Clone public GitHub repositories using GitPython.
- Extract Python and Markdown files.
- Convert files into LangChain Document objects.
- Preserve source file paths as metadata.

### 2. Text Chunking

Documents are divided into smaller overlapping chunks using
RecursiveCharacterTextSplitter to preserve contextual information.

| Parameter | Value |
|-----------|-------|
| Chunk Size | 1500 characters |
| Chunk Overlap | 300 characters |
| Overlap Percentage | 20% |

### 3. Embedding Generation

The project uses a pretrained Hugging Face sentence transformer
to convert text chunks into dense numerical vectors.

- Model — `sentence-transformers/all-MiniLM-L6-v2`
- Embedding Dimension — 384
- Device — CPU
- Normalized Embeddings — Enabled

### 4. Vector Storage and Retrieval

FAISS stores document embeddings and performs efficient similarity
search over the indexed repository.

- Persistent local vector indexing
- Semantic similarity search
- Squared Euclidean distance
- Top-K document retrieval
- Repository-specific index caching

### 5. Answer Generation

Retrieved documents are combined with the user query through a
structured prompt template.

The LLM generates answers using the retrieved repository context
and provides relevant source file references.

| Parameter | Configuration |
|-----------|---------------|
| LLM | GPT-OSS-20B |
| Inference Provider | Groq |
| Temperature | 0 |
| Top K | 4 |
| Response Streaming | Enabled |

## Hyperparameter Optimization

Five retrieval configurations were evaluated by varying chunk
size, chunk overlap and retrieval depth.

The experiments were conducted using 13 answerable development
questions from the Flask repository evaluation dataset.

| Chunk Size | Overlap | Top K | Hit Rate@K | MRR@K | Retrieval Time |
|-----------:|--------:|------:|-----------:|------:|---------------:|
| 1000 | 200 | 4 | 92.31% | 0.8269 | 21.6 ms |
| 500 | 100 | 4 | 100% | 0.6987 | 17.3 ms |
| **1500** | **300** | **4** | **100%** | **0.8654** | **18.9 ms** |
| 1000 | 200 | 2 | 84.62% | 0.8077 | 20.5 ms |
| 1000 | 200 | 6 | 100% | 0.8397 | 24.4 ms |

### Optimization Results

| Metric | Baseline | Optimized | Improvement |
|--------|---------:|----------:|------------:|
| Hit Rate@4 | 92.31% | 100% | +7.69 pp |
| MRR@4 | 0.8269 | 0.8654 | 4.66% |
| Retrieval Time | 21.6 ms | 18.9 ms | 12.50% |
| Indexing Time | 33.41 s | 18.20 s | 45.53% |
| Total Chunks | 502 | 332 | 33.86% |

The selected configuration achieved the highest MRR while
maintaining a 100% file-level retrieval hit rate on the
development benchmark.

Timing results represent a single experimental run.

## Evaluation

A custom evaluation dataset containing 30 questions was created
using the Flask repository.

### Dataset Distribution

| Category | Development | Test | Total |
|----------|------------:|-----:|------:|
| Basic Understanding | 3 | 2 | 5 |
| Code-Specific | 7 | 3 | 10 |
| Advanced Conceptual | 3 | 2 | 5 |
| Out-of-Context | 7 | 3 | 10 |
| **Total** | **20** | **10** | **30** |

### Evaluation Metrics

- **Hit Rate@K** — Measures whether an expected source file
  appears among the top K retrieved chunks.
- **Mean Reciprocal Rank (MRR)** — Measures the ranking quality
  of the first relevant source.
- **Response Latency** — Measures end-to-end answer generation time.
- **Out-of-Context Handling** — Evaluates whether the assistant
  acknowledges insufficient repository information.

### Final Held-Out Test Results

| Metric | Result |
|--------|-------:|
| Total Test Questions | 10 |
| Answerable Questions | 7 |
| Out-of-Context Questions | 3 |
| File-Level Hit Rate@4 | 100% |
| MRR@4 | 0.9048 |
| Correct Out-of-Context Handling | 3/3 |
| Successful API Requests | 100% |
| Average Response Time | 7.12 seconds |

The optimized configuration retrieved an expected source file
for all seven answerable test questions. Six relevant sources
appeared at the first position and one appeared at the third.

All three out-of-context questions were handled appropriately.

Retrieval metrics measure source-file relevance. Answer correctness
and grounding were assessed separately through manual review.

## Project Structure

```text
GitHub-RAG-Assistant/
│
├── app.py
├── ingestion.py
├── retrieval.py
├── evaluate.py
├── optimize.py
├── evaluation_data.json
├── optimization_results.csv
├── requirements.txt
├── .gitignore
└── README.md
```

| File | Description |
|------|-------------|
| `app.py` | Streamlit dashboard and application integration |
| `ingestion.py` | Document loading, chunking and embedding generation |
| `retrieval.py` | Semantic retrieval and LLM integration |
| `evaluate.py` | Automated RAG evaluation |
| `optimize.py` | Hyperparameter optimization experiments |
| `evaluation_data.json` | Custom evaluation dataset |
| `optimization_results.csv` | Experimental performance results |
| `requirements.txt` | Project dependencies |

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/PriyankaIITK/GitHub-RAG-Assistant.git
cd GitHub-RAG-Assistant
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the virtual environment.

**Windows PowerShell**

```powershell
.\venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_groq_api_key
```

Generate an API key from the [Groq Console](https://console.groq.com/keys).

Keep the API key private and exclude the `.env` file from version control.

### 5. Run the Application

```bash
python -m streamlit run app.py
```

Open the application in your browser at:

```text
http://localhost:8501
```

## Usage

1. Enter a public GitHub repository URL.
2. Click **Process Repository**.
3. Wait for document processing and vector indexing.
4. Enter a question about the repository.
5. Review the generated answer and retrieved source files.

### Example Repository

```text
https://github.com/pallets/flask
```

### Example Questions

- What is the purpose of this repository?
- How does Flask handle URL routing?
- How does Flask manage user sessions?
- How are HTML templates rendered?
- How does Flask handle invalid session signatures?
- How does Flask execute view functions?
- How does Flask handle HTTP requests?

## Running Evaluation

Process the Flask repository through the dashboard before running
the evaluation scripts.

### Evaluate the RAG Pipeline

```bash
python evaluate.py
```

### Run Hyperparameter Optimization

```bash
python optimize.py
```

The optimization script automatically compares retrieval
configurations and exports results to `optimization_results.csv`.

## Performance Optimization Techniques

- Persistent FAISS indexing
- Embedding model caching
- LLM client caching
- Elimination of redundant retrieval calls
- Response streaming
- Selective document ingestion
- Vector store reuse across experiments
- Experimental tuning of chunk size, overlap and retrieval depth

## Future Enhancements

- Hybrid search combining keyword and semantic retrieval
- Code-aware chunking using Tree-sitter
- Cross-encoder reranking
- Conversational memory
- Incremental repository indexing
- Support for additional programming languages
- Automated evaluation using RAGAS

## Author

**Priyanka Paliwal**

Indian Institute of Technology Kanpur

[GitHub Profile](https://github.com/PriyankaIITK)