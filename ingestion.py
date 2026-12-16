from git import Repo
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Clone GitHub repository
def clone_repository(repo_url):

    repo_name = repo_url.rstrip("/").split("/")[-1].removesuffix(".git")
    repo_path = Path("repos") / repo_name

    if not repo_path.exists():
        repo_path.parent.mkdir(exist_ok=True)
        Repo.clone_from(repo_url, repo_path, depth=1)
        print("Repository cloned successfully!")

    else:
        print("Repository already exists!")

    return repo_path


# Load Python and Markdown files


def load_documents(repo_path):

    documents = []

    for file_path in repo_path.rglob("*"):

        # Skip unnecessary directories
        if any(part in {
            "tests",
            "test",
            "__pycache__",
            ".git",
            "venv",
            "node_modules"
        } for part in file_path.relative_to(repo_path).parts):
            continue

        if file_path.is_symlink():
            continue

        if file_path.is_file() and file_path.suffix in [".py", ".md"]:

            try:
                content = file_path.read_text(encoding="utf-8")

                doc = Document(
                    page_content=content,
                    metadata={
                        "source": str(file_path.relative_to(repo_path))
                    }
                )

                documents.append(doc)

            except (UnicodeDecodeError, OSError) as e:
                print(f"Error reading {file_path}: {e}")

    return documents


def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=300,
        length_function=len
    )

    chunks = text_splitter.split_documents(documents)

    return chunks





# Initialize embedding model
def create_embeddings():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    return embeddings


# Create and save FAISS vector store
def create_vector_store(chunks, embeddings):

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    vector_store.save_local("faiss_index")

    print("Vector store saved successfully!")

    return vector_store

# Testing

if __name__ == "__main__":

    repo_url = "https://github.com/pallets/flask"

    # Clone repository
    repo_path = clone_repository(repo_url)

    # Load documents
    documents = load_documents(repo_path)
    print("Total documents:", len(documents))

    # Split documents
    chunks = split_documents(documents)
    print("Total chunks:", len(chunks))

    if not chunks:
        raise ValueError("No chunks found!")

    # Initialize embedding model
    embeddings = create_embeddings()

    # Create vector store
    vector_store = create_vector_store(chunks, embeddings)

    # Check total stored vectors
    print("Total vectors stored:", vector_store.index.ntotal)


