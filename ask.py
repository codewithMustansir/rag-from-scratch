#CLI entry point for asking questions over a document collection.
import argparse #for parsing command-line arguments
from pathlib import Path
from dotenv import load_dotenv
from src.loader import load_documents
from src.chunker import chunk_documents
from src.embedder import Embedder, load_or_create_vectors
from src.retriever import retrieve
from src.answerer import answer_question

ROOT = Path(__file__).resolve().parent

#main function to handle command-line arguments and execute the question-answering process
def main():
    load_dotenv()
    #set up argument like question, top-k, chunk size, overlap, and minimum score
    parser = argparse.ArgumentParser(description="Ask questions over your document collection.")
    parser.add_argument("question", help="Question to ask")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve (default: 5)")
    parser.add_argument("--chunk-size", type=int, default=800, help="Chunk size in characters (default: 800)")
    parser.add_argument("--overlap", type=int, default=150, help="Chunk overlap in characters (default: 150)")
    parser.add_argument("--min-score", type=float, default=0.30, help="Minimum cosine similarity (default: 0.30)")
    args = parser.parse_args()

    documents = load_documents(ROOT / "data")
    if len(documents) < 10:
        raise SystemExit(f"Assignment requires 10+ documents; found {len(documents)} in data/")
    chunks = chunk_documents(documents, args.chunk_size, args.overlap) #to chunk the documents based on the specified chunk size and overlap
    embedder = Embedder()
    vectors = load_or_create_vectors(chunks, ROOT / "vector_store", embedder) #to load or create vector embeddings for the chunks using the specified embedder
    query_vector = embedder.encode([args.question])[0]
    retrieved = retrieve(query_vector, chunks, vectors, args.top_k, args.min_score)
    result = answer_question(args.question, retrieved)
    print("\n" + json_dumps(result))

#function to serialize a Python object to a JSON-formatted string with indentation and UTF-8 encoding
def json_dumps(value):
    import json
    return json.dumps(value, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main()
