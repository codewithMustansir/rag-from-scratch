#evaluation script for source-level retrieval recall, using a golden dataset of questions and relevant sources to measure the performance of the retrieval system.
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv
from src.loader import load_documents
from src.chunker import chunk_documents
from src.embedder import Embedder, load_or_create_vectors
from src.retriever import retrieve

#function to evaluate the retrieval system using a golden dataset of questions and relevant sources, calculating recall and hit rate at k, and saving a detailed report to a specified output file.
def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--overlap", type=int, default=150)
    parser.add_argument("--min-score", type=float, default=0.0,
                        help="Use 0.0 for evaluation so the top-k ranking is measured without threshold filtering.")
    parser.add_argument("--golden", type=Path, default=ROOT / "golden.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "eval_latest.json")
    args = parser.parse_args()
    if args.k <= 0:
        parser.error("--k must be positive")
    golden = json.loads(args.golden.read_text(encoding="utf-8"))
    docs = load_documents(ROOT / "data")
    chunks = chunk_documents(docs, args.chunk_size, args.overlap)
    embedder = Embedder()
    vectors = load_or_create_vectors(chunks, ROOT / "vector_store", embedder)
    rows = []
    total_relevant = total_retrieved_relevant = 0
    hits = 0

    #Iterate through each question in the golden dataset, encode the question into a vector, retrieve the top-k most similar chunks, and calculate recall and hit rate metrics.
    for item in golden:
        qvec = embedder.encode([item["question"]])[0]
        ranked = retrieve(qvec, chunks, vectors, args.k, args.min_score)
        relevant = set(item["relevant_sources"])
        found = relevant.intersection({c["source"] for c in ranked})
        total_relevant += len(relevant)
        total_retrieved_relevant += len(found)
        hits += bool(found)
        rows.append({
            "id": item["id"], "question": item["question"],
            "relevant_sources": sorted(relevant),
            "retrieved_sources_at_k": [c["source"] for c in ranked],
            "relevant_sources_found": sorted(found),
            "recall_at_k": len(found) / len(relevant) if relevant else 0.0,
            "hit_at_k": bool(found),
        })

    #Calculate overall recall and hit rate metrics, create a report dictionary with evaluation details, save the report to the specified output file, and print summary statistics to the console.
    recall = total_retrieved_relevant / total_relevant if total_relevant else 0.0
    hit_rate = hits / len(golden) if golden else 0.0
    report = {
        "evaluation": "source-level retrieval recall",
        "k": args.k, "chunk_size": args.chunk_size, "overlap": args.overlap,
        "min_score": args.min_score, "question_count": len(golden),
        "recall_at_k": recall, "hit_rate_at_k": hit_rate, "rows": rows,
    }

    #Ensure the output directory exists, write the report to a JSON file with indentation for readability, and print the recall and hit rate metrics along with the location of the detailed report.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Recall@{args.k}: {recall:.3f} ({total_retrieved_relevant}/{total_relevant} relevant source labels)")
    print(f"Hit rate@{args.k}: {hit_rate:.3f} ({hits}/{len(golden)} questions with >=1 relevant source)")
    print(f"Detailed report: {args.output}")

if __name__ == "__main__":
    main()
