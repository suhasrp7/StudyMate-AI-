import os
import argparse
from typing import List, Dict

from studymate.pdf_loader import extract_text_from_pdf_bytes
from studymate.text_processing import chunk_pages
from studymate.embeddings import EmbeddingModel
from studymate.vectorstore import FAISSIndex


def gather_pdfs(pdf_dir: str) -> List[str]:
    paths: List[str] = []
    for root, _, files in os.walk(pdf_dir):
        for f in files:
            if f.lower().endswith(".pdf"):
                paths.append(os.path.join(root, f))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed PDFs into a FAISS index")
    parser.add_argument("--pdf_dir", required=True, help="Directory containing PDFs")
    parser.add_argument("--index_name", required=True, help="Name for the index")
    parser.add_argument("--chunk_size", type=int, default=800)
    parser.add_argument("--chunk_overlap", type=int, default=200)
    args = parser.parse_args()

    pdf_paths = gather_pdfs(args.pdf_dir)
    if not pdf_paths:
        print("No PDFs found.")
        return

    pages: List[Dict] = []
    for path in pdf_paths:
        with open(path, "rb") as f:
            pages.extend(extract_text_from_pdf_bytes(f.read(), source_name=os.path.basename(path)))

    chunks = chunk_pages(pages, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    texts = [c["text"] for c in chunks]
    metadata = [
        {"source": c["source"], "page": c["page"], "chunk_id": i}
        for i, c in enumerate(chunks)
    ]

    emb = EmbeddingModel()
    X = emb.encode_texts(texts)

    index_dir = os.path.join("data", "indexes", args.index_name)
    os.makedirs(index_dir, exist_ok=True)
    index_path = os.path.join(index_dir, "index.faiss")
    meta_path = os.path.join(index_dir, "metadata.json")

    vs = FAISSIndex(dimension=X.shape[1])
    vs.build(X, metadata, texts)
    vs.save(index_path, meta_path)

    print(f"Saved index to {index_dir}")


if __name__ == "__main__":
    main()


