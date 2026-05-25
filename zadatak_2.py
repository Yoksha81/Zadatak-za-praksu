from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).parent.resolve()
DATASET_PATH = "hf://datasets/Madnesss/manga-query/data-manga.csv"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDINGS_PATH = ROOT / "doc_embeddings.npy"
OUTPUT_PATH = ROOT / "top_50_results.csv"


def load_data():
    df = pd.read_csv(DATASET_PATH)

    df["title"] = df["title"].fillna("").astype(str)
    df["description"] = df["description"].fillna("").astype(str)
    df["tags"] = df["tags"].fillna("").astype(str)

    df["pretraga"] = (
        "Title: " + df["title"] + "\n" +
        "Description: " + df["description"] + "\n" +
        "Tags: " + df["tags"]
    )

    return df


def create_or_load_embeddings(model, texts):
    if EMBEDDINGS_PATH.exists():
        print("Učitavam postojeće embeddinge...")
        doc_embeddings = np.load(EMBEDDINGS_PATH)
    else:
        print("Računam embeddinge za dokumente...")
        doc_embeddings = model.encode(
            texts,
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True
        )

        np.save(EMBEDDINGS_PATH, doc_embeddings)
        print(f"Embedding vektori su sačuvani u fajl: {EMBEDDINGS_PATH}")

    return doc_embeddings


def semantic_search(df, doc_embeddings, model, query, top_k=50):
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )

    # Pošto su embedding vektori normalizovani, dot product je ekvivalentan cosine similarity.
    scores = doc_embeddings @ query_embedding[0]

    df = df.copy()
    df["score"] = scores

    top_results = df.sort_values("score", ascending=False).head(top_k)

    return top_results[["title", "description", "tags", "score"]]


def main():
    query = "svemirski vampiri"

    print("Učitavam podatke")
    df = load_data()

    print("Učitavam model")
    model = SentenceTransformer(MODEL_NAME)

    texts = df["pretraga"].tolist()

    doc_embeddings = create_or_load_embeddings(model, texts)

    top_50 = semantic_search(
        df=df,
        doc_embeddings=doc_embeddings,
        model=model,
        query=query,
        top_k=50
    )

    print("\nTop 50 rezultata:")
    print(top_50)

    top_50.to_csv(OUTPUT_PATH, index=False)
    print(f"\nRezultati su sačuvani u fajl: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()