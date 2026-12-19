
import ollama
import numpy as np
import pickle
import re
import unicodedata

from pathlib import Path


EMBEDDING_MODEL = "nomic-embed-text"

STORE_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "vector_store.pkl"
)


def normalize_text(text):
    """Normalize text for lexical comparison."""

    text = unicodedata.normalize("NFKD", text.lower())

    text = "".join(
        char for char in text
        if not unicodedata.combining(char)
    )

    return re.findall(r"[a-z0-9]+", text)


def get_embedding(text):
    """Convert text into a numerical vector."""

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Le texte à encoder est vide.")

    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=text.strip()
    )

    return np.array(
        response.embeddings[0],
        dtype=np.float32
    )


def build_vector_store(chunks):
    """Create embeddings for valid course chunks."""

    vector_store = []

    for index, chunk in enumerate(chunks):

        text = chunk.get("text", "").strip()

        if not text:
            continue

        embedding = get_embedding(text)

        vector_store.append({
            "id": index,
            "page": chunk["page"],
            "text": text,
            "embedding": embedding
        })

    return vector_store


def cosine_similarity(vector_a, vector_b):
    """Calculate cosine similarity."""

    vector_a = np.asarray(vector_a, dtype=np.float32)
    vector_b = np.asarray(vector_b, dtype=np.float32)

    if vector_a.shape != vector_b.shape:
        raise ValueError("Dimensions des embeddings incompatibles.")

    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return float(
        np.dot(vector_a, vector_b) / (norm_a * norm_b)
    )


def is_informative_chunk(text):
    """Reject empty or very short passages."""

    words = text.split()

    return len(words) >= 12


def lexical_similarity(query, text):
    """
    Measure lexical overlap between query and passage.
    This is a ranking signal, not a confidence score.
    """

    query_words = set(normalize_text(query))
    text_words = set(normalize_text(text))

    stop_words = {
        "le", "la", "les", "un", "une", "des",
        "de", "du", "dans", "sur", "pour", "par",
        "et", "ou", "est", "sont", "que", "qui",
        "ce", "cette", "ces", "au", "aux",
        "the", "a", "an", "of", "in", "on",
        "for", "and", "or", "is", "are", "to"
    }

    query_words -= stop_words
    text_words -= stop_words

    if not query_words:
        return 0.0

    overlap = query_words.intersection(text_words)

    return len(overlap) / len(query_words)


def search_similar_chunks(
    query,
    vector_store,
    top_k=3,
    min_score=0.0
):
    """
    Retrieve relevant course passages using
    semantic and lexical similarity.
    """

    if not isinstance(query, str) or not query.strip():
        return []

    if not vector_store:
        return []

    query_embedding = get_embedding(query)

    results = []

    for chunk in vector_store:

        text = chunk.get("text", "")

        if not is_informative_chunk(text):
            continue

        semantic_score = cosine_similarity(
            query_embedding,
            chunk["embedding"]
        )

        lexical_score = lexical_similarity(
            query,
            text
        )

        # Combined ranking score
        combined_score = (
            0.75 * semantic_score
            + 0.25 * lexical_score
        )

        if semantic_score >= min_score:

            results.append({
                "id": chunk["id"],
                "page": chunk["page"],
                "text": text,
                "score": round(combined_score, 4),
                "semantic_score": round(semantic_score, 4),
                "lexical_score": round(lexical_score, 4)
            })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    # Avoid returning almost identical passages
    selected = []

    for result in results:

        duplicate = False

        for previous in selected:

            similarity = lexical_similarity(
                result["text"],
                previous["text"]
            )

            if similarity > 0.85:
                duplicate = True
                break

        if not duplicate:
            selected.append(result)

        if len(selected) >= top_k:
            break

    return selected


def save_vector_store(vector_store):
    """Save vectors permanently to disk."""

    STORE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(STORE_PATH, "wb") as file:
        pickle.dump(vector_store, file)

    return True


def load_vector_store():
    """Load previously saved vectors."""

    if not STORE_PATH.exists():
        return []

    if STORE_PATH.stat().st_size == 0:
        return []

    with open(STORE_PATH, "rb") as file:
        return pickle.load(file)


