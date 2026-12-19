
from modules.vector_store import (
    load_vector_store,
    search_similar_chunks
)

from ai_engine import ask_qwen


def answer_question(question, top_k=3, language="fr"):

    # 1. Validate the question
    if not question or not question.strip():
        return {
            "answer": "Veuillez saisir une question.",
            "sources": []
        }

    # 2. Load vector store
    try:
        vector_store = load_vector_store()

    except Exception as e:
        return {
            "answer": f"Erreur lors du chargement du cours : {e}",
            "sources": []
        }

    if not vector_store:
        return {
            "answer": "Aucun cours n'est disponible. Veuillez importer un PDF.",
            "sources": []
        }

    # 3. Retrieve relevant passages
    try:
        results = search_similar_chunks(
            question,
            vector_store,
            top_k=top_k
        )

    except Exception as e:
        return {
            "answer": f"Erreur lors de la recherche : {e}",
            "sources": []
        }

    if not results:
        return {
            "answer": (
                "Aucune information suffisamment pertinente "
                "n'a été trouvée dans le cours."
            ),
            "sources": []
        }

    # 4. Build context with page references
    context_parts = []

    for index, result in enumerate(results, start=1):
        context_parts.append(
            f"[EXTRAIT {index} - PAGE {result['page']}]\n"
            f"{result['text']}"
        )

    context = "\n\n".join(context_parts)
    
    # 5. Strict RAG prompt
    prompt = f"""
Tu es un assistant universitaire.

QUESTION :
{question}

LANGUE :
{language}

EXTRAITS DU COURS :
{context}

REGLES ABSOLUES :

- Utilise uniquement les informations explicitement présentes
  dans les extraits.
- N'utilise aucune connaissance extérieure.
- N'ajoute aucune propriété, conséquence ou application.
- N'invente aucun exemple.
- Ne complète pas les informations manquantes.
- Si les extraits ne suffisent pas, indique-le.
- Ne répète pas les définitions.
- Ne crée pas de nouvelles sections.
- N'invente jamais une page ou une référence.

FORMAT OBLIGATOIRE :

**Réponse :**
Réponse directe à la question.

**Explication :**
Explication courte basée uniquement sur les extraits.

**Limites :**
Indique les informations qui ne sont pas précisées
dans les extraits. Si aucune limite importante n'existe,
écris : Aucune.

N'écris rien après ces trois sections.

REPONSE :
"""


    # 6. Generate answer
    try:
        answer = ask_qwen(
            prompt,
            language=language,
            temperature=0.0
        )

    except Exception as e:
        return {
            "answer": f"Erreur lors de la génération de la réponse : {e}",
            "sources": []
        }

    # 7. Prepare source references
    sources = [
        {
            "page": result["page"],
            "score": round(float(result["score"]), 4)
        }
        for result in results
    ]

    # 8. Return final result
    return {
        "answer": answer,
        "sources": sources
    }

