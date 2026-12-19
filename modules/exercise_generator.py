
from modules.vector_store import (
    load_vector_store,
    search_similar_chunks
)

from modules.exercise_validator import validate_exercise

from modules.adaptive_selector import (
    analyze_student_performance,
    select_next_exercise
)

from ai_engine import ask_qwen


VALID_DIFFICULTIES = {
    "easy": "facile",
    "medium": "moyen",
    "hard": "difficile"
}

MAX_GENERATION_ATTEMPTS = 3


def generate_exercise(
    topic,
    difficulty="medium",
    language="fr"
):
    """
    Generate and validate one exercise.
    Retry automatically when structural validation fails.
    """

    # 1. Validate topic
    if not isinstance(topic, str) or not topic.strip():
        return {
            "success": False,
            "exercise": "Veuillez préciser le sujet.",
            "solution": "",
            "sources": []
        }

    topic = topic.strip()

    # 2. Validate difficulty
    if not isinstance(difficulty, str):
        difficulty = "medium"

    difficulty = difficulty.lower().strip()

    if difficulty not in VALID_DIFFICULTIES:
        return {
            "success": False,
            "exercise": "Niveau invalide. Choisissez easy, medium ou hard.",
            "solution": "",
            "sources": []
        }

    difficulty_label = VALID_DIFFICULTIES[difficulty]

    # 3. Load vector store
    try:
        vector_store = load_vector_store()

    except Exception as e:
        return {
            "success": False,
            "exercise": f"Erreur lors du chargement du cours : {e}",
            "solution": "",
            "sources": []
        }

    if not vector_store:
        return {
            "success": False,
            "exercise": "Aucun cours disponible. Veuillez importer un PDF.",
            "solution": "",
            "sources": []
        }

    # 4. Search relevant passages
    search_query = (
        f"{topic}. Concepts, définitions, règles, "
        "propriétés, méthodes et exemples liés à ce sujet."
    )

    try:
        results = search_similar_chunks(
            search_query,
            vector_store,
            top_k=3,
            min_score=0.55
        )

    except Exception as e:
        return {
            "success": False,
            "exercise": f"Erreur lors de la recherche : {e}",
            "solution": "",
            "sources": []
        }

    if not results:
        return {
            "success": False,
            "exercise": (
                "Aucun passage suffisamment pertinent "
                "n'a été trouvé dans le cours."
            ),
            "solution": "",
            "sources": []
        }

    # 5. Build context
    context_parts = []

    for index, result in enumerate(results, start=1):
        context_parts.append(
            f"[EXTRAIT {index} - PAGE {result['page']}]\n"
            f"{result['text']}"
        )

    context = "\n\n".join(context_parts)

    # 6. Initial generation prompt
    base_prompt = f"""
Tu es un professeur universitaire rigoureux.

OBJECTIF :
Créer UN SEUL exercice pédagogique de qualité.

SUJET :
{topic}

NIVEAU :
{difficulty_label}

EXTRAITS DU COURS :
{context}

REGLES OBLIGATOIRES :

1. Génère exactement un seul exercice.
2. Utilise uniquement les notions présentes dans les extraits.
3. N'invente aucune définition, propriété ou hypothèse.
4. Vérifie que toutes les hypothèses nécessaires sont données.
5. Adapte l'exercice à la discipline du document.
6. Ne demande jamais de démontrer une propriété
   déjà supposée dans l'énoncé.
7. Ne pose aucune question tautologique.
8. Chaque question doit tester une connaissance
   ou un raisonnement non trivial.
9. Ne transforme jamais une propriété fausse
   en question à démontrer.
10. Ne donne aucune correction ni solution.

CONTROLE PEDAGOGIQUE :

Vérifie que :
- l'exercice est résoluble avec les extraits ;
- les hypothèses sont suffisantes ;
- chaque question est pertinente ;
- la conclusion n'est pas déjà donnée ;
- les questions sont cohérentes ;
- le niveau est respecté.

Si le contexte est insuffisant, réponds exactement :
INSUFFISANT

FORMAT :

**Exercice :**
Un seul énoncé avec au maximum deux questions
liées au même problème.

N'écris aucune solution ni aucun commentaire.
"""

    # 7. Generate and validate with retries
    exercise = ""
    validation = None
    generation_attempts = 0

    for attempt in range(MAX_GENERATION_ATTEMPTS):

        generation_attempts += 1

        if attempt == 0:
            prompt = base_prompt

        else:
            prompt = f"""
{base_prompt}

ATTENTION : TA GENERATION PRECEDENTE A ETE REJETEE.

EXERCICE PRECEDENT :
{exercise}

ERREURS DETECTEES :
{validation['errors']}

CONSIGNES DE CORRECTION :
- Corrige toutes les erreurs détectées.
- Ne reproduis pas les questions rejetées.
- Remplace toute question tautologique par
  une question réellement pertinente.
- Conserve uniquement les notions justifiées
  par les extraits du cours.
- Génère un nouvel exercice complet.
"""

        try:
            exercise = ask_qwen(
                prompt,
                language=language,
                temperature=0.0
            )

        except Exception as e:
            return {
                "success": False,
                "exercise": f"Erreur lors de la génération : {e}",
                "solution": "",
                "sources": [],
                "generation_attempts": generation_attempts
            }

        if not isinstance(exercise, str) or not exercise.strip():
            return {
                "success": False,
                "exercise": "La génération n'a produit aucun résultat.",
                "solution": "",
                "sources": [],
                "generation_attempts": generation_attempts
            }

        # Check insufficient context
        if exercise.strip().upper() == "INSUFFISANT":
            return {
                "success": False,
                "exercise": (
                    "Le contenu récupéré est insuffisant "
                    "pour générer un exercice fiable."
                ),
                "solution": "",
                "sources": [],
                "validation": {
                    "valid": False,
                    "errors": ["Contexte insuffisant."],
                    "warnings": []
                },
                "generation_attempts": generation_attempts
            }

        # Structural validation
        validation = validate_exercise(exercise)

        if validation["valid"]:
            break

    # 8. Reject if all attempts failed
    if not validation or not validation["valid"]:
        return {
            "success": False,
            "exercise": (
                "Impossible de générer un exercice "
                "satisfaisant après plusieurs tentatives."
            ),
            "solution": "",
            "sources": [],
            "validation": validation,
            "generation_attempts": generation_attempts
        }

    # 9. Prepare sources
    sources = [
        {
            "page": result["page"],
            "score": round(float(result["score"]), 4)
        }
        for result in results
    ]

    # 10. Return validated exercise
    return {
        "success": True,
        "exercise": exercise,
        "solution": "",
        "sources": sources,
        "validation": validation,
        "topic": topic,
        "difficulty": difficulty,
        "generation_attempts": generation_attempts
    }


def generate_adaptive_exercise(
    evaluations,
    language="fr"
):
    """
    Analyze student performance and generate
    an adapted exercise.
    """

    # 1. Analyze student performance
    performance = analyze_student_performance(evaluations)

    if not performance["success"]:
        return {
            "success": False,
            "message": performance.get(
                "message",
                "Impossible d'analyser les performances."
            ),
            "performance": performance
        }

    # 2. Select next topic and difficulty
    adaptation = select_next_exercise(performance)

    if not adaptation["success"]:
        return {
            "success": False,
            "message": adaptation.get(
                "message",
                "Impossible de choisir le prochain exercice."
            ),
            "performance": performance
        }

    next_topic = adaptation["next_topic"]
    difficulty = adaptation["difficulty"]

    # 3. Generate adapted exercise
    result = generate_exercise(
        topic=next_topic,
        difficulty=difficulty,
        language=language
    )

    # 4. Return complete adaptive result
    return {
        "success": result.get("success", False),
        "performance": performance,
        "adaptation": adaptation,
        "exercise": result.get("exercise", ""),
        "solution": result.get("solution", ""),
        "sources": result.get("sources", []),
        "validation": result.get("validation", {}),
        "generation_attempts": result.get(
            "generation_attempts", 0
        ),
        "topic": next_topic,
        "difficulty": difficulty
    }
