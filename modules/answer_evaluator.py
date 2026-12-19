
import json
import re
import unicodedata

from modules.vector_store import (
    load_vector_store,
    search_similar_chunks
)

from ai_engine import ask_qwen


NOTICE = (
    "Cette note est indicative et ne remplace pas "
    "une correction officielle."
)


def normalize_text(text):
    """Normalise un texte pour faciliter sa comparaison."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(
        char for char in text
        if not unicodedata.combining(char)
    )
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())

def normalize_condition_text(text):
    """Normalise le texte en conservant les opérateurs mathématiques."""

    text = unicodedata.normalize("NFKD", text.lower())

    text = "".join(
        char for char in text
        if not unicodedata.combining(char)
    )

    return re.sub(r"\s+", " ", text).strip()


def detect_condition_contradiction(exercise, student_answer):
    """
    Détecte certaines contradictions entre les conditions
    positives d'un exercice et la réponse de l'étudiant.
    """

    exercise_text = normalize_condition_text(exercise)
    answer_text = normalize_condition_text(student_answer)

    # Recherche les conditions du type a > 0
    positive_variables = re.findall(
        r"\b([a-z])\s*>\s*0\b",
        exercise_text
    )

    # Recherche aussi les conditions écrites en toutes lettres
    positive_variables += re.findall(
        r"\b([a-z])\s+(?:est\s+)?(?:strictement\s+)?positif(?:ve)?\b",
        exercise_text
    )

    contradictions = []

    for variable in set(positive_variables):

        negative_patterns = [
            rf"\b{variable}\s*<\s*0\b",
            rf"\b{variable}\s+(?:est\s+)?(?:strictement\s+)?negatif(?:ve)?\b",
            rf"\b{variable}\s+(?:n\s+est\s+pas|est\s+non)\s+positif(?:ve)?\b"
        ]

        for pattern in negative_patterns:

            if re.search(pattern, answer_text):
                contradictions.append(
                    f"La réponse affirme que {variable} est négatif "
                    f"alors que l'exercice impose {variable} > 0."
                )
                break

    return contradictions


def is_non_answer(answer):
    """Détecte les réponses indiquant explicitement une absence de réponse."""
    normalized = normalize_text(answer)

    non_answers = {
        "je ne sais pas",
        "je sais pas",
        "je ne sais rien",
        "aucune idee",
        "pas de reponse",
        "je n ai aucune idee",
        "i dont know",
        "i do not know",
        "idk",
        "no idea",
        "i have no idea",
        "i dont know the answer",
        "i do not know the answer",
        "no se",
        "no lo se"
    }

    return normalized in non_answers
def is_generic_non_answer(answer):
    """
    Détecte une phrase générale qui ne contient
    aucune information scientifique exploitable.
    """

    normalized = normalize_text(answer)

    generic_answers = {
        "je pense que la reponse est correcte",
        "je crois que la reponse est correcte",
        "je pense que c est correct",
        "je crois que c est correct",
        "la reponse est correcte",
        "la reponse est juste",
        "c est la bonne reponse",
        "je suis sur que c est correct"
    }

    return normalized in generic_answers

def build_empty_answer_result(language):
    """Construit une évaluation pour une absence de réponse."""

    messages = {
        "fr": {
            "error": "Aucune réponse pertinente n'a été fournie.",
            "feedback": (
                "Vous n'avez pas proposé de réponse à l'exercice. "
                "Aucun point ne peut donc être attribué."
            ),
            "missing": "Une réponse à la consigne.",
            "improvement": (
                "Essayez de répondre à la question en utilisant "
                "les notions étudiées dans le cours."
            )
        },
        "en": {
            "error": "No relevant answer was provided.",
            "feedback": (
                "You did not provide an answer to the exercise. "
                "Therefore, no points can be awarded."
            ),
            "missing": "An answer to the exercise.",
            "improvement": (
                "Try answering the question using the concepts "
                "studied in the course."
            )
        }
    }

    msg = messages.get(language, messages["fr"])

    return {
        "success": True,
        "evaluation": {
            "score": 0,
            "out_of": 20,
            "status": "evaluated",
            "correct_points": [],
            "errors": [msg["error"]],
            "missing_points": [msg["missing"]],
            "feedback": msg["feedback"],
            "improvements": [msg["improvement"]]
        },
        "sources": [],
        "notice": NOTICE
    }


def evaluate_answer(
    exercise,
    student_answer,
    language="fr"
):
    """
    Évalue la réponse d'un étudiant à partir
    des extraits de son cours.

    La note est indicative et non officielle.
    """

    # 1. Validation des entrées

    if not isinstance(exercise, str) or not exercise.strip():
        return {
            "success": False,
            "error": "L'exercice est vide ou invalide."
        }

    if not isinstance(student_answer, str) or not student_answer.strip():
        return {
            "success": False,
            "error": "La réponse de l'étudiant est vide ou invalide."
        }

    if not isinstance(language, str) or not language.strip():
        language = "fr"

    language = language.lower().strip()

    language_instruction = {
        "fr": "français",
        "en": "anglais"
    }

    selected_language = language_instruction.get(
        language,
        language
    )

    # 2. Détection déterministe des réponses sans contenu

    if is_non_answer(student_answer):
        return build_empty_answer_result(language)  
    if is_generic_non_answer(student_answer):
        return build_empty_answer_result(language)
    condition_contradictions = detect_condition_contradiction(
        exercise,
        student_answer
    )
    # 3. Chargement du cours

    try:
        vector_store = load_vector_store()

    except Exception as e:
        return {
            "success": False,
            "error": f"Erreur de chargement du cours : {e}"
        }

    if not vector_store:
        return {
            "success": False,
            "error": "Aucun cours disponible."
        }

    # 4. Recherche des extraits pertinents

    search_query = exercise + "\n" + student_answer

    try:
        results = search_similar_chunks(
            search_query,
            vector_store,
            top_k=4,
            min_score=0.50
        )

    except Exception as e:
        return {
            "success": False,
            "error": f"Erreur de recherche : {e}"
        }

    if not results:
        return {
            "success": False,
            "error": (
                "Aucun extrait pertinent trouvé. "
                "Évaluation impossible."
            )
        }

    # 5. Construction du contexte

    context = "\n\n".join(
        f"[PAGE {item['page']}]\n{item['text']}"
        for item in results
    )

    # 6. Préparation du prompt

    prompt = f"""
Tu es un enseignant universitaire rigoureux, impartial
et capable d'évaluer les réponses partielles.

Ta mission est d'évaluer uniquement la réponse réellement
écrite par l'étudiant.

EXERCICE :
{exercise}

RÉPONSE DE L'ÉTUDIANT :
{student_answer}

EXTRAITS DU COURS :
{context}
CONTROLE DES CONDITIONS :

Contradictions détectées automatiquement :
{json.dumps(condition_contradictions, ensure_ascii=False)}

RÈGLE OBLIGATOIRE :
- Si une contradiction est détectée, elle doit apparaître
  dans le champ errors.
- Ne présente jamais comme correcte une affirmation
  qui contredit une condition explicite de l'exercice.
- Conserve les points partiellement corrects qui ne
  sont pas concernés par cette contradiction.
- Adapte la note à la gravité de l'erreur.

RÈGLES FONDAMENTALES :

1. Évalue uniquement ce que l'étudiant a réellement écrit.

2. Le cours fourni est la référence principale.

3. N'invente aucune propriété, définition, condition
   ou erreur scientifique.

4. N'exige pas une propriété qui n'est pas nécessaire
   pour résoudre l'exercice.

5. Distingue une erreur scientifique d'une justification
   simplement courte.

6. Une réponse courte peut être correcte.

7. Si le cours indique qu'une démonstration est immédiate,
   ne réclame pas inutilement une démonstration détaillée.

8. Si une proposition du cours répond directement
   à la question, son utilisation peut constituer
   une justification suffisante.

9. Ne réclame pas une autre proposition uniquement
   parce qu'elle apparaît dans les extraits récupérés.

10. Les points manquants doivent correspondre à des éléments
    réellement nécessaires et absents de la réponse.

11. Si les extraits sont insuffisants pour vérifier
    une affirmation, signale cette limite.

12. Ne confonds jamais une réponse incomplète avec
    une réponse entièrement fausse.


MÉTHODE D'ÉVALUATION OBLIGATOIRE :

Étape 1 :
Identifie les connaissances et les éléments nécessaires
pour répondre à l'exercice.

Étape 2 :
Examine chaque affirmation de l'étudiant séparément.

Étape 3 :
Identifie les éléments corrects, même si la réponse
ne constitue pas une démonstration complète.

Étape 4 :
Identifie les erreurs scientifiques réelles.

Étape 5 :
Identifie les éléments nécessaires qui manquent.

Étape 6 :
Attribue une note proportionnelle à la qualité réelle
de la réponse.
VERIFICATION OBLIGATOIRE DE LA CONSIGNE :

- Identifie précisément ce que demande l'exercice.
- Vérifie si la réponse traite réellement la question posée.
- Une information correcte sur le sujet ne suffit pas
  nécessairement pour répondre à la consigne.
- Si l'exercice demande de démontrer une propriété,
  vérifie que l'étudiant établit réellement cette propriété.
- Si l'étudiant donne uniquement une hypothèse ou une
  définition sans répondre à la question, considère
  la réponse comme partielle.
- Dans ce cas, ajoute l'élément essentiel manquant
  dans missing_points.
- N'affirme jamais que la réponse est complète si
  la consigne principale n'est pas satisfaite.
IMPORTANT :

- Une affirmation correcte mérite des points même si
  sa justification est incomplète.
- Une réponse qui identifie correctement l'idée principale
  ne doit pas recevoir automatiquement zéro.
- Si l'étudiant donne la bonne conclusion sans expliquer
  suffisamment pourquoi, attribue des points partiels.
- Si l'étudiant reconnaît une condition importante,
  valorise cette connaissance.
- Si une réponse contient une affirmation fausse qui
  contredit une condition fondamentale, pénalise cette erreur.
- Ne considère pas une réponse comme fausse uniquement
  parce qu'elle est courte.
- N'attribue pas des points pour des informations
  présentes dans le cours mais absentes de la réponse.


ATTRIBUTION DE LA NOTE SUR 20 :

Utilise les repères suivants :

- 0 à 2 : réponse sans rapport ou entièrement incorrecte.
- 3 à 7 : quelques éléments pertinents, mais réponse
  très incomplète.
- 8 à 12 : idée principale correcte, mais justification
  ou explication insuffisante.
- 13 à 17 : réponse largement correcte avec quelques lacunes.
- 18 à 20 : réponse correcte et suffisamment justifiée.

Ces intervalles sont des repères.
Adapte la note à la difficulté et au contenu de l'exercice.

Une réponse partiellement correcte ne doit pas recevoir
zéro simplement parce qu'elle ne contient pas toute
la démonstration.

Une réponse entièrement correcte et suffisamment justifiée
doit obtenir entre 18 et 20.

Si aucune information fiable ne permet l'évaluation,
utilise score = null et status = "insufficient_context".


COHÉRENCE OBLIGATOIRE :

- correct_points doit contenir les éléments réellement corrects.
- errors doit contenir uniquement les erreurs réellement commises.
- missing_points doit contenir uniquement les éléments
  nécessaires qui sont absents.
- Le feedback doit correspondre à la note attribuée.
- Si une réponse contient des éléments corrects,
  explique-les et valorise-les.
- Si errors et missing_points sont vides,
  la réponse doit normalement obtenir entre 18 et 20.
- Ne donne pas arbitrairement 15/20 à une réponse
  que tu considères entièrement correcte.
- Ne recommande jamais une amélioration qui contredit
  ton propre feedback.
- Ne crée pas artificiellement des points manquants.


LANGUE :

Réponds exclusivement en {selected_language}.
Tous les textes explicatifs du JSON doivent utiliser
cette langue.


FORMAT :

Retourne uniquement un JSON valide.
N'utilise pas de bloc Markdown.
N'ajoute aucun texte avant ou après le JSON.

Structure obligatoire :

{{
    "score": 0,
    "out_of": 20,
    "status": "evaluated",
    "correct_points": [],
    "errors": [],
    "missing_points": [],
    "feedback": "",
    "improvements": []
}}
"""

    # 7. Appel de Qwen

    try:
        raw_result = ask_qwen(
            prompt,
            language=selected_language,
            temperature=0.0
        )

    except Exception as e:
        return {
            "success": False,
            "error": f"Erreur IA : {e}"
        }

    if not isinstance(raw_result, str) or not raw_result.strip():
        return {
            "success": False,
            "error": "Le modèle IA n'a retourné aucune réponse."
        }

    # 8. Extraction et réparation du JSON

    try:
        cleaned_result = raw_result.strip()

        cleaned_result = re.sub(
            r"^```(?:json)?\s*",
            "",
            cleaned_result,
            flags=re.IGNORECASE
        )

        cleaned_result = re.sub(
            r"\s*```$",
            "",
            cleaned_result
        )

        start = cleaned_result.find("{")
        end = cleaned_result.rfind("}")

        if start == -1 or end == -1 or end < start:
            raise ValueError("JSON introuvable.")

        json_text = cleaned_result[start:end + 1]

        try:
            evaluation = json.loads(json_text)

        except json.JSONDecodeError:
            repaired_text = re.sub(
                r'\\(?!["\\/bfnrtu])',
                r'\\\\',
                json_text
            )
            evaluation = json.loads(repaired_text)

    except (ValueError, json.JSONDecodeError) as e:
        return {
            "success": False,
            "error": (
                "Impossible de lire l'évaluation générée. "
                f"Détail : {e}. Réponse IA : {raw_result}"
            )
        }

    # 9. Vérification de la structure

    required_fields = [
        "score",
        "out_of",
        "status",
        "correct_points",
        "errors",
        "missing_points",
        "feedback",
        "improvements"
    ]

    if not isinstance(evaluation, dict):
        return {
            "success": False,
            "error": "Le résultat IA n'est pas un objet JSON."
        }

    missing_fields = [
        field for field in required_fields
        if field not in evaluation
    ]

    if missing_fields:
        return {
            "success": False,
            "error": (
                "Évaluation incomplète. Champs manquants : "
                + ", ".join(missing_fields)
            )
        }

    # 10. Vérification de la note

    score = evaluation["score"]

    if score is not None:
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not 0 <= score <= 20
        ):
            return {
                "success": False,
                "error": "La note générée est invalide."
            }

    if (
        isinstance(evaluation["out_of"], bool)
        or evaluation["out_of"] != 20
    ):
        return {
            "success": False,
            "error": "Le barème doit être égal à 20."
        }

    # 11. Vérification du statut

    if evaluation["status"] not in [
        "evaluated",
        "insufficient_context"
    ]:
        return {
            "success": False,
            "error": "Le statut d'évaluation est invalide."
        }

    if (
        evaluation["status"] == "insufficient_context"
        and score is not None
    ):
        return {
            "success": False,
            "error": (
                "Une évaluation avec contexte insuffisant "
                "ne doit pas attribuer de note."
            )
        }

    if (
        evaluation["status"] == "evaluated"
        and score is None
    ):
        return {
            "success": False,
            "error": (
                "Une évaluation terminée doit contenir une note."
            )
        }

    # 12. Vérification des champs textuels

    text_fields = [
        "correct_points",
        "errors",
        "missing_points",
        "improvements"
    ]

    for field in text_fields:
        if (
            not isinstance(evaluation[field], list)
            or not all(
                isinstance(item, str)
                for item in evaluation[field]
            )
        ):
            return {
                "success": False,
                "error": (
                    f"Le champ {field} doit être une liste de textes."
                )
            }

    if not isinstance(evaluation["feedback"], str):
        return {
            "success": False,
            "error": "Le feedback doit être un texte."
        }
        # 12.5 Cohérence entre la note et le feedback

    if (
        evaluation["status"] == "evaluated"
        and evaluation["score"] is not None
        and evaluation["correct_points"]
        and not evaluation["errors"]
        and not evaluation["missing_points"]
        and not evaluation["improvements"]
    ):

        evaluation["score"] = max(
            evaluation["score"],
            18
        )

        evaluation["feedback"] = (
            "Votre réponse est correcte selon les éléments "
            "du cours récupérés. Les points essentiels sont "
            "présents et aucune erreur ou lacune nécessaire "
            "n'a été détectée."
        )
        # 13. Application des contradictions détectées

    if condition_contradictions:

        for contradiction in condition_contradictions:
            if contradiction not in evaluation["errors"]:
                evaluation["errors"].append(contradiction)

        # Une contradiction fondamentale limite la note.
        if evaluation["score"] is not None:
            evaluation["score"] = min(
                evaluation["score"],
                7
            )

        contradiction_feedback = (
            "Attention : votre réponse contient une contradiction "
            "avec une condition donnée dans l'exercice. "
            + " ".join(condition_contradictions)
        )

        evaluation["feedback"] = (
            contradiction_feedback
            + " Les éléments corrects de votre réponse "
            "restent pris en compte."
        )

        evaluation["improvements"].append(
            "Relisez les conditions de l'exercice et vérifiez "
            "que votre raisonnement les respecte."
        )
    # 14. Informations sur les sources

    sources = [
        {
            "page": item["page"],
            "score": round(float(item["score"]), 4)
        }
        for item in results
    ]

    # 15. Résultat final

    return {
        "success": True,
        "evaluation": evaluation,
        "sources": sources,
        "notice": NOTICE
    }

