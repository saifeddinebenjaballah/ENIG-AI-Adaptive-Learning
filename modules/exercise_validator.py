
import re
import unicodedata


def normalize_text(text):
    """Normalize text for more reliable pattern matching."""

    text = text.lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(
        char for char in text
        if not unicodedata.combining(char)
    )

    text = text.replace("μ", "mu")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def detect_circular_questions(text):
    """
    Detect questions that ask students to prove
    something already explicitly stated.
    """

    normalized = normalize_text(text)
    problems = []

    patterns = [
        # A positive measure is assumed, then must be proved positive.
        (
            r"soit\s+([a-z][a-z0-9_]*)\s+"
            r"une mesure positive"
            r"[\s\S]{0,250}?"
            r"montrer que\s+\1\s+"
            r"est une mesure positive"
        ),

        # A sequence of positive measures is assumed,
        # then positivity of its terms is requested.
        (
            r"suite de mesures positives"
            r"[\s\S]{0,300}?"
            r"montrer que\s+(?:chaque\s+terme|"
            r"les termes|[a-z][a-z0-9_]*n?)"
            r"[\s\S]{0,100}?"
            r"est une mesure positive"
        ),

        # A sequence is declared positive and the same
        # property is requested for every index.
        (
            r"suite de mesures positives"
            r"[\s\S]{0,300}?"
            r"montrer que[\s\S]{0,150}?"
            r"mesure positive pour tout"
        ),

        # A variable is assumed positive, then must be
        # proved positive.
        (
            r"soit\s+([a-z][a-z0-9_]*)\s+positif"
            r"[\s\S]{0,150}?"
            r"montrer que\s+\1\s+est positif"
        )
    ]

    for pattern in patterns:
        if re.search(pattern, normalized):
            problems.append(
                "Une question semble demander de démontrer "
                "une propriété déjà donnée dans les hypothèses."
            )
            break

    return problems


def validate_exercise(exercise):

    errors = []
    warnings = []

    if not isinstance(exercise, str) or not exercise.strip():
        return {
            "valid": False,
            "errors": ["L'exercice est vide."],
            "warnings": []
        }

    text = exercise.strip()
    lower_text = normalize_text(text)

    # 1. Minimum length
    if len(text) < 40:
        errors.append("L'exercice est trop court.")

    # 2. Exactly one exercise
    headings = re.findall(
        r"(?im)^\s*(?:\*\*)?\s*exercice(?:\s+\d+)?\s*:",
        text
    )

    if len(headings) == 0:
        errors.append("Aucun titre d'exercice détecté.")

    elif len(headings) > 1:
        errors.append("Plusieurs exercices ont été générés.")

    # 3. Maximum two questions
    question_headings = re.findall(
        r"(?im)^\s*(?:\*\*)?\s*question\s+\d+\s*:",
        text
    )

    numbered_questions = re.findall(
        r"(?m)^\s*\d+[.)]\s+\S",
        text
    )

    question_count = max(
        len(question_headings),
        len(numbered_questions)
    )

    if question_count > 2:
        errors.append(
            "L'exercice contient plus de deux questions."
        )

    # 4. Detect instructions
    instructions = [
        "calculer", "montrer", "determiner",
        "expliquer", "decrire", "comparer",
        "identifier", "analyser", "justifier",
        "resoudre", "citer", "definir",
        "demontrer", "preciser", "completer",
        "etudier", "construire", "tracer",
        "interpreter", "rediger"
    ]

    has_instruction = any(
        re.search(
            r"\b" + re.escape(word) + r"\b",
            lower_text
        )
        for word in instructions
    )

    if not has_instruction:
        errors.append("Aucune consigne détectée.")

    # 5. Detect solutions
    solution_patterns = [
        r"(?im)^\s*(?:\*\*)?\s*solution\s*:",
        r"(?im)^\s*(?:\*\*)?\s*correction\s*:",
        r"(?im)^\s*(?:\*\*)?\s*reponse\s*:"
    ]

    if any(
        re.search(pattern, lower_text)
        for pattern in solution_patterns
    ):
        errors.append(
            "L'exercice contient une solution ou une correction."
        )

    # 6. Suspicious mathematical statements
    suspicious_patterns = [
        r"somme des mesures est egale a la limite",
        r"somme des mesures egale a la limite",
        r"sum of measures equals the limit"
    ]

    if any(
        re.search(pattern, lower_text)
        for pattern in suspicious_patterns
    ):
        warnings.append(
            "Une relation mathématique potentiellement incorrecte "
            "a été détectée. Vérification académique nécessaire."
        )

    # 7. Detect circular questions
    circular_problems = detect_circular_questions(text)

    if circular_problems:
        errors.extend(circular_problems)

    # 8. Detect proof requests without visible assumptions
    proof_words = [
        "montrer que",
        "demontrer que",
        "prouver que"
    ]

    has_proof_request = any(
        word in lower_text
        for word in proof_words
    )

    assumption_words = [
        "soit",
        "supposons",
        "on suppose",
        "sachant que",
        "etant donne",
        "tel que",
        "si ",
        "pour tout",
        "pour chaque"
    ]

    has_visible_assumption = any(
        word in lower_text
        for word in assumption_words
    )

    if has_proof_request and not has_visible_assumption:
        warnings.append(
            "Une démonstration est demandée sans hypothèse "
            "clairement détectée. Vérification nécessaire."
        )

    # 9. General academic limitation
    warnings.append(
        "La validation structurelle ne garantit pas "
        "l'exactitude scientifique ou académique."
    )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings
    }
