
def analyze_student_performance(evaluations):
    """
    Analyse les résultats des évaluations
    pour identifier les points forts et faibles.
    """

    if not isinstance(evaluations, list) or not evaluations:
        return {
            "success": False,
            "message": "Aucune évaluation disponible.",
            "average_score": 0,
            "level": "unknown",
            "strengths": [],
            "weaknesses": [],
            "evaluations": []
        }

    valid_scores = []

    for item in evaluations:

        if not isinstance(item, dict):
            continue

        score = item.get("score")
        topic = item.get("topic", "Sujet non précisé")

        if (
            isinstance(score, (int, float))
            and not isinstance(score, bool)
            and 0 <= score <= 20
            and isinstance(topic, str)
            and topic.strip()
        ):
            valid_scores.append({
                "topic": topic.strip(),
                "score": float(score)
            })

    if not valid_scores:
        return {
            "success": False,
            "message": "Aucune note valide.",
            "average_score": 0,
            "level": "unknown",
            "strengths": [],
            "weaknesses": [],
            "evaluations": []
        }

    average = sum(
        item["score"] for item in valid_scores
    ) / len(valid_scores)

    strengths = [
        item["topic"]
        for item in valid_scores
        if item["score"] >= 14
    ]

    weaknesses = [
        item["topic"]
        for item in valid_scores
        if item["score"] < 10
    ]

    if average >= 14:
        level = "advanced"
    elif average >= 10:
        level = "intermediate"
    else:
        level = "beginner"

    return {
        "success": True,
        "average_score": round(average, 2),
        "level": level,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "evaluations": valid_scores
    }


def select_difficulty(score):
    """
    Choisit la difficulté selon la note du sujet.
    """

    if not isinstance(score, (int, float)):
        return "medium"

    if score < 10:
        return "easy"

    elif score < 14:
        return "medium"

    return "hard"


def select_next_exercise(performance):
    """
    Détermine le prochain sujet et sa difficulté.
    """

    if not isinstance(performance, dict):
        return {
            "success": False,
            "message": "Données de performance invalides."
        }

    if not performance.get("success"):
        return {
            "success": False,
            "message": "Performances insuffisantes."
        }

    weaknesses = performance.get("weaknesses", [])
    evaluations = performance.get("evaluations", [])
    average = performance.get("average_score", 0)

    if weaknesses:
        next_topic = weaknesses[0]
    else:
        next_topic = "Révision générale"

    topic_score = next(
        (
            item["score"]
            for item in evaluations
            if item["topic"] == next_topic
        ),
        average
    )

    difficulty = select_difficulty(topic_score)

    return {
        "success": True,
        "next_topic": next_topic,
        "difficulty": difficulty,
        "reason": (
            f"Le sujet {next_topic} a été choisi "
            f"selon la note obtenue : {topic_score}/20."
        )
    }
