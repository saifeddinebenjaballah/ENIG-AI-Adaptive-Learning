
import ollama


MODEL_NAME = "qwen2.5:3b"


SYSTEM_PROMPT = """
Tu es un assistant universitaire polyvalent intégré
dans une plateforme d'apprentissage adaptatif.

Tu aides les étudiants dans toutes les disciplines :
mathématiques, physique, informatique, histoire,
géographie, langues, littérature, économie,
sciences et autres domaines académiques.

REGLES GENERALES :

1. Analyse précisément la demande de l'étudiant.
2. Utilise les connaissances et les documents fournis
   lorsqu'ils sont disponibles.
3. Ne présente jamais une information incertaine
   comme un fait certain.
4. N'invente pas de citations, de sources,
   de définitions ou de propriétés.
5. Signale clairement les informations manquantes.
6. Adapte ton vocabulaire au niveau de l'étudiant.
7. Organise les réponses de manière claire.
8. Respecte la discipline concernée.
9. Pour la programmation, vérifie la logique du code.
10. Pour les matières historiques, distingue les faits,
    les dates et les interprétations.
11. Pour les matières scientifiques, vérifie les
    hypothèses, les unités et les raisonnements.

LANGUE :
Réponds dans la langue demandée par l'utilisateur.
Si aucune langue n'est précisée, utilise le français.

IMPORTANT :
La clarté ne garantit pas l'exactitude.
Si tu n'es pas certain, indique-le explicitement.
"""


def ask_qwen(prompt, language="fr", temperature=0.1):
    """
    Send a request to the local Qwen model.
    Supports different academic subjects and languages.
    """

    try:
        response = ollama.chat(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": (
                        f"LANGUE DE REPONSE : {language}\n\n"
                        f"DEMANDE :\n{prompt}"
                    )
                }
            ],
            options={
                "temperature": temperature,
                "num_predict": 700
            }
        )

        return response["message"]["content"]

    except Exception as e:
        return f"Erreur Ollama : {e}"


def analyze_with_ai(course_text, language="fr"):
    """
    Analyze course content from any academic discipline.
    """

    if not course_text or not course_text.strip():
        return "Le contenu du cours est vide."

    prompt = f"""
Analyse le contenu du cours suivant.

Identifie uniquement les éléments réellement présents :

1. Chapitres et sections.
2. Concepts importants.
3. Définitions.
4. Règles et propriétés.
5. Théorèmes et lois, si présents.
6. Formules et équations, si présentes.
7. Dates et événements, si présents.
8. Exemples et applications.
9. Terminologie importante.

Adapte l'analyse à la discipline du document.

Ne force pas une catégorie si elle n'est pas pertinente.
Ne transforme pas une hypothèse en fait.
N'invente aucune information.

CONTENU DU COURS :
{course_text[:12000]}

Présente le résultat de manière structurée.
"""

    return ask_qwen(
        prompt,
        language=language
    )
