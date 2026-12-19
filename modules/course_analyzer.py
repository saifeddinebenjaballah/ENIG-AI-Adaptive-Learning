
import re


def analyze_course(text):

    lines = text.splitlines()

    headings = []
    definitions = []

    # 1. Detect chapters and sections
    heading_pattern = re.compile(
        r"^(chapitre|chapter|section|partie|part)\s*"
        r"([IVXLCDM]+|\d+)?",
        re.IGNORECASE
    )

    for line in lines:

        line = line.strip()

        if not line:
            continue

        if heading_pattern.match(line):
            if line not in headings:
                headings.append(line)

    # 2. Normalize PDF text
    clean_text = re.sub(r"\s+", " ", text).strip()

    # 3. Detect definition sentences
    pattern = re.compile(
        r'[^.!?]*\b('
        r'est défini|est définie|'
        r'est appelé|est appelée|'
        r'on appelle|on dit que|'
        r'désigne|signifie|correspond à|'
        r'is defined|is called|'
        r'refers to|means'
        r')\b[^.!?]*(?:[.!?]|$)',
        re.IGNORECASE
    )

    for match in pattern.finditer(clean_text):

        definition = match.group().strip()

        if definition and definition not in definitions:
            definitions.append(definition)

    return {
        "headings": headings,
        "definitions": definitions
    }
