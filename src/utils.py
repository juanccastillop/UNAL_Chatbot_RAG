import re
from typing import List, Dict, Any


def normalize_text(text: str) -> str:
    """
    Limpia y normaliza texto:
    - elimina espacios múltiples
    - elimina saltos de línea innecesarios
    - recorta espacios al inicio y final
    """
    if not text:
        return ""

    text = re.sub(r"\s+", " ", text)
    return text.strip()


def truncate_text(text: str, max_len: int = 500) -> str:
    """
    Recorta texto largo para logs, debug o preview.
    """
    if not text:
        return ""

    text = text.strip()
    if len(text) <= max_len:
        return text

    return text[:max_len].rstrip() + "..."


def deduplicate_sources(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Devuelve una lista única de fuentes/páginas a partir de chunks recuperados.
    """
    seen = set()
    unique_sources = []

    for chunk in chunks:
        source = chunk.get("source", "desconocido")
        page = chunk.get("page", "?")

        key = (source, page)

        if key not in seen:
            seen.add(key)
            unique_sources.append({
                "source": source,
                "page": page
            })

    return unique_sources


def format_sources_for_user(chunks: List[Dict[str, Any]]) -> str:
    """
    Devuelve un bloque de texto con fuentes únicas para mostrar al usuario.
    """
    unique_sources = deduplicate_sources(chunks)

    if not unique_sources:
        return "📚 Fuentes: No disponibles."

    lines = ["📚 Fuentes:"]
    for item in unique_sources:
        source = item["source"]
        page = item["page"]
        lines.append(f"- {source} (pág. {page})")

    return "\n".join(lines)


def safe_get_chat_text(update) -> str:
    """
    Extrae texto del mensaje de Telegram de forma segura.
    """
    try:
        if update and update.message and update.message.text:
            return update.message.text.strip()
    except Exception:
        pass

    return ""


def is_followup_question(question: str) -> bool:
    """
    Detecta si una pregunta parece depender del contexto previo.
    Útil para enriquecer retrieval o prompting.

    Ejemplos:
    - "¿Y eso aplica también?"
    - "¿Puedes explicarlo mejor?"
    - "¿Y en ese caso?"
    """
    if not question:
        return False

    q = question.lower().strip()

    followup_patterns = [
        "y ",
        "y si",
        "y los",
        "y las",
        "y el",
        "y la",
        "eso",
        "esa",
        "ese",
        "ahí",
        "alli",
        "allí",
        "también",
        "tambien",
        "entonces",
        "qué pasa",
        "que pasa",
        "aplica",
        "sirve",
        "funciona",
        "en ese caso",
        "y qué",
        "y que",
        "¿y",
        "? y",
        "puedes resumir",
        "puedes explicar",
        "explicalo",
        "explícalo",
        "resumelo",
        "resúmelo",
        "más simple",
        "mas simple",
        "en otras palabras",
        "qué significa",
        "que significa"
    ]

    return any(q.startswith(p) for p in followup_patterns)


def is_reformulation_request(question: str) -> bool:
    """
    Detecta si el usuario NO está haciendo una nueva pregunta documental,
    sino pidiendo que la respuesta anterior se reformule, simplifique o resuma.

    Ejemplos:
    - "¿Puedes resumirlo mejor?"
    - "Explícalo más simple"
    - "Dímelo en otras palabras"
    - "¿Qué significa eso?"
    """
    if not question:
        return False

    q = question.lower().strip()

    reformulation_patterns = [
        "puedes resumir",
        "resumelo",
        "resúmelo",
        "resumen",
        "más corto",
        "mas corto",
        "más breve",
        "mas breve",
        "puedes explicarlo",
        "explícalo",
        "explicalo",
        "más simple",
        "mas simple",
        "más claro",
        "mas claro",
        "en otras palabras",
        "dímelo en otras palabras",
        "dimelo en otras palabras",
        "qué significa eso",
        "que significa eso",
        "qué quiere decir",
        "que quiere decir",
        "no entendí",
        "no entendi",
        "acláralo",
        "aclaralo"
    ]

    return any(p in q for p in reformulation_patterns)


def build_history_aware_query(question: str, history_text: str) -> str:
    """
    Construye una consulta enriquecida con historial si la pregunta
    parece ambigua o dependiente del contexto previo.
    """
    if not history_text.strip():
        return question.strip()

    if is_followup_question(question):
        return f"{history_text}\nPregunta actual: {question.strip()}"

    return question.strip()