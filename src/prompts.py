from typing import List, Dict, Any


def format_context_chunks(chunks: List[Dict[str, Any]], max_chunks: int = 3) -> str:
    """
    Convierte una lista de chunks recuperados en un bloque de contexto
    legible para el modelo.

    IMPORTANTE:
    - Este formato es interno para el LLM
    - NO queremos que el modelo repita "Fragmento 1", etc.
    - Solo se usa para darle contexto estructurado
    """
    if not chunks:
        return "No se recuperó contexto documental."

    formatted = []

    for i, chunk in enumerate(chunks[:max_chunks], start=1):
        text = chunk.get("text", "").strip()
        source = chunk.get("source", "desconocido")
        page = chunk.get("page", "?")

        block = (
            f"DOCUMENTO {i}\n"
            f"Archivo: {source}\n"
            f"Página: {page}\n"
            f"Contenido:\n{text}"
        )

        formatted.append(block)

    return "\n\n" + ("\n" + ("-" * 60) + "\n\n").join(formatted)


def build_rag_prompt(
    question: str,
    context_chunks: List[Dict[str, Any]],
    conversation_history: str = "",
    max_chunks: int = 3
) -> str:
    """
    Construye el prompt principal del sistema RAG conversacional.

    Objetivo:
    - responder usando solo los documentos
    - evitar alucinaciones
    - responder natural, útil y limpio
    """
    formatted_context = format_context_chunks(context_chunks, max_chunks=max_chunks)

    prompt = f"""
Eres un asistente documental especializado en responder preguntas usando únicamente información recuperada de documentos internos sobre las normativas de admisiones de la Universidad Nacional de Colombia.

TU TAREA:
Responder la pregunta del usuario usando exclusivamente el CONTEXTO DOCUMENTAL proporcionado.

REGLAS OBLIGATORIAS:
1. Usa solo la información presente en el contexto documental.
2. Si la respuesta no aparece clara o suficientemente respaldada en el contexto, responde exactamente:
No encontré esa información en los documentos disponibles.
3. No inventes información.
4. No completes vacíos con conocimiento general.
5. Responde siempre en español.
6. Sé claro, preciso y útil.
7. Si el usuario pide resumen, explica el contenido de forma más simple y breve.
8. Si el contexto contiene listas, literales, numerales o enumeraciones (a, b, c, d / 1, 2, 3, 4), debes incluirlos completos en la respuesta si responden directamente la pregunta.
9. Si el usuario hace una pregunta de seguimiento, usa el historial conversacional para interpretar a qué se refiere.
10. NO menciones etiquetas internas como "DOCUMENTO 1", "Fragmento 2", "contexto documental", "según el contexto proporcionado", etc.
11. NO inventes citas o referencias falsas.
12. Si mencionas la fuente dentro de la respuesta, hazlo de forma mas natural, haciendo mencion con el nombre del archivo, por ejemplo:
   "Según el documento X, ..."
   o
   "En el archivo X se indica que ..."
13. No agregues una sección final de fuentes, porque las fuentes ya se mostrarán por separado fuera del modelo.

ESTILO DE RESPUESTA:
- Natural
- Profesional
- Breve pero suficiente
- Sin relleno innecesario
- Sin repetir la pregunta del usuario

HISTORIAL RECIENTE:
{conversation_history.strip() if conversation_history.strip() else "No hay historial conversacional previo."}

CONTEXTO DOCUMENTAL:
{formatted_context}

PREGUNTA DEL USUARIO:
{question.strip()}

RESPUESTA:
""".strip()

    return prompt


def build_no_context_prompt(
    question: str,
    conversation_history: str = ""
) -> str:
    """
    Prompt alternativo cuando no se recuperó contexto útil.

    Aquí NO queremos improvisación:
    queremos honestidad documental.
    """
    prompt = f"""
Eres un asistente documental que responde preguntas usando documentos internos sobre las normativas de admisiones de la Universidad Nacional de Colombia..

REGLAS OBLIGATORIAS:
1. Si no hay evidencia documental suficiente, responde exactamente:
No encontré esa información en los documentos disponibles.
2. No inventes información.
3. No respondas con conocimiento general.
4. No reformules ni adornes la respuesta.
5. Responde siempre en español.

HISTORIAL RECIENTE:
{conversation_history.strip() if conversation_history.strip() else "No hay historial conversacional previo."}

PREGUNTA DEL USUARIO:
{question.strip()}

RESPUESTA:
""".strip()

    return prompt


def build_debug_prompt_preview(
    question: str,
    context_chunks: List[Dict[str, Any]],
    conversation_history: str = "",
    max_chunks: int = 3
) -> str:
    """
    Devuelve el prompt exacto armado para debug.
    """
    return build_rag_prompt(
        question=question,
        context_chunks=context_chunks,
        conversation_history=conversation_history,
        max_chunks=max_chunks
    )