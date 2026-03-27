from src.prompts import (
    format_context_chunks,
    build_rag_prompt,
    build_no_context_prompt
)

chunks = [
    {
        "text": "El soporte es de lunes a viernes en horario laboral.",
        "source": "manual_soporte.pdf",
        "page": 4,
        "score": 0.9231
    },
    {
        "text": "Los reembolsos se pueden solicitar dentro de 30 días.",
        "source": "politicas.pdf",
        "page": 2,
        "score": 0.8812
    }
]

history = """Usuario: ¿Cuál es el horario de soporte?
Asistente: El soporte es de lunes a viernes."""

question = "¿Y los sábados?"

print("=== CONTEXTO FORMATEADO ===")
print(format_context_chunks(chunks))

print("\n=== PROMPT RAG ===")
print(build_rag_prompt(
    question=question,
    context_chunks=chunks,
    conversation_history=history
))

print("\n=== PROMPT SIN CONTEXTO ===")
print(build_no_context_prompt(
    question="¿Cuál es el color favorito del fundador?",
    conversation_history=history
))