from src.utils import (
    normalize_text,
    truncate_text,
    deduplicate_sources,
    format_sources_for_user,
    is_followup_question,
    build_history_aware_query
)

print("=== normalize_text ===")
print(normalize_text("Hola \n\n esto    viene raro"))

print("\n=== truncate_text ===")
print(truncate_text("a" * 100, max_len=20))

print("\n=== deduplicate_sources ===")
chunks = [
    {"source": "manual.pdf", "page": 4, "text": "abc"},
    {"source": "manual.pdf", "page": 4, "text": "def"},
    {"source": "politicas.pdf", "page": 2, "text": "ghi"},
]
print(deduplicate_sources(chunks))

print("\n=== format_sources_for_user ===")
print(format_sources_for_user(chunks))

print("\n=== is_followup_question ===")
print(is_followup_question("¿Y los sábados?"))
print(is_followup_question("¿Cuál es el horario?"))

print("\n=== build_history_aware_query ===")
history = """Usuario: ¿Cuál es el horario de soporte?
Asistente: El soporte es de lunes a viernes."""
question = "¿Y los sábados?"
print(build_history_aware_query(question, history))