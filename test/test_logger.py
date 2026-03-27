from src.logger import ChatLogger

logger = ChatLogger()

print("=== LOG PATH ===")
print(logger.get_log_path())

print("\n=== WRITING STARTUP LOG ===")
logger.log_startup({
    "retriever_ok": True,
    "generator_ok": True,
    "model": "llama3"
})

print("Startup registrado.")

print("\n=== WRITING CHAT LOG ===")
logger.log_chat_interaction(
    chat_id=12345,
    user_question="¿Cuál es el horario de soporte?",
    bot_response="El soporte es de lunes a viernes.",
    retrieved_chunks=[
        {
            "text": "El soporte es de lunes a viernes.",
            "source": "manual_soporte.pdf",
            "page": 4,
            "score": 0.18
        }
    ],
    used_context_chunks=[
        {
            "text": "El soporte es de lunes a viernes.",
            "source": "manual_soporte.pdf",
            "page": 4,
            "score": 0.18
        }
    ],
    prompt="PROMPT DE PRUEBA",
    model_name="llama3",
    latency_ms=1320,
    retrieval_k=5
)

print("Interacción registrada.")

print("\n=== WRITING ERROR LOG ===")
logger.log_error("Error de prueba", {"module": "test_logger"})
print("Error registrado.")c