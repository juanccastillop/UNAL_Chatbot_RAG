from typing import Dict, Any, List

from src.memory import ConversationMemory
from src.retriever import Retriever
from src.generator import OllamaGenerator
from src.prompts import build_rag_prompt, build_no_context_prompt
from src.logger import ChatLogger
from src.utils import (
    format_sources_for_user,
    is_reformulation_request
)


class ChatEngine:
    """
    Orquestador principal del chatbot RAG conversacional.

    Une:
    - memoria conversacional
    - retriever semántico
    - generación con LLM local
    - prompting controlado
    - logging
    """

    def __init__(
        self,
        retriever: Retriever,
        generator: OllamaGenerator,
        memory: ConversationMemory,
        logger: ChatLogger,
        retrieval_k: int = 5,
        max_context_chunks: int = 3,
        history_limit: int = 6
    ):
        self.retriever = retriever
        self.generator = generator
        self.memory = memory
        self.logger = logger
        self.retrieval_k = retrieval_k
        self.max_context_chunks = max_context_chunks
        self.history_limit = history_limit

    def ask(self, chat_id: int, question: str) -> Dict[str, Any]:
        """
        Procesa una pregunta completa del usuario usando pipeline RAG.
        """
        question = (question or "").strip()

        if not question:
            return {
                "response": "No recibí una pregunta válida.",
                "sources_text": "📚 Fuentes: No disponibles.",
                "retrieved_chunks": [],
                "used_context_chunks": [],
                "prompt": "",
                "latency_ms": 0,
                "status": "error"
            }

        try:
            # 1) Obtener historial conversacional
            conversation_history = self.memory.format_history(
                chat_id=chat_id,
                limit=self.history_limit
            )

            # 2) Detectar si el usuario está pidiendo reformulación
            reformulation_mode = is_reformulation_request(question)

            # 3) Si es reformulación, enriquecer la pregunta con la última respuesta del bot
            effective_question = question
            last_assistant_message = self.memory.get_last_assistant_message(chat_id)

            if reformulation_mode and last_assistant_message:
                effective_question = (
                    f"Explica o resume mejor esta información previa: "
                    f"{last_assistant_message}. "
                    f"Instrucción del usuario: {question}"
                )

            # 4) Retrieval semántico
            retrieved_chunks = self.retriever.search(
                question=effective_question,
                k=self.retrieval_k,
                history_text=conversation_history
            )

            # 5) Filtrar contexto útil para prompt
            used_context_chunks = self.retriever.build_context(
                chunks=retrieved_chunks,
                max_chunks=self.max_context_chunks
            )

            # 6) Ajustar pregunta final para prompt
            prompt_question = question

            if reformulation_mode and last_assistant_message:
                prompt_question = (
                    f"El usuario quiere que reformules, simplifiques o resumas mejor "
                    f"la explicación anterior. Última respuesta del asistente: "
                    f"{last_assistant_message}\n\n"
                    f"Nueva instrucción del usuario: {question}"
                )

            # 7) Decidir tipo de prompt
            if self.retriever.has_relevant_context(used_context_chunks):
                prompt = build_rag_prompt(
                    question=prompt_question,
                    context_chunks=used_context_chunks,
                    conversation_history=conversation_history,
                    max_chunks=self.max_context_chunks
                )
            else:
                prompt = build_no_context_prompt(
                    question=prompt_question,
                    conversation_history=conversation_history
                )

            # 8) Generar respuesta con el LLM
            generation_result = self.generator.generate(prompt)

            response_text = (generation_result.get("response") or "").strip()
            latency_ms = generation_result.get("latency_ms", 0)
            model_name = generation_result.get("model", "desconocido")
            generation_status = generation_result.get("status", "unknown")

            if not response_text:
                response_text = "No encontré esa información en los documentos disponibles."

            # 9) Guardar en memoria
            self.memory.add_message(chat_id, "user", question)
            self.memory.add_message(chat_id, "assistant", response_text)

            # 10) Formatear fuentes
            sources_text = format_sources_for_user(used_context_chunks)

            # 11) Registrar logs
            self.logger.log_chat_interaction(
                chat_id=chat_id,
                user_question=question,
                bot_response=response_text,
                retrieved_chunks=retrieved_chunks,
                used_context_chunks=used_context_chunks,
                prompt=prompt,
                model_name=model_name,
                latency_ms=latency_ms,
                retrieval_k=self.retrieval_k,
                extra_metadata={
                    "generation_status": generation_status,
                    "history_used": conversation_history,
                    "reformulation_mode": reformulation_mode,
                    "effective_question": effective_question
                }
            )

            return {
                "response": response_text,
                "sources_text": sources_text,
                "retrieved_chunks": retrieved_chunks,
                "used_context_chunks": used_context_chunks,
                "prompt": prompt,
                "latency_ms": latency_ms,
                "model": model_name,
                "status": generation_status
            }

        except Exception as e:
            self.logger.log_error(
                error_message=str(e),
                context={
                    "module": "chat_engine.ask",
                    "chat_id": chat_id,
                    "question": question
                }
            )

            return {
                "response": "Ocurrió un error procesando tu consulta.",
                "sources_text": "📚 Fuentes: No disponibles.",
                "retrieved_chunks": [],
                "used_context_chunks": [],
                "prompt": "",
                "latency_ms": 0,
                "status": "error"
            }

    def reset_chat(self, chat_id: int) -> Dict[str, Any]:
        """
        Borra la memoria conversacional de un chat específico.
        """
        try:
            self.memory.clear_history(chat_id)

            self.logger.log_event("chat_reset", {
                "chat_id": chat_id
            })

            return {
                "status": "success",
                "message": "Memoria conversacional reiniciada."
            }

        except Exception as e:
            self.logger.log_error(
                error_message=str(e),
                context={
                    "module": "chat_engine.reset_chat",
                    "chat_id": chat_id
                }
            )

            return {
                "status": "error",
                "message": "No se pudo reiniciar la conversación."
            }

    def health_check(self) -> Dict[str, Any]:
        """
        Verifica el estado general del motor conversacional.
        """
        try:
            retriever_stats = self.retriever.get_stats()
            generator_status = self.generator.health_check()

            return {
                "status": "ok" if generator_status["available"] else "degraded",
                "retriever": retriever_stats,
                "generator": generator_status
            }

        except Exception as e:
            self.logger.log_error(
                error_message=str(e),
                context={"module": "chat_engine.health_check"}
            )

            return {
                "status": "error",
                "error": str(e)
            }