import time
from typing import Dict, Any, List

from src.memory import ConversationMemory
from src.retriever import Retriever
from src.generator import OllamaGenerator
from src.prompts import build_rag_prompt, build_no_context_prompt
from src.logger import ChatLogger
from src.utils import format_sources_for_user


class ChatEngine:
    """
    Orquestador principal del chatbot RAG conversacional.

    Une:
    - memoria conversacional
    - retriever semántico
    - generación con LLM local
    - prompting controlado
    - logging
    - métricas experimentales para evaluación (Fase 3)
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
        """
        :param retriever: instancia de Retriever
        :param generator: instancia de OllamaGenerator
        :param memory: instancia de ConversationMemory
        :param logger: instancia de ChatLogger
        :param retrieval_k: cuántos chunks recuperar
        :param max_context_chunks: cuántos chunks usar realmente en prompt
        :param history_limit: cuántos mensajes recientes usar del historial
        """
        self.retriever = retriever
        self.generator = generator
        self.memory = memory
        self.logger = logger
        self.retrieval_k = retrieval_k
        self.max_context_chunks = max_context_chunks
        self.history_limit = history_limit

        self.no_answer_text = "No encontré esa información en los documentos disponibles."

    def ask(self, chat_id: int, question: str) -> Dict[str, Any]:
        """
        Procesa una pregunta completa del usuario usando pipeline RAG.

        :param chat_id: ID del chat
        :param question: pregunta del usuario
        :return: dict estructurado con respuesta y metadatos
        """
        total_start = time.time()
        question = (question or "").strip()

        if not question:
            return {
                "response": "No recibí una pregunta válida.",
                "sources_text": "📚 Fuentes: No disponibles.",
                "retrieved_chunks": [],
                "used_context_chunks": [],
                "prompt": "",
                "latency_ms": 0,
                "status": "error",
                "metrics": {
                    "retrieval_time_ms": 0,
                    "generation_time_ms": 0,
                    "prompt_chars": 0,
                    "response_chars": 0,
                    "retrieved_count": 0,
                    "used_context_count": 0,
                    "fallback_no_answer": False,
                    "empty_response_recovered": False
                }
            }

        try:
            # =====================================================
            # 1) Obtener historial conversacional
            # =====================================================
            conversation_history = self.memory.format_history(
                chat_id=chat_id,
                limit=self.history_limit
            )

            # =====================================================
            # 2) Retrieval semántico + medición
            # =====================================================
            retrieval_start = time.time()

            retrieved_chunks = self.retriever.search(
                question=question,
                k=self.retrieval_k,
                history_text=conversation_history
            )

            used_context_chunks = self.retriever.build_context(
                chunks=retrieved_chunks,
                max_chunks=self.max_context_chunks
            )

            retrieval_time_ms = int((time.time() - retrieval_start) * 1000)

            # =====================================================
            # 3) Decidir tipo de prompt
            # =====================================================
            has_context = self.retriever.has_relevant_context(used_context_chunks)

            if has_context:
                prompt = build_rag_prompt(
                    question=question,
                    context_chunks=used_context_chunks,
                    conversation_history=conversation_history,
                    max_chunks=self.max_context_chunks
                )
            else:
                prompt = build_no_context_prompt(
                    question=question,
                    conversation_history=conversation_history
                )

            prompt_chars = len(prompt)

            # =====================================================
            # 4) Generación con el LLM + medición
            # =====================================================
            generation_start = time.time()
            generation_result = self.generator.generate(prompt)
            generation_time_ms = int((time.time() - generation_start) * 1000)

            response_text = (generation_result.get("response") or "").strip()
            model_name = generation_result.get("model", "desconocido")
            generation_status = generation_result.get("status", "unknown")

            empty_response_recovered = False

            # fallback si el modelo devolvió vacío
            if not response_text:
                response_text = self.no_answer_text
                empty_response_recovered = True

            response_chars = len(response_text)

            fallback_no_answer = (
                response_text.strip().lower() == self.no_answer_text.strip().lower()
            )

            # =====================================================
            # 5) Actualizar memoria conversacional
            # =====================================================
            self.memory.add_message(chat_id, "user", question)
            self.memory.add_message(chat_id, "assistant", response_text)

            # =====================================================
            # 6) Formatear fuentes para usuario
            # =====================================================
            sources_text = format_sources_for_user(used_context_chunks)

            # =====================================================
            # 7) Métricas experimentales
            # =====================================================
            total_latency_ms = int((time.time() - total_start) * 1000)

            metrics = {
                "retrieval_time_ms": retrieval_time_ms, # Qué tan rápido recupera el sistema RAG la evidencia documental?
                "generation_time_ms": generation_time_ms, # Qué tan rápido genera la respuesta el modelo LLM local?
                "prompt_chars": prompt_chars, # Cuántos caracteres tiene el prompt final que se le envio al modelo?
                "response_chars": response_chars, # Cuántos caracteres tiene la respuesta generada por el modelo?
                "retrieved_count": len(retrieved_chunks), # Cuántos chunks recuperó el sistema RAG para una consulta?
                "used_context_count": len(used_context_chunks), # Cuántos chunks recuperados se usaron realmente en el prompt final?
                "fallback_no_answer": fallback_no_answer, # En cuántas ocasiones el modelo no pudo generar una respuesta y se tuvo que usar un mensaje de fallback indicando que no se encontró la información?
                "empty_response_recovered": empty_response_recovered, # En cuántas ocasiones el modelo generó una respuesta vacía y se tuvo que usar un mensaje de fallback indicando que no se encontró la información?
                "has_context": has_context # En qué porcentaje de las consultas el sistema RAG pudo recuperar contexto relevante para usar en el prompt? (métrica de efectividad del retriever)
            }

            # =====================================================
            # 8) Registrar logs
            # =====================================================
            self.logger.log_chat_interaction(
                chat_id=chat_id,
                user_question=question,
                bot_response=response_text,
                retrieved_chunks=retrieved_chunks,
                used_context_chunks=used_context_chunks,
                prompt=prompt,
                model_name=model_name,
                latency_ms=total_latency_ms,
                retrieval_k=self.retrieval_k,
                extra_metadata={
                    "generation_status": generation_status,
                    "history_used": conversation_history,
                    "metrics": metrics
                }
            )

            return {
                "response": response_text,
                "sources_text": sources_text,
                "retrieved_chunks": retrieved_chunks,
                "used_context_chunks": used_context_chunks,
                "prompt": prompt,
                "latency_ms": total_latency_ms,
                "model": model_name,
                "status": generation_status,
                "metrics": metrics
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
                "status": "error",
                "metrics": {
                    "retrieval_time_ms": 0,
                    "generation_time_ms": 0,
                    "prompt_chars": 0,
                    "response_chars": 0,
                    "retrieved_count": 0,
                    "used_context_count": 0,
                    "fallback_no_answer": False,
                    "empty_response_recovered": False
                }
            }

    def reset_chat(self, chat_id: int) -> Dict[str, Any]:
        """
        Borra la memoria conversacional de un chat específico.

        :param chat_id: ID del chat
        :return: resultado de la operación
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

        :return: dict con estado del sistema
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