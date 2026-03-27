import os
import json
from datetime import datetime
from typing import Dict, Any, List, Optional


class ChatLogger:
    """
    Logger simple para registrar interacciones del chatbot en archivos JSONL.
    Cada línea del archivo es un JSON independiente.
    """

    def __init__(self, log_dir: str = "logs", filename: str = "chat_logs.jsonl"):
        """
        :param log_dir: carpeta donde se guardan los logs
        :param filename: nombre del archivo principal de logs
        """
        self.log_dir = log_dir
        self.filename = filename
        self.log_path = os.path.join(self.log_dir, self.filename)

        self._ensure_log_dir()

    def _ensure_log_dir(self) -> None:
        """
        Crea la carpeta de logs si no existe.
        """
        os.makedirs(self.log_dir, exist_ok=True)

    def _timestamp(self) -> str:
        """
        Devuelve timestamp ISO legible.

        :return: timestamp string
        """
        return datetime.now().isoformat(timespec="seconds")

    def log_event(self, event_type: str, data: Dict[str, Any]) -> None:
        """
        Registra un evento genérico en el archivo JSONL.

        :param event_type: tipo de evento (ej. "chat_interaction", "error", "startup")
        :param data: datos del evento
        """
        record = {
            "timestamp": self._timestamp(),
            "event_type": event_type,
            "data": data
        }

        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def log_chat_interaction(
        self,
        chat_id: int,
        user_question: str,
        bot_response: str,
        retrieved_chunks: Optional[List[Dict[str, Any]]] = None,
        used_context_chunks: Optional[List[Dict[str, Any]]] = None,
        prompt: str = "",
        model_name: str = "",
        latency_ms: int = 0,
        retrieval_k: int = 0,
        extra_metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Registra una interacción completa del chatbot.

        :param chat_id: ID del chat
        :param user_question: pregunta del usuario
        :param bot_response: respuesta generada
        :param retrieved_chunks: chunks recuperados por el retriever
        :param used_context_chunks: chunks realmente usados en el prompt
        :param prompt: prompt enviado al modelo
        :param model_name: nombre del modelo usado
        :param latency_ms: latencia de generación
        :param retrieval_k: cantidad de resultados recuperados
        :param extra_metadata: metadatos adicionales opcionales
        """
        data = {
            "chat_id": chat_id,
            "user_question": user_question,
            "bot_response": bot_response,
            "retrieved_chunks": retrieved_chunks or [],
            "used_context_chunks": used_context_chunks or [],
            "prompt": prompt,
            "model_name": model_name,
            "latency_ms": latency_ms,
            "retrieval_k": retrieval_k,
            "extra_metadata": extra_metadata or {}
        }

        self.log_event("chat_interaction", data)

    def log_error(
        self,
        error_message: str,
        context: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Registra un error del sistema.

        :param error_message: mensaje del error
        :param context: información adicional útil
        """
        data = {
            "error_message": error_message,
            "context": context or {}
        }

        self.log_event("error", data)

    def log_startup(
        self,
        components_status: Dict[str, Any]
    ) -> None:
        """
        Registra el estado del sistema al iniciar.

        :param components_status: estado de componentes (retriever, generator, etc.)
        """
        self.log_event("startup", components_status)

    def log_retrieval_only(
        self,
        chat_id: int,
        user_question: str,
        retrieved_chunks: List[Dict[str, Any]],
        history_used: str = ""
    ) -> None:
        """
        Registra solo la parte de retrieval (útil para análisis/debug).

        :param chat_id: ID del chat
        :param user_question: pregunta del usuario
        :param retrieved_chunks: resultados recuperados
        :param history_used: historial usado en la consulta
        """
        data = {
            "chat_id": chat_id,
            "user_question": user_question,
            "retrieved_chunks": retrieved_chunks,
            "history_used": history_used
        }

        self.log_event("retrieval_debug", data)

    def get_log_path(self) -> str:
        """
        Devuelve la ruta del archivo principal de logs.

        :return: ruta del log
        """
        return self.log_path