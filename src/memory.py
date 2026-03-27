from typing import Dict, List, Optional


class ConversationMemory:
    """
    Memoria conversacional simple en RAM, separada por chat_id.
    Guarda mensajes recientes del usuario y del asistente.
    """

    def __init__(self, max_messages: int = 10):
        """
        :param max_messages: número máximo de mensajes guardados por chat.
                             Recomendado: entre 8 y 12.
        """
        self.max_messages = max_messages
        self.memory: Dict[int, List[Dict[str, str]]] = {}

    def add_message(self, chat_id: int, role: str, content: str) -> None:
        """
        Agrega un mensaje al historial de un chat.

        :param chat_id: ID del chat
        :param role: 'user' o 'assistant'
        :param content: contenido del mensaje
        """
        if role not in ("user", "assistant"):
            raise ValueError("role debe ser 'user' o 'assistant'")

        if not content or not content.strip():
            return

        if chat_id not in self.memory:
            self.memory[chat_id] = []

        self.memory[chat_id].append({
            "role": role,
            "content": content.strip()
        })

        # Mantener solo los últimos N mensajes
        if len(self.memory[chat_id]) > self.max_messages:
            self.memory[chat_id] = self.memory[chat_id][-self.max_messages:]

    def get_history(self, chat_id: int, limit: int = 6) -> List[Dict[str, str]]:
        """
        Devuelve los últimos mensajes de un chat.
        """
        if chat_id not in self.memory:
            return []

        return self.memory[chat_id][-limit:]

    def format_history(self, chat_id: int, limit: int = 6) -> str:
        """
        Devuelve el historial formateado como texto para usar en el prompt.
        """
        history = self.get_history(chat_id, limit=limit)

        if not history:
            return ""

        lines = []
        for msg in history:
            role_label = "Usuario" if msg["role"] == "user" else "Asistente"
            lines.append(f"{role_label}: {msg['content']}")

        return "\n".join(lines)

    def get_last_message_by_role(self, chat_id: int, role: str) -> Optional[str]:
        """
        Devuelve el contenido del último mensaje de un rol específico
        ('user' o 'assistant') dentro del chat.

        :param chat_id: ID del chat
        :param role: 'user' o 'assistant'
        :return: contenido del último mensaje encontrado o None
        """
        if role not in ("user", "assistant"):
            raise ValueError("role debe ser 'user' o 'assistant'")

        if chat_id not in self.memory:
            return None

        for msg in reversed(self.memory[chat_id]):
            if msg["role"] == role:
                return msg["content"]

        return None

    def get_last_user_message(self, chat_id: int) -> Optional[str]:
        """
        Devuelve el último mensaje del usuario.
        """
        return self.get_last_message_by_role(chat_id, "user")

    def get_last_assistant_message(self, chat_id: int) -> Optional[str]:
        """
        Devuelve la última respuesta del asistente.
        """
        return self.get_last_message_by_role(chat_id, "assistant")

    def clear_history(self, chat_id: int) -> None:
        """
        Borra el historial de un chat específico.
        """
        if chat_id in self.memory:
            del self.memory[chat_id]

    def get_all_memory(self) -> Dict[int, List[Dict[str, str]]]:
        """
        Devuelve toda la memoria (útil para debug).
        """
        return self.memory