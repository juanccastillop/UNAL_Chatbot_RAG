from src.memory import ConversationMemory

memory = ConversationMemory(max_messages=10)

chat_id = 12345

memory.add_message(chat_id, "user", "¿Cuál es el horario?")
memory.add_message(chat_id, "assistant", "El horario es de lunes a viernes.")
memory.add_message(chat_id, "user", "¿Y los sábados?")

print("=== HISTORIAL RAW ===")
print(memory.get_history(chat_id))

print("\n=== HISTORIAL FORMATEADO ===")
print(memory.format_history(chat_id))

print("\n=== BORRANDO HISTORIAL ===")
memory.clear_history(chat_id)
print(memory.get_history(chat_id))