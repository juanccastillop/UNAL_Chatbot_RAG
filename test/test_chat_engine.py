from src.memory import ConversationMemory
from src.retriever import Retriever
from src.generator import OllamaGenerator
from src.logger import ChatLogger
from src.chat_engine import ChatEngine

# 1. Componentes base
memory = ConversationMemory(max_messages=10)
logger = ChatLogger()

retriever = Retriever(
    index_path="storage/index.faiss",
    docs_path="storage/docs.json",
    embedding_model_name="intfloat/multilingual-e5-base",
    use_e5_format=True
)

generator = OllamaGenerator(model_name="llama3")

# 2. Motor principal
chat_engine = ChatEngine(
    retriever=retriever,
    generator=generator,
    memory=memory,
    logger=logger,
    retrieval_k=5,
    max_context_chunks=3,
    history_limit=6
)

# 3. Health check
print("=== HEALTH CHECK ===")
print(chat_engine.health_check())

# 4. Primera pregunta
print("\n=== PRIMERA PREGUNTA ===")
result1 = chat_engine.ask(
    chat_id=12345,
    question="¿Cuál es el horario de soporte?"
)
print(result1["response"])
print(result1["sources_text"])

# 5. Pregunta de seguimiento
print("\n=== PREGUNTA DE SEGUIMIENTO ===")
result2 = chat_engine.ask(
    chat_id=12345,
    question="¿Y los sábados?"
)
print(result2["response"])
print(result2["sources_text"])

# 6. Reset de memoria
print("\n=== RESET ===")
print(chat_engine.reset_chat(chat_id=12345))