from src.memory import ConversationMemory
from src.retriever import Retriever
from src.generator import OllamaGenerator
from src.logger import ChatLogger
from src.chat_engine import ChatEngine


def main():
    print("=== INICIANDO TEST LOCAL DEL CHAT ENGINE ===")

    # 1. Componentes
    memory = ConversationMemory(max_messages=10)
    logger = ChatLogger()

    retriever = Retriever(
        index_path="storage/index.faiss",
        docs_path="storage/docs.json",
        embedding_model_name="intfloat/multilingual-e5-base",
        use_e5_format=True
    )

    generator = OllamaGenerator(
        model_name="llama3",
        base_url="http://localhost:11434/api/generate",
        timeout=120
    )

    chat_engine = ChatEngine(
        retriever=retriever,
        generator=generator,
        memory=memory,
        logger=logger,
        retrieval_k=5,
        max_context_chunks=3,
        history_limit=6
    )

    # 2. Health check
    print("\n=== HEALTH CHECK ===")
    print(chat_engine.health_check())

    # 3. Pregunta de prueba
    print("\n=== PREGUNTA 1 ===")
    result1 = chat_engine.ask(
        chat_id=999,
        question="¿De qué tratan los documentos?"
    )
    print("\nRESPUESTA:")
    print(result1["response"])
    print("\nFUENTES:")
    print(result1["sources_text"])

    # 4. Seguimiento conversacional
    print("\n=== PREGUNTA 2 ===")
    result2 = chat_engine.ask(
        chat_id=999,
        question="¿Puedes resumirlo mejor?"
    )
    print("\nRESPUESTA:")
    print(result2["response"])
    print("\nFUENTES:")
    print(result2["sources_text"])


if __name__ == "__main__":
    main()