import os
import sys
from dotenv import load_dotenv

from src.memory import ConversationMemory
from src.retriever import Retriever
from src.generator import OllamaGenerator
from src.logger import ChatLogger
from src.chat_engine import ChatEngine
from src.telegram_bot import TelegramBot


def build_config() -> dict:
    """
    Carga configuración desde variables de entorno.
    """
    load_dotenv(override=True)
    print(os.getenv("TELEGRAM_TOKEN"))

    config = {
        "telegram_token": os.getenv("TELEGRAM_TOKEN", "").strip(),
        "ollama_model": os.getenv("OLLAMA_MODEL", "llama3").strip(),
        "ollama_url": os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate").strip(),
        "index_path": os.getenv("INDEX_PATH", "storage/index.faiss").strip(),
        "docs_path": os.getenv("DOCS_PATH", "storage/docs.json").strip(),
        "embedding_model": os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-base").strip(),
        "retrieval_k": int(os.getenv("RETRIEVAL_K", "5")),
        "max_context_chunks": int(os.getenv("MAX_CONTEXT_CHUNKS", "3")),
        "history_limit": int(os.getenv("HISTORY_LIMIT", "6")),
        "memory_max_messages": int(os.getenv("MEMORY_MAX_MESSAGES", "10")),
        "bot_name": os.getenv("BOT_NAME", "Chatbot RAG").strip(),
        "log_dir": os.getenv("LOG_DIR", "logs").strip(),
        "log_file": os.getenv("LOG_FILE", "chat_logs.jsonl").strip()
    }

    return config


def validate_config(config: dict, require_telegram: bool = True) -> None:
    """
    Valida configuración mínima obligatoria.
    """
    if require_telegram and not config["telegram_token"]:
        raise ValueError("No se encontró TELEGRAM_TOKEN en las variables de entorno.")

    if not config["index_path"]:
        raise ValueError("INDEX_PATH no está configurado.")

    if not config["docs_path"]:
        raise ValueError("DOCS_PATH no está configurado.")


def initialize_system(config: dict):
    """
    Inicializa todos los componentes del sistema.
    """
    print("🔧 Inicializando componentes...")

    # 1. Memoria
    memory = ConversationMemory(max_messages=config["memory_max_messages"])

    # 2. Logger
    logger = ChatLogger(
        log_dir=config["log_dir"],
        filename=config["log_file"]
    )

    # 3. Retriever
    retriever = Retriever(
        index_path=config["index_path"],
        docs_path=config["docs_path"],
        embedding_model_name=config["embedding_model"],
        use_e5_format=True
    )

    # 4. Generator
    generator = OllamaGenerator(
        model_name=config["ollama_model"],
        base_url=config["ollama_url"],
        timeout=300
    )

    # 5. ChatEngine
    chat_engine = ChatEngine(
        retriever=retriever,
        generator=generator,
        memory=memory,
        logger=logger,
        retrieval_k=config["retrieval_k"],
        max_context_chunks=config["max_context_chunks"],
        history_limit=config["history_limit"]
    )

    # 6. Health check inicial
    system_status = chat_engine.health_check()

    logger.log_startup({
        "config": {
            "ollama_model": config["ollama_model"],
            "index_path": config["index_path"],
            "docs_path": config["docs_path"],
            "embedding_model": config["embedding_model"],
            "retrieval_k": config["retrieval_k"],
            "max_context_chunks": config["max_context_chunks"],
            "history_limit": config["history_limit"]
        },
        "health_check": system_status
    })

    print("✅ Componentes inicializados correctamente.")
    print(f"📚 Docs/chunks indexados: {system_status.get('retriever', {}).get('num_docs', 'N/D')}")
    print(f"🤖 Modelo local: {config['ollama_model']}")
    print(f"📄 Logs: {logger.get_log_path()}")

    return chat_engine, system_status, logger


def run_cli(chat_engine: ChatEngine):
    """
    Ejecuta un modo consola local para pruebas rápidas.
    """
    print("\n🧪 MODO CONSOLA ACTIVO")
    print("Escribe tus preguntas. Usa 'salir' para terminar y '/reset' para limpiar memoria.\n")

    chat_id = 999999  # chat ficticio para pruebas locales

    while True:
        try:
            user_input = input("👤 Tú: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ("salir", "exit", "quit"):
                print("👋 Cerrando modo consola.")
                break

            if user_input.lower() == "/reset":
                result = chat_engine.reset_chat(chat_id)
                print(f"🤖 Bot: {result['message']}\n")
                continue

            result = chat_engine.ask(chat_id=chat_id, question=user_input)

            print(f"\n🤖 Bot: {result['response']}")
            print(result["sources_text"])
            print()

        except KeyboardInterrupt:
            print("\n👋 Cerrando modo consola.")
            break
        except Exception as e:
            print(f"❌ Error en modo consola: {e}")


def run_telegram(config: dict, chat_engine: ChatEngine):
    """
    Ejecuta el bot de Telegram.
    """
    telegram_bot = TelegramBot(
        token=config["telegram_token"],
        chat_engine=chat_engine,
        bot_name=config["bot_name"]
    )

    telegram_bot.run()


def main():
    """
    Punto de entrada principal.
    """
    print("🚀 Iniciando sistema de chatbot RAG...")

    try:
        cli_mode = "--cli" in sys.argv

        # 1. Config
        config = build_config()
        validate_config(config, require_telegram=not cli_mode)

        # 2. Inicialización
        chat_engine, system_status, logger = initialize_system(config)

        # 3. Estado general
        if system_status["status"] == "ok":
            print("✅ Sistema listo.")
        elif system_status["status"] == "degraded":
            print("⚠️ Sistema iniciado, pero el modelo local no respondió correctamente.")
        else:
            print("⚠️ Sistema iniciado con advertencias.")

        # 4. Ejecutar modo correspondiente
        if cli_mode:
            run_cli(chat_engine)
        else:
            run_telegram(config, chat_engine)

    except Exception as e:
        print(f"❌ Error fatal al iniciar el sistema: {e}")


if __name__ == "__main__":
    main()