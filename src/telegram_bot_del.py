import logging
import asyncio
from typing import Optional

from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters
)

from src.chat_engine import ChatEngine


class TelegramBot:
    """
    Bot de Telegram conectado al ChatEngine (LLM local como Llama3)
    """

    def __init__(self, token: str, chat_engine: ChatEngine, bot_name: str = "Chatbot RAG"):
        self.token = token
        self.chat_engine = chat_engine
        self.bot_name = bot_name
        self.app: Optional[Application] = None

        self._configure_logging()
        self._build_application()

    def _configure_logging(self) -> None:
        logging.basicConfig(
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            level=logging.INFO
        )
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.info("📌 Logging configurado correctamente")

    def _build_application(self) -> None:
        logging.info("🔧 Construyendo aplicación de Telegram...")
        self.app = Application.builder().token(self.token).build()

        # Comandos
        self.app.add_handler(CommandHandler("start", self.start_command))
        self.app.add_handler(CommandHandler("help", self.help_command))
        self.app.add_handler(CommandHandler("reset", self.reset_command))
        self.app.add_handler(CommandHandler("health", self.health_command))

        # Mensajes normales
        self.app.add_handler(
            MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_message)
        )

        logging.info("✅ Handlers de Telegram registrados correctamente")

    async def start_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        logging.info("📩 Comando /start recibido")
        welcome_text = (
            f"👋 Hola, soy *{self.bot_name}*.\n\n"
            "Estoy conectado a un sistema RAG con documentos indexados.\n"
            "Puedes hacerme preguntas sobre el contenido de los PDFs cargados.\n\n"
            "Comandos disponibles:\n"
            "/help - Ver ayuda\n"
            "/reset - Reiniciar memoria conversacional\n"
            "/health - Ver estado del sistema"
        )
        await update.message.reply_text(welcome_text, parse_mode="Markdown")

    async def help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        logging.info("📩 Comando /help recibido")
        help_text = (
            "📘 *Ayuda de uso*\n\n"
            "Puedes preguntarme cosas como:\n"
            "- ¿Cuál es el horario de soporte?\n"
            "- Resume el documento X\n"
            "- ¿Qué dice el PDF sobre garantías?\n"
            "- ¿Y eso aplica los sábados?\n\n"
            "Comandos:\n"
            "/start - Mensaje de bienvenida\n"
            "/help - Mostrar esta ayuda\n"
            "/reset - Borrar historial de esta conversación\n"
            "/health - Estado técnico del sistema"
        )
        await update.message.reply_text(help_text, parse_mode="Markdown")

    async def reset_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        logging.info("📩 Comando /reset recibido")
        chat_id = update.effective_chat.id
        result = self.chat_engine.reset_chat(chat_id)
        if result.get("status") == "success":
            await update.message.reply_text("🧠 Memoria conversacional reiniciada.")
        else:
            await update.message.reply_text("⚠️ No se pudo reiniciar la memoria.")

    async def health_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        logging.info("📩 Comando /health recibido")
        status = self.chat_engine.health_check()
        if status["status"] == "ok":
            retriever_docs = status["retriever"].get("num_docs", "N/D")
            model_name = status["generator"].get("model", "N/D")
            latency = status["generator"].get("latency_ms", "N/D")
            text = (
                "✅ *Estado del sistema: OK*\n\n"
                f"📚 Documentos/chunks indexados: `{retriever_docs}`\n"
                f"🤖 Modelo: `{model_name}`\n"
                f"⏱️ Latencia de prueba: `{latency} ms`"
            )
        elif status["status"] == "degraded":
            text = (
                "⚠️ *Estado del sistema: Degradado*\n\n"
                "El retriever parece estar disponible, pero el modelo local no respondió correctamente."
            )
        else:
            text = (
                "❌ *Estado del sistema: Error*\n\n"
                f"Detalle: `{status.get('error', 'desconocido')}`"
            )
        await update.message.reply_text(text, parse_mode="Markdown")

    async def handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """
        Maneja mensajes de texto normales usando asyncio.to_thread para llamadas bloqueantes
        """
        chat_id = update.effective_chat.id
        user_text = (update.message.text or "").strip()
        logging.info(f"📨 Mensaje recibido | chat_id={chat_id} | texto='{user_text}'")

        if not user_text:
            await update.message.reply_text("No recibí un mensaje válido.")
            return

        await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)

        try:
            # Ejecutar ChatEngine.ask en thread separado para no bloquear event loop
            result = await asyncio.to_thread(self.chat_engine.ask, chat_id, user_text)
            logging.info(f"🧠 Resultado ChatEngine: {result}")

            response_text = result.get("response", "No pude generar una respuesta.")
            sources_text = result.get("sources_text", "📚 Fuentes: No disponibles.")

            final_text = f"{response_text}\n\n{sources_text}"
            if len(final_text) > 4000:
                final_text = final_text[:3900] + "\n\n...[respuesta truncada]"

            await update.message.reply_text(final_text)
            logging.info("📤 Respuesta enviada a Telegram")

        except Exception as e:
            logging.error(f"❌ Error en handle_message: {e}", exc_info=True)
            await update.message.reply_text("⚠️ Ocurrió un error procesando tu mensaje.")

    def run(self) -> None:
        if not self.app:
            raise RuntimeError("La aplicación de Telegram no fue inicializada correctamente.")

        logging.info("🤖 Bot de Telegram en ejecución...")
        logging.info("📡 Esperando mensajes desde Telegram...")
        self.app.run_polling(drop_pending_updates=True)