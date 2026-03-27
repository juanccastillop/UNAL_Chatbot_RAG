print("INICIANDO BOT...")

import os
import faiss
import numpy as np
import requests
import asyncio
from sentence_transformers import SentenceTransformer
from telegram import Update
from telegram.ext import ApplicationBuilder, MessageHandler, filters, ContextTypes

# Embeddings
embed_model = SentenceTransformer("BAAI/bge-base-en")

# Cargar datos
index = faiss.read_index("index.faiss")
docs = open("docs.txt", encoding="utf-8").read().splitlines()
print("Dimensión index:", index.d)

# Buscar contexto
def buscar_contexto(pregunta, k=2):
    emb = embed_model.encode([pregunta])
    print("Dim embedding:", len(emb[0]))
    D, I = index.search(np.array(emb).astype("float32"), k)
    return [docs[i] for i in I[0]]

# Llamar a Ollama
def preguntar_llama(prompt):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3",
            "prompt": prompt,
            "stream": False
        }
    )
    return response.json()["response"]

# Handler Telegram
async def responder(update: Update, context: ContextTypes.DEFAULT_TYPE):
    pregunta = update.message.text

    contexto = buscar_contexto(pregunta)

    prompt = f"""
Responde usando SOLO el contexto.

Incluye la fuente (PDF) si está disponible.

Contexto:
{contexto}

Pregunta: {pregunta}
"""

    respuesta = preguntar_llama(prompt)

    await update.message.reply_text(respuesta)

#Control si el Token está vacío
token = os.getenv("TELEGRAM_TOKEN")

if not token:
    raise ValueError("No se encontró TELEGRAM_TOKEN")

#Bot
app = ApplicationBuilder().token(token).build()
app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, responder))

#print("Bot local corriendo...")
#app.run_polling()

async def main():
    print("Bot local corriendo...")
    await app.run_polling()

if __name__ == "__main__":
    print("Bot local corriendo...")
    app.run_polling(close_loop=False)