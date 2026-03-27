import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

print("INICIANDO INDEXACIÓN...")

# 📌 Modelo embeddings
model = SentenceTransformer("BAAI/bge-base-en")

# 📁 Carpeta PDFs
DATA_PATH = "data"

# 📝 Docs manuales (los tuyos originales)
docs_manual = [
    "La empresa hace envíos en 24 horas",
    "El soporte es de lunes a viernes",
    "Puedes pedir reembolso en 30 días"
]

# 📄 Leer PDFs
def cargar_pdfs(path):
    textos = []
    if not os.path.exists(path):
        print("No existe carpeta data/, se omiten PDFs")
        return textos

    for archivo in os.listdir(path):
        if archivo.endswith(".pdf"):
            ruta = os.path.join(path, archivo)
            print(f"Leyendo {archivo}...")

            reader = PdfReader(ruta)
            texto = ""

            for page in reader.pages:
                contenido = page.extract_text()
                if contenido:
                    texto += contenido

            if texto.strip():
                textos.append(texto)

    return textos

# ✂️ Chunking
def chunk_text(texto, size=500, overlap=50):
    chunks = []
    for i in range(0, len(texto), size - overlap):
        chunk = texto[i:i + size]
        if chunk.strip():
            chunks.append(chunk)
    return chunks

# 🚀 Pipeline

# 1. PDFs
docs_pdf_raw = cargar_pdfs(DATA_PATH)

# 2. Convertir PDFs a chunks
docs_pdf = []
for texto in docs_pdf_raw:
    docs_pdf.extend(chunk_text(texto))

# 3. Combinar todo
docs = docs_manual + docs_pdf

print(f"Docs manuales: {len(docs_manual)}")
print(f"Chunks PDF: {len(docs_pdf)}")
print(f"Total docs: {len(docs)}")

# 🧠 Embeddings
print("Generando embeddings...")
embeddings = model.encode(docs, show_progress_bar=True)

# 📦 FAISS
dim = len(embeddings[0])
index = faiss.IndexFlatL2(dim)
index.add(np.array(embeddings).astype("float32"))

# 💾 Guardar
faiss.write_index(index, "index.faiss")

with open("docs.txt", "w", encoding="utf-8") as f:
    for d in docs:
        f.write(d.replace("\n", " ") + "\n")

print("INDEXACIÓN COMPLETADA ✅")