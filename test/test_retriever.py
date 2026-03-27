from src.retriever import Retriever

retriever = Retriever(
    index_path="storage/index.faiss",
    docs_path="storage/docs.json",
    embedding_model_name="intfloat/multilingual-e5-base",
    use_e5_format=True
)

print("=== STATS ===")
print(retriever.get_stats())

question = "¿Cuál es el horario de soporte?"

print("\n=== SEARCH RESULTS ===")
results = retriever.search(question=question, k=5)

for r in results:
    print("-" * 60)
    print(f"RANK: {r['rank']}")
    print(f"SOURCE: {r['source']}")
    print(f"PAGE: {r['page']}")
    print(f"SCORE: {r['score']}")
    print(f"TEXT: {r['text'][:200]}")

print("\n=== BUILD CONTEXT ===")
context = retriever.build_context(results, max_chunks=3)
for c in context:
    print("-" * 60)
    print(f"{c['source']} | pág. {c['page']}")
    print(c['text'][:200])

print("\n=== HAS RELEVANT CONTEXT ===")
print(retriever.has_relevant_context(context))