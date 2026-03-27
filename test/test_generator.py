from src.generator import OllamaGenerator

generator = OllamaGenerator(model_name="llama3")

print("=== HEALTH CHECK ===")
health = generator.health_check()
print(health)

print("\n=== GENERATE TEST ===")
prompt = "Responde únicamente con esta frase: Hola, prueba exitosa."
result = generator.generate(prompt)
print(result)