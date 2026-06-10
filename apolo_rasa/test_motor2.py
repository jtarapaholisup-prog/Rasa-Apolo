from pysentimiento import create_analyzer

# Cargar los dos modelos
print("Cargando Motor 2 - pysentimiento...")
sentiment_analyzer = create_analyzer(task="sentiment", lang="es")
emotion_analyzer   = create_analyzer(task="emotion",   lang="es")
print("Motor 2 listo.")

# Frases de prueba en español peruano universitario
frases = [
    "estoy muy estresado con los parciales",
    "tengo miedo de jalar el curso",
    "me siento muy triste y solo",
    "me fue bien en el examen estoy feliz",
    "a qué hora atiende bienestar",
    "no tengo ganas de estudiar para nada",
    "estoy agotado no dormí nada anoche",
    "siento mucha ansiedad por la exposición",
]

print("\n=== RESULTADOS MOTOR 2 ===\n")
for frase in frases:
    sent = sentiment_analyzer.predict(frase)
    emot = emotion_analyzer.predict(frase)

    print(f"FRASE     : {frase}")
    print(f"Sentimiento: {sent.output} "
          f"(confianza: {max(sent.probas.values()):.2f})")
    print(f"Emoción   : {emot.output} "
          f"(confianza: {max(emot.probas.values()):.2f})")
    print()