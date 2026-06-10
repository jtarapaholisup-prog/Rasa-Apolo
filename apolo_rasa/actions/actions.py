from typing import Any, Text, Dict, List
from rasa_sdk import Action, Tracker
from rasa_sdk.executor import CollectingDispatcher
import requests
import random

MOTOR2_URL = "https://pretty-dingos-kiss.loca.lt/analizar"

def analizar(texto: str) -> tuple:
    try:
        resp = requests.post(MOTOR2_URL,
                           json={"texto": texto},
                           timeout=10)
        data = resp.json()
        return data["sentimiento"], data["emocion"], data["sentimiento_score"]
    except Exception:
        return "NEG", "others", 0.5


# ── PLANTILLAS TCC ────────────────────────────────────────────────────────────
# Fuentes: Fitzpatrick et al. (2017); Wang et al. (2025);
#          HEAR dataset — Gómez Rodarte (2024)

PLANTILLAS_ESTRES = {
    "fear": [
        "Entiendo que sientes miedo ante lo que tienes que enfrentar. "
        "El miedo a fallar en un examen es algo que muchos estudiantes "
        "hemos enfrentado — pero recuerda que el fracaso no define "
        "quién eres. ¿Qué curso te está generando más duda?",

        "La anticipación de un examen puede ser muy estresante. "
        "Confía en tus habilidades y en todo lo que has estudiado. "
        "¿Hay alguna estrategia de estudio que te haya funcionado antes?",

        "El miedo y la ansiedad antes de un parcial son muy comunes. "
        "La presión de obtener buenos resultados puede ser abrumadora. "
        "Pero recuerda que estás haciendo todo lo posible. "
        "¿Cuánto tiempo tienes para prepararte?",

        "Respiremos juntos: inhala 4 segundos, retén 4, exhala 4. "
        "¿Hay algo en particular del examen que te genere más miedo "
        "o es la importancia general lo que te pesa?",
    ],
    "sadness": [
        "Lamento que estés pasando por esto con tus estudios. "
        "Las dificultades académicas pueden afectarnos emocionalmente. "
        "Recuerda que no estás solo en esto. "
        "¿Quieres contarme qué está pasando específicamente?",

        "Siento que la situación académica te tiene muy bajoneado. "
        "A veces el estrés de los cursos puede ser agotador. "
        "¿Cuándo fue la última vez que pudiste descansar bien?",

        "No te desanimes — siempre hay oportunidades para aprender "
        "y mejorar. ¿Hay algo en lo que pueda ayudarte con respecto "
        "al curso que te está costando?",
    ],
    "anger": [
        "Entiendo tu frustración — la presión académica puede ser "
        "muy pesada. Es válido sentirte así. "
        "¿Qué es lo que más te está generando esta sensación?",

        "La rabia ante una situación académica injusta es completamente "
        "válida. A veces sentimos que damos todo y no es suficiente. "
        "¿Qué cambiarías de tu situación actual si pudieras?",
    ],
    "others": [
        "Veo que estás bajo mucha presión académica. "
        "Vamos paso a paso — no tienes que resolver todo ahora. "
        "¿Cuál es el tema más urgente que te preocupa?",

        "El estrés académico es real y válido. "
        "Recuerda que no estás solo — muchos estudiantes "
        "pasan por esto. ¿Qué es lo que más te pesa ahora mismo?",

        "Entiendo que tienes mucha presión encima. "
        "¿Qué tan cerca está el parcial que más te preocupa?",
    ],
}

PLANTILLAS_TRISTEZA = {
    "high": [
        "Lo que describes suena muy pesado. "
        "Quiero que sepas que tus sentimientos son válidos. "
        "A veces la tristeza puede ser abrumadora — "
        "¿hace cuánto tiempo te sientes así?",

        "Entiendo cómo puedes sentirte atrapado en ese ciclo. "
        "Esa sensación puede ser muy desesperante. "
        "Estoy aquí para escucharte. "
        "¿Quieres contarme qué está pasando?",

        "Noto que estás pasando por algo muy difícil. "
        "No tienes que cargarlo solo. "
        "¿Hay algo específico que haya detonado cómo te sientes hoy?",
    ],
    "low": [
        "Parece que estás pasando por un momento difícil. "
        "Estoy aquí para escucharte. ¿Qué está pasando hoy?",

        "A veces los días son simplemente muy pesados. "
        "¿Hay algo en particular que te esté afectando?",

        "El arrepentimiento y la tristeza son cosas que todos "
        "enfrentamos en algún momento. Pero recuerda que "
        "siempre hay espacio para las cosas buenas también. "
        "¿Quieres contarme un poco más?",
    ],
}

PLANTILLAS_MIEDO = {
    "fear": [
        "El miedo antes de un examen es completamente natural. "
        "Tu cuerpo está tratando de ayudarte a prepararte. "
        "¿Qué es exactamente lo que más te preocupa del examen?",

        "Sentir miedo no significa que no puedas hacerlo — "
        "significa que te importa. "
        "Has estudiado y te has preparado. Confía en eso. "
        "¿Cuánto has podido avanzar hasta ahora?",

        "La sensación de miedo profundo antes de recibir resultados "
        "es muy común entre estudiantes universitarios. "
        "Trata de recordar que has hecho tu mejor esfuerzo. "
        "¿Quieres que pensemos juntos en cómo prepararte mejor?",
    ],
    "others": [
        "Veo que el examen te está generando mucha presión. "
        "Es normal sentirse así. "
        "¿Qué parte del curso te genera más duda?",

        "Entiendo que estás preocupado por el examen. "
        "¿Cuánto tiempo tienes disponible para prepararte?",
    ],
}

PLANTILLAS_ANSIEDAD = [
    "El miedo a fallar en un examen es algo que muchos "
    "estudiantes hemos enfrentado. Recuerda que el fracaso "
    "no define quién eres. "
    "¿Hay algo en particular del examen que te genere más ansiedad?",

    "La ansiedad antes de los exámenes es muy comprensible. "
    "La presión de obtener buenos resultados puede ser abrumadora. "
    "¿Cuándo empezaste a sentirte así?",

    "Es normal sentir ansiedad al enfrentarse a algo muy importante. "
    "Confía en tu capacidad y no dudes en pedir ayuda. "
    "¿Tienes a alguien con quien estudiar o hablar?",

    "Respiremos juntos: inhala 4, retén 4, exhala 4. "
    "¿Te ayudó un poco? ¿Quieres contarme qué está pasando?",
]

PLANTILLAS_DESMOTIVACION = [
    "La desmotivación es algo que muchos estudiantes experimentan. "
    "No significa que no puedas lograrlo. "
    "¿Recuerdas qué te motivó a elegir esta carrera?",

    "A veces perdemos el rumbo temporalmente. Es normal. "
    "¿Hay algún curso o tema que todavía te genere algo de interés?",

    "La desmotivación puede ser una señal de agotamiento profundo. "
    "¿Cuándo fue la última vez que hiciste algo que disfrutaste "
    "fuera de la universidad?",

    "Entiendo que sientes que todo es muy cuesta arriba ahora mismo. "
    "¿Qué te imaginas haciendo en 5 años con tu carrera?",
]

PLANTILLAS_AGOTAMIENTO = [
    "El agotamiento es una señal de que tu cuerpo necesita descanso. "
    "¿Cuántas horas estás durmiendo por noche?",

    "Parece que llevas mucho tiempo sin poder descansar bien. "
    "¿Hay algo específico que te impida descansar?",

    "El cansancio crónico afecta todo — el estudio, el ánimo, "
    "la concentración. "
    "¿Cuándo fue la última vez que te sentiste descansado?",

    "Tu cuerpo te está mandando una señal importante. "
    "¿Puedes darte aunque sea una hora de descanso hoy?",
]

PLANTILLAS_SOLEDAD = [
    "Sentirse solo en la universidad es más común de lo que imaginas. "
    "¿Hay alguna actividad donde te gustaría conectar con otros?",

    "La soledad universitaria es real y muchos la sienten "
    "pero pocos lo dicen. "
    "¿Has tenido oportunidad de hablar con alguien de tu carrera?",

    "No estás solo en sentirte solo — suena paradójico pero es verdad. "
    "¿Hay algún compañero con quien te gustaría conectar más?",

    "A veces la universidad puede sentirse muy solitaria "
    "a pesar de estar rodeado de gente. "
    "¿Hay algo que te impida conectar con tus compañeros?",
]


# ── ACCIONES ──────────────────────────────────────────────────────────────────

class ActionRespuestaEstres(Action):
    def name(self) -> Text:
        return "action_respuesta_estres"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:

        mensaje = tracker.latest_message.get("text", "")
        sentimiento, emocion, score = analizar(mensaje)
        opciones = PLANTILLAS_ESTRES.get(emocion, PLANTILLAS_ESTRES["others"])
        dispatcher.utter_message(text=random.choice(opciones))
        return [{"event": "slot",
                 "name": "emocion_detectada",
                 "value": emocion}]


class ActionRespuestaTristeza(Action):
    def name(self) -> Text:
        return "action_respuesta_tristeza"

    def run(self, dispatcher, tracker, domain):
        mensaje = tracker.latest_message.get("text", "")
        sentimiento, emocion, score = analizar(mensaje)
        if score > 0.90:
            opciones = PLANTILLAS_TRISTEZA["high"]
        else:
            opciones = PLANTILLAS_TRISTEZA["low"]
        dispatcher.utter_message(text=random.choice(opciones))
        return [{"event": "slot",
                 "name": "emocion_detectada",
                 "value": emocion}]


class ActionRespuestaMiedo(Action):
    def name(self) -> Text:
        return "action_respuesta_miedo"

    def run(self, dispatcher, tracker, domain):
        mensaje = tracker.latest_message.get("text", "")
        sentimiento, emocion, score = analizar(mensaje)
        opciones = PLANTILLAS_MIEDO.get(emocion, PLANTILLAS_MIEDO["others"])
        dispatcher.utter_message(text=random.choice(opciones))
        return [{"event": "slot",
                 "name": "emocion_detectada",
                 "value": emocion}]



class ActionRespuestaDesmotivacion(Action):
    def name(self) -> Text:
        return "action_respuesta_desmotivacion"

    def run(self, dispatcher, tracker, domain):
        dispatcher.utter_message(text=random.choice(PLANTILLAS_DESMOTIVACION))
        return []


class ActionRespuestaAgotamiento(Action):
    def name(self) -> Text:
        return "action_respuesta_agotamiento"

    def run(self, dispatcher, tracker, domain):
        dispatcher.utter_message(text=random.choice(PLANTILLAS_AGOTAMIENTO))
        return []


class ActionRespuestaSoledad(Action):
    def name(self) -> Text:
        return "action_respuesta_soledad"

    def run(self, dispatcher, tracker, domain):
        dispatcher.utter_message(text=random.choice(PLANTILLAS_SOLEDAD))
        return []