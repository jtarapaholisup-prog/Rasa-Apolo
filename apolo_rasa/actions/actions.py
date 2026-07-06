import json
import logging
import os
import random
import re
from typing import Any, Text, Dict, List, Optional, Tuple

import requests
from rasa_sdk import Action, Tracker
from rasa_sdk.events import ActionExecuted, SessionStarted, SlotSet
from rasa_sdk.executor import CollectingDispatcher

logger = logging.getLogger(__name__)

# Solo se usan como fallback (ver analizar()) — el flujo normal recibe esto
# precalculado en el metadata del webhook que envía el backend FastAPI.
MOTOR2_URL = os.environ.get("MOTOR2_URL", "http://localhost:8000/motor2/analizar")
INTERNAL_API_SECRET = os.environ.get("INTERNAL_API_SECRET", "")


def analizar(tracker: Tracker) -> Tuple[str, str, float]:
    """Sentimiento/emoción del último mensaje del usuario.

    Primero intenta leer el resultado que FastAPI ya calculó y adjuntó como
    metadata del webhook (services/nlp.py) — evita correr el modelo de
    Motor 2 dos veces por mensaje. Solo si falta (p. ej. probando con
    `rasa shell` sin pasar por FastAPI) cae al llamado HTTP a /motor2/analizar.
    """
    metadata = tracker.latest_message.get("metadata") or {}
    if "sentimiento" in metadata and "emocion" in metadata:
        return (
            metadata.get("sentimiento", "NEU"),
            metadata.get("emocion", "others"),
            float(metadata.get("sentimiento_score", 0.5)),
        )

    mensaje = tracker.latest_message.get("text", "")
    try:
        resp = requests.post(
            MOTOR2_URL,
            json={"texto": mensaje},
            headers={"X-Internal-Token": INTERNAL_API_SECRET},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["sentimiento"], data["emocion"], data["sentimiento_score"]
    except Exception as exc:
        logger.warning("Error llamando a Motor 2 (%s): %s — usando valores por defecto.", MOTOR2_URL, exc)
        return "NEG", "others", 0.5


def obtener_user_context(tracker: Tracker) -> Optional[Dict[str, Any]]:
    """Contexto de personalización (nombre, cursos en riesgo, horario, ánimo
    reciente) adjuntado por FastAPI — ver services/personalization_context.py."""
    metadata = tracker.latest_message.get("metadata") or {}
    return metadata.get("user_context")


def _texto_cursos_riesgo(ctx: Dict[str, Any]) -> str:
    nombres = ctx.get("courses_at_risk_names") or []
    if not nombres:
        return ""
    if len(nombres) == 1:
        return nombres[0]
    return ", ".join(nombres[:-1]) + f" y {nombres[-1]}"


def _texto_proxima_clase(ctx: Dict[str, Any]) -> str:
    nc = ctx.get("next_class")
    if not nc:
        return ""
    minutos = nc.get("minutes_until")
    if minutos is None or minutos <= 0:
        return ""
    if minutos < 60:
        return f"tienes {nc['name']} en {minutos} minutos"
    horas = minutos // 60
    if horas < 6:
        return f"tienes {nc['name']} en {horas} hora{'s' if horas != 1 else ''}"
    return ""  # falta demasiado, no es lo más relevante ahora


def _texto_ultimo_animo(ctx: Dict[str, Any]) -> str:
    lc = ctx.get("last_check_in")
    if not lc:
        return ""
    dias = lc.get("days_ago", 999)
    if dias > 7:
        return ""  # muy viejo, ya no es relevante traerlo de vuelta
    cuando = "hoy" if dias == 0 else ("ayer" if dias == 1 else f"hace {dias} días")
    emocion = (lc.get("emotion_label") or "").lower()
    return f"la última vez ({cuando}) me dijiste que te sentías {emocion}" if emocion else ""


def personalizar(tracker: Tracker, tipo: str) -> str:
    """Como máximo UNA frase corta de personalización, elegida por prioridad
    según el tipo de respuesta — para no apilar varios datos y sonar a checklist.

    tipo='academico': prioriza el curso en riesgo, luego la próxima clase.
    tipo='emocional' : prioriza la continuidad con el último check-in reciente.
    """
    ctx = obtener_user_context(tracker)
    if not ctx:
        return ""

    if tipo == "academico":
        cursos = _texto_cursos_riesgo(ctx)
        if cursos:
            return f" Sé que estás llevando {cursos} y que está en riesgo — vamos paso a paso."
        proxima = _texto_proxima_clase(ctx)
        if proxima:
            return f" Por cierto, {proxima}."
        return ""

    animo = _texto_ultimo_animo(ctx)
    if animo:
        return f" {animo[0].upper()}{animo[1:]}, ¿esto viene de los mismos días?"
    return ""


_FRASES_CONTINUIDAD = [
    "Veo que esto sigue pesándote. ",
    "Seguimos con esto, está bien. ",
    "Noto que continúas con lo mismo. ",
]


def frase_continuidad(tracker: Tracker, tipo: str) -> str:
    """Si el turno anterior fue del mismo tipo (académico/emocional), antepone
    una frase corta que reconoce la continuidad en vez de empezar de cero.
    Usa el slot `ultimo_tema` — no requiere reentrenar políticas de diálogo.
    """
    anterior = tracker.get_slot("ultimo_tema")
    if anterior and anterior == tipo:
        return random.choice(_FRASES_CONTINUIDAD)
    return ""


# ── HORARIO DE ESTUDIO POR CHAT ────────────────────────────────────────────────
# Rasa solo PROPONE (calcula huecos reales o usa lo que el usuario pidió);
# la escritura real en class_schedules la hace el backend (chat.py), con el
# caller_id ya verificado por JWT — ver services/nlp.py (clave "custom" de
# la respuesta del webhook) y services/schedule_sync.py.

_NOMBRES_DIA = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
_INICIO_DIA_MIN = 8 * 60    # 8:00am
_FIN_DIA_MIN = 21 * 60      # 9:00pm
_DURACION_BLOQUE_MIN = 90   # bloque de estudio de 1.5h


def _debe_ofrecer_horario(ctx: Optional[Dict[str, Any]]) -> bool:
    """Solo ofrece armar un horario si hay un curso en riesgo Y ya hay
    horario de clases registrado — si no, la propuesta no tendría con qué
    trabajar."""
    if not ctx:
        return False
    return bool(ctx.get("courses_at_risk_names")) and bool(ctx.get("weekly_schedule"))


def _formatear_hora(minutos: int) -> str:
    return f"{minutos // 60:02d}:{minutos % 60:02d}"


def _minutos(hora_texto: str) -> Optional[int]:
    partes = hora_texto.split(":")
    try:
        return int(partes[0]) * 60 + int(partes[1])
    except (ValueError, IndexError):
        return None


def _parsear_hora_usuario(texto: str) -> Optional[str]:
    """Convierte texto libre ("5pm", "a las 5", "17:00", "5 de la tarde")
    a formato HH:MM de 24 horas. Es una heurística, no un parser robusto —
    para casos ambiguos asume horario de estudio típico (tarde/noche)."""
    texto = texto.lower().strip()

    m = re.search(r"(\d{1,2}):(\d{2})", texto)
    if m:
        return f"{int(m.group(1)):02d}:{m.group(2)}"

    m = re.search(r"(\d{1,2})\s?(am|pm)", texto)
    if m:
        hora = int(m.group(1)) % 12
        if m.group(2) == "pm":
            hora += 12
        return f"{hora:02d}:00"

    m = re.search(r"(\d{1,2})\s*de la (mañana|tarde|noche)", texto)
    if m:
        hora = int(m.group(1)) % 12
        if m.group(2) in ("tarde", "noche"):
            hora += 12
        return f"{hora:02d}:00"

    m = re.search(r"(?:a las|las)\s*(\d{1,2})", texto)
    if m:
        hora = int(m.group(1))
        if 1 <= hora <= 7:  # ambiguo sin am/pm — asumimos tarde, uso típico de estudio
            hora += 12
        return f"{hora % 24:02d}:00"

    return None


def _parsear_duracion_usuario(texto: str) -> Optional[int]:
    """Convierte texto libre de duración ("2 horas", "una hora y media",
    "90 minutos") a minutos enteros. Retorna None si no puede parsear."""
    texto = texto.lower().strip()
    NUM_PALABRAS = {"una": 1, "un": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5}

    m = re.search(r"(\d+|una?|dos|tres|cuatro|cinco)\s*horas?", texto)
    if m:
        raw = m.group(1)
        horas = NUM_PALABRAS.get(raw) or int(raw)
        extra = 30 if re.search(r"y\s*media", texto) else (15 if re.search(r"y\s*cuarto", texto) else 0)
        m2 = re.search(r"(\d+)\s*minutos?", texto)
        extra = int(m2.group(1)) if m2 else extra
        return horas * 60 + extra

    m = re.search(r"(\d+)\s*minutos?", texto)
    if m:
        return int(m.group(1))

    if re.search(r"media\s*hora", texto):
        return 30

    return None


def _encontrar_hueco_en_dia(
    weekly_schedule: List[Dict[str, Any]],
    dia: int,
    duracion_min: int = _DURACION_BLOQUE_MIN,
) -> Optional[Dict[str, Any]]:
    """Busca el primer bloque libre de `duracion_min` en el día indicado.
    Si no encuentra en ese día, devuelve None (el llamador decide si expande
    a toda la semana)."""
    ocupado = sorted(
        ((_minutos(c["start_time"]), _minutos(c["end_time"]))
         for c in weekly_schedule
         if c["day"] == dia
         and _minutos(c["start_time"]) is not None
         and _minutos(c["end_time"]) is not None),
    )
    cursor = _INICIO_DIA_MIN
    for inicio, fin in ocupado:
        if inicio is not None and fin is not None:
            if inicio - cursor >= duracion_min:
                return {"day": dia, "start": cursor, "end": cursor + duracion_min}
            cursor = max(cursor, fin)
    if _FIN_DIA_MIN - cursor >= duracion_min:
        return {"day": dia, "start": cursor, "end": cursor + duracion_min}
    return None


def _encontrar_hueco(
    weekly_schedule: List[Dict[str, Any]],
    duracion_min: int = _DURACION_BLOQUE_MIN,
) -> Optional[Dict[str, Any]]:
    """Busca un bloque libre de `duracion_min` entre 8am y 9pm, priorizando
    días que ya tienen clases (más fácil de recordar que un día suelto)."""
    por_dia: Dict[int, List[Tuple[int, int]]] = {d: [] for d in range(7)}
    for c in weekly_schedule:
        inicio = _minutos(c["start_time"])
        fin = _minutos(c["end_time"])
        if inicio is not None and fin is not None:
            por_dia[c["day"]].append((inicio, fin))

    dias_con_clases = [d for d, bloques in por_dia.items() if bloques]
    orden_dias = dias_con_clases + [d for d in range(7) if d not in dias_con_clases]

    for dia in orden_dias:
        ocupado = sorted(por_dia[dia])
        cursor = _INICIO_DIA_MIN
        for inicio, fin in ocupado:
            if inicio - cursor >= duracion_min:
                return {"day": dia, "start": cursor, "end": cursor + duracion_min}
            cursor = max(cursor, fin)
        if _FIN_DIA_MIN - cursor >= duracion_min:
            return {"day": dia, "start": cursor, "end": cursor + duracion_min}

    return None


def _nombre_bloque_estudio(ctx: Dict[str, Any]) -> str:
    cursos = ctx.get("courses_at_risk_names") or []
    return f"Estudio: {cursos[0]}" if cursos else "Estudio"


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


# ── SESIÓN ────────────────────────────────────────────────────────────────────

class ActionSessionStart(Action):
    """Sobreescribe el inicio de sesión por defecto de Rasa para llenar los
    slots de personalización desde metadata.user_context (ver nlp.py)."""

    def name(self) -> Text:
        return "action_session_start"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:

        events: List[Dict[Text, Any]] = [SessionStarted()]

        # OJO: aquí NO se puede usar tracker.latest_message.get("metadata") —
        # action_session_start corre ANTES de que el mensaje que la dispara
        # quede registrado como evento en el tracker (no hay "pasado" todavía).
        # Rasa expone esos datos en el slot especial "session_started_metadata".
        session_metadata = tracker.get_slot("session_started_metadata") or {}
        ctx = session_metadata.get("user_context")
        if ctx:
            nombre = ctx.get("first_name")
            events.append(SlotSet("nombre", f" {nombre}" if nombre else ""))
            events.append(SlotSet("carrera", ctx.get("career") or ""))
            events.append(SlotSet("ciclo", str(ctx["cycle"]) if ctx.get("cycle") else ""))
            events.append(SlotSet("cursos_riesgo", _texto_cursos_riesgo(ctx)))
            events.append(SlotSet("proxima_clase", _texto_proxima_clase(ctx)))
            events.append(SlotSet("ultimo_animo", _texto_ultimo_animo(ctx)))

        events.append(ActionExecuted("action_listen"))
        return events


# ── ACCIONES ──────────────────────────────────────────────────────────────────

class ActionRespuestaEstres(Action):
    def name(self) -> Text:
        return "action_respuesta_estres"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:

        sentimiento, emocion, score = analizar(tracker)
        opciones = PLANTILLAS_ESTRES.get(emocion, PLANTILLAS_ESTRES["others"])
        respuesta = (
            frase_continuidad(tracker, "academico")
            + random.choice(opciones)
            + personalizar(tracker, "academico")
        )
        events: List[Dict[Text, Any]] = [
            {"event": "slot", "name": "emocion_detectada", "value": emocion},
            {"event": "slot", "name": "ultimo_tema", "value": "academico"},
        ]
        if _debe_ofrecer_horario(obtener_user_context(tracker)):
            respuesta += (
                " Por cierto, noto que ya tienes tu horario de clases "
                "registrado — puedo ayudarte a organizar tiempos de estudio si quieres."
            )
            events.append({"event": "active_loop", "name": "ofrecer_horario_form"})
        dispatcher.utter_message(text=respuesta)
        return events


class ActionRespuestaTristeza(Action):
    def name(self) -> Text:
        return "action_respuesta_tristeza"

    def run(self, dispatcher, tracker, domain):
        sentimiento, emocion, score = analizar(tracker)
        if score > 0.90:
            opciones = PLANTILLAS_TRISTEZA["high"]
        else:
            opciones = PLANTILLAS_TRISTEZA["low"]
        respuesta = (
            frase_continuidad(tracker, "emocional")
            + random.choice(opciones)
            + personalizar(tracker, "emocional")
        )
        dispatcher.utter_message(text=respuesta)
        return [
            {"event": "slot", "name": "emocion_detectada", "value": emocion},
            {"event": "slot", "name": "ultimo_tema", "value": "emocional"},
        ]


class ActionRespuestaMiedo(Action):
    def name(self) -> Text:
        return "action_respuesta_miedo"

    def run(self, dispatcher, tracker, domain):
        sentimiento, emocion, score = analizar(tracker)
        opciones = PLANTILLAS_MIEDO.get(emocion, PLANTILLAS_MIEDO["others"])
        respuesta = (
            frase_continuidad(tracker, "academico")
            + random.choice(opciones)
            + personalizar(tracker, "academico")
        )
        events: List[Dict[Text, Any]] = [
            {"event": "slot", "name": "emocion_detectada", "value": emocion},
            {"event": "slot", "name": "ultimo_tema", "value": "academico"},
        ]
        if _debe_ofrecer_horario(obtener_user_context(tracker)):
            respuesta += (
                " Por cierto, noto que ya tienes tu horario de clases "
                "registrado — puedo ayudarte a organizar tiempos de estudio si quieres."
            )
            events.append({"event": "active_loop", "name": "ofrecer_horario_form"})
        dispatcher.utter_message(text=respuesta)
        return events


class ActionRespuestaDesmotivacion(Action):
    def name(self) -> Text:
        return "action_respuesta_desmotivacion"

    def run(self, dispatcher, tracker, domain):
        sentimiento, emocion, score = analizar(tracker)
        respuesta = (
            frase_continuidad(tracker, "emocional")
            + random.choice(PLANTILLAS_DESMOTIVACION)
            + personalizar(tracker, "emocional")
        )
        dispatcher.utter_message(text=respuesta)
        return [
            {"event": "slot", "name": "emocion_detectada", "value": emocion},
            {"event": "slot", "name": "ultimo_tema", "value": "emocional"},
        ]


class ActionRespuestaAgotamiento(Action):
    def name(self) -> Text:
        return "action_respuesta_agotamiento"

    def run(self, dispatcher, tracker, domain):
        sentimiento, emocion, score = analizar(tracker)
        respuesta = (
            frase_continuidad(tracker, "emocional")
            + random.choice(PLANTILLAS_AGOTAMIENTO)
            + personalizar(tracker, "emocional")
        )
        dispatcher.utter_message(text=respuesta)
        return [
            {"event": "slot", "name": "emocion_detectada", "value": emocion},
            {"event": "slot", "name": "ultimo_tema", "value": "emocional"},
        ]


class ActionRespuestaSoledad(Action):
    def name(self) -> Text:
        return "action_respuesta_soledad"

    def run(self, dispatcher, tracker, domain):
        sentimiento, emocion, score = analizar(tracker)
        respuesta = (
            frase_continuidad(tracker, "emocional")
            + random.choice(PLANTILLAS_SOLEDAD)
            + personalizar(tracker, "emocional")
        )
        dispatcher.utter_message(text=respuesta)
        return [
            {"event": "slot", "name": "emocion_detectada", "value": emocion},
            {"event": "slot", "name": "ultimo_tema", "value": "emocional"},
        ]


class ActionProponerHorarioEstudio(Action):
    """Construye una propuesta de bloque de estudio — con el día/hora que el
    usuario haya dado (entidades dia/hora), o calculando un hueco real de su
    horario si no especificó nada. Guarda la propuesta para confirmarla
    después; todavía no escribe nada en la base de datos."""

    def name(self) -> Text:
        return "action_proponer_horario_estudio"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:

        # Fix E: el user_context llega en el metadata de CADA mensaje; si el
        # usuario registró el horario después de abrir sesión, este ctx ya lo ve.
        ctx = obtener_user_context(tracker) or {}
        horario = ctx.get("weekly_schedule") or []

        # Limpiar slots al final (no antes, los necesitamos para la lógica).
        # acepta_oferta/confirmado también se resetean — si quedaran en true/false
        # de un ciclo anterior, el próximo form se saltaría la pregunta.
        clear_events: List[Dict[Text, Any]] = [
            {"event": "slot", "name": "dia_estudio",    "value": None},
            {"event": "slot", "name": "hora_estudio",   "value": None},
            {"event": "slot", "name": "duracion_estudio", "value": None},
            {"event": "slot", "name": "acepta_oferta",  "value": None},
            {"event": "slot", "name": "confirmado",     "value": None},
        ]

        if not horario:
            dispatcher.utter_message(
                text="Parece que aún no tengo tu horario de clases registrado. "
                     "Agrégalo en la sección de Perfil → Académico y después te "
                     "ayudo a encontrar los mejores huecos para estudiar."
            )
            return clear_events

        # ── Leer preferencias del usuario ────────────────────────────────────
        dia_slot      = tracker.get_slot("dia_estudio")
        hora_slot     = tracker.get_slot("hora_estudio")
        duracion_slot = tracker.get_slot("duracion_estudio")

        dia: Optional[int] = None
        hora_inicio_str: Optional[str] = None
        duracion_min = _DURACION_BLOQUE_MIN  # default 90 min

        if dia_slot is not None:
            try:
                dia = int(dia_slot)
            except (TypeError, ValueError):
                dia = None

        if hora_slot is not None:
            hora_inicio_str = _parsear_hora_usuario(str(hora_slot))

        if duracion_slot is not None:
            parsed = _parsear_duracion_usuario(str(duracion_slot))
            if parsed and 30 <= parsed <= 240:   # entre 30 min y 4 h
                duracion_min = parsed

        # ── Construir bloque con lógica OR (Fix A) ───────────────────────────
        # Antes se requería dia Y hora al mismo tiempo → siempre ignoraba el día.
        # Ahora: dia solo → busca hueco en ese día; hora sola → cualquier día a
        # esa hora; ninguno → primer hueco de la semana.
        bloque: Optional[Dict[str, Any]] = None
        pedido_explicito = dia is not None or hora_inicio_str is not None

        if dia is not None and hora_inicio_str is not None:
            # Día + hora exactos → usar directamente
            inicio_min = _minutos(hora_inicio_str)
            if inicio_min is not None:
                bloque = {"day": dia, "start": inicio_min, "end": inicio_min + duracion_min}

        if bloque is None and dia is not None:
            # Solo día → buscar primer hueco libre en ese día
            bloque = _encontrar_hueco_en_dia(horario, dia, duracion_min)
            if bloque is None:
                # Sin hueco en ese día → expandir a toda la semana con aviso
                bloque = _encontrar_hueco(horario, duracion_min)
                if bloque is not None:
                    dia_alt = _NOMBRES_DIA[bloque["day"]]
                    dia_ped = _NOMBRES_DIA[dia]
                    dispatcher.utter_message(
                        text=f"No encontré un hueco libre el {dia_ped}. "
                             f"El próximo espacio que veo es el {dia_alt}:"
                    )

        if bloque is None and hora_inicio_str is not None:
            # Solo hora → cualquier día a esa hora
            for d in range(7):
                candidato = _encontrar_hueco_en_dia(horario, d, duracion_min)
                if candidato:
                    inicio_min = _minutos(hora_inicio_str)
                    if inicio_min is not None:
                        bloque = {"day": d, "start": inicio_min, "end": inicio_min + duracion_min}
                        break

        if bloque is None:
            bloque = _encontrar_hueco(horario, duracion_min)

        if bloque is None:
            dispatcher.utter_message(
                text=f"No encontré un espacio libre de {duracion_min // 60} hora(s) "
                     f"en tu semana — tu horario está bastante lleno. "
                     f"¿Quieres que lo intentemos con menos tiempo?"
            )
            return clear_events

        nombre = _nombre_bloque_estudio(ctx)
        propuesta = {
            "name": nombre,
            "day": bloque["day"],
            "startTime": _formatear_hora(bloque["start"]),
            "endTime":   _formatear_hora(bloque["end"]),
            "type": "study",
        }

        dia_texto   = _NOMBRES_DIA[propuesta["day"]]
        nombre_limpio = nombre.replace("Estudio: ", "").replace("Estudio", "tus cursos")
        if pedido_explicito:
            texto = (
                f"Perfecto. Te propongo el {dia_texto} de "
                f"{propuesta['startTime']} a {propuesta['endTime']} "
                f"para estudiar {nombre_limpio}. ¿Lo agrego así a tu horario?"
            )
        else:
            texto = (
                f"Veo un espacio libre el {dia_texto} de {propuesta['startTime']} "
                f"a {propuesta['endTime']} — ¿lo agrego como bloque de estudio "
                f"para {nombre_limpio}?"
            )

        dispatcher.utter_message(text=texto)

        return clear_events + [
            {"event": "slot", "name": "propuesta_horario", "value": json.dumps(propuesta)},
            {"event": "active_loop", "name": "confirmar_horario_form"},
        ]


class ActionSubmitConfirmarHorario(Action):
    """Se ejecuta cuando el usuario confirma (o rechaza) la propuesta de
    `action_proponer_horario_estudio`. Si confirma, reenvía la propuesta como
    payload `custom` — la escritura real la hace el backend (ver nlp.py/chat.py),
    nunca esta acción directamente."""

    def name(self) -> Text:
        return "action_submit_confirmar_horario"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:

        raw = tracker.get_slot("propuesta_horario")
        clear = [
            {"event": "slot", "name": "propuesta_horario", "value": ""},
            {"event": "slot", "name": "confirmado", "value": None},
        ]

        if not raw:
            dispatcher.utter_message(text="No tengo una propuesta pendiente para confirmar.")
            return clear

        try:
            propuesta = json.loads(raw)
        except (TypeError, ValueError):
            logger.warning("propuesta_horario con JSON inválido: %r", raw)
            dispatcher.utter_message(text="Algo salió mal con esa propuesta, intentemos de nuevo más tarde.")
            return clear

        dispatcher.utter_message(
            text="¡Listo! Agregué ese bloque a tu horario de estudio.",
            json_message={"schedule_commit": {"classes": [propuesta]}},
        )
        return clear


class ActionCerrarOfertaHorario(Action):
    """Cierra el ofrecimiento de horario cuando el usuario dice que no.
    Resetea `acepta_oferta` — si quedara en false, la próxima oferta se
    cerraría sola sin volver a preguntar."""

    def name(self) -> Text:
        return "action_cerrar_oferta_horario"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:
        dispatcher.utter_message(response="utter_cierre_oferta_horario")
        return [{"event": "slot", "name": "acepta_oferta", "value": None}]


class ActionCerrarHorarioRechazado(Action):
    """Cierra la propuesta de horario cuando el usuario la rechaza.
    Resetea `confirmado` por la misma razón que ActionCerrarOfertaHorario."""

    def name(self) -> Text:
        return "action_cerrar_horario_rechazado"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:
        dispatcher.utter_message(response="utter_cierre_horario_rechazado")
        return [{"event": "slot", "name": "confirmado", "value": None}]
