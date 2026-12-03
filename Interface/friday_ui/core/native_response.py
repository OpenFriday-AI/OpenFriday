"""Identify narrow chat requests that can be answered without tools."""

from __future__ import annotations

import re
import unicodedata


_CONVERSATIONAL_START = re.compile(
    r"^(?:what (?:is|are|was|were|does|do|would)|who (?:is|was|were|are)|"
    r"why |how (?:does|do i|can i|should i|is|are)|explain |define |translate |"
    r"compare |tell me about |give me (?:an example|ideas)|brainstorm |"
    r"write (?:me )?(?:a poem|a story)|"
    r"que (?:es|son|significa)|quien (?:es|fue)|por que |como (?:puedo|funciona|se)|"
    r"explica(?:me)? |define |traduce |compara |cuenta(?:me)? (?:de|sobre) )\b"
)
_GREETING = re.compile(r"^(?:hi|hello|hey|good morning|good afternoon|thanks|thank you|hola|buenas|gracias)[!.?\s]*$")
_ANALYSIS_START = re.compile(
    r"^(?:can you |could you |please |puedes |podrias )?"
    r"(?:summari[sz]e|describe|analy[sz]e|extract|compare|what|who|which|why|how|"
    r"read|tell me|help me (?:understand|with)|resum(?:e|ir|eme)|describe|analiza|"
    r"extrae|que|cual|quien|como|ayuda(?:me)?)\b"
)
_ACTION_CLAUSE = re.compile(
    r"(?:[.!?;]\s*|\b(?:and|then|also|y|luego|despues)\s+)(?:please\s+)?"
    r"(?:open|launch|send|email|post|move|rename|delete|download|upload|"
    r"save|create|run|execute|install|click|change|turn|search|find|check|"
    r"abre|envia|mueve|elimina|descarga|guarda|crea|ejecuta|instala|busca)\b"
)
_HISTORY_LOOKUP = re.compile(
    r"\b(?:last|previous|earlier) (?:message|reply|answer|response|turn)\b"
    r"|\b(?:mensaje|respuesta|turno) (?:anterior|previo|previa)\b"
)
_LIVE_LOOKUP = re.compile(
    r"\b(?:my|our|this|current|active|mi|mis|este|esta|actual)\s+"
    r"(?:screen|computer|desktop|downloads|files?|folders?|directory|workspace|calendar|"
    r"email|inbox|system|cpu|memory|disk|battery|connection|network|weather|"
    r"pantalla|escritorio|computadora|descargas|archivo|carpeta|calendario|correo|bateria|red)\b"
    r"|\b(?:currently|today|right now|latest|real.time|search the web|look up|"
    r"hoy|ahora|ultima|ultimas|reciente|busca en internet)\b"
    r"|\b(?:on the screen|on the desktop|open in (?:chrome|firefox)|running on this)\b"
)


def is_conversational_query(query: str, *, has_reference: bool = False, has_history: bool = False) -> bool:
    """Leave commands and requests for live data with the agent harness."""
    normalized = "".join(
        char for char in unicodedata.normalize("NFKD", query.casefold())
        if not unicodedata.combining(char)
    )
    normalized = " ".join(normalized.split()).lstrip("¿¡")
    if _ACTION_CLAUSE.search(normalized):
        return False
    if has_reference and _ANALYSIS_START.match(normalized):
        return True
    return not _LIVE_LOOKUP.search(normalized) and bool(
        _GREETING.fullmatch(normalized) or _CONVERSATIONAL_START.match(normalized)
        or (has_history and _HISTORY_LOOKUP.search(normalized) and _ANALYSIS_START.match(normalized))
    )


def chat_prompt(query: str) -> str:
    """Build a no-tools ChatML turn without model-delimiter injection."""
    return (
        "<|im_start|>system\nYou are Friday, a local assistant. Answer the user's question directly. "
        "Reply in the user's language and honor the requested format. Use the supplied reference data "
        "only when relevant. You cannot call tools or perform desktop actions in this conversation.<|im_end|>\n"
        f"<|im_start|>user\n{literal_query(query)}<|im_end|>\n<|im_start|>assistant\n<think></think>\n"
    )


def literal_query(query: str) -> str:
    return query.replace("<|", "<\u200b|").replace("|>", "|\u200b>")


def visible_reply(text: str) -> str:
    """Preserve readable model replies while suppressing hidden model tags."""
    text = re.sub(
        r"<(thought|think|tool_call|tool_response)>[\s\S]*?(?:</\1>|$)", "", text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"^[\s\S]*?</(?:thought|think)>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<(?:/?(?:thought|think|tool_call|tool_response)\b[^>]*|[a-z]{0,3})$", "", text)
    return re.sub(r"\[end of text\]|<\|[^>]+\|>", "", text, flags=re.IGNORECASE)
