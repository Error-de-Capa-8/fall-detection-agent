"""Alerta por la API de bots de Telegram, con `requests` y sin librerías de bots."""
from __future__ import annotations

from pathlib import Path

import requests

_API = "https://api.telegram.org/bot{token}/{metodo}"


def _revisar(respuesta: requests.Response) -> dict:
    try:
        datos = respuesta.json()
    except ValueError:
        datos = {}
    if not respuesta.ok or not datos.get("ok"):
        raise RuntimeError(f"Telegram respondió {respuesta.status_code}: {respuesta.text[:300]}")
    return datos


def enviar_mensaje(token: str, chat_id: str, texto: str, timeout: float = 15) -> None:
    r = requests.post(
        _API.format(token=token, metodo="sendMessage"),
        data={"chat_id": chat_id, "text": texto},
        timeout=timeout,
    )
    _revisar(r)


def enviar_video(token: str, chat_id: str, ruta: Path, texto: str, timeout: float = 120) -> None:
    with open(ruta, "rb") as archivo:
        r = requests.post(
            _API.format(token=token, metodo="sendVideo"),
            data={"chat_id": chat_id, "caption": texto, "supports_streaming": "true"},
            files={"video": (ruta.name, archivo, "video/mp4")},
            timeout=timeout,
        )
    _revisar(r)


def chats_recientes(token: str) -> list[tuple[str, str]]:
    """Chats que le escribieron al bot hace poco: sirve para encontrar el TELEGRAM_CHAT_ID."""
    datos = _revisar(requests.get(_API.format(token=token, metodo="getUpdates"), timeout=15))
    chats = {}
    for u in datos.get("result", []):
        chat = (u.get("message") or u.get("edited_message") or {}).get("chat")
        if chat:
            nombre = chat.get("title") or " ".join(
                x for x in (chat.get("first_name"), chat.get("last_name")) if x
            )
            chats[str(chat["id"])] = nombre or chat.get("username", "")
    return list(chats.items())
