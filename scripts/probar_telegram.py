"""Prueba el bot de Telegram.

1. Sin TELEGRAM_CHAT_ID: muestra los chats que le escribieron al bot (para copiar el id).
2. Con TELEGRAM_CHAT_ID: envía un mensaje de prueba.

Uso: python scripts/probar_telegram.py
"""
import _raiz  # noqa: F401

from src.alerts import telegram
from src.config import CONFIG

if __name__ == "__main__":
    if not CONFIG.telegram_token:
        raise SystemExit("Falta TELEGRAM_BOT_TOKEN en el archivo .env")
    if not CONFIG.telegram_chat_id:
        chats = telegram.chats_recientes(CONFIG.telegram_token)
        if not chats:
            raise SystemExit(
                "El bot no tiene mensajes. Desde el celular del cuidador, abra el bot en Telegram, "
                "escríbale /start y vuelva a correr este script."
            )
        print("Chats encontrados (copie el id en .env como TELEGRAM_CHAT_ID):")
        for chat_id, nombre in chats:
            print(f"  {chat_id}  {nombre}")
    else:
        telegram.enviar_mensaje(
            CONFIG.telegram_token, CONFIG.telegram_chat_id, "✅ Prueba del detector de caídas: el bot funciona."
        )
        print("Mensaje enviado. Revise Telegram en el celular del cuidador.")
