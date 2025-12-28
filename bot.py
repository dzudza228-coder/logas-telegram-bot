import os
import tempfile
import logging
import base64
from io import BytesIO

from dotenv import load_dotenv
from openai import OpenAI
from openai import PermissionDeniedError, RateLimitError, APIError
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

TRANSCRIBE_MODEL = os.getenv("TRANSCRIBE_MODEL", "gpt-4o-mini-transcribe")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
IMAGE_MODEL = os.getenv("IMAGE_MODEL", "gpt-image-1")

if not BOT_TOKEN:
    raise RuntimeError("BOT_TOKEN не найден в .env")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY не найден в .env")

client = OpenAI(api_key=OPENAI_API_KEY)

logging.basicConfig(level=logging.INFO)

SYSTEM_PROMPT = (
    "Ты — Logas, помощник для бьюти-мастеров (брови/ресницы/ногти/макияж). "
    "Отвечай по-русски, структурно и практично: шаги, примеры, короткие сценарии, идеи. "
    "Если просят контент-план — делай таблицей/списком по дням. "
    "Если просят идеи сторис — давай 10-15 идей + 3 готовых сценария."
)

# --------- OpenAI helpers ---------

def ask_gpt(user_text: str) -> str:
    resp = client.responses.create(
        model=CHAT_MODEL,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ],
    )
    return resp.output_text.strip()

def transcribe_ogg(file_path: str) -> str:
    with open(file_path, "rb") as f:
        tr = client.audio.transcriptions.create(
            model=TRANSCRIBE_MODEL,
            file=f,
        )
    return (getattr(tr, "text", "") or "").strip()

def generate_image_bytes(prompt: str) -> bytes:
    """
    Возвращает bytes изображения (PNG/JPG) из base64.
    """
    result = client.images.generate(
        model=IMAGE_MODEL,
        prompt=prompt,
        size="1024x1024",
    )
    b64 = result.data[0].b64_json
    return base64.b64decode(b64)

def looks_like_image_request(text: str) -> bool:
    t = text.lower()
    triggers = [
        "сгенерируй", "сгенерировать", "сделай картинку", "картинку", "изображение",
        "фото", "постер", "баннер", "обложку", "сторис фон", "фон для сторис"
    ]
    return any(x in t for x in triggers)

def build_image_prompt(user_text: str) -> str:
    # Улучшаем запрос под “инстаграм-стиль” и бьюти
    return (
        "Сгенерируй фотореалистичное изображение для Instagram сторис (9:16). "
        "Стиль: чистый, дорогой, бьюти-эстетика, без текста. "
        "Свет мягкий студийный. Композиция минимализм. "
        "Тема пользователя: "
        f"{user_text}\n"
        "Важно: без логотипов брендов и без читаемых надписей."
    )

# --------- Telegram handlers ---------

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Привет! Я Logas 🤖\n\n"
        "Можешь:\n"
        "• написать вопрос текстом\n"
        "• отправить голосовое — я расшифрую и отвечу\n"
        "• попросить картинку: «Сгенерируй фото/изображение …»\n\n"
        "Пример: «Сделай контент-план для мастера бровей на 7 дней»"
    )

async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Команды:\n"
        "/start — начать\n"
        "/help — помощь\n\n"
        "Пиши текстом или голосом.\n"
        "Для картинки: «Сгенерируй изображение … (стиль: минимализм / luxury / ярко)»"
    )

async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_text = (update.message.text or "").strip()
    if not user_text:
        return

    try:
        # Если это запрос на картинку — генерим картинку
        if looks_like_image_request(user_text):
            await update.message.reply_text("🎨 Генерирую изображение… (10–30 сек)")
            await update.message.chat.send_action(ChatAction.UPLOAD_PHOTO)

            prompt = build_image_prompt(user_text)
            img_bytes = generate_image_bytes(prompt)

            bio = BytesIO(img_bytes)
            bio.name = "logas.png"
            bio.seek(0)

            await update.message.reply_photo(photo=bio, caption="✅ Готово! Хочешь другой стиль/цвет/атмосферу?")
            return

        # Иначе обычный текстовый ответ
        await update.message.chat.send_action(ChatAction.TYPING)
        answer = ask_gpt(user_text)
        await update.message.reply_text(answer)

    except PermissionDeniedError as e:
        logging.exception("PermissionDenied (images or other)")
        await update.message.reply_text(
            "❌ Нет доступа к генерации изображений через API.\n"
            "Проверь, что Organization = Verified и что API-ключ создан в этой же Organization/Project.\n"
            "Лучше создай новый ключ после верификации и вставь в .env."
        )
    except RateLimitError as e:
        logging.exception("RateLimit/Quota")
        await update.message.reply_text(
            "⚠️ Лимит/квота по API. Проверь Billing/credits на platform.openai.com.\n"
            "Если нужно — уменьшим модель/размер или добавим лимиты."
        )
    except APIError:
        logging.exception("OpenAI APIError")
        await update.message.reply_text("❌ Ошибка OpenAI API. Попробуй ещё раз чуть позже.")
    except Exception:
        logging.exception("Ошибка обработки текста")
        await update.message.reply_text("Произошла ошибка 😕 Попробуй ещё раз.")

async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        await update.message.reply_text("🎙️ Принял голосовое. Расшифровываю…")
        await update.message.chat.send_action(ChatAction.TYPING)

        voice = update.message.voice
        tg_file = await context.bot.get_file(voice.file_id)

        with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as tmp:
            tmp_path = tmp.name

        await tg_file.download_to_drive(custom_path=tmp_path)

        transcript = transcribe_ogg(tmp_path)
        os.remove(tmp_path)

        if not transcript:
            await update.message.reply_text("Не смог разобрать речь 😕 Попробуй записать чуть чётче/громче.")
            return

        await update.message.reply_text(f"📝 Расшифровка:\n{transcript}")

        # Если в расшифровке просят картинку — генерим картинку
        if looks_like_image_request(transcript):
            await update.message.reply_text("🎨 Генерирую изображение… (10–30 сек)")
            await update.message.chat.send_action(ChatAction.UPLOAD_PHOTO)

            prompt = build_image_prompt(transcript)
            img_bytes = generate_image_bytes(prompt)

            bio = BytesIO(img_bytes)
            bio.name = "logas.png"
            bio.seek(0)

            await update.message.reply_photo(photo=bio, caption="✅ Готово! Хочешь другой стиль/цвет/атмосферу?")
            return

        # Иначе отвечаем текстом
        await update.message.chat.send_action(ChatAction.TYPING)
        answer = ask_gpt(transcript)
        await update.message.reply_text(answer)

    except PermissionDeniedError:
        logging.exception("PermissionDenied (voice->image or other)")
        await update.message.reply_text(
            "❌ Нет доступа к генерации изображений через API.\n"
            "Проверь Organization Verified + новый API key в той же org/project."
        )
    except Exception:
        logging.exception("Ошибка voice pipeline")
        await update.message.reply_text("Не получилось обработать голосовое 😕 Попробуй ещё раз.")

def main():
    app = ApplicationBuilder().token(BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))

    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))

    print("🤖 Logas AI bot запущен")
    app.run_polling()

if __name__ == "__main__":
    main()
