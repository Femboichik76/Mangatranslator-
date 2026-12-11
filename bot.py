import asyncio
import logging
import os
import re
from io import BytesIO

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont
from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart, Command
from aiogram.types import (
    Message, BufferedInputFile, CallbackQuery,
    InlineKeyboardMarkup, InlineKeyboardButton
)
from aiogram.utils.keyboard import InlineKeyboardBuilder
from aiohttp import web
from dotenv import load_dotenv

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
OCR_SPACE_KEY = os.getenv("OCR_SPACE_KEY", "").strip()
PORT = int(os.getenv("PORT", "10000"))

if not BOT_TOKEN:
    raise RuntimeError("Не задан BOT_TOKEN. Добавьте его в переменные окружения.")

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("manga-translator")

bot = Bot(BOT_TOKEN)
dp = Dispatcher()

# OCR.Space language code -> MyMemory language code.
LANGUAGES = {
    "eng": ("Английский", "en"),
    "jpn": ("Японский", "ja"),
    "kor": ("Корейский", "ko"),
    "chs": ("Китайский (упрощённый)", "zh-CN"),
    "cht": ("Китайский (традиционный)", "zh-TW"),
    "fre": ("Французский", "fr"),
    "ger": ("Немецкий", "de"),
    "spa": ("Испанский", "es"),
    "ita": ("Итальянский", "it"),
    "rus": ("Русский", "ru"),
}
user_languages = {}

def language_keyboard():
    builder = InlineKeyboardBuilder()
    for code, (name, _) in LANGUAGES.items():
        builder.button(text=name, callback_data=f"lang:{code}")
    builder.adjust(2)
    return builder.as_markup()

@dp.message(CommandStart())
async def start(message: Message):
    await message.answer(
        "Привет! Я Manga Translator.\n\n"
        "Отправь страницу манги как фотографию или файл — я попробую "
        "распознать надписи, перевести их на русский и заменить текст.\n\n"
        "Перед первой обработкой выбери язык командой /language.\n"
        "Поддерживаются японский, английский, корейский, китайский и другие языки.\n\n"
        "Важно: это экспериментальная версия. Сложный фон, рукописные звуки "
        "и вертикальный текст могут обрабатываться неточно."
    )

@dp.message(Command("language"))
async def choose_language(message: Message):
    await message.answer("Выбери язык оригинала:", reply_markup=language_keyboard())

@dp.callback_query(F.data.startswith("lang:"))
async def set_language(callback: CallbackQuery):
    code = callback.data.split(":", 1)[1]
    if code not in LANGUAGES:
        await callback.answer("Неизвестный язык", show_alert=True)
        return
    user_languages[callback.from_user.id] = code
    await callback.answer("Язык выбран")
    await callback.message.edit_text(
        f"Язык оригинала: {LANGUAGES[code][0]}.\n"
        "Теперь отправь страницу манги."
    )

def ocr_space(image_bytes: bytes, lang_code: str):
    if not OCR_SPACE_KEY:
        raise RuntimeError("Не задан OCR_SPACE_KEY. Добавьте ключ OCR.Space в Render.")
    response = requests.post(
        "https://api.ocr.space/parse/image",
        files={"file": ("manga.jpg", image_bytes)},
        data={
            "apikey": OCR_SPACE_KEY,
            "language": lang_code,
            "isOverlayRequired": "true",
            "OCREngine": "2",
            "scale": "true",
            "detectOrientation": "true",
        },
        timeout=90,
    )
    response.raise_for_status()
    data = response.json()
    if data.get("IsErroredOnProcessing"):
        raise RuntimeError(str(data.get("ErrorMessage", "Ошибка OCR")))
    results = data.get("ParsedResults") or []
    if not results:
        return []
    overlay = results[0].get("TextOverlay") or {}
    lines = overlay.get("Lines") or []
    output = []
    for line in lines:
        words = line.get("Words") or []
        text = " ".join(w.get("WordText", "") for w in words).strip()
        if not text or not words:
            continue
        left = min(int(w.get("Left", 0)) for w in words)
        top = min(int(w.get("Top", 0)) for w in words)
        right = max(int(w.get("Left", 0)) + int(w.get("Width", 0)) for w in words)
        bottom = max(int(w.get("Top", 0)) + int(w.get("Height", 0)) for w in words)
        output.append((left, top, right, bottom, text))
    return output

def translate(text: str, source_code: str) -> str:
    source_lang = LANGUAGES[source_code][1]
    # MyMemory has a daily free-use limit; keep each request short.
    response = requests.get(
        "https://api.mymemory.translated.net/get",
        params={"q": text[:450], "langpair": f"{source_lang}|ru"},
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    translated = (data.get("responseData") or {}).get("translatedText", "")
    if not translated or data.get("responseStatus") not in (200, "200"):
        raise RuntimeError("Сервис перевода не вернул перевод.")
    # Decode common HTML entities returned by the translation service.
    import html
    return html.unescape(translated)

def load_font(size):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()

def wrap_text(draw, text, font, max_width):
    words = text.split()
    if not words:
        return [text]
    lines, current = [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if draw.textbbox((0, 0), candidate, font=font)[2] <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines

def render_translated(image_bytes: bytes, lang_code: str) -> bytes:
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    original = np.array(image)
    height, width = original.shape[:2]

    lines = ocr_space(image_bytes, lang_code)
    if not lines:
        raise RuntimeError("Не удалось распознать текст. Попробуй выбрать другой язык или отправить изображение чётче.")

    translated_lines = []
    mask = np.zeros((height, width), dtype=np.uint8)

    for x1, y1, x2, y2, source_text in lines:
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        translated = translate(source_text, lang_code)
        translated_lines.append((x1, y1, x2, y2, translated))
        pad = max(2, int(min(x2-x1, y2-y1) * 0.12))
        cv2.rectangle(
            mask,
            (max(0, x1-pad), max(0, y1-pad)),
            (min(width-1, x2+pad), min(height-1, y2+pad)),
            255, -1
        )

    cleaned = cv2.inpaint(original, mask, 3, cv2.INPAINT_TELEA)
    result = Image.fromarray(cleaned)
    draw = ImageDraw.Draw(result)

    for x1, y1, x2, y2, text in translated_lines:
        box_w, box_h = max(1, x2-x1), max(1, y2-y1)
        # Start near the detected text height and shrink to fit.
        font_size = max(9, min(32, int(box_h * 0.85)))
        chosen_lines = [text]
        chosen_font = load_font(font_size)
        while font_size > 7:
            chosen_font = load_font(font_size)
            chosen_lines = wrap_text(draw, text, chosen_font, max(8, box_w - 4))
            line_height = int(font_size * 1.2)
            if len(chosen_lines) * line_height <= box_h + line_height:
                break
            font_size -= 1

        line_height = int(font_size * 1.2)
        total_h = len(chosen_lines) * line_height
        y = y1 + max(0, (box_h-total_h)//2)
        for line in chosen_lines:
            bbox = draw.textbbox((0, 0), line, font=chosen_font, stroke_width=0)
            text_w = bbox[2] - bbox[0]
            x = x1 + max(0, (box_w-text_w)//2)
            draw.text((x, y), line, font=chosen_font, fill="black")
            y += line_height

    out = BytesIO()
    result.save(out, format="PNG", optimize=True)
    return out.getvalue()

@dp.message(F.photo)
async def handle_photo(message: Message):
    lang = user_languages.get(message.from_user.id)
    if not lang:
        await message.answer("Сначала выбери язык оригинала командой /language.")
        return

    status = await message.answer("Получила страницу. Распознаю и перевожу текст…")
    try:
        photo = message.photo[-1]
        file = await bot.get_file(photo.file_id)
        buffer = BytesIO()
        await bot.download_file(file.file_path, buffer)
        result = await asyncio.to_thread(render_translated, buffer.getvalue(), lang)
        await message.answer_document(
            BufferedInputFile(result, filename="manga-translated.png"),
            caption="Готово! Проверь перевод: автоматическая очистка может быть неточной."
        )
        await status.delete()
    except Exception as exc:
        log.exception("Image processing failed")
        await status.edit_text(
            "Не получилось обработать страницу.\n"
            f"Причина: {str(exc)[:700]}\n\n"
            "Проверь выбранный язык и попробуй изображение меньшего размера."
        )

@dp.message(F.document)
async def handle_document(message: Message):
    doc = message.document
    if not doc.mime_type or not doc.mime_type.startswith("image/"):
        await message.answer("Пожалуйста, отправь изображение в формате JPG или PNG.")
        return
    lang = user_languages.get(message.from_user.id)
    if not lang:
        await message.answer("Сначала выбери язык оригинала командой /language.")
        return
    if doc.file_size and doc.file_size > 8 * 1024 * 1024:
        await message.answer("Файл слишком большой. Пока отправляй изображения до 8 МБ.")
        return
    status = await message.answer("Обрабатываю изображение…")
    try:
        file = await bot.get_file(doc.file_id)
        buffer = BytesIO()
        await bot.download_file(file.file_path, buffer)
        result = await asyncio.to_thread(render_translated, buffer.getvalue(), lang)
        await message.answer_document(
            BufferedInputFile(result, filename="manga-translated.png"),
            caption="Готово! Проверь результат."
        )
        await status.delete()
    except Exception as exc:
        log.exception("Document processing failed")
        await status.edit_text(f"Ошибка обработки: {str(exc)[:700]}")

async def health(request):
    return web.Response(text="Manga Translator is running")

async def run_web():
    app = web.Application()
    app.router.add_get("/", health)
    app.router.add_get("/health", health)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", PORT)
    await site.start()
    log.info("Health server started on port %s", PORT)
    return runner

async def main():
    runner = await run_web()
    try:
        await dp.start_polling(bot)
    finally:
        await runner.cleanup()
        await bot.session.close()

if __name__ == "__main__":
    asyncio.run(main())
