"""Telegram-бот для поиска по готовому индексу дорожных товаров."""

import argparse
import os
import sys
import time
from pathlib import Path

import requests
from dotenv import dotenv_values

from main import ROOT, embed, load_data, namespace_for, prepare_index, request, search, settings

START = (
    "Помогу подобрать вещи в дорогу. Напишите, что вам нужно, например «Чем взвесить багаж?» "
    "Покажу три товара из каталога, их ID и оценки сходства.\n\n"
    "/examples — пять вопросов для проверки\n/catalog — все товары\n\n"
    "Текст вопроса обрабатывает ProxyAPI. В Pinecone отправляется вектор. "
    "Не указывайте личные данные."
)


class CatalogBot:
    def __init__(self, proxy_env=None):
        self.catalog, self.queries = load_data()
        self.proxy, self.headers = settings(proxy_env)
        self.host = prepare_index(self.headers)
        self.namespace = namespace_for(self.catalog)
        stats = request("POST", self.host + "/describe_index_stats", self.headers, json={})
        if stats["namespaces"].get(self.namespace, {}).get("vectorCount") != len(self.catalog):
            raise RuntimeError("Сначала загрузите каталог командой python main.py.")

    def reply(self, text):
        text = text.strip()
        if not text or text in ("/start", "/help"):
            return START
        if text == "/examples":
            return "Нажмите на номер вопроса\n\n" + "\n\n".join(
                f"/q{i}  {q['question']}" for i, q in enumerate(self.queries, 1))
        if text == "/catalog":
            return "\n\n".join(f"{uid}  {t}" for uid, t in self.catalog.items())
        examples = {f"/q{i}": q["question"] for i, q in enumerate(self.queries, 1)}
        if text in examples:
            text = examples[text]
        elif text.startswith("/"):
            return "Команды бота — /help, /examples и /catalog."
        if len(text) > 500:
            return "Сократите вопрос до 500 символов."
        vector = embed([text], self.proxy)[0]
        hits = search(self.host, self.headers, self.namespace, vector, self.catalog)
        lines = [text]
        for i, hit in enumerate(hits, 1):
            lines.append(f"{i}. {hit['id']}  ·  сходство {hit['score']:.4f}\n{hit['text']}")
        return "\n\n".join(lines)


def telegram(token, method, **data):
    # Исключения requests могут содержать адрес с токеном. Не выводим их в журнал.
    try:
        response = requests.post(f"https://api.telegram.org/bot{token}/{method}",
                                 json=data, timeout=(10, 40), allow_redirects=False)
        body = response.json()
    except (requests.RequestException, ValueError):
        raise RuntimeError(f"Нет ответа от Telegram при вызове {method}.") from None
    if not body.get("ok"):
        if response.status_code == 409:
            raise SystemExit("Этот бот уже запущен. Остановите второй экземпляр.")
        if response.status_code in (401, 404):
            raise SystemExit("Проверьте TELEGRAM_BOT_TOKEN.")
        raise RuntimeError(f"Telegram {method} вернул HTTP {response.status_code}.")
    return body["result"]


def poll(token, bot):
    offset = None
    started = int(time.time())
    connected = False
    while True:
        try:
            params = {"timeout": 25 if connected else 0, "allowed_updates": ["message"]}
            if offset is not None:
                params["offset"] = offset
            updates = telegram(token, "getUpdates", **params)
            if not connected:
                print("Telegram принимает запросы getUpdates.", flush=True)
                connected = True
            for update in updates:
                offset = update["update_id"] + 1
                msg = update.get("message", {})
                chat = msg.get("chat", {})
                if chat.get("type") != "private" or "text" not in msg or msg["date"] < started:
                    continue
                try:
                    answer = bot.reply(msg["text"])
                except (requests.RequestException, RuntimeError, KeyError, ValueError) as exc:
                    print("Ошибка поиска:", type(exc).__name__, flush=True)
                    answer = "Поиск сейчас недоступен. Попробуйте ещё раз через минуту."
                telegram(token, "sendMessage", chat_id=chat["id"], text=answer,
                         link_preview_options={"is_disabled": True})
        except RuntimeError as exc:
            print(exc, flush=True)
            time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proxy-env", type=Path)
    parser.add_argument("--check", action="store_true", help="Проверка без отправки сообщений")
    args = parser.parse_args()
    config = dotenv_values(ROOT / ".env", encoding="utf-8-sig")
    token = os.getenv("TELEGRAM_BOT_TOKEN") or config.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("Укажите TELEGRAM_BOT_TOKEN в .env.")
    me = telegram(token, "getMe")
    if telegram(token, "getWebhookInfo")["url"]:
        raise SystemExit("У бота настроен webhook. Нужен отдельный бот для long polling.")
    print("Telegram подключён, @" + me["username"], flush=True)
    bot = CatalogBot(args.proxy_env)
    if args.check:
        print(bot.reply("/q5"))
        return
    print(f"В каталоге {len(bot.catalog)} товаров. Ожидаю вопросы.", flush=True)
    poll(token, bot)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (requests.RequestException, RuntimeError, ValueError, KeyError) as error:
        sys.exit(f"Ошибка запуска: {error}")
