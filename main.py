"""Поиск по каталогу дорожных товаров через ProxyAPI и Pinecone."""

import argparse
import hashlib
import json
import math
import os
import socket
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent
MODEL = "openai/text-embedding-3-small"
DIMENSION = 1536
INDEX = "travel-catalog-vpg02"
CONTROL = "https://api.pinecone.io/indexes"
EMBED_URL = "https://api.proxyapi.ru/v1/embeddings"
TOP_K = 3
SESSION = requests.Session()


class ProxyAPIAdapter(requests.adapters.HTTPAdapter):
    """По запросу пользователя привязывает только сокеты ProxyAPI к интерфейсу Windows."""

    def __init__(self, interface):
        self.interface = interface
        super().__init__()

    def init_poolmanager(self, connections, maxsize, block=False, **kwargs):
        # Windows принимает индекс IP_UNICAST_IF в сетевом порядке байтов.
        kwargs["socket_options"] = [
            (socket.IPPROTO_TCP, socket.TCP_NODELAY, 1),
            (socket.IPPROTO_IP, getattr(socket, "IP_UNICAST_IF", 31),
             struct.pack("!I", self.interface)),
        ]
        return super().init_poolmanager(connections, maxsize, block, **kwargs)


def load_data():
    catalog = json.loads((ROOT / "catalog.json").read_text(encoding="utf-8-sig"))
    queries = json.loads((ROOT / "queries.json").read_text(encoding="utf-8-sig"))
    if len(set(catalog.values())) < 20 or not all(t.strip() for t in catalog.values()):
        raise ValueError("Нужно хотя бы 20 разных непустых описаний.")
    if not 3 <= len(queries) <= 5 or len({q["question"] for q in queries}) != len(queries):
        raise ValueError("Нужно от трёх до пяти разных запросов.")
    if any(q["expected"] not in catalog or not q["question"].strip() for q in queries):
        raise ValueError("Проверьте текст вопроса и ожидаемый ID в queries.json.")
    return catalog, queries


def request(method, url, headers, **options):
    # Повторяем только неудачные попытки установить соединение до отправки данных.
    for attempt in range(5):
        try:
            response = SESSION.request(method, url, headers=headers, timeout=(5 if url == EMBED_URL else 20, 60),
                                       allow_redirects=False, **options)
            break
        except requests.ConnectTimeout:
            if attempt == 4:
                raise
    if not 200 <= response.status_code < 300:
        hint = {401: "Проверьте ключ API.", 402: "Проверьте баланс.",
                403: "Проверьте права доступа и лимит индексов.",
                429: "Превышен лимит запросов. Повторите позже."}
        raise RuntimeError(f"{method} {urlparse(url).path} на {urlparse(url).hostname} "
                           f"вернул HTTP {response.status_code}. "
                           + hint.get(response.status_code, "Проверьте параметры запроса."))
    return response.json()


def embed(texts, key):
    result = request("POST", EMBED_URL, {"Authorization": f"Bearer {key}"},
                     json={"model": MODEL, "input": texts})
    rows = sorted(result["data"], key=lambda row: row["index"])
    if [row["index"] for row in rows] != list(range(len(texts))):
        raise ValueError("Ответ ProxyAPI не соответствует списку текстов.")
    vectors = [row["embedding"] for row in rows]
    for vector in vectors:
        if len(vector) != DIMENSION or not all(map(math.isfinite, vector)) or not any(vector):
            raise ValueError("Ошибка проверки размерности или значений вектора.")
    return vectors


def prepare_index(headers):
    names = {item["name"] for item in request("GET", CONTROL, headers)["indexes"]}
    if INDEX not in names:
        request("POST", CONTROL, headers, json={
            "name": INDEX, "dimension": DIMENSION, "metric": "cosine",
            "spec": {"serverless": {"cloud": "aws", "region": "us-east-1"}},
        })
    for _ in range(60):
        info = request("GET", f"{CONTROL}/{INDEX}", headers)
        if info["dimension"] != DIMENSION or info["metric"] != "cosine":
            raise ValueError("У существующего индекса другая размерность или метрика.")
        if info["status"]["ready"]:
            host = info["host"]
            if not host.endswith(".pinecone.io") or urlparse("https://" + host).hostname != host:
                raise ValueError("Проверьте адрес индекса Pinecone.")
            return "https://" + host
        time.sleep(2)
    raise TimeoutError("Индекс ещё не готов. Повторите запуск через минуту.")


def upload(host, headers, namespace, catalog, vectors):
    records = [{"id": uid, "values": v, "metadata": {"text": text}}
               for (uid, text), v in zip(catalog.items(), vectors, strict=True)]
    for start in range(0, len(records), 3):
        batch = records[start:start + 3]
        result = request("POST", host + "/vectors/upsert", headers,
                         json={"namespace": namespace, "vectors": batch})
        if result["upsertedCount"] != len(batch):
            raise RuntimeError("Pinecone принял не все векторы.")
        print(f"Загружено {start + len(batch)} из {len(records)}")
    # После записи данные могут появиться в поиске с небольшой задержкой.
    for _ in range(30):
        stats = request("POST", host + "/describe_index_stats", headers, json={})
        count = stats["namespaces"].get(namespace, {}).get("vectorCount", 0)
        if count == len(catalog):
            saved = request("GET", host + "/vectors/fetch", headers,
                            params={"namespace": namespace, "ids": list(catalog)})["vectors"]
            if (set(saved) == set(catalog)
                    and all(saved[k]["metadata"]["text"] == catalog[k]
                            and len(saved[k]["values"]) == DIMENSION for k in catalog)):
                return count
        time.sleep(2)
    raise RuntimeError("Не удалось подтвердить запись всех ID и текстов в Pinecone.")


def search(host, headers, namespace, vector, catalog):
    result = request("POST", host + "/query", headers, json={
        "namespace": namespace, "vector": vector, "topK": TOP_K,
        "includeMetadata": True, "includeValues": False,
    })
    hits = [{"id": hit["id"], "text": hit["metadata"]["text"], "score": hit["score"]}
            for hit in result["matches"]]
    if len(hits) != TOP_K or len({hit["id"] for hit in hits}) != TOP_K:
        raise ValueError("Проверьте число результатов поиска.")
    for hit in hits:
        if catalog.get(hit["id"]) != hit["text"] or not math.isfinite(hit["score"]):
            raise ValueError("Ошибка в ID, тексте или оценке совпадения.")
    return hits


def save_report(report):
    results = report["results"]
    sample = report["sample"]
    correct = sum(row["expected"] == row["matches"][0]["id"] for row in results)
    lines = [
        "# Поиск по смыслу в каталоге дорожных товаров", "",
        f"Я загрузил в Pinecone {report['verified']} описания товаров. "
        f"Заранее выбрал по одному подходящему товару для каждого из {len(results)} вопросов. "
        f"В {correct} из {len(results)} случаев он оказался первым в выдаче.", "",
        f"Через ProxyAPI я получил эмбеддинги модели `{MODEL}`. "
        f"Проверил вектор для {sample['id']}. В нём {sample['dimension']} чисел, "
        f"первые пять — {', '.join(format(n, '.5f') for n in sample['first_values'])}.", "",
        f"Создал индекс `{INDEX}` с метрикой `cosine`. "
        "После загрузки сверил ID и тексты записей с исходным каталогом. "
        "В таблицах показаны три ближайших результата по каждому запросу. "
        "Чем выше оценка, тем ближе описание к вопросу.", "",
    ]
    for i, row in enumerate(results, 1):
        lines += [f"## {i}. {row['question']}", "",
                  f"Ожидал {row['expected']}. Первым в выдаче оказался {row['matches'][0]['id']}.", "",
                  "| ID | Сходство | Описание товара |", "| --- | ---: | --- |"]
        for hit in row["matches"]:
            lines.append(f"| {hit['id']} | {hit['score']:.4f} | {hit['text']} |")
        lines.append("")
    (ROOT / "results.md").write_text("\n".join(lines), encoding="utf-8")


def namespace_for(catalog):
    fingerprint = hashlib.sha256(json.dumps(catalog, sort_keys=True).encode()).hexdigest()[:10]
    return "travel-" + fingerprint


def settings(proxy_env=None, test_vector=False):
    config = dotenv_values(ROOT / ".env", encoding="utf-8-sig")
    interface = os.getenv("PROXYAPI_INTERFACE_INDEX") or config.get("PROXYAPI_INTERFACE_INDEX")
    if interface and sys.platform == "win32":
        SESSION.mount("https://api.proxyapi.ru/", ProxyAPIAdapter(int(interface)))
    proxy = os.getenv("PROXYAPI_API_KEY") or config.get("PROXYAPI_API_KEY")
    if not proxy and proxy_env:
        proxy = dotenv_values(proxy_env, encoding="utf-8-sig").get("PROXYAPI_API_KEY")
    key = os.getenv("PINECONE_API_KEY") or config.get("PINECONE_API_KEY")
    if not proxy or (not test_vector and not key):
        raise ValueError("Заполните PROXYAPI_API_KEY и PINECONE_API_KEY в файле .env.")
    return proxy, {"Api-Key": key, "X-Pinecone-API-Version": "2025-10"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proxy-env", type=Path, help="Дополнительный .env с ключом ProxyAPI")
    parser.add_argument("--test-vector", action="store_true", help="Проверить только эмбеддинг")
    args = parser.parse_args()
    catalog, questions = load_data()
    proxy, headers = settings(args.proxy_env, args.test_vector)

    texts = list(catalog.values())
    first = embed(texts[:1], proxy)[0]
    sample = {"id": next(iter(catalog)), "dimension": len(first),
              "first_values": first[:5], "norm": math.hypot(*first)}
    print("Тестовый вектор:", sample)
    if args.test_vector:
        return

    host = prepare_index(headers)
    namespace = namespace_for(catalog)
    print(f"Индекс {INDEX} готов. Раздел {namespace}.")
    vectors = [first] + embed(texts[1:], proxy)
    verified = upload(host, headers, namespace, catalog, vectors)
    print(f"Проверено записей в Pinecone: {verified}")
    query_vectors = embed([q["question"] for q in questions], proxy)
    results = []
    for q, vector in zip(questions, query_vectors, strict=True):
        hits = search(host, headers, namespace, vector, catalog)
        results.append({**q, "matches": hits})
        print("\n" + q["question"])
        for hit in hits:
            print(f"  {hit['id']}  {hit['score']:.4f}  {hit['text']}")
    report = {"run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "index": INDEX, "namespace": namespace, "metric": "cosine",
              "provider": "ProxyAPI", "model": MODEL, "sample": sample,
              "verified": verified, "top_k": TOP_K, "results": results}
    path = ROOT / "results.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save_report(report)
    print("\nРезультаты сохранены в results.json и results.md")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, RuntimeError, TimeoutError, requests.RequestException) as exc:
        sys.exit(f"Ошибка: {exc}")
