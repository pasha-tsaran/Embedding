"""Проверки без доступа к сети и без расхода токенов."""

import unittest
from unittest.mock import patch

import main
import bot


class ProjectTest(unittest.TestCase):
    def test_dataset(self):
        catalog, queries = main.load_data()
        self.assertEqual(len(catalog), 24)
        self.assertEqual(len(queries), 5)
        self.assertEqual(len({q["expected"] for q in queries}), 5)

    @patch("main.request")
    def test_embeddings_follow_input_order(self, api):
        a = [0.2] * main.DIMENSION
        b = [0.4] * main.DIMENSION
        api.return_value = {"data": [{"index": 1, "embedding": b}, {"index": 0, "embedding": a}]}
        self.assertEqual(main.embed(["кофе", "чай"], "test"), [a, b])

    @patch("main.request")
    def test_invalid_embedding(self, api):
        for vector in ([1], [float("nan")] * main.DIMENSION, [0] * main.DIMENSION):
            api.return_value = {"data": [{"index": 0, "embedding": vector}]}
            with self.assertRaises(ValueError):
                main.embed(["чай"], "test")

    @patch("main.request")
    def test_incompatible_index(self, api):
        api.side_effect = [{"indexes": [{"name": main.INDEX}]},
                           {"dimension": 1024, "metric": "cosine"}]
        with self.assertRaises(ValueError):
            main.prepare_index({})
        self.assertEqual(api.call_count, 2)

    @patch("main.request")
    def test_text_must_come_from_pinecone(self, api):
        catalog, _ = main.load_data()
        hits = [{"id": uid, "metadata": {"text": catalog[uid]}, "score": score}
                for uid, score in (("T09", 0.81), ("T11", 0.62), ("T10", 0.55))]
        api.return_value = {"matches": hits}
        result = main.search("https://example.invalid", {}, "test", [1], catalog)
        self.assertEqual([x["id"] for x in result], ["T09", "T11", "T10"])
        hits[0]["metadata"]["text"] = "Чужая запись"
        with self.assertRaises(ValueError):
            main.search("https://example.invalid", {}, "test", [1], catalog)


class BotTest(unittest.TestCase):
    def setUp(self):
        self.bot = bot.CatalogBot.__new__(bot.CatalogBot)
        self.bot.catalog, self.bot.queries = main.load_data()
        self.bot.proxy = "test"
        self.bot.headers = {}
        self.bot.host = "https://example.invalid"
        self.bot.namespace = main.namespace_for(self.bot.catalog)

    @patch("bot.embed")
    def test_commands_work_without_api(self, embed):
        self.assertIn("ProxyAPI", self.bot.reply("/start"))
        self.assertIn("/q5", self.bot.reply("/examples"))
        self.assertIn("T24", self.bot.reply("/catalog"))
        self.assertIn("500", self.bot.reply("a" * 501))
        self.assertIn("/help", self.bot.reply("/unknown"))
        embed.assert_not_called()

    @patch("bot.search")
    @patch("bot.embed", return_value=[[0.4, 0.6]])
    def test_examples_send_only_the_question(self, embed, search):
        search.return_value = [{"id": uid, "text": self.bot.catalog[uid], "score": score}
                               for uid, score in (("T22", 0.60), ("T21", 0.52), ("T23", 0.42))]
        answer = self.bot.reply("/q5")
        embed.assert_called_once_with([self.bot.queries[4]["question"]], "test")
        self.assertIn("1. T22", answer)
        self.assertIn(self.bot.catalog["T21"], answer)
        self.assertIn("0.4200", answer)

    @patch("bot.requests.post", side_effect=bot.requests.ConnectionError("hidden-token"))
    def test_token_not_shown_in_error(self, post):
        with self.assertRaises(RuntimeError) as error:
            bot.telegram("hidden-token", "getMe")
        self.assertNotIn("hidden-token", str(error.exception))

    @patch("bot.telegram")
    @patch("bot.time.time", return_value=100)
    def test_poll_only_replies_to_new_private_messages(self, now, call):
        from unittest.mock import Mock
        fake = Mock()
        fake.reply.return_value = "Ответ"
        messages = [{"update_id": i, "message": {"chat": {"type": kind, "id": 7},
                     "text": text, "date": date}} for i, (kind, text, date) in enumerate(
                         [("private", "старый", 45), ("group", "группа", 120),
                          ("private", "вопрос", 121)])]
        call.side_effect = [messages, {}, KeyboardInterrupt()]
        with self.assertRaises(KeyboardInterrupt):
            bot.poll("test", fake)
        fake.reply.assert_called_once_with("вопрос")
        self.assertEqual(call.call_args_list[1].kwargs["text"], "Ответ")
        self.assertEqual(call.call_args_list[2].kwargs["offset"], 3)


if __name__ == "__main__":
    unittest.main()
