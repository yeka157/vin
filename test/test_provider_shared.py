"""The shared provider flow: checks before sending, plugging in any client, and error wording."""

from contextlib import AbstractContextManager
from threading import Event
from types import TracebackType
from typing import TypedDict
import unittest

import httpx2
import openai

from vin import agent
from vin.provider.events import ReplyEvents
from vin.types.events import EventSender, ReplyEvent
from vin.provider.shared import error_message, stream_reply
from vin.types.agent import Outcome
from vin.types.history import History

SECRET = "sk-secret-value"


def status_error(status: int, code: object = None, message: str = "bad") -> openai.APIStatusError:
    request = httpx2.Request("POST", "https://example.test/v1")
    return openai.APIStatusError(message, response=httpx2.Response(status, request=request),
                                 body={"message": message, "code": code})


class Flags(TypedDict, total=False):
    search: bool
    fetch: bool


class FakeClient(AbstractContextManager[object]):
    def __init__(self) -> None:
        self.closed = False

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None,
                 traceback: TracebackType | None) -> None:
        self.closed = True


class StreamReplyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.events = ReplyEvents()
        self.cancel = Event()
        self.clients: list[FakeClient] = []
        self.keys: list[str] = []
        self.searches: list[bool] = []
        self.fetches: list[bool] = []

    def connect(self, key: str) -> FakeClient:
        self.keys.append(key)
        client = FakeClient()
        self.clients.append(client)
        return client

    def run_reply(self, key: str | None = SECRET, model: object = "any/model", problem: str | None = None,
                  search: bool | None = None, fetch: bool | None = None) -> list[ReplyEvent]:
        def complete(client: FakeClient, model: str, history: History, send: EventSender, cancel_event: Event, *,
                     compact_only: bool, subagent: bool, task: bool, search: bool,
                     fetch: bool) -> tuple[History, bool]:
            self.searches.append(search)
            self.fetches.append(fetch)
            send("text", f"answer from {model}")
            return [{"type": "message", "role": "assistant",
                     "content": [{"type": "output_text", "text": "answer"}]}], True

        flags: Flags = {}
        if search is not None:
            flags["search"] = search
        if fetch is not None:
            flags["fetch"] = fetch
        stream_reply("Fake", key, model, [{"role": "user", "content": "hi"}], self.events, self.cancel,
                     connect=self.connect, complete=complete, problem=problem, **flags)
        result: list[ReplyEvent] = []
        while not self.events.empty():
            result.append(self.events.get_nowait())
        return result

    def test_any_client_and_wire_format_can_plug_in(self) -> None:
        events = self.run_reply()
        self.assertEqual(events[0], ("text", "answer from any/model"))
        self.assertEqual(events[-1][0], "complete")
        self.assertEqual(self.keys, [SECRET])
        self.assertTrue(self.clients[0].closed)

    def test_web_search_is_off_unless_asked_for_and_reaches_the_request(self) -> None:
        _ = self.run_reply()
        _ = self.run_reply(search=True)
        _ = self.run_reply(search=False)
        self.assertEqual(self.searches, [False, True, False])

    def test_web_fetch_is_off_unless_asked_for_and_reaches_the_request(self) -> None:
        _ = self.run_reply()
        _ = self.run_reply(fetch=True)
        _ = self.run_reply(fetch=False)
        self.assertEqual(self.fetches, [False, True, False])

    def test_checks_run_in_order_before_connecting(self) -> None:
        cases: list[tuple[str | None, object, str | None, str]] = [
            (None, "m", None, "Sign in with /login before sending a message."),
            ("  ", "m", "ignored", "Sign in with /login before sending a message."),
            (SECRET, "m", "Plan is not enabled.", "Plan is not enabled."),
            (SECRET, None, None, "Choose a model with /model before sending a message."),
            (SECRET, " ", None, "Choose a model with /model before sending a message."),
        ]
        for key, model, problem, message in cases:
            with self.subTest(message=message, key=key, model=model):
                self.setUp()
                self.assertEqual(self.run_reply(key, model, problem), [("error", message)])
                self.assertEqual(self.clients, [])

    def test_cancel_before_start_sends_nothing(self) -> None:
        self.cancel.set()
        self.assertEqual(self.run_reply(), [])
        self.assertEqual(self.clients, [])


class ErrorMessageTests(unittest.TestCase):
    def test_wording_uses_the_provider_name(self) -> None:
        request = httpx2.Request("POST", "https://example.test/v1")
        cases: list[tuple[Exception, str]] = [
            (openai.APITimeoutError(request), "Fake request timed out. Please try again."),
            (openai.APIConnectionError(request=request), "Could not connect to Fake. Please try again."),
            (openai.APIError("stream broke", request, body=None), "Fake response did not complete. Please try again."),
            (RuntimeError(SECRET), "Fake request failed. Please try again."),
            (status_error(500), "Fake request failed (HTTP 500). bad"),
        ]
        for error, message in cases:
            with self.subTest(error=type(error).__name__):
                self.assertEqual(error_message(error, "Fake", SECRET, {}), ("error", message))

    def test_provider_statuses_win_and_429_is_a_rate_limit(self) -> None:
        statuses: dict[int, Outcome] = {402: ("error", "Out of credits.")}
        self.assertEqual(error_message(status_error(402), "Fake", SECRET, statuses), ("error", "Out of credits."))
        self.assertEqual(error_message(status_error(429), "Fake", SECRET, {}),
                         ("rate_limit", "Fake request failed (HTTP 429). bad"))

    def test_too_long_conversation_beats_provider_statuses(self) -> None:
        error = status_error(400, "context_length_exceeded")
        self.assertEqual(error_message(error, "Fake", SECRET, {400: ("error", "Other.")}), ("error", agent.CONTEXT_FULL))

    def test_safe_codes_are_shown_but_secrets_and_repeated_statuses_are_not(self) -> None:
        self.assertEqual(error_message(status_error(400, "invalid_value"), "Fake", SECRET, {})[1],
                         "Fake request failed (HTTP 400). code=invalid_value. bad")
        for code in (SECRET, "400", "bad\ncode", 400):
            with self.subTest(code=code):
                self.assertEqual(error_message(status_error(400, code), "Fake", SECRET, {})[1],
                                 "Fake request failed (HTTP 400). bad")

    def test_the_providers_own_reason_is_shown_on_one_line_without_secrets(self) -> None:
        batch = ":batch models cannot be used with the chat/completions endpoint"
        cases: list[tuple[openai.APIStatusError, str]] = [
            (status_error(404, message=batch), f"Fake request failed (HTTP 404). {batch}"),
            (status_error(404, message="line one\n\tline   two"), "Fake request failed (HTTP 404). line one line two"),
            (status_error(404, message="x" * 500), "Fake request failed (HTTP 404). " + "x" * 200),
            (status_error(404, message=f"bad key {SECRET}"), "Fake request failed (HTTP 404)."),
            (status_error(404, message="   "), "Fake request failed (HTTP 404)."),
        ]
        for error, message in cases:
            with self.subTest(message=message[:50]):
                self.assertEqual(error_message(error, "Fake", SECRET, {})[1], message)
        request = httpx2.Request("POST", "https://example.test/v1")
        for body in (None, "plain text", {"message": 5}):
            with self.subTest(body=body):
                error = openai.APIStatusError("x", response=httpx2.Response(404, request=request), body=body)
                self.assertEqual(error_message(error, "Fake", SECRET, {})[1], "Fake request failed (HTTP 404).")


if __name__ == "__main__":
    unittest.main()
