from __future__ import annotations

import json
import logging
from collections.abc import Sequence

import requests

LOGGER = logging.getLogger(__name__)

BATCH_SIZE = 8
PROMPT = (
    "Ты помогаешь поиску по сайту застройщика. Ниже куски текста страницы "
    "с номерами в квадратных скобках.\n"
    "Для каждого куска сформулируй до {per_chunk} коротких вопросов на русском, "
    "на которые этот кусок отвечает. Вопросы должны звучать как запросы клиента "
    "(например «какие сроки сдачи у ЖК Акватория»), без «в этом тексте» и без "
    "выдуманных фактов: спрашивай только о том, что есть в куске.\n"
    "Ответ строго JSON-объект, ключи — номера кусков строками, значения — массивы "
    "вопросов. Пример: {{\"1\": [\"вопрос\", \"вопрос\"], \"2\": [\"вопрос\"]}}. "
    "Без пояснений и без markdown."
)


class QuestionGenerator:
    def __init__(
        self,
        api_key: str,
        *,
        model: str = "deepseek-flash",
        base_url: str = "https://api.deepseek.com",
        per_chunk: int = 0,
        timeout: float = 90.0,
    ) -> None:
        self._api_key = api_key.strip()
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._per_chunk = per_chunk
        self._timeout = timeout

    @property
    def enabled(self) -> bool:
        return bool(self._api_key) and self._per_chunk > 0

    def for_chunks(self, chunks: Sequence[str]) -> list[list[str]]:
        result: list[list[str]] = [[] for _ in chunks]
        if not self.enabled or not chunks:
            return result

        for start in range(0, len(chunks), BATCH_SIZE):
            batch = list(chunks[start : start + BATCH_SIZE])
            try:
                answers = self._ask(batch)
            except (requests.RequestException, ValueError, KeyError, TypeError) as error:
                LOGGER.warning("doc2query: %s", error)
                continue
            for offset, questions in enumerate(answers):
                result[start + offset] = questions
        return result

    def _ask(self, chunks: Sequence[str]) -> list[list[str]]:
        numbered = "\n\n".join(
            f"[{index}]\n{chunk}" for index, chunk in enumerate(chunks, 1)
        )
        payload = {
            "model": self._model,
            "messages": [
                {
                    "role": "system",
                    "content": PROMPT.format(per_chunk=self._per_chunk),
                },
                {"role": "user", "content": numbered},
            ],
            "temperature": 0.2,
            "thinking": {"type": "disabled"},
            "response_format": {"type": "json_object"},
            "max_tokens": self._per_chunk * len(chunks) * 40 + 100,
        }
        response = requests.post(
            f"{self._base_url}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout=self._timeout,
        )
        response.raise_for_status()
        message = response.json()["choices"][0]["message"]
        content = str(message.get("content") or "").strip()
        if content.startswith("```"):
            content = content.strip("`")
            content = content.removeprefix("json").strip()
        if not content:
            raise ValueError("empty response")
        data = json.loads(content)
        answers: list[list[str]] = []
        for index in range(1, len(chunks) + 1):
            raw = data.get(str(index)) or []
            if not isinstance(raw, list):
                raw = []
            questions = [
                str(item).strip() for item in raw if str(item).strip()
            ][: self._per_chunk]
            answers.append(questions)
        return answers
