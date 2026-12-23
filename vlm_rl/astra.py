"""Open-loop structured action plans via the OpenAI Responses API."""

import json
from collections.abc import Callable, Mapping, Sequence

from openai import APIError, OpenAI

from .intervention import Plan, Request
from .rollout import Action, Observation


class AstraGuide:
    model = "gpt-6.3-astra"

    def __init__(
        self,
        prompt: Callable[[Request], str],
        actions: Mapping[str, Action],
        *,
        max_calls: int,
        legal_actions: Callable[[Observation], Sequence[Action]] | None = None,
        client: OpenAI | None = None,
        strategy: bool = False,
    ):
        if max_calls < 1 or not actions:
            raise ValueError("positive call budget and available actions required")
        self.prompt = prompt
        self.legal_actions = legal_actions
        self.actions = dict(actions)
        self.client = client
        self.strategy = strategy
        self.max_calls = max_calls
        self.calls = self.input_tokens = self.output_tokens = self.cached_tokens = 0

    def payload(self, request: Request) -> dict:
        """Construct the exact request locally, without credentials or network I/O."""
        names = list(self.actions)
        if request.horizon == 1 and self.legal_actions:
            legal = self.legal_actions(request.observation)
            names = [name for name in names if self.actions[name] in legal]
        schema = {
            "type": "object",
            "properties": {
                "actions": {
                    "type": "array",
                    "items": {"type": "string", "enum": names},
                    "minItems": request.horizon,
                    "maxItems": request.horizon,
                }
            },
            "required": ["actions"],
            "additionalProperties": False,
        }
        instructions = (
            f"Propose exactly {request.horizon} actions maximizing expected environment return. "
            "Actions after episode end are ignored."
        )
        if self.strategy:
            schema["properties"]["strategy"] = {"type": "string"}
            schema["required"].append("strategy")
            instructions += (
                " In strategy, summarize the intended effect in one short sentence."
            )
        return {
            "model": self.model,
            "instructions": instructions,
            "input": self.prompt(request),
            "reasoning": {"effort": "low"},
            "max_output_tokens": 512,
            "store": False,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "action_plan",
                    "strict": True,
                    "schema": schema,
                }
            },
        }

    def __call__(self, request: Request) -> Plan:
        if self.calls >= self.max_calls:
            raise ValueError("Astra call budget exhausted")
        payload = self.payload(request)
        if self.client is None:
            self.client = OpenAI(max_retries=0, timeout=60.0)
        self.calls += 1
        try:
            response = self.client.responses.create(**payload)
        except APIError as exc:
            raise ValueError(f"{type(exc).__name__} ({exc.code})") from exc

        if response.usage:
            self.input_tokens += response.usage.input_tokens
            self.output_tokens += response.usage.output_tokens
            details = response.usage.input_tokens_details
            if details:
                self.cached_tokens += details.cached_tokens
        if response.status != "completed" or not response.output_text:
            raise ValueError("Astra refused or returned an incomplete plan")
        try:
            result = json.loads(response.output_text)
            names = result["actions"]
            strategy = result["strategy"] if self.strategy else ""
            if not isinstance(strategy, str):
                raise TypeError("missing strategy")
            if not isinstance(names, list) or len(names) != request.horizon:
                raise ValueError("wrong number of actions")
            return Plan(tuple(self.actions[name] for name in names), strategy)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("malformed Astra plan") from exc
