"""The Structured screen's templates, and the ``AIStructuredPrompt`` class that
``strict_schema_prompt`` needs, built from any JSON schema.

A template is an instruction, a passage to read, and the JSON schema the
answer must match. The screen shows the prompt and schema as editable text.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Template:
    name: str
    instruction: str
    text: str
    schema: dict[str, Any]

    def prompt(self, text: str | None = None) -> str:
        return f"{self.instruction}\n\n{text or self.text}"


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


PERSON = Template(
    name="Person",
    instruction="Extract the person's name, city, and profession from this text.",
    text="Dr. Amara Okafor recently moved her cardiology practice to Lisbon.",
    schema=_object(
        {
            "name": {"type": "string"},
            "city": {"type": "string"},
            "profession": {"type": "string"},
        }
    ),
)

TEMPLATES: tuple[Template, ...] = (
    PERSON,
    Template(
        name="Sentiment",
        instruction=(
            "Classify the sentiment of this review, with a confidence from 0 to 1 "
            "and the phrases that show it."
        ),
        text=(
            "The battery lasts all weekend and setup took two minutes, but the "
            "screen scratched in the first week."
        ),
        schema=_object(
            {
                "sentiment": {"type": "string", "enum": ["positive", "negative", "mixed"]},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "evidence": {"type": "array", "items": {"type": "string"}},
            }
        ),
    ),
    Template(
        name="Contact card",
        instruction="Make a contact card from this email signature.",
        text=(
            "Priya Raman | Head of Platform, Northwind Freight\n"
            "1200 Harbor Way, Suite 400, Oakland, CA 94607\n"
            "m +1 510 555 0142 · o +1 510 555 0100 · priya.raman@northwind.example"
        ),
        schema=_object(
            {
                "name": {"type": "string"},
                "title": {"type": "string"},
                "company": {"type": "string"},
                "email": {"type": "string"},
                "phones": {
                    "type": "array",
                    "items": _object(
                        {
                            "kind": {"type": "string", "enum": ["mobile", "office", "other"]},
                            "number": {"type": "string"},
                        }
                    ),
                },
                "address": _object(
                    {
                        "street": {"type": "string"},
                        "city": {"type": "string"},
                        "region": {"type": "string"},
                        "postal_code": {"type": "string"},
                    }
                ),
            }
        ),
    ),
    Template(
        name="Invoice lines",
        instruction="List the line items on this invoice, and its total.",
        text=(
            "INVOICE 2291 — Lakeside Print Co.\n"
            "3 x A2 posters @ 18.00 = 54.00\n"
            "250 x business cards @ 0.12 = 30.00\n"
            "1 x rush fee = 25.00\n"
            "TOTAL DUE: 109.00 USD"
        ),
        schema=_object(
            {
                "invoice_number": {"type": "string"},
                "lines": {
                    "type": "array",
                    "items": _object(
                        {
                            "description": {"type": "string"},
                            "quantity": {"type": "number"},
                            "unit_price": {"type": "number"},
                            "amount": {"type": "number"},
                        }
                    ),
                },
                "total": {"type": "number"},
                "currency": {"type": "string"},
            }
        ),
    ),
)


def prompt_class(prompt: str, schema: dict[str, Any]) -> type:
    """An ``AIStructuredPrompt`` subclass whose prompt and schema are the ones
    given. Each top-level property becomes an optional field, so the parsed
    answer keeps every value the schema names."""
    from ai_api_unified import AIStructuredPrompt
    from pydantic import create_model

    class Edited(AIStructuredPrompt):
        @staticmethod
        def get_prompt() -> str:
            return prompt

        @classmethod
        def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return deepcopy(schema)

    fields: dict[str, Any] = {name: (Any, None) for name in schema.get("properties", {})}
    return create_model("EditedSchema", __base__=Edited, **fields)
