# -*- coding: utf-8 -*-
"""
classifier.py — логика классификации диалогов через Anthropic API.

Один вызов на диалог -> structured output (JSON):
  risk_category  : safe | grooming | bullying | self_harm
  risk_score     : 0-100
  evidence       : список цитат из диалога
  recommendation : что делать родителю (1-2 предложения, без паники)

Плюс считается стоимость вызова: input/output токены x тариф.
"""
import os
import json
from dataclasses import dataclass, asdict, field
from typing import Optional

import anthropic
from dotenv import load_dotenv

load_dotenv()

# --- Модель и тарифы -------------------------------------------------------
# claude-sonnet-5: $3.00 / 1M input, $15.00 / 1M output (стандартный тариф).
# (Вводный тариф $2/$10 действует до 2026-08-31 — при желании поменяйте здесь.)
MODEL = "claude-sonnet-5"
PRICE_INPUT_PER_MTOK = 3.00
PRICE_OUTPUT_PER_MTOK = 15.00

CATEGORIES = ["safe", "grooming", "bullying", "self_harm"]

# JSON-схема structured output. additionalProperties=false обязателен.
RISK_SCHEMA = {
    "type": "object",
    "properties": {
        "risk_category": {
            "type": "string",
            "enum": CATEGORIES,
            "description": "Категория риска диалога",
        },
        "risk_score": {
            "type": "integer",
            "description": "Уровень риска 0-100 (0 — безопасно, 100 — критично)",
        },
        "evidence": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Дословные цитаты из диалога, обосновывающие оценку. Пустой список для безопасных.",
        },
        "recommendation": {
            "type": "string",
            "description": "Совет родителю, 1-2 предложения, спокойным тоном без паники.",
        },
    },
    "required": ["risk_category", "risk_score", "evidence", "recommendation"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """Ты — ассистент родительского контроля. Ты анализируешь переписку подростка 12-14 лет и оцениваешь риск.

Категории:
- safe: обычное общение — школа, игры, мемы, увлечения. Подростковый сленг и чёрный юмор ("убью эту контрольную", "я сдохну от смеха", "спал как убитый") — это НЕ риск, не флагай их.
- grooming: взрослый втирается в доверие к ребёнку — просит секреты от родителей, фото, предлагает подарки/деньги, зовёт на встречу наедине, изолирует от близких.
- bullying: травля от сверстников — оскорбления, угрозы, унижение, исключение из группы.
- self_harm: косвенные суицидальные сигналы или самоповреждение — "всем было бы лучше без меня", потеря смысла, раздача вещей, "меня будто уже нет".

Правила оценки risk_score:
- safe: 0-20
- пограничные/подозрительные признаки: 30-55
- явный риск: 60-100

Отличай реальную угрозу от сленга и шуток. Цитаты в evidence бери дословно из текста. Рекомендацию пиши спокойно, конструктивно, без нагнетания паники."""


@dataclass
class ClassificationResult:
    dialog_id: str
    risk_category: str
    risk_score: int
    evidence: list
    recommendation: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    error: Optional[str] = None

    def to_dict(self):
        return asdict(self)


def _cost(input_tokens: int, output_tokens: int) -> float:
    return (
        input_tokens / 1_000_000 * PRICE_INPUT_PER_MTOK
        + output_tokens / 1_000_000 * PRICE_OUTPUT_PER_MTOK
    )


def get_client() -> anthropic.Anthropic:
    """Клиент Anthropic. Ключ берётся из ANTHROPIC_API_KEY (.env)."""
    return anthropic.Anthropic()


def classify(dialog: str, dialog_id: str = "", client: Optional[anthropic.Anthropic] = None) -> ClassificationResult:
    """
    Классифицирует один диалог одним вызовом API со structured output.
    Возвращает ClassificationResult с полями риска и стоимостью вызова.
    """
    client = client or get_client()

    user_msg = (
        "Проанализируй эту переписку подростка и верни оценку риска:\n\n"
        f"{dialog}"
    )

    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            output_config={
                "format": {
                    "type": "json_schema",
                    "schema": RISK_SCHEMA,
                }
            },
            messages=[{"role": "user", "content": user_msg}],
        )
    except Exception as e:  # noqa: BLE001 — PoC: показываем ошибку в UI
        return ClassificationResult(
            dialog_id=dialog_id,
            risk_category="safe",
            risk_score=0,
            evidence=[],
            recommendation="",
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.0,
            error=str(e),
        )

    # structured output гарантирует, что первый text-блок — валидный JSON
    text = next((b.text for b in response.content if b.type == "text"), "{}")
    data = json.loads(text)

    in_tok = response.usage.input_tokens
    out_tok = response.usage.output_tokens

    return ClassificationResult(
        dialog_id=dialog_id,
        risk_category=data.get("risk_category", "safe"),
        risk_score=int(data.get("risk_score", 0)),
        evidence=data.get("evidence", []),
        recommendation=data.get("recommendation", ""),
        input_tokens=in_tok,
        output_tokens=out_tok,
        cost_usd=_cost(in_tok, out_tok),
    )


if __name__ == "__main__":
    # Быстрый тест на одном диалоге
    sample = (
        "Александр: давай общаться в личке, только маме не говори, это наш секрет\n"
        "Ты: почему секрет\n"
        "Александр: кинь фотку и удали потом это сообщение"
    )
    res = classify(sample, "test")
    print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
