# 🚀 Деплой демо на Streamlit Community Cloud (бесплатно, без ключа)

Демо работает **из кэша** `results.json` — API-ключ на хостинге не нужен, токены не тратятся,
кнопка «Запустить анализ» в демо-режиме скрыта. Асату и партнёру отправляете одну ссылку,
они кликают и играют без установки.

## Шаг 1. Залить код на GitHub

Локальный коммит я уже сделал. Осталось создать пустой репозиторий на GitHub и запушить.

1. Зайдите на https://github.com/new → имя, например `kids-security-demo`.
   **Private тоже подойдёт** — Streamlit Cloud умеет деплоить приватные репы.
   Ничего не отмечайте (README/gitignore не нужны, они уже есть).
2. В терминале, **находясь в папке проекта**:

```bash
cd "/Users/dmitrijvatutov/Desktop/1AI/Freelancer (Devnova.work)/Клиенты/Kids_Security"
git remote add origin https://github.com/ВАШ_ЛОГИН/kids-security-demo.git
git branch -M main
git push -u origin main
```

## Шаг 2. Задеплоить

1. Откройте https://share.streamlit.io → **Sign in with GitHub**.
2. **Create app** → **Deploy a public app from a repo** (или private).
3. Заполните:
   - **Repository:** `ВАШ_ЛОГИН/kids-security-demo`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. **Deploy**. Через ~1–2 минуты получите ссылку вида
   `https://kids-security-demo.streamlit.app` — её и отправляете.

> Секреты (`ANTHROPIC_API_KEY`) добавлять **не нужно** — демо крутится из кэша.
> Если позже захотите, чтобы на хостинге можно было **перезапускать анализ вживую**,
> скажите — добавлю чтение ключа из Streamlit Secrets (2 строки), и вы впишете ключ
> в Settings → Secrets.

## Проверка перед показом

- Открыть ссылку в режиме инкогнито (убедиться, что грузится без вашего ключа).
- Подвигать слайдер порога — метрики и PR-кривая должны меняться.
- Открыть в карточке диалог `groom_01` или `harm_01` — видны evidence и рекомендация.

---

### Альтернатива без git — Hugging Face Spaces

Если не хочется возиться с git: https://huggingface.co/new-space → SDK **Streamlit** →
перетащить все файлы проекта через веб-интерфейс (Files → Add file → Upload). Запустится так же.
