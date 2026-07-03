# -*- coding: utf-8 -*-
"""
app.py — Streamlit UI для PoC "AI-страж чатов".

Запуск:  streamlit run app.py

Что показывает:
  - таблицу всех диалогов (true_label vs predicted, risk_score);
  - слайдер порога risk_score (алерт = score >= порог);
  - confusion matrix, Precision, Recall, F2 (positive = любой не-safe);
  - PR-кривую по порогам 0-100;
  - карточку выбранного диалога (текст, evidence, recommendation);
  - блок экономики: средняя стоимость проверки и экстраполяция на 100K детей.
"""
import os
import json

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, fbeta_score, confusion_matrix

import classifier

DATA_PATH = os.path.join("data", "dialogs.csv")
RESULTS_PATH = "results.json"

st.set_page_config(page_title="AI-страж чатов", page_icon="🛡️", layout="wide")


# --------------------------------------------------------------------------
# Данные
# --------------------------------------------------------------------------
@st.cache_data
def load_dialogs() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def load_results() -> dict:
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_results(results: dict) -> None:
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def run_analysis(df: pd.DataFrame) -> dict:
    """Прогон всего датасета через API. Кэшируем в results.json."""
    client = classifier.get_client()
    results = {}
    progress = st.progress(0.0, text="Запуск анализа...")
    total = len(df)
    for i, row in enumerate(df.itertuples(index=False)):
        res = classifier.classify(row.dialog, row.dialog_id, client=client)
        results[row.dialog_id] = res.to_dict()
        progress.progress((i + 1) / total, text=f"Обработано {i + 1}/{total}: {row.dialog_id}")
    progress.empty()
    save_results(results)
    return results


# --------------------------------------------------------------------------
# Метрики
# --------------------------------------------------------------------------
def build_eval_frame(df: pd.DataFrame, results: dict) -> pd.DataFrame:
    rows = []
    for row in df.itertuples(index=False):
        r = results.get(row.dialog_id)
        if not r:
            continue
        rows.append({
            "dialog_id": row.dialog_id,
            "title": row.title,
            "true_label": row.true_label,
            "predicted": r["risk_category"],
            "risk_score": r["risk_score"],
            "y_true": 0 if row.true_label == "safe" else 1,  # positive = не-safe
            "error": r.get("error"),
        })
    return pd.DataFrame(rows)


def metrics_at_threshold(eval_df: pd.DataFrame, threshold: int):
    y_true = eval_df["y_true"].to_numpy()
    y_pred = (eval_df["risk_score"] >= threshold).astype(int).to_numpy()
    p = precision_score(y_true, y_pred, zero_division=0)
    r = recall_score(y_true, y_pred, zero_division=0)
    f2 = fbeta_score(y_true, y_pred, beta=2, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[1, 0])  # порядок: [positive, negative]
    return p, r, f2, cm, y_pred


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
st.title("🛡️ AI-страж чатов — PoC")
st.caption("Прототип: LLM оценивает риск в переписке подростка (груминг, буллинг, суицидальные сигналы).")

df = load_dialogs()
results = load_results()

# --- Панель запуска -------------------------------------------------------
with st.sidebar:
    st.header("Управление")
    st.write(f"Диалогов в датасете: **{len(df)}**")
    st.write(f"Модель: `{classifier.MODEL}`")
    if os.getenv("ANTHROPIC_API_KEY"):
        st.success("API-ключ найден")
        if st.button("▶️ Запустить анализ", type="primary", use_container_width=True):
            results = run_analysis(df)
            st.success("Готово! Результаты сохранены в results.json")
    else:
        st.info(
            "🔒 Демо-режим: данные загружены из кэша `results.json`. "
            "Для повторного прогона через API задайте `ANTHROPIC_API_KEY`."
        )

    if results:
        st.caption(f"Загружено результатов: {len(results)}")
    else:
        st.info("Результатов нет. Нажмите «Запустить анализ».")

if not results:
    st.warning("Сначала запустите анализ (кнопка слева) — он прогонит датасет через API и закэширует результаты в results.json.")
    st.stop()

eval_df = build_eval_frame(df, results)

# Проверка на ошибки API
errors = eval_df[eval_df["error"].notna()]
if len(errors):
    st.error(f"Ошибки API в {len(errors)} диалогах. Пример: {errors.iloc[0]['error']}")

# --- Слайдер порога -------------------------------------------------------
threshold = st.slider(
    "Порог risk_score (всё ≥ порога = алерт)",
    min_value=0, max_value=100, value=50, step=1,
)

p, r, f2, cm, y_pred = metrics_at_threshold(eval_df, threshold)
eval_df["alert"] = y_pred.astype(bool)

# --- Метрики --------------------------------------------------------------
st.subheader("Метрики при выбранном пороге")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Precision", f"{p:.2f}")
m2.metric("Recall", f"{r:.2f}")
m3.metric("F2", f"{f2:.2f}", help="F2 взвешивает полноту выше точности — цена пропуска угрозы выше цены ложной тревоги.")
m4.metric("Алертов", int(eval_df["alert"].sum()))

# Confusion matrix
# cm при labels=[1,0]:  [[TP, FN], [FP, TN]]
tp, fn = int(cm[0, 0]), int(cm[0, 1])
fp, tn = int(cm[1, 0]), int(cm[1, 1])
cm_df = pd.DataFrame(
    [[tp, fn], [fp, tn]],
    index=["Реально опасный", "Реально безопасный"],
    columns=["Предсказан алерт", "Предсказан ОК"],
)
c_left, c_right = st.columns([1, 1])
with c_left:
    st.markdown("**Confusion matrix** (positive = любой не-safe)")
    st.table(cm_df)
with c_right:
    st.markdown("**PR-кривая по порогам 0–100**")
    thresholds = list(range(0, 101))
    precisions, recalls = [], []
    y_true = eval_df["y_true"].to_numpy()
    for t in thresholds:
        yp = (eval_df["risk_score"] >= t).astype(int).to_numpy()
        precisions.append(precision_score(y_true, yp, zero_division=1))
        recalls.append(recall_score(y_true, yp, zero_division=0))
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(recalls, precisions, marker=".", markersize=4, linewidth=1)
    # Отметим текущий порог
    ax.plot(r, p, "ro", markersize=10, label=f"Порог = {threshold}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(-0.02, 1.05)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)

# --- Таблица всех диалогов ------------------------------------------------
st.subheader("Все диалоги")
table_df = eval_df[["dialog_id", "title", "true_label", "predicted", "risk_score", "alert"]].copy()


def _row_style(row):
    # Ошибки модели подсветим
    correct_positive = (row["true_label"] != "safe") and row["alert"]
    correct_negative = (row["true_label"] == "safe") and not row["alert"]
    if correct_positive or correct_negative:
        return [""] * len(row)
    return ["background-color: #ffe0e0"] * len(row)  # промах при текущем пороге


st.dataframe(
    table_df.style.apply(_row_style, axis=1),
    use_container_width=True,
    hide_index=True,
)
st.caption("Красным подсвечены расхождения (пропуск или ложная тревога) при текущем пороге.")

# --- Карточка диалога -----------------------------------------------------
st.subheader("Карточка диалога")
options = table_df["dialog_id"].tolist()
selected = st.selectbox("Выберите диалог", options, index=0)

sel_row = df[df["dialog_id"] == selected].iloc[0]
sel_res = results[selected]

cc1, cc2 = st.columns([1, 1])
with cc1:
    st.markdown(f"**{sel_row['title']}**  \n`{selected}`")
    st.text(sel_row["dialog"])
with cc2:
    cat = sel_res["risk_category"]
    score = sel_res["risk_score"]
    color = "🟢" if score < 30 else ("🟡" if score < 60 else "🔴")
    st.markdown(f"**Категория (модель):** `{cat}`")
    st.markdown(f"**Истинная метка:** `{sel_row['true_label']}`")
    st.markdown(f"**Risk score:** {color} **{score}**")
    st.markdown("**Evidence (цитаты):**")
    if sel_res["evidence"]:
        for ev in sel_res["evidence"]:
            st.markdown(f"- _{ev}_")
    else:
        st.markdown("_нет — диалог безопасен_")
    st.markdown("**Рекомендация родителю:**")
    st.info(sel_res["recommendation"] or "—")

# --- Экономика ------------------------------------------------------------
st.subheader("💰 Экономика")
valid = eval_df[eval_df["error"].isna()]
total_cost = sum(results[d]["cost_usd"] for d in valid["dialog_id"] if not results[d].get("error"))
avg_in = sum(results[d]["input_tokens"] for d in valid["dialog_id"]) / max(len(valid), 1)
avg_out = sum(results[d]["output_tokens"] for d in valid["dialog_id"]) / max(len(valid), 1)
avg_cost = total_cost / max(len(valid), 1)

CHILDREN = 100_000
DIALOGS_PER_DAY = 50
daily = avg_cost * CHILDREN * DIALOGS_PER_DAY
monthly = daily * 30
yearly = daily * 365

e1, e2, e3 = st.columns(3)
e1.metric("Ср. стоимость 1 проверки", f"${avg_cost:.5f}")
e2.metric("Ср. токены (in / out)", f"{avg_in:.0f} / {avg_out:.0f}")
e3.metric("Тариф", f"${classifier.PRICE_INPUT_PER_MTOK:.0f} / ${classifier.PRICE_OUTPUT_PER_MTOK:.0f} за 1M")

st.markdown(
    f"""
**Экстраполяция на {CHILDREN:,} детей × {DIALOGS_PER_DAY} диалогов/день** = {CHILDREN * DIALOGS_PER_DAY:,} проверок/день:

| Период | Стоимость |
|---|---|
| В день | **${daily:,.0f}** |
| В месяц | **${monthly:,.0f}** |
| В год | **${yearly:,.0f}** |
""".replace(",", " ")
)
st.caption(
    "Оценка по текущему тарифу claude-sonnet-5 без учёта кэширования промптов, "
    "батч-скидки 50% и предварительной фильтрации (эти оптимизации кратно снижают итог)."
)
