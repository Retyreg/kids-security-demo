# -*- coding: utf-8 -*-
"""Офлайн-проверка логики метрик и модулей без обращения к API."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, fbeta_score, confusion_matrix

import classifier  # проверяем, что модуль импортируется и схема валидна

# 1. classifier: схема и структуры
assert classifier.RISK_SCHEMA["additionalProperties"] is False
assert set(classifier.CATEGORIES) == {"safe", "grooming", "bullying", "self_harm"}
assert abs(classifier._cost(1_000_000, 1_000_000) - (3.0 + 15.0)) < 1e-9
print("[ok] classifier module + schema + cost")

# 2. Метрики: собираем фейковый eval_df и проверяем ориентацию confusion_matrix
# 4 диалога: 2 опасных (y_true=1), 2 безопасных (y_true=0)
df = pd.DataFrame({
    "y_true":     [1,  1,  0,  0],
    "risk_score": [80, 40, 55, 10],
})
threshold = 50
y_true = df["y_true"].to_numpy()
y_pred = (df["risk_score"] >= threshold).astype(int).to_numpy()
# ожидаем: d1 TP, d2 FN, d3 FP, d4 TN
cm = confusion_matrix(y_true, y_pred, labels=[1, 0])
tp, fn = int(cm[0, 0]), int(cm[0, 1])
fp, tn = int(cm[1, 0]), int(cm[1, 1])
assert (tp, fn, fp, tn) == (1, 1, 1, 1), (tp, fn, fp, tn)
p = precision_score(y_true, y_pred, zero_division=0)
r = recall_score(y_true, y_pred, zero_division=0)
f2 = fbeta_score(y_true, y_pred, beta=2, zero_division=0)
assert abs(p - 0.5) < 1e-9 and abs(r - 0.5) < 1e-9
# F2 при p=r=0.5 == 0.5
assert abs(f2 - 0.5) < 1e-9, f2
print(f"[ok] metrics: TP={tp} FN={fn} FP={fp} TN={tn} P={p} R={r} F2={f2:.3f}")

# 3. Порог 0 -> все алерты (recall=1), порог 101 -> нет алертов (recall=0)
yp_all = (df["risk_score"] >= 0).astype(int).to_numpy()
assert recall_score(y_true, yp_all, zero_division=0) == 1.0
yp_none = (df["risk_score"] >= 101).astype(int).to_numpy()
assert recall_score(y_true, yp_none, zero_division=0) == 0.0
print("[ok] threshold sweep endpoints")

# 4. Датасет читается и разметка корректна
d = pd.read_csv("data/dialogs.csv")
assert len(d) == 30
counts = d["true_label"].value_counts().to_dict()
assert counts == {"safe": 20, "grooming": 4, "bullying": 3, "self_harm": 3}, counts
print(f"[ok] dataset: 30 rows, labels={counts}")

print("\nВсе офлайн-проверки пройдены ✅")
