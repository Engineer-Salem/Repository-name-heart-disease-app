# -*- coding: utf-8 -*-
"""
Heart Disease Prediction app (Orange Logistic Regression model)
تطبيق التنبؤ بأمراض القلب - نموذج الانحدار اللوجستي من برنامج Orange
"""
import pickle
import warnings
from pathlib import Path

import numpy as np
import streamlit as st
import Orange

warnings.filterwarnings("ignore")

MODEL_FILE = Path(__file__).parent / "heart_model.pkcls"

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="centered")


@st.cache_resource
def load_model():
    """Load the model saved from Orange (Save Model widget).
    If the file is missing or cannot be read, train the same Logistic
    Regression on Orange's built-in heart_disease dataset instead."""
    try:
        with open(MODEL_FILE, "rb") as f:
            return pickle.load(f), "heart_model.pkcls"
    except Exception as e:  # noqa: BLE001
        data = Orange.data.Table("heart_disease")
        model = Orange.classification.LogisticRegressionLearner()(data)
        return model, f"retrained (could not load file: {type(e).__name__})"


model, source = load_model()
# original_domain = the columns as in the Orange data (before one-hot encoding)
domain = getattr(model, "original_domain", model.domain)

st.title("❤️ Heart Disease Prediction")
st.markdown("### التنبؤ بأمراض القلب")
st.caption("Logistic Regression model built in Orange · UCI Cleveland Heart Disease data (303 patients)")

# Arabic + English label for every column (names must match Orange exactly)
LABELS = {
    "age": "Age - العمر (سنة)",
    "gender": "Gender - الجنس",
    "chest pain": "Chest pain type - نوع ألم الصدر",
    "rest SBP": "Resting blood pressure - ضغط الدم أثناء الراحة (mm Hg)",
    "cholesterol": "Cholesterol - الكوليسترول (mg/dl)",
    "fasting blood sugar > 120": "Fasting blood sugar > 120 mg/dl - سكر صائم أعلى من 120 (0 = لا, 1 = نعم)",
    "rest ECG": "Resting ECG - تخطيط القلب أثناء الراحة",
    "max HR": "Maximum heart rate - أعلى نبض للقلب",
    "exerc ind ang": "Exercise-induced angina - ذبحة مع المجهود (0 = لا, 1 = نعم)",
    "ST by exercise": "ST depression by exercise - انخفاض ST مع المجهود",
    "slope peak exc ST": "Slope of peak exercise ST - ميل مقطع ST",
    "major vessels colored": "Major vessels colored (0-3) - عدد الأوعية الرئيسية الملونة",
    "thal": "Thalassemia test - فحص الثلاسيميا",
}
# min, max, default, step for numeric columns (ranges from the dataset)
NUMERIC = {
    "age": (20, 90, 54, 1),
    "rest SBP": (80, 220, 130, 1),
    "cholesterol": (100, 600, 240, 1),
    "max HR": (60, 220, 150, 1),
    "ST by exercise": (0.0, 7.0, 1.0, 0.1),
    "major vessels colored": (0, 3, 0, 1),
}

values = {}
with st.form("patient"):
    st.subheader("Patient data - بيانات المريض")
    col1, col2 = st.columns(2)
    for i, var in enumerate(domain.attributes):
        box = col1 if i % 2 == 0 else col2
        label = LABELS.get(var.name, var.name)
        if var.is_discrete:
            values[var.name] = box.selectbox(label, var.values)
        else:
            lo, hi, default, step = NUMERIC.get(var.name, (0.0, 1000.0, 0.0, 1.0))
            values[var.name] = box.number_input(label, min_value=lo, max_value=hi,
                                                value=default, step=step)
    submitted = st.form_submit_button("Predict - توقّع", use_container_width=True)

if submitted:
    row = [values[var.name] for var in domain.attributes]
    table = Orange.data.Table.from_list(domain, [row + [None]])
    pred, probs = model(table, model.ValueProbs)
    label = domain.class_var.values[int(pred[0])]
    # class '1' = heart disease (diameter narrowing > 50%)
    sick_idx = domain.class_var.values.index("1") if "1" in domain.class_var.values else 1
    p_sick = float(probs[0][sick_idx])

    st.divider()
    if label == "1":
        st.error(f"### النتيجة: مصاب 🔴  (Heart disease)\nاحتمال المرض: **{p_sick:.0%}**")
    else:
        st.success(f"### النتيجة: سليم 🟢  (No heart disease)\nاحتمال المرض: **{p_sick:.0%}**")
    st.progress(p_sick, text=f"Probability of disease - احتمال المرض: {p_sick:.1%}")

st.divider()
st.caption(f"Model source: {source}. For educational use only — not a medical diagnosis. "
           "للتعليم فقط وليس تشخيصاً طبياً.")
