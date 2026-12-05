# Heart Disease Prediction (Orange + Streamlit)

A web app that predicts heart disease from 13 patient measurements.
The model is a Logistic Regression built in **Orange Data Mining** on the
UCI Cleveland Heart Disease dataset (303 patients, 80/20 split; AUC 0.914, CA 90%).

Files:
- `app.py` – Streamlit app (form with 13 inputs → prediction + probability)
- `heart_model.pkcls` – model saved with Orange's *Save Model* widget
- `requirements.txt` – `streamlit`, `orange3`

For educational use only, not a medical diagnosis.
