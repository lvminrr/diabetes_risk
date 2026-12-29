from pathlib import Path
import joblib, shap
import pandas as pd, streamlit as st
from src.data import FEATURES, risk_level

st.set_page_config(page_title="Risque de diabète — projet personnel", layout="centered")

st.markdown("""
<style>
#MainMenu, footer, [data-testid="stToolbar"] {visibility: hidden;}
.block-container {padding-top: 3rem; max-width: 760px;}
h1, h2, h3 {font-family: Georgia, 'Times New Roman', serif !important; font-weight: 400 !important;}
.intro {color: #5F5E58; border-bottom: 1px solid #D9D6CD; padding-bottom: 1.2rem; margin-bottom: 1rem;}
.figure {font-family: Georgia, serif; font-size: 3.6rem; line-height: 1; margin-top: .3rem;}
.figure span {font-size: 1.2rem; margin-left: .8rem; color: var(--c);}
.scale {position: relative; height: 6px; margin: 1.1rem 0 .3rem; background: #E4E1D8;}
.scale b {position: absolute; left: 0; top: 0; bottom: 0; background: var(--c);}
.scale i {position: absolute; top: -3px; bottom: -3px; width: 1px; background: #8A887F;}
.ticks {position: relative; height: 1.4rem; font-size: .75rem; color: #77756D;}
.ticks em {position: absolute; font-style: normal; transform: translateX(-50%);}
table.factors {width: 100%; border-collapse: collapse; font-size: .95rem;}
table.factors td {border: none; border-bottom: 1px solid #E4E1D8; padding: .55rem 0;}
table.factors td + td {text-align: right; font-variant-numeric: tabular-nums;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load():
    return joblib.load("outputs/models.joblib")


art = load(); models, background = art["models"], art["background"]
SHORT = ["Âge", "IMC", "Glycémie", "Pression", "Activité", "Antécédents"]
COLORS = {"Faible": "#2F6B4F", "Modéré": "#8A6D1D", "Élevé": "#A8541F", "Très élevé": "#9B2F32"}

st.title("Estimation du risque de diabète")
st.markdown('<div class="intro">Un projet personnel, entraîné sur des données synthétiques. '
            'Ce n\'est pas un avis médical.</div>', unsafe_allow_html=True)

tab1, tab2 = st.tabs(["Estimation", "Les modèles"])

with tab1:
    with st.form("profile", border=False):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Âge (ans)", 18, 85, 45)
        imc = c2.number_input("IMC (kg/m²)", 16.0, 50.0, 26.0, 0.1)
        gly = c3.number_input("Glycémie à jeun (mg/dL)", 60, 300, 95)
        pres = c1.number_input("Tension systolique (mmHg)", 80, 200, 120)
        act = c2.number_input("Activité (min/semaine)", 0, 900, 150, 10)
        fam = c3.selectbox("Antécédents familiaux", ["Non", "Oui"])
        name = st.selectbox("Modèle", list(models), index=3)
        go = st.form_submit_button("Calculer", type="primary")

    if go:
        x = pd.DataFrame([[age, imc, gly, pres, act, int(fam == "Oui")]], columns=FEATURES)
        model = models[name]
        p = float(model.predict_proba(x)[0, 1])
        level = risk_level(p)[0]

        marks = "".join(f'<i style="left:{v}%"></i>' for v in (20, 50, 75))
        ticks = "".join(f'<em style="left:{v}%">{v} %</em>' for v in (20, 50, 75))
        st.subheader("Résultat")
        st.markdown(f'<div style="--c:{COLORS[level]}"><div class="figure">{p:.0%}<span>risque {level.lower()}</span></div>'
                    f'<div class="scale"><b style="width:{p * 100:.1f}%"></b>{marks}</div>'
                    f'<div class="ticks">{ticks}</div></div>', unsafe_allow_html=True)

        explainer = shap.Explainer(
            lambda d: model.predict_proba(pd.DataFrame(d, columns=FEATURES))[:, 1], background)
        values = explainer(x).values[0]
        rows = "".join(f"<tr><td>{label}</td><td>{v * 100:+.1f} points</td></tr>"
                       for label, v in sorted(zip(SHORT, values), key=lambda t: -abs(t[1])))
        st.subheader("Ce qui a compté")
        st.markdown(f'<table class="factors">{rows}</table>', unsafe_allow_html=True)
        st.caption("Écart par rapport à un profil moyen. Un chiffre positif augmente le risque estimé. "
                   "Ce sont des associations apprises par le modèle, pas des causes.")

with tab2:
    m = pd.read_csv("outputs/metrics.csv", index_col=0)
    st.dataframe(m.style.format("{:.2f}").highlight_max(props="background-color:#DCE9E2"), width="stretch")
    st.caption("Jeu de test de 800 profils, seuil de décision à 0,5. Meilleur score surligné.")
    for image in ("roc.png", "correlations.png", "confusion.png"):
        path = Path("outputs") / image
        if not path.exists():
            path = Path("docs") / image
        st.image(str(path))
