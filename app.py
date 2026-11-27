"""PenguinAI: aplicativo acadêmico Streamlit."""
import pandas as pd
import streamlit as st
from train import FEATURES, fit_and_evaluate

st.set_page_config(page_title="PenguinAI", page_icon="🐧", layout="centered")
st.markdown("""<style>
.block-container {max-width:900px;padding-top:2rem}
.hero {background:linear-gradient(110deg,#0b334d,#0e8491);padding:28px;border-radius:18px;color:white}
.hero h1 {color:white;margin:0}.hero p {color:#e0f8ff;margin:8px 0 0}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🐧 PenguinAI</h1><p>Classificador de espécies — Machine Learning | FECAF</p></div>', unsafe_allow_html=True)
st.write("Informe as medidas de um pinguim para prever sua espécie com base no conjunto de dados Palmer Penguins.")

@st.cache_resource(show_spinner="Treinando e comparando três modelos...")
def load_model():
    model, metrics, _ = fit_and_evaluate()
    return model, metrics

try:
    model, metrics = load_model()
except Exception as exc:
    st.error("Não foi possível preparar o modelo. Verifique a conexão com os dados e as dependências.")
    st.exception(exc)
    st.stop()

with st.form("identificar"):
    a, b = st.columns(2)
    with a:
        bill_length = st.number_input("Comprimento do bico (mm)", min_value=20., max_value=80., value=45., step=.1)
        bill_depth = st.number_input("Profundidade do bico (mm)", min_value=8., max_value=30., value=17., step=.1)
    with b:
        flipper_length = st.number_input("Comprimento da nadadeira (mm)", min_value=150., max_value=260., value=200., step=1.)
        body_mass = st.number_input("Massa corporal (g)", min_value=2000., max_value=7000., value=4000., step=50.)
    submitted = st.form_submit_button("🔎 Identificar espécie", use_container_width=True)

if submitted:
    sample = pd.DataFrame([[bill_length, bill_depth, flipper_length, body_mass]], columns=FEATURES)
    prediction = model.predict(sample)[0]
    prob = model.predict_proba(sample)[0]
    labels = {"Adelie": "Adélia", "Chinstrap": "Barbicha", "Gentoo": "Gentoo"}
    st.success("Espécie prevista: **" + labels.get(prediction, prediction) + "**")
    chart = pd.DataFrame({"Espécie": [labels.get(x, x) for x in model.classes_], "Probabilidade": prob})
    st.bar_chart(chart.set_index("Espécie"))
    st.caption("Probabilidades estimadas pelo modelo; não são garantia de identificação científica.")

with st.expander("Metodologia e resultados do experimento"):
    winner = metrics["modelo_escolhido"]
    st.write("**Modelo selecionado:**", winner["modelo"])
    st.write("**F1 macro de validação cruzada:**", f'{winner["f1_macro_cv"]:.3f}')
    st.write("**Acurácia no teste:**", f'{metrics["teste"]["accuracy"]:.3f}')
    st.write("**F1 macro no teste:**", f'{metrics["teste"]["f1_macro"]:.3f}')
    comparison = pd.DataFrame(metrics["resultados_cv"])[["modelo", "f1_macro_cv"]]
    st.bar_chart(comparison.set_index("modelo"))
    st.write("**Matriz de confusão no teste**")
    st.dataframe(pd.DataFrame(metrics["teste"]["matriz_confusao"], index=metrics["teste"]["classes"], columns=metrics["teste"]["classes"]))
st.caption("Projeto acadêmico • Palmer Penguins • Quatro medidas físicas • 344 registros")
