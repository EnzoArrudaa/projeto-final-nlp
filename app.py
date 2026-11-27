import streamlit as st
from transformers import pipeline
import torch

st.set_page_config(page_title="Análise de Sentimentos", page_icon="💬")
st.title("💬 Classificador de Sentimentos")
st.write("Digite uma frase ou avaliação em português e veja a previsão.")

@st.cache_resource
def carregar_modelo():
    device = 0 if torch.cuda.is_available() else -1
    return pipeline(
        "text-classification",
        model="lxyuan/distilbert-base-multilingual-cased-sentiments-student",
        tokenizer="lxyuan/distilbert-base-multilingual-cased-sentiments-student",
        device=device,
        truncation=True
    )

modelo = carregar_modelo()
texto = st.text_area("Texto para analisar", placeholder="Ex.: Gostei muito do atendimento!")
if st.button("Analisar sentimento", type="primary"):
    if not texto.strip():
        st.warning("Digite algum texto.")
    else:
        pred = modelo(texto[:4000])[0]
        label = pred["label"].lower()
        score = float(pred["score"])
        traduzido = {"positive":"Positivo 😊", "neutral":"Neutro 😐", "negative":"Negativo 😞"}.get(label, label)
        st.subheader(f"Resultado: {traduzido}")
        st.metric("Confiança do modelo", f"{score:.1%}")
        st.progress(score)
        st.caption("A confiança é a pontuação do modelo, não uma garantia de acerto.")
