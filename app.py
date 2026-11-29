"""App Streamlit: detector de sentimento em português.

Modelo: lxyuan/distilbert-base-multilingual-cased-sentiments-student (Hugging Face)
Executar localmente:  streamlit run app.py
"""

import streamlit as st

from src.sentiment import LINK_DO_MODELO, NOME_DO_MODELO, carregar_modelo, classificar_sentimento

st.set_page_config(page_title="Detector de Sentimento", page_icon="💬")

ICONES = {"positivo": "🟢", "neutro": "⚪", "negativo": "🔴"}


@st.cache_resource(show_spinner="Carregando o modelo (só na primeira vez)...")
def obter_modelo():
    # st.cache_resource guarda o modelo na memória do servidor:
    # ele é carregado uma vez e reaproveitado em todas as interações.
    return carregar_modelo()


modelo = obter_modelo()

st.title("💬 Detector de Sentimento")
st.write(
    "Digite uma avaliação em português e o modelo dirá se o sentimento é "
    "**positivo**, **neutro** ou **negativo**."
)

texto = st.text_area(
    "Avaliação",
    placeholder="Exemplo: O produto chegou rápido e funcionou perfeitamente.",
    height=120,
)

if st.button("Classificar sentimento", type="primary"):
    if not texto.strip():
        st.warning("Digite uma avaliação antes de classificar.")
    else:
        resultado = classificar_sentimento(texto, modelo)
        rotulo = resultado["rotulo"]
        score = resultado["score"]

        st.subheader("Resultado")
        col1, col2 = st.columns(2)
        col1.metric("Sentimento", f"{ICONES.get(rotulo, '')} {rotulo.capitalize()}")
        col2.metric("Confiança do modelo", f"{score:.2%}")
        st.progress(score)
        if score < 0.5:
            st.info("Confiança baixa: o modelo está em dúvida sobre esta frase.")

with st.expander("ℹ️ Sobre o modelo"):
    st.markdown(
        f"""
- **Modelo:** [`{NOME_DO_MODELO}`]({LINK_DO_MODELO})
- **Tipo:** DistilBERT multilíngue, destilado para análise de sentimento
- **Licença:** Apache-2.0
- **Rótulos:** `positive` → positivo, `neutral` → neutro, `negative` → negativo
- **Confiança:** probabilidade que o modelo atribui ao rótulo escolhido.
  Mede *o quanto o modelo tem certeza*, não *a chance de ele estar certo*.
"""
    )

st.caption(
    "⚠️ O resultado é uma previsão automática e pode falhar em frases irônicas, "
    "ambíguas, com negação ou com gírias. Nos testes do projeto, a acurácia foi "
    "medida em apenas 20 frases criadas manualmente — não use para decisões comerciais."
)
