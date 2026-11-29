"""App Streamlit: detector de sentimento em português.

Modelo: lxyuan/distilbert-base-multilingual-cased-sentiments-student (Hugging Face)
Executar localmente:  streamlit run app.py
"""

import pandas as pd
import streamlit as st

from src.sentiment import (
    LINK_DO_MODELO,
    MAX_CARACTERES,
    NOME_DO_MODELO,
    ROTULOS_PT,
    carregar_modelo,
    classificar_lote,
    classificar_sentimento,
)

st.set_page_config(page_title="Detector de Sentimento", page_icon="💬", layout="centered")

ICONES = {"positivo": "🟢", "neutro": "⚪", "negativo": "🔴"}
ORDEM = list(ROTULOS_PT.values())
MAX_LINHAS_LOTE = 500
EXEMPLOS = [
    "O produto chegou rápido e funcionou perfeitamente.",
    "Atendimento demorado, mas resolveram o problema.",
    "Péssima experiência, nunca mais compro aqui.",
]


@st.cache_resource(show_spinner="Carregando o modelo (só na primeira vez)...")
def obter_modelo():
    # st.cache_resource guarda o modelo na memória do servidor:
    # ele é carregado uma vez e reaproveitado por todos os usuários.
    return carregar_modelo()


def grafico_probabilidades(probabilidades: dict[str, float]) -> None:
    df = pd.DataFrame(
        {"Sentimento": ORDEM, "Probabilidade": [probabilidades.get(r, 0.0) for r in ORDEM]}
    ).set_index("Sentimento")
    st.bar_chart(df, horizontal=True, height=180)


def aba_texto(modelo) -> None:
    st.caption("Experimente um exemplo:")
    cols = st.columns(len(EXEMPLOS))
    for col, exemplo in zip(cols, EXEMPLOS, strict=True):
        if col.button(exemplo[:28] + "…", help=exemplo, use_container_width=True):
            st.session_state["texto"] = exemplo

    with st.form("form_texto"):
        texto = st.text_area(
            "Avaliação",
            key="texto",
            placeholder="Exemplo: O produto chegou rápido e funcionou perfeitamente.",
            height=120,
            max_chars=MAX_CARACTERES,
        )
        enviado = st.form_submit_button("Classificar sentimento", type="primary")

    if not enviado:
        return
    if not texto.strip():
        st.warning("Digite uma avaliação antes de classificar.")
        return

    resultado = classificar_sentimento(texto, modelo)
    rotulo, score = resultado["rotulo"], resultado["score"]

    st.subheader("Resultado")
    col1, col2 = st.columns(2)
    col1.metric("Sentimento", f"{ICONES.get(rotulo, '')} {rotulo.capitalize()}")
    col2.metric("Confiança do modelo", f"{score:.1%}")
    grafico_probabilidades(resultado["probabilidades"])
    if score < 0.5:
        st.info("Confiança baixa: o modelo está em dúvida sobre esta frase.")


def aba_lote(modelo) -> None:
    st.write(
        f"Envie um arquivo **CSV** com uma coluna de textos (até {MAX_LINHAS_LOTE} linhas). "
        "O resultado pode ser baixado em CSV."
    )
    arquivo = st.file_uploader("Arquivo CSV", type="csv")
    if arquivo is None:
        return

    try:
        df = pd.read_csv(arquivo, sep=None, engine="python")
    except Exception:  # noqa: BLE001 - qualquer falha de leitura vira mensagem amigável
        st.error("Não consegui ler o arquivo. Verifique se é um CSV válido.")
        return
    if df.empty:
        st.warning("O arquivo está vazio.")
        return

    colunas_texto = list(df.select_dtypes(include="object").columns) or list(df.columns)
    coluna = st.selectbox("Coluna com os textos", colunas_texto)

    if not st.button("Classificar arquivo", type="primary"):
        return

    textos = df[coluna].astype(str).str.strip()
    validos = df[textos.ne("") & df[coluna].notna()].head(MAX_LINHAS_LOTE).copy()
    if validos.empty:
        st.warning("Nenhum texto válido na coluna escolhida.")
        return
    if len(df) > MAX_LINHAS_LOTE:
        st.info(f"Apenas as primeiras {MAX_LINHAS_LOTE} linhas válidas foram analisadas.")

    with st.spinner(f"Classificando {len(validos)} textos..."):
        resultados = classificar_lote(validos[coluna].astype(str).tolist(), modelo)

    validos["sentimento"] = [r["rotulo"] for r in resultados]
    validos["confianca"] = [round(r["score"], 4) for r in resultados]

    st.subheader("Resumo")
    contagem = validos["sentimento"].value_counts().reindex(ORDEM, fill_value=0)
    cols = st.columns(len(ORDEM))
    for col, rotulo in zip(cols, ORDEM, strict=True):
        col.metric(
            f"{ICONES[rotulo]} {rotulo.capitalize()}", f"{contagem[rotulo] / len(validos):.0%}"
        )
    st.bar_chart(contagem.rename("Quantidade"))

    st.dataframe(validos, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Baixar resultados (CSV)",
        validos.to_csv(index=False).encode("utf-8"),
        file_name="sentimentos.csv",
        mime="text/csv",
    )


def main() -> None:
    modelo = obter_modelo()

    st.title("💬 Detector de Sentimento")
    st.write(
        "Classifica avaliações em português como **positivo**, **neutro** ou **negativo** "
        "usando um modelo pré-treinado do Hugging Face."
    )

    tab_texto, tab_lote = st.tabs(["✍️ Texto único", "📄 Análise em lote (CSV)"])
    with tab_texto:
        aba_texto(modelo)
    with tab_lote:
        aba_lote(modelo)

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


main()
