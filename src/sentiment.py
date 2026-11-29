"""Classificação de sentimento em português com um modelo pré-treinado do Hugging Face.

Modelo usado: lxyuan/distilbert-base-multilingual-cased-sentiments-student
Página:       https://huggingface.co/lxyuan/distilbert-base-multilingual-cased-sentiments-student
Licença:      Apache-2.0

O modelo devolve três rótulos em inglês: "positive", "neutral" e "negative".
Este módulo traduz os rótulos para português e padroniza o formato da resposta.
"""

from functools import lru_cache

from transformers import pipeline

NOME_DO_MODELO = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
LINK_DO_MODELO = f"https://huggingface.co/{NOME_DO_MODELO}"

# Rótulo original do modelo -> rótulo em português
ROTULOS_PT = {
    "positive": "positivo",
    "neutral": "neutro",
    "negative": "negativo",
}


@lru_cache(maxsize=1)
def carregar_modelo():
    """Carrega o pipeline uma única vez (as chamadas seguintes reutilizam o mesmo objeto)."""
    return pipeline("sentiment-analysis", model=NOME_DO_MODELO)


def classificar_sentimento(texto, modelo=None):
    """Classifica o sentimento de um texto.

    Retorna um dicionário com:
      - texto:  o texto original
      - rotulo: "positivo", "neutro" ou "negativo"
      - score:  confiança do modelo na previsão (0 a 1). Não é garantia de acerto.
    """
    if not isinstance(texto, str) or not texto.strip():
        raise ValueError("O texto não pode estar vazio.")

    modelo = modelo or carregar_modelo()
    # truncation=True evita erro com textos maiores que o limite do modelo (512 tokens)
    resultado = modelo(texto.strip(), truncation=True)[0]

    return {
        "texto": texto,
        "rotulo": ROTULOS_PT.get(resultado["label"], resultado["label"]),
        "score": float(resultado["score"]),
    }
