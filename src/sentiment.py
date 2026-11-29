"""Classificação de sentimento em português com um modelo pré-treinado do Hugging Face.

Modelo usado: lxyuan/distilbert-base-multilingual-cased-sentiments-student
Página:       https://huggingface.co/lxyuan/distilbert-base-multilingual-cased-sentiments-student
Licença:      Apache-2.0

O modelo devolve três rótulos em inglês: "positive", "neutral" e "negative".
Este módulo traduz os rótulos para português e padroniza o formato da resposta.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import lru_cache
from typing import Any

NOME_DO_MODELO = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
LINK_DO_MODELO = f"https://huggingface.co/{NOME_DO_MODELO}"

# Limite de caracteres aceito por texto (o modelo trunca em 512 tokens de qualquer forma;
# este limite evita que o app processe entradas gigantes sem necessidade).
MAX_CARACTERES = 5000

# Rótulo original do modelo -> rótulo em português (ordem usada na exibição)
ROTULOS_PT = {
    "positive": "positivo",
    "neutral": "neutro",
    "negative": "negativo",
}

Modelo = Callable[..., Any]


@lru_cache(maxsize=1)
def carregar_modelo() -> Modelo:
    """Carrega o pipeline uma única vez (as chamadas seguintes reutilizam o mesmo objeto)."""
    from transformers import pipeline  # import tardio: os testes rodam sem baixar o modelo

    return pipeline("sentiment-analysis", model=NOME_DO_MODELO)


def _validar(texto: Any) -> str:
    if not isinstance(texto, str) or not texto.strip():
        raise ValueError("O texto não pode estar vazio.")
    return texto.strip()[:MAX_CARACTERES]


def _formatar(texto: str, saida: list[dict[str, Any]]) -> dict[str, Any]:
    """Converte a saída do pipeline (todas as classes) no formato do projeto."""
    probabilidades = {
        ROTULOS_PT.get(item["label"], item["label"]): float(item["score"]) for item in saida
    }
    rotulo = max(probabilidades, key=probabilidades.get)
    return {
        "texto": texto,
        "rotulo": rotulo,
        "score": probabilidades[rotulo],
        "probabilidades": probabilidades,
    }


def classificar_sentimento(texto: str, modelo: Modelo | None = None) -> dict[str, Any]:
    """Classifica o sentimento de um texto.

    Retorna um dicionário com:
      - texto:          o texto original
      - rotulo:         "positivo", "neutro" ou "negativo"
      - score:          confiança do modelo na previsão (0 a 1). Não é garantia de acerto.
      - probabilidades: probabilidade de cada uma das três classes
    """
    return classificar_lote([texto], modelo)[0]


def classificar_lote(
    textos: Iterable[str], modelo: Modelo | None = None, batch_size: int = 16
) -> list[dict[str, Any]]:
    """Classifica vários textos de uma vez (mais rápido que um por um).

    Levanta ValueError se algum texto estiver vazio.
    """
    originais = list(textos)
    limpos = [_validar(t) for t in originais]
    if not limpos:
        return []

    modelo = modelo or carregar_modelo()
    # truncation=True evita erro com textos maiores que o limite do modelo (512 tokens);
    # top_k=None devolve a probabilidade de todas as classes, não só a vencedora.
    saidas = modelo(limpos, truncation=True, top_k=None, batch_size=batch_size)
    return [_formatar(t, s) for t, s in zip(originais, saidas, strict=True)]
