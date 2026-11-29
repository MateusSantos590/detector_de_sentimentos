"""Testes da camada de classificação.

Os testes unitários usam um modelo falso (sem download).
O teste de integração (marcado com `integracao`) baixa o modelo real:
    pytest -m integracao
"""

import pytest

from src.sentiment import MAX_CARACTERES, classificar_lote, classificar_sentimento


def modelo_falso(textos, **kwargs):
    """Imita o pipeline com top_k=None: lista de classes por texto."""
    assert kwargs.get("truncation") is True
    assert kwargs.get("top_k", "ausente") is None
    saidas = []
    for texto in textos:
        positivo = 0.8 if "bom" in texto else 0.1
        saidas.append(
            [
                {"label": "positive", "score": positivo},
                {"label": "negative", "score": 0.9 - positivo},
                {"label": "neutral", "score": 0.1},
            ]
        )
    return saidas


def test_classifica_e_traduz_rotulo():
    r = classificar_sentimento("Produto bom", modelo_falso)
    assert r["rotulo"] == "positivo"
    assert r["score"] == pytest.approx(0.8)
    assert set(r["probabilidades"]) == {"positivo", "neutro", "negativo"}


def test_preserva_texto_original():
    r = classificar_sentimento("  Produto bom  ", modelo_falso)
    assert r["texto"] == "  Produto bom  "


def test_lote_mantem_ordem():
    rs = classificar_lote(["bom", "ruim", "bom demais"], modelo_falso)
    assert [r["rotulo"] for r in rs] == ["positivo", "negativo", "positivo"]


def test_lote_vazio():
    assert classificar_lote([], modelo_falso) == []


@pytest.mark.parametrize("entrada", ["", "   ", None, 123])
def test_rejeita_texto_invalido(entrada):
    with pytest.raises(ValueError):
        classificar_sentimento(entrada, modelo_falso)


def test_trunca_texto_muito_longo():
    recebidos = []

    def modelo_espiao(textos, **kwargs):
        recebidos.extend(textos)
        return modelo_falso(textos, **kwargs)

    classificar_sentimento("a" * (MAX_CARACTERES + 100), modelo_espiao)
    assert len(recebidos[0]) == MAX_CARACTERES


@pytest.mark.integracao
def test_modelo_real():
    assert classificar_sentimento("Adorei, produto excelente!")["rotulo"] == "positivo"
    assert classificar_sentimento("Horrível, péssima qualidade.")["rotulo"] == "negativo"
