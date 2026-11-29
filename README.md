# 💬 Detector de Sentimento em Português

[![CI](https://github.com/mateussantos590/detector_de_sentimentos/actions/workflows/ci.yml/badge.svg)](https://github.com/mateussantos590/detector_de_sentimentos/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://mateussantos590-detector-de-sentimentos-app-tkpz9d.streamlit.app/)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

Projeto de entrada em IA aplicada: classificar o sentimento de avaliações em português (**positivo**, **neutro** ou **negativo**) usando um modelo **pré-treinado** do Hugging Face, **sem treinamento**. O foco está em usar um modelo pronto, medir o desempenho e entender onde ele falha.

![Interface do app](images/screenshot.png)

## Funcionalidades

- **Texto único:** classifica uma avaliação e mostra a probabilidade de cada classe.
- **Análise em lote:** envie um CSV (até 500 linhas), veja o resumo por sentimento e baixe os resultados.
- **API Python reutilizável:** `classificar_sentimento()` e `classificar_lote()` em `src/sentiment.py`.
- **Qualidade:** testes automatizados (pytest), lint/format (ruff) e CI no GitHub Actions.

## Pergunta central

> Um modelo pré-treinado consegue classificar corretamente avaliações simples em português? Em quais tipos de frase ele tem mais dificuldade?

**Resposta curta:** acerta bem frases diretas com palavras de opinião explícitas ("maravilhoso", "péssimo"), mas erra muito com ironia, gíria, negação e sentimento implícito. A acurácia foi de **60%** no conjunto de teste (detalhes abaixo).

## Modelo utilizado

| | |
|---|---|
| **Nome** | `lxyuan/distilbert-base-multilingual-cased-sentiments-student` |
| **Página** | https://huggingface.co/lxyuan/distilbert-base-multilingual-cased-sentiments-student |
| **Licença** | Apache-2.0 |
| **Arquitetura** | DistilBERT multilíngue (versão "destilada", menor e mais rápida, do BERT) |
| **Tamanho** | ~540 MB, roda em CPU, carrega em ~10 s |

**Por que este modelo:** é público, tem licença permissiva, suporta português, devolve rótulos legíveis e é leve o bastante para o Streamlit Community Cloud. Também considerei o `cardiffnlp/twitter-xlm-roberta-base-sentiment`, mas ele tem mais que o dobro do tamanho e exige dependências extras de tokenização, o que dificulta o deploy gratuito.

### Como interpretar o resultado

- **Rótulo:** o modelo devolve `positive`, `neutral` ou `negative`. O código traduz para `positivo`, `neutro` e `negativo`.
- **Score (confiança):** é a probabilidade, de 0 a 100%, que o modelo atribui ao rótulo escolhido. Como existem 3 classes, um score perto de 33% significa que ele praticamente "chutou".
- ⚠️ **O score mede o quanto o modelo tem certeza, não a chance de ele estar certo.** No teste, o pior erro (uma frase irônica) teve **96%** de confiança.

## Resultados dos testes

Conjunto de **20 frases** escritas manualmente (10 positivas e 10 negativas), com o rótulo esperado definido **antes** de rodar o modelo. Uma previsão "neutra" conta como erro.

| Métrica | Valor |
|---|---|
| Acertos | 12 |
| Erros | 8 |
| **Acurácia geral** | **60%** |
| Acerto em frases positivas | 70% (7/10) |
| Acerto em frases negativas | 50% (5/10) |

Exemplos de erros (a análise completa dos 8 erros está no notebook):

| Frase | Esperado | Previsto | Score | Hipótese |
|---|---|---|---|---|
| Nossa, que maravilha, veio com a tela quebrada. | negativo | positivo | 0,96 | **Ironia**: o modelo lê "maravilha" ao pé da letra |
| Esse fone é top demais, som absurdo! | positivo | negativo | 0,59 | **Gíria**: "absurdo" como elogio |
| Não recomendo, qualidade muito ruim. | negativo | positivo | 0,50 | **Negação**: "recomendo" pesa mais que o "não" |
| Estou muito satisfeito com a compra. | positivo | negativo | 0,82 | Erro claro, sem truque na frase |
| O aplicativo trava o tempo todo. | negativo | positivo | 0,58 | **Sentimento implícito**: nenhuma palavra de opinião |

> A acurácia foi medida em um conjunto **pequeno e criado manualmente**, com algumas frases difíceis de propósito. Cada frase vale 5 pontos percentuais, então o número mostra uma tendência e não é uma medida estatisticamente robusta.

## Limitações

1. **Ironia e sarcasmo:** o modelo interpreta palavras literalmente e pode errar com confiança altíssima.
2. **Gírias e linguagem informal** ("top", "absurdo" como elogio, "kkkk") não são bem compreendidas.
3. **Negação** ("não recomendo", "não tenho nada a reclamar") frequentemente inverte ou neutraliza a previsão.
4. **Sentimento implícito:** frases sem adjetivo de opinião ("o app trava o tempo todo") dependem de conhecimento de mundo que o modelo não tem.
5. **Score não é garantia:** confiança alta não significa acerto.
6. **Viés de idioma:** o modelo foi destilado a partir de dados majoritariamente em inglês; o português é atendido, mas com qualidade inferior.
7. **Avaliação limitada:** apenas 20 frases, criadas por uma pessoa. **Não use para decisões comerciais.**

## Estrutura do repositório

```
├── app.py              # interface Streamlit
├── notebook.ipynb      # exploração, testes, acurácia e análise de erros
├── src/sentiment.py    # classificar_sentimento() e classificar_lote()
├── tests/              # testes unitários (modelo falso) e de integração
├── .github/workflows/  # CI: ruff + pytest
├── .streamlit/         # tema e configuração do servidor
├── pyproject.toml      # configuração de ruff e pytest
├── requirements.txt    # dependências do app (usadas no deploy)
├── requirements-dev.txt
├── images/screenshot.png
└── README.md
```

## Como executar localmente

Requisitos: Python 3.10+.

```bash
git clone https://github.com/mateussantos590/detector_de_sentimentos.git
cd detector_de_sentimentos
python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Na primeira execução, o modelo (~540 MB) é baixado do Hugging Face. Depois, ele fica em cache.

### Usar a função em outro código

```python
from src.sentiment import classificar_lote, classificar_sentimento

classificar_sentimento("O produto chegou rápido e funcionou perfeitamente.")
# {'texto': '...', 'rotulo': 'positivo', 'score': 0.91,
#  'probabilidades': {'positivo': 0.91, 'negativo': 0.06, 'neutro': 0.03}}

classificar_lote(["Adorei!", "Péssimo atendimento."])  # lista de dicionários, mesma ordem
```

### Testes e qualidade

```bash
pip install -r requirements-dev.txt
pytest                 # testes unitários (rápidos, sem baixar o modelo)
pytest -m integracao   # teste com o modelo real
ruff check . && ruff format --check .
```

### Notebook

Abra `notebook.ipynb` no Jupyter, no VS Code ou no [Google Colab](https://colab.research.google.com/github/mateussantos590/detector_de_sentimentos/blob/main/notebook.ipynb) (descomente a célula de `pip install`).

## App publicado

🔗 **Link:** https://mateussantos590-detector-de-sentimentos-app-tkpz9d.streamlit.app/

Para publicar sua própria cópia: em [share.streamlit.io](https://share.streamlit.io), clique em *New app*, escolha este repositório, a branch `main` e o arquivo `app.py`.

## Ferramentas e contribuições

Ferramentas usadas no desenvolvimento deste projeto:

| Ferramenta | Papel no projeto |
|---|---|
| [Python](https://www.python.org/) | Linguagem do projeto inteiro: notebook, função e app |
| [Hugging Face Transformers](https://huggingface.co/docs/transformers) | Biblioteca que baixa o modelo e executa o `pipeline` de análise de sentimento |
| [Hugging Face Hub](https://huggingface.co/) | Hospeda o modelo pré-treinado `lxyuan/distilbert-base-multilingual-cased-sentiments-student` |
| [PyTorch](https://pytorch.org/) | Motor que faz os cálculos da rede neural por trás do modelo |
| [Streamlit](https://streamlit.io/) | Cria a interface web a partir de um script Python |
| [Streamlit Community Cloud](https://streamlit.io/cloud) | Hospedagem gratuita do app |
| [pandas](https://pandas.pydata.org/) | Tabela de resultados, acurácia e matriz de confusão no notebook |
| [Jupyter](https://jupyter.org/) | Ambiente do notebook de exploração e avaliação |
| [Git](https://git-scm.com/) e [GitHub](https://github.com/) | Controle de versão e publicação do código |
| [Playwright](https://playwright.dev/) | Teste automatizado da interface e captura do print do app |
| [Claude Code](https://claude.com/claude-code) (Anthropic) | Assistente de IA usado para gerar o código, executar e avaliar o modelo, escrever a análise de erros e a documentação |

### Autoria

- **Mateus Santos**: idealização, especificação do projeto, revisão e publicação.
- **Claude Code**: implementação assistida (notebook, `src/sentiment.py`, `app.py`, testes e README).

Agradecimento ao autor do modelo, [lxyuan](https://huggingface.co/lxyuan), por disponibilizá-lo sob licença Apache-2.0.
