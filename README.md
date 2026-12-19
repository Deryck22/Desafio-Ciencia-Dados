# Desafio Ciência de Dados - FGV

## 1. Objetivo
Esse projeto foi desenvolvido com o objetivo de construir um mini motor de busca semântica e um classificador de temas aplicados a notícias econômicas.

O projeto comtempla:

- Carregamento, validação e tratamento dos dados.
- Limpeza de textos e preparação para processamento da limguagem natural (NLP).
- Comparação textual utilizando TF-IDF.
- Comparação semântica utilizando embeddings.
- Busca semântica por consultas em linguagem natural.
- Classificação supervisionada de categorias ausentes.
- Avaliação manual de pares de notícias.
- Exportação de indicadores e resultados para CSV e Excel.

Com isso, pretendo demostrar a aplicação de técnicas de Ciência de Dados, processamento de linguagem natural, avaliação de modelos e análise crítica dos resultados.

Tudo descrito no projeto tem caráter experimental e acadêmico, não sendo apresentado como um sistema de produção.

## Estrutura do projeto

``` text
Desafio_Ciencia_de_dados/
├── dados/
│   ├── raw/
│   │   └── noticias_brutas.json
│   └── processed/
│       ├── dados_limpos.csv
│       ├── previsoes.csv
│       └── resultados_busca_semantica.csv
├── outputs/
│   ├── auditoria_final_nlp.xlsx
│   ├── auditoria_similaridade_nlp.csv
│   └── erros_classificador.csv
├── src/
│   ├── analise/
│   ├── auditoria/
│   ├── config/
│   ├── dados/
│   ├── modelos/
│   ├── nlp/
│   ├── relatorios/
│   ├── utils/
│   └── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

O código foi estruturado de forma a permitir uma melhor definição das responsabilidades, além de facilitar a manutenção, os testes e o aprimoramento do projeto.

## Tecnologias e execução
### Tecnologias utilizadas
- Python 3.10+
- Pandas
- Numpy
- BeautifulSoup
- Scikit-learn
- Sentence Transformers
- NLTK
- OpenPyXl

### Instalação
Crie e ative um ambiente virtual:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
### Instale as dependências:
```powershell
pip install -r requirements.txt
```
### Execução:
A partir da raiz do projeto:
```powershell
python -m src.main
```
O arquivo original utilizado no projeto está localizado em `dados/raw/noticias_brutas.json`

## Tratamento e qualidade dos dados
Como boa prática em trabalho com dados sensíveis, o projeto preserva os dados originais e realiza o tratamento em uma estrutura separada.

As etapas incluem:
- Validação das colunas obrigatórias.
- Verificação de identificadores duplicados.
- Remoções de marcações HTML.
- Normalização de espaços e conteúdo textual.
- Conversão e validação de datas.
- Identificação de valores ausentes.
- Registro do tamanho dos textos antes e depois da limpeza.
- Identificação de registros com conteúdo insuficiente para análise textual.

### Resultados da preparação
Execução realizada com base do desafio:
| Indicador | Resultado |
|---|---:|
| Registros originais | 63 |
| Registros tratados | 63 |
| Categorias ausentes | 13 |
| Notícias utilizadas na análise de similaridade | 62 |
| Registros preservados, mas excluídos da análise de similaridade por texto insuficiente | 1 |

O registro de ID 47 contém texto muito curto e foi preservado na base tratada, mas não participou da comparação entre documentos.

Os registros sem categoria também foram mantidos para a etapa de classificação supervisionada.

## Representação textual e similaridade
Foram utilizadas duas abordagens complementares para comparar notícias.

### TF-IDF
O TF-IDF foi utilizado no projeto, pois, com o auxílio dele, podemos fazer uma representação numérica dos documentos, considerando a importância relativa dos termos no conjunto de textos.

No projeto, essa técnica é utilizada para:
- Comparação lexical entre notícias.
- Identificação de termos compartilhados.
- Apoio à investigação de possíveis conteúdos semelhantes.
- Representação textual na classificação supervisionada.

### Embeddings semânticos
Foi utilizado o modelo:
`paraphrase-multilingual-MiniLM-L12-v2`

O modelo deriva da família do Sentence Transformers e transforma textos em vetores densos, permitindo comparar o significado aproximado das notícias, mesmo quando utilizam palavras diferentes.

A comparação é realizada por similaridade de cosseno.

### Resultado da comparação
Na execução realizada:

| Indicador | Resultado |
|---|---:|
| Notícias analisadas | 62 |
| Pares únicos comparados | 1.891 |
| Dimensões da matriz TF-IDF | 62 × 3.163 |
| Dimensões dos embeddings | 62 × 384 |

A distribuição dos níveis de similaridade observados foi:

| Abordagem | Baixa | Intermediária | Alta |
|---|---:|---:|---:|
| TF-IDF | 1.889 | — | 2 |
| Embeddings | 1.442 | 434 | 15 |

Os níveis representam faixas de similaridade definidas pelo projeto, e não probabilidades de duplicidade.

**Importante:** similaridade elevada não comprova que duas notícias sejam duplicadas. Os resultados apresentaram como candidatos para uma análise minuciosa e investigações complementares.

## Busca semântica em texto livre
A busca semântica permite consultar as notícias utilizando frases em linguagem natural.

A função `busca_por_texto()` recebe uma consulta, transforma o texto em embedding utilizando o mesmo encoder dos documentos e retorna os três artigos mais proximos

Foram utilizadas as seguintes consultas:

1. `déficit fiscal e endividamento do governo`
2. `queda da atividade industrial`
3. `valorização do dólar e impacto nas exportações`
4. `inflação e decisões de política monetária no Brasil`

A quarta consulta foi adicionada como avaliação complementar.

Os resultados são exportados para:

- `dados/processed/resultados_busca_semantica.csv`
- Aba **Buscas semânticas** do arquivo Excel.

Os scores representam proximidade vetorial entre consulta e documentos. Não devem ser interpretados como probabilidades de relevância.

A avaliação dos resultados deve considerar se os documentos recuperados realmente respondem ao assunto pesquisado, observando também possíveis relações temáticas indiretas.

## Classificação supervisionada de temas

A classificação supervisionada é uma etapa independente da análise de similaridade.

Seu objetivo é prever categorias ausentes utilizando os registros que já possuem classificação.

### Estratégia

Foram utilizadas as seguintes técnicas:

- `TfidfVectorizer`
- `LinearSVC`
- `Pipeline` do Scikit-learn
- `StratifiedKFold`
- `DummyClassifier`

O texto de entrada combina título e texto limpo.

Somente os registros com categoria preenchida são utilizados para treinamento e avaliação.

O vetorizador permanece dentro do Pipeline, garantindo que o vocabulário e os pesos IDF sejam ajustados somente com os dados de treinamento de cada fold, evitando vazamento de informação.

Após a avaliação, o modelo é reajustado com todos os registros rotulados para prever as categorias ausentes.

### Avaliação do modelo

A execução apresentou os seguintes resultados:

| Métrica | Resultado |
|---|---:|
| Acurácia | 0,62 |
| Acurácia balanceada | 0,6296 |
| Precisão macro | 0,6241 |
| Revocação macro | 0,6296 |
| F1 macro | 0,6122 |
| F1 ponderado | 0,6032 |

O baseline baseado na categoria mais frequente apresentou:

| Métrica | Resultado |
|---|---:|
| Acurácia | 0,16 |
| F1 macro | 0,0652 |

O modelo apresentou desempenho superior ao baseline nessa avaliação. Com isso, conseguiu identificar padrões nos textos além de simplesmente prever a categoria mais frequente.

Foram identificados 19 erros nas previsões out-of-fold.

### Análise crítica

A base rotulada possui apenas 50 registros, o que limita a capacidade de generalização do classificador.

Por isso, as métricas devem ser interpretadas com cautela.

Os principais pontos de atenção são:

- Pequena quantidade de exemplos por categoria.
- Possível sobreposição temática entre categorias econômicas.
- Textos curtos ou pouco informativos.
- Variação dos resultados conforme a composição dos folds.

As categorias previstas para os registros sem rótulo são sugestões automatizadas, não classificações confirmadas.

O `LinearSVC` não produz probabilidades calibradas. Portanto, seus scores de decisão não são apresentados como níveis probabilísticos de confiança.

## Auditoria manual e interpretação dos resultados

Além das comparações automáticas, foi implementada no projeto uma pequena avaliação manual de pares de notícias.

Na avaliação realizada, foram examinados 26 pares:

| Resultado da avaliação | Quantidade |
|---|---:|
| Relações temáticas | 14 |
| Conteúdos distintos | 8 |
| Possíveis duplicidades | 2 |
| Contextos econômicos relacionados | 2 |
| **Total** | **26** |

Essa etapa é importante porque documentos podem apresentar alta similaridade sem necessariamente representar duplicidade.

Duas notícias podem tratar do mesmo assunto econômico, mas apresentar acontecimentos, informações ou abordagens diferentes.

A revisão humana permite interpretar os resultados quantitativos e reduzir o risco de conclusões equivocadas.

## Arquivos gerados

| Arquivo | Descrição |
|---|---|
| `dados/processed/dados_limpos.csv` | Base tratada completa, incluindo registros sem categoria e textos curtos. |
| `dados/processed/previsoes.csv` | Previsões das categorias ausentes, contendo `id` e `categoria_prevista`. |
| `dados/processed/resultados_busca_semantica.csv` | Resultados das consultas semânticas, com posição, ID, título e score. |
| `outputs/auditoria_similaridade_nlp.csv` | Pares de notícias e respectivos scores TF-IDF e embeddings. |
| `outputs/erros_classificador.csv` | Casos incorretos identificados na validação cruzada. |
| `outputs/auditoria_final_nlp.xlsx` | Relatório consolidado com indicadores, comparações, auditoria manual, buscas, métricas, matriz de confusão e erros do classificador. |

## Considerações finais

O projeto demonstra como diferentes técnicas de Ciência de Dados e Processamento de Linguagem Natural podem ser combinadas para investigar conteúdos jornalísticos.

O uso de TF-IDF permite observar relações lexicais, enquanto embeddings oferecem uma perspectiva semântica da similaridade entre documentos.

A busca em linguagem natural amplia as possibilidades de recuperação de informações, e a classificação supervisionada auxilia na identificação de categorias ausentes.

A combinação entre métodos quantitativos e auditoria manual reforça a importância de interpretar os resultados antes de tomar decisões.

O projeto prioriza transparência, reprodutibilidade e avaliação crítica, reconhecendo que modelos automatizados são ferramentas de apoio à análise, e não substitutos da validação humana.

## 12. Reprodutibilidade

Para reproduzir o projeto:

1. Utilize Python 3.10 ou superior.
2. Mantenha o arquivo original em `dados/raw/noticias_brutas.json`.
3. Instale as dependências com `pip install -r requirements.txt`.
4. Execute `python -m src.main`.
5. Consulte os arquivos CSV e Excel gerados nas pastas `dados/processed/` e `outputs/`.

Os resultados apresentados neste documento correspondem à execução realizada durante o desenvolvimento do desafio. Alterações na base de dados, nas dependências ou nas configurações dos modelos podem produzir resultados diferentes.

## 🤝 Vamos nos conectar?

Estou aberto a oportunidades de estágio em Tecnologia da Informação, Desenvolvimento Backend, Banco de Dados e Ciência de Dados.

Se você é recrutador, profissional da área ou estudante de tecnologia, fique à vontade para conhecer meus projetos e entrar em contato.

- 💼 **LinkedIn:** [Deryck Silva](https://www.linkedin.com/in/deryck-silva-543303202/)

**Meu objetivo é continuar aprendendo, construir soluções úteis e transformar conhecimento em experiência prática.** 🚀
