from pathlib import Path

# Raiz do projeto: Desafio_Ciencia_de_dados/
RAIZ_PROJETO = Path(__file__).resolve().parents[2]
PASTA_RAW = RAIZ_PROJETO / "dados" / "raw"
PASTA_PROCESSED = RAIZ_PROJETO / "dados" / "processed"
PASTA_OUTPUTS = RAIZ_PROJETO / "outputs"
CAMINHO_BASE = PASTA_RAW / "noticias_brutas.json"
ARQUIVO_DADOS_LIMPOS = PASTA_PROCESSED / "dados_limpos.csv"
ARQUIVO_PREVISOES = PASTA_PROCESSED / "previsoes.csv"
ARQUIVO_BUSCA_SEMANTICA = PASTA_PROCESSED / "resultados_busca_semantica.csv"
ARQUIVO_EXCEL = PASTA_OUTPUTS / "auditoria_final_nlp.xlsx"
ARQUIVO_CSV_AUDITORIA = PASTA_OUTPUTS / "auditoria_similaridade_nlp.csv"
ARQUIVO_ERROS_CLASSIFICACAO = PASTA_OUTPUTS / "erros_classificador.csv"

MODELO_SENTENCETRANSFORMER = "paraphrase-multilingual-MiniLM-L12-v2"
LIMITE_TEXTO_NLP = 20
TOP_N = 20
SEMENTE_ALEATORIA = 42
LIMIAR_TFIDF_ALTO = 0.80
LIMIAR_TFIDF_MEDIO = 0.25
LIMIAR_EMBEDDING_ALTO = 0.84
LIMIAR_TFIDF_DIVERGENTE = 0.20

COLUNAS_OBRIGATORIAS = {"id", "titulo", "texto", "categoria", "fonte", "data"}

def criar_pastas():
    for pasta in (PASTA_RAW, PASTA_PROCESSED, PASTA_OUTPUTS):
        pasta.mkdir(parents=True, exist_ok=True)
