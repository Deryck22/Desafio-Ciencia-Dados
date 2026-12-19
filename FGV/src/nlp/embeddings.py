from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from src.config.configuracoes import MODELO_SENTENCETRANSFORMER


def executar_embeddings(df_nlp):
    """Carrega o encoder, gera embeddings dos documentos e a matriz de similaridade."""
    print("Carregando modelo:", MODELO_SENTENCETRANSFORMER)
    print("Na primeira execução, o modelo poderá ser baixado da internet.")
    modelo = SentenceTransformer(MODELO_SENTENCETRANSFORMER, device="cpu")
    textos = df_nlp["texto_limpo"].fillna("").tolist()
    embeddings = modelo.encode(
        textos,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=16,
    )
    if len(embeddings) != len(df_nlp):
        raise ValueError("Quantidade de embeddings diferente da quantidade de notícias.")
    similaridade = cosine_similarity(embeddings)
    if similaridade.shape != (len(df_nlp), len(df_nlp)):
        raise ValueError("Dimensões da matriz semântica incompatíveis com a base NLP.")
    print("Quantidade de documentos:", len(embeddings))
    print("Dimensões dos embeddings:", embeddings.shape)
    print("Tipo de dados:", embeddings.dtype)
    return modelo, embeddings, similaridade
