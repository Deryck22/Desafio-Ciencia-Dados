"""Busca semântica por consultas em linguagem natural."""
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


CONSULTAS_AVALIACAO = [
    "déficit fiscal e endividamento do governo",
    "queda da atividade industrial",
    "valorização do dólar e impacto nas exportações",
    "inflação e decisões de política monetária no Brasil",
]


def buscar_similares(vetor_consulta, embeddings, top_n=3):
    """Retorna índices e scores dos documentos mais próximos de um vetor."""
    vetor_consulta = np.asarray(vetor_consulta)
    embeddings = np.asarray(embeddings)
    if vetor_consulta.ndim == 1:
        vetor_consulta = vetor_consulta.reshape(1, -1)
    if vetor_consulta.ndim != 2 or vetor_consulta.shape[0] != 1:
        raise ValueError("O embedding da consulta deve representar exatamente uma consulta.")
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("Os embeddings dos documentos devem formar uma matriz não vazia.")
    if vetor_consulta.shape[1] != embeddings.shape[1]:
        raise ValueError("A dimensão do embedding da consulta difere dos documentos.")
    if top_n < 1:
        raise ValueError("top_n precisa ser maior que zero.")

    scores = cosine_similarity(vetor_consulta, embeddings).ravel()
    indices = np.argsort(-scores, kind="stable")[: min(top_n, len(scores))]
    return indices, scores[indices]


def buscar_por_texto(consulta, modelo, df_nlp, embeddings, top_n=3):
    """Codifica uma frase em português e retorna ID, título e score Top N."""
    if not isinstance(consulta, str) or not consulta.strip():
        raise ValueError("A consulta precisa ser um texto não vazio.")
    if len(df_nlp) != len(embeddings):
        raise ValueError("A base de notícias e a matriz de embeddings têm tamanhos diferentes.")

    vetor_consulta = modelo.encode(
        [consulta.strip()], convert_to_numpy=True, normalize_embeddings=True
    )
    indices, scores = buscar_similares(vetor_consulta, embeddings, top_n=top_n)
    resultado = df_nlp.iloc[indices][["id", "titulo"]].copy().reset_index(drop=True)
    resultado.insert(0, "consulta", consulta.strip())
    resultado.insert(1, "posicao", np.arange(1, len(resultado) + 1))
    resultado["score_similaridade"] = scores
    return resultado[["consulta", "posicao", "id", "titulo", "score_similaridade"]]


def executar_consultas_avaliacao(modelo, df_nlp, embeddings, consultas=None):
    """Executa as três consultas obrigatórias e uma consulta adicional."""
    consultas = CONSULTAS_AVALIACAO if consultas is None else consultas
    if len(consultas) < 4:
        raise ValueError("A avaliação da banca requer três consultas obrigatórias e uma adicional.")
    resultados = [buscar_por_texto(q, modelo, df_nlp, embeddings, top_n=3) for q in consultas]
    return pd.concat(resultados, ignore_index=True)
