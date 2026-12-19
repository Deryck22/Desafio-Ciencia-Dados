import pandas as pd
from src.config.configuracoes import LIMIAR_EMBEDDING_ALTO, LIMIAR_TFIDF_DIVERGENTE, TOP_N, SEMENTE_ALEATORIA

def selecionar_candidatos_divergentes(comparacao):
    return comparacao[
        (comparacao.similaridade_embeddings >= LIMIAR_EMBEDDING_ALTO)
        & (comparacao.similaridade_tfidf < LIMIAR_TFIDF_DIVERGENTE)
        & (~comparacao.id_1.isin([9, 32]))
        & (~comparacao.id_2.isin([9, 32]))
    ].copy()

def amostrar_baixa_similaridade(comparacao):
    baixa = comparacao[comparacao.classificacao_tfidf == "Baixa similaridade"].copy()
    quantidade = min(TOP_N, len(baixa))
    if quantidade:
        return baixa.sample(n=quantidade, random_state=SEMENTE_ALEATORIA).sort_values("similaridade_tfidf", ascending=False)
    return baixa
