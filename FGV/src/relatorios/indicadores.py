import pandas as pd

def gerar_indicadores(df, df_tratado, df_nlp, comparacao, auditoria_manual, candidatos, pares_sem_correspondencia):
    indicadores = pd.DataFrame({
        "indicador": [
            "Notícias na base original", "Notícias na base tratada",
            "Notícias incluídas na análise NLP", "Notícias preservadas fora da NLP",
            "Pares únicos analisados", "Pares avaliados manualmente",
            "Candidatos divergentes selecionados", "Pares manuais sem correspondência na base NLP",
        ],
        "valor": [len(df), len(df_tratado), len(df_nlp), len(df_tratado)-len(df_nlp), len(comparacao), len(auditoria_manual), len(candidatos), len(pares_sem_correspondencia)],
    })
    resumo_tfidf = comparacao.classificacao_tfidf.value_counts().rename_axis("classificacao").reset_index(name="quantidade")
    resumo_tfidf["percentual"] = (resumo_tfidf.quantidade / len(comparacao) * 100).round(2) if len(comparacao) else 0
    resumo_embeddings = comparacao.classificacao_embeddings.value_counts().rename_axis("classificacao").reset_index(name="quantidade")
    resumo_embeddings["percentual"] = (resumo_embeddings.quantidade / len(comparacao) * 100).round(2) if len(comparacao) else 0
    print("\nIndicadores gerais:\n", indicadores.to_string(index=False))
    print("\nDistribuição TF-IDF:\n", resumo_tfidf.to_string(index=False))
    print("\nDistribuição embeddings:\n", resumo_embeddings.to_string(index=False))
    return indicadores, resumo_tfidf, resumo_embeddings
