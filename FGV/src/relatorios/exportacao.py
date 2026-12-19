"""Exportação dos resultados de auditoria, busca e classificação."""
import pandas as pd
from src.config.configuracoes import (
    ARQUIVO_EXCEL,
    ARQUIVO_CSV_AUDITORIA,
    ARQUIVO_DADOS_LIMPOS,
    ARQUIVO_PREVISOES,
    ARQUIVO_BUSCA_SEMANTICA,
    ARQUIVO_ERROS_CLASSIFICACAO,
    criar_pastas,
)


def exportar_resultados(
    df_tratado,
    df_nlp,
    comparacao,
    manual,
    candidatos,
    amostra,
    relatorio_ausentes,
    indicadores,
    resumo_tfidf,
    resumo_embeddings,
    resultado_classificacao,
    resultados_busca,
):
    """Exporta cada produto para seu arquivo próprio, sem misturar finalidades."""
    criar_pastas()
    ids_nlp = set(df_nlp.id.tolist())
    fora_nlp = df_tratado[~df_tratado.id.isin(ids_nlp)].copy()
    colunas_auditoria = [
        "id_1", "id_2", "titulo_1", "titulo_2", "similaridade_tfidf",
        "similaridade_embeddings", "classificacao_tfidf",
        "classificacao_embeddings", "avaliacao_manual", "tipo_relacao",
    ]
    manual_export = (
        manual[colunas_auditoria].sort_values("similaridade_embeddings", ascending=False).copy()
        if not manual.empty else pd.DataFrame(columns=colunas_auditoria)
    )
    todos_pares = comparacao.drop(columns=["chave_par"], errors="ignore").copy()
    previsoes = resultado_classificacao["previsoes"].copy()

    # Contrato de entrega da banca: exatamente duas colunas e somente registros sem rótulo.
    colunas_esperadas = ["id", "categoria_prevista"]
    if previsoes.columns.tolist() != colunas_esperadas:
        raise ValueError(
            "previsoes.csv deve conter exatamente as colunas: id, categoria_prevista."
        )
    ids_esperados = set(df_tratado.loc[df_tratado["categoria"].isna(), "id"].tolist())
    ids_previstos = set(previsoes["id"].tolist())
    if ids_previstos != ids_esperados:
        raise ValueError("As previsões não correspondem exatamente aos registros sem categoria.")
    if previsoes["id"].duplicated().any():
        raise ValueError("Há IDs duplicados no arquivo de previsões.")
    if not previsoes.empty and not previsoes["categoria_prevista"].notna().all():
        raise ValueError("Há previsões de categoria vazias.")

    df_tratado.to_csv(ARQUIVO_DADOS_LIMPOS, index=False, encoding="utf-8-sig")
    previsoes.to_csv(ARQUIVO_PREVISOES, index=False, encoding="utf-8-sig")
    resultados_busca.to_csv(ARQUIVO_BUSCA_SEMANTICA, index=False, encoding="utf-8-sig")
    resultado_classificacao["erros"].to_csv(ARQUIVO_ERROS_CLASSIFICACAO, index=False, encoding="utf-8-sig")
    todos_pares.to_csv(ARQUIVO_CSV_AUDITORIA, index=False, encoding="utf-8-sig")

    metricas = pd.DataFrame([
        {"modelo": "TF-IDF + LinearSVC", **resultado_classificacao["metricas_modelo"]},
        {"modelo": "Baseline (classe mais frequente)", **resultado_classificacao["metricas_baseline"]},
    ])

    with pd.ExcelWriter(ARQUIVO_EXCEL, engine="openpyxl") as writer:
        indicadores.to_excel(writer, sheet_name="Resumo", index=False)
        resumo_tfidf.to_excel(writer, sheet_name="Distribuição TF-IDF", index=False)
        resumo_embeddings.to_excel(writer, sheet_name="Distribuição Embeddings", index=False)
        todos_pares.to_excel(writer, sheet_name="Todos os pares", index=False)
        comparacao.sort_values("similaridade_tfidf", ascending=False).head(20).to_excel(
            writer, sheet_name="Top 20 TF-IDF", index=False
        )
        comparacao.sort_values("similaridade_embeddings", ascending=False).head(20).to_excel(
            writer, sheet_name="Top 20 Embeddings", index=False
        )
        candidatos.head(20).to_excel(writer, sheet_name="Pares divergentes", index=False)
        manual_export.to_excel(writer, sheet_name="Avaliação manual", index=False)
        amostra.to_excel(writer, sheet_name="Amostra baixa similaridade", index=False)
        df_tratado.to_excel(writer, sheet_name="Base tratada", index=False)
        fora_nlp.to_excel(writer, sheet_name="Fora da análise NLP", index=False)
        relatorio_ausentes.to_excel(writer, sheet_name="Dados ausentes")
        metricas.to_excel(writer, sheet_name="Métricas classificador", index=False)
        resultado_classificacao["relatorio_por_categoria"].to_excel(
            writer, sheet_name="Relatório por classe", index=False
        )
        resultado_classificacao["matriz_confusao"].to_excel(
            writer, sheet_name="Matriz de confusão", index=False
        )
        resultado_classificacao["erros"].to_excel(
            writer, sheet_name="Erros do classificador", index=False
        )
        resultado_classificacao["distribuicao_categorias"].to_excel(
            writer, sheet_name="Distribuição categorias", index=False
        )
        previsoes.to_excel(writer, sheet_name="Previsões de categoria", index=False)
        resultados_busca.to_excel(writer, sheet_name="Buscas semânticas", index=False)

    print("\nArquivos exportados:")
    for arquivo in [
        ARQUIVO_DADOS_LIMPOS, ARQUIVO_PREVISOES, ARQUIVO_BUSCA_SEMANTICA,
        ARQUIVO_EXCEL, ARQUIVO_CSV_AUDITORIA, ARQUIVO_ERROS_CLASSIFICACAO,
    ]:
        print(arquivo)
