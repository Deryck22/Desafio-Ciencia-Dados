"""Ponto de entrada do projeto de auditoria de notícias e similaridade textual."""
from src.config.configuracoes import (
    criar_pastas, LIMITE_TEXTO_NLP, TOP_N, ARQUIVO_DADOS_LIMPOS,
)
from src.dados.carregamento import carregar_base
from src.dados.validacao import validar_estrutura
from src.dados.tratamento import tratar_base, preparar_base_nlp
from src.analise.exploratoria import executar_analise_exploratoria
from src.analise.investigacao import investigar_registros
from src.nlp.tfidf import executar_tfidf
from src.nlp.embeddings import executar_embeddings
from src.nlp.busca_semantica import executar_consultas_avaliacao
from src.modelos.classificacao import treinar_avaliar_classificador
from src.nlp.comparacao import comparar_metodos, investigar_pares
from src.auditoria.avaliacoes_manuais import consolidar_avaliacoes
from src.auditoria.candidatos import selecionar_candidatos_divergentes, amostrar_baixa_similaridade
from src.relatorios.indicadores import gerar_indicadores
from src.relatorios.exportacao import exportar_resultados


def main():
    criar_pastas()
    print("\n" + "=" * 75 + "\nCARREGAMENTO E VALIDAÇÃO DA BASE\n" + "=" * 75)
    df, dados_originais = carregar_base()
    validar_estrutura(df)
    relatorio_ausentes = executar_analise_exploratoria(df)

    print("\n" + "=" * 75 + "\nTRATAMENTO E INVESTIGAÇÃO\n" + "=" * 75)
    df_tratado = tratar_base(df)
    investigar_registros(df_tratado, dados_originais)
    df_nlp = preparar_base_nlp(df_tratado, LIMITE_TEXTO_NLP)
    print("\nRegistros na base tratada:", len(df_tratado))
    print("Registros na base NLP:", len(df_nlp))
    print("Registros preservados fora da NLP:", len(df_tratado) - len(df_nlp))
    print("IDs únicos:", df_nlp.id.is_unique)

    print("\n" + "=" * 75 + "\nVETORIZAÇÃO TF-IDF\n" + "=" * 75)
    _, matriz_tfidf, linhas, colunas = executar_tfidf(df_nlp)
    print("\n" + "=" * 75 + "\nEMBEDDINGS SEMÂNTICOS\n" + "=" * 75)
    modelo_embeddings, embeddings_documentos, matriz_semantica = executar_embeddings(df_nlp)

    print("\n" + "=" * 75 + "\nCOMPARAÇÃO E INVESTIGAÇÃO\n" + "=" * 75)
    comparacao = comparar_metodos(df_nlp, matriz_tfidf, matriz_semantica, linhas, colunas)
    print("Total de pares analisados:", len(comparacao))
    print("\nTop 20 por similaridade semântica:\n", comparacao.head(TOP_N).to_string(index=False))
    investigar_pares(comparacao, df_nlp)

    print("\n" + "=" * 75 + "\nAUDITORIA MANUAL E CANDIDATOS\n" + "=" * 75)
    candidatos = selecionar_candidatos_divergentes(comparacao)
    print("Total de candidatos divergentes:", len(candidatos))
    print(candidatos.head(TOP_N).to_string(index=False))
    comparacao, manual, sem_par = consolidar_avaliacoes(comparacao)
    amostra = amostrar_baixa_similaridade(comparacao)
    print("Quantidade de pares na amostra de baixa similaridade:", len(amostra))
    if not amostra.empty:
        print(amostra[["id_1", "id_2", "titulo_1", "titulo_2", "similaridade_tfidf", "similaridade_embeddings"]].to_string(index=False))

    print("\n" + "=" * 75 + "\nCLASSIFICAÇÃO SUPERVISIONADA DE TEMAS\n" + "=" * 75)
    resultado_classificacao = treinar_avaliar_classificador(df_tratado)
    print("Notícias rotuladas:", resultado_classificacao["quantidade_rotulados"])
    print("Notícias sem categoria previstas:", resultado_classificacao["quantidade_sem_rotulo"])
    print("Folds estratificados:", resultado_classificacao["quantidade_folds"])
    print("Métricas TF-IDF + LinearSVC:", resultado_classificacao["metricas_modelo"])
    print("Métricas baseline:", resultado_classificacao["metricas_baseline"])
    print("Quantidade de erros out-of-fold:", len(resultado_classificacao["erros"]))
    if not resultado_classificacao["erros"].empty:
        print("\nErros para análise:")
        print(resultado_classificacao["erros"][["id", "categoria_real", "categoria_prevista"]].to_string(index=False))

    print("\n" + "=" * 75 + "\nBUSCA SEMÂNTICA POR TEXTO LIVRE\n" + "=" * 75)
    resultados_busca = executar_consultas_avaliacao(modelo_embeddings, df_nlp, embeddings_documentos)
    print(resultados_busca.to_string(index=False))

    indicadores, resumo_tfidf, resumo_embeddings = gerar_indicadores(
        df, df_tratado, df_nlp, comparacao, manual, candidatos, sem_par
    )
    exportar_resultados(
        df_tratado, df_nlp, comparacao, manual, candidatos, amostra,
        relatorio_ausentes, indicadores, resumo_tfidf, resumo_embeddings,
        resultado_classificacao, resultados_busca,
    )
    print("\n========== PROCESSAMENTO CONCLUÍDO ==========")
    print("A base original foi preservada.")
    print("Registros sem conteúdo suficiente foram excluídos apenas da etapa NLP.")
    print("As similaridades TF-IDF e semânticas foram mantidas em colunas separadas.")
    print("As avaliações manuais foram consolidadas sem sobrescrever os resultados.")
    print("A interpretação de duplicidade exige validação do conteúdo.")
    print("A classificação de temas foi avaliada separadamente da similaridade.")
    print("previsoes.csv contém somente id e categoria_prevista.")


if __name__ == "__main__":
    main()
