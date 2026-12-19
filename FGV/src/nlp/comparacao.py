import pandas as pd
from src.utils.funcoes_auxiliares import classificar_tfidf, classificar_embeddings, normalizar_par, obter_registro_por_id, similaridade_caracteres

def comparar_metodos(df_nlp, matriz_tfidf, matriz_semantica, linhas, colunas):
    comparacao = pd.DataFrame({
        "id_1": df_nlp.iloc[linhas]["id"].to_numpy(),
        "id_2": df_nlp.iloc[colunas]["id"].to_numpy(),
        "similaridade_tfidf": matriz_tfidf[linhas, colunas],
        "similaridade_embeddings": matriz_semantica[linhas, colunas],
    })
    for campo in ["titulo", "fonte", "categoria", "data"]:
        mapa = df_nlp.set_index("id")[campo]
        comparacao[f"{campo}_1"] = comparacao["id_1"].map(mapa)
        comparacao[f"{campo}_2"] = comparacao["id_2"].map(mapa)
    comparacao["classificacao_tfidf"] = comparacao["similaridade_tfidf"].apply(classificar_tfidf)
    comparacao["classificacao_embeddings"] = comparacao["similaridade_embeddings"].apply(classificar_embeddings)
    comparacao["diferenca_metodos"] = comparacao["similaridade_embeddings"] - comparacao["similaridade_tfidf"]
    return comparacao.sort_values("similaridade_embeddings", ascending=False).reset_index(drop=True)

def investigar_pares(comparacao, df_nlp, pares=((9, 52), (32, 55))):
    print("\nINVESTIGAÇÃO DOS PARES ESPECÍFICOS")
    for id_1, id_2 in pares:
        par = comparacao[((comparacao.id_1 == id_1) & (comparacao.id_2 == id_2)) | ((comparacao.id_1 == id_2) & (comparacao.id_2 == id_1))]
        print(f"\nPar {id_1} × {id_2}:")
        if par.empty:
            print("Um ou ambos os IDs não estão na base NLP.")
            continue
        linha = par.iloc[0]
        print(f"TF-IDF: {linha.similaridade_tfidf:.4f}")
        print(f"Embeddings: {linha.similaridade_embeddings:.4f}")
        n1, n2 = obter_registro_por_id(df_nlp, id_1), obter_registro_por_id(df_nlp, id_2)
        print("Título 1:", n1["titulo"])
        print("Título 2:", n2["titulo"])
        print("Similaridade de caracteres (SequenceMatcher):", f"{similaridade_caracteres(n1['texto_limpo'], n2['texto_limpo']):.4f}")
