import pandas as pd

def executar_analise_exploratoria(df):
    print("Dimensões:", df.shape)
    print("\nColunas:", df.columns.tolist())
    print("\nTipos de dados:\n", df.dtypes)
    print("\nPrimeiras notícias:\n", df.head())
    print("\nValores ausentes:\n", df.isna().sum())
    print("\nRegistros totalmente duplicados:", df.duplicated().sum())
    print("\nDistribuição das categorias:\n", df["categoria"].value_counts(dropna=False))
    relatorio = pd.DataFrame({
        "valores_ausentes": df.isna().sum(),
        "percentual_ausente": (df.isna().mean() * 100).round(2),
        "tipo": df.dtypes.astype(str),
    })
    print("\nDiagnóstico de dados ausentes:\n", relatorio)
    print("\nRelação entre fonte e categoria:")
    print(pd.crosstab(df["fonte"], df["categoria"], dropna=False))
    print("\nPercentual de categorias por fonte:")
    print((pd.crosstab(df["fonte"], df["categoria"], normalize="index", dropna=False) * 100).round(2))
    print("\nEstatística do tamanho dos textos:\n", df["texto"].fillna("").astype(str).str.len().describe())
    return relatorio
