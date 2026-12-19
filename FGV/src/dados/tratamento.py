import pandas as pd
from src.utils.funcoes_auxiliares import limpar_texto

def tratar_base(df):
    tratado = df.copy()
    tratado["texto_limpo"] = tratado["texto"].apply(limpar_texto)
    tratado["data"] = pd.to_datetime(tratado["data"], errors="coerce")
    tratado["tamanho_texto_original"] = tratado["texto"].fillna("").astype(str).str.len()
    tratado["tamanho_texto_limpo"] = tratado["texto_limpo"].fillna("").str.len()
    return tratado

def preparar_base_nlp(df_tratado, limite):
    df_nlp = df_tratado.loc[
        df_tratado["texto_limpo"].notna()
        & (df_tratado["texto_limpo"].fillna("").str.strip().str.len() > limite)
    ].copy().reset_index(drop=True)
    if df_nlp.empty:
        raise ValueError("Nenhuma notícia possui texto suficiente para a análise NLP.")
    if not df_nlp["id"].is_unique:
        raise ValueError("A base NLP contém IDs duplicados.")
    return df_nlp
