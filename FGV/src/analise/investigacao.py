import json
import pandas as pd
from src.config.configuracoes import LIMITE_TEXTO_NLP

def investigar_registros(df_tratado, dados_originais):
    mascara_vazia = df_tratado["texto_limpo"].isna() | df_tratado["texto_limpo"].fillna("").str.strip().eq("")
    registros_vazios = df_tratado.loc[mascara_vazia].copy()
    print("Total de notícias:", len(df_tratado))
    print("Textos originais preenchidos:", df_tratado["texto"].notna().sum())
    print("Textos vazios após tratamento:", mascara_vazia.sum())
    possiveis_tags = df_tratado["texto_limpo"].str.contains(r"<[^>]+>", regex=True, na=False).sum()
    print("Registros com possíveis tags HTML remanescentes:", possiveis_tags)
    print("\nRegistros com texto vazio:")
    print(registros_vazios[["id", "titulo", "categoria", "fonte", "texto_limpo"]].to_string(index=False) if not registros_vazios.empty else "Nenhum registro vazio encontrado.")
    sem_categoria = df_tratado[df_tratado["categoria"].isna()]
    print("\nNotícias sem categoria:", len(sem_categoria))
    if not sem_categoria.empty:
        print(sem_categoria[["id", "titulo", "data", "fonte", "categoria"]].to_string(index=False))
    duplicados = df_tratado[df_tratado["titulo"].duplicated(keep=False)].sort_values("titulo")
    print("\nTítulos duplicados:")
    print(duplicados[["id", "titulo", "categoria", "fonte", "data"]].to_string(index=False) if not duplicados.empty else "Nenhum título duplicado.")
    print("\nTextos tratados duplicados:", df_tratado["texto_limpo"].duplicated().sum())
    print("\nPeríodo das notícias:", df_tratado["data"].min(), "até", df_tratado["data"].max())
    print("\nQuantidade por mês:\n", df_tratado["data"].dt.to_period("M").value_counts().sort_index())
    textos_curtos = df_tratado[df_tratado["texto_limpo"].fillna("").str.len() <= LIMITE_TEXTO_NLP]
    print(f"\nRegistros com até {LIMITE_TEXTO_NLP} caracteres:")
    print(textos_curtos[["id", "titulo", "texto_limpo", "fonte", "categoria"]].to_string(index=False) if not textos_curtos.empty else "Nenhum registro encontrado.")
    registro_47 = df_tratado[df_tratado["id"] == 47]
    if not registro_47.empty:
        print("\nRegistro ID 47 tratado:\n", registro_47[["id", "titulo", "fonte", "categoria", "data", "texto_limpo"]].to_string(index=False))
        original = [item for item in dados_originais if item.get("id") == 47]
        print("\nRegistro original ID 47:\n", json.dumps(original, indent=4, ensure_ascii=False))
        if original:
            print("Campos disponíveis:", list(original[0].keys()))
        print("Conclusão: conteúdo textual insuficiente para NLP; registro preservado nas bases original e tratada e excluído somente da vetorização.")
    else:
        print("O ID 47 não foi localizado nesta versão da base.")
    desconhecidas = df_tratado[df_tratado["fonte"].astype(str).str.strip().str.casefold() == "desconhecida"]
    print("\nRegistros com fonte desconhecida:")
    print(desconhecidas[["id", "titulo", "texto_limpo", "categoria", "data"]].to_string(index=False) if not desconhecidas.empty else "Nenhum registro encontrado.")
