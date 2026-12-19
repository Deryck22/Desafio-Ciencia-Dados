from src.config.configuracoes import COLUNAS_OBRIGATORIAS


def validar_estrutura(df):
    ausentes = COLUNAS_OBRIGATORIAS - set(df.columns)

    if ausentes:
        raise ValueError(
            f"A base não contém as colunas obrigatórias: {sorted(ausentes)}"
        )

    if df["id"].duplicated().any():
        ids = df.loc[
            df["id"].duplicated(keep=False), "id"
        ].tolist()

        raise ValueError(
            f"Existem IDs duplicados na base: {ids}"
        )

    return True
