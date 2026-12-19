import json
import pandas as pd
from src.config.configuracoes import CAMINHO_BASE

def carregar_base(caminho=CAMINHO_BASE):
    if not caminho.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}. Coloque noticias_brutas.json em dados/raw/.")
    with open(caminho, "r", encoding="utf-8") as arquivo:
        dados = json.load(arquivo)
    return pd.DataFrame(dados), dados
