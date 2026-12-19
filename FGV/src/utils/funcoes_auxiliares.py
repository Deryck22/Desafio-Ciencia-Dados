import difflib
import re
from bs4 import BeautifulSoup
from src.config.configuracoes import LIMIAR_TFIDF_ALTO, LIMIAR_TFIDF_MEDIO, LIMIAR_EMBEDDING_ALTO

def titulo_secao(titulo):
    print("\n" + "=" * 75)
    print(titulo)
    print("=" * 75)

def limpar_texto(texto):
    """Remove HTML e elementos não textuais, preservando o texto original."""
    if not isinstance(texto, str):
        return ""
    soup = BeautifulSoup(texto, "html.parser")
    for elemento in soup(["script", "style", "noscript", "iframe"]):
        elemento.decompose()
    seletores = [
        {"class": "rodape"}, {"class": "footer"},
        {"class": "publicidade"}, {"class": "advertisement"},
    ]
    for seletor in seletores:
        for elemento in soup.find_all("div", seletor):
            elemento.decompose()
    return re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()

def normalizar_par(id_1, id_2):
    return tuple(sorted((int(id_1), int(id_2))))

def obter_registro_por_id(base, id_noticia):
    resultado = base.loc[base["id"] == id_noticia]
    if resultado.empty:
        raise ValueError(f"Notícia de ID {id_noticia} não encontrada.")
    return resultado.iloc[0]

def classificar_tfidf(score):
    if score >= LIMIAR_TFIDF_ALTO:
        return "Alta similaridade"
    if score >= LIMIAR_TFIDF_MEDIO:
        return "Similaridade intermediária"
    return "Baixa similaridade"

def classificar_embeddings(score):
    if score >= LIMIAR_EMBEDDING_ALTO:
        return "Alta similaridade semântica"
    if score >= 0.65:
        return "Similaridade semântica intermediária"
    return "Baixa similaridade semântica"

def similaridade_caracteres(texto_1, texto_2):
    return difflib.SequenceMatcher(None, str(texto_1).casefold(), str(texto_2).casefold()).ratio()
