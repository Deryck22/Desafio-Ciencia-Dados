import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.nlp.stopwords import carregar_stopwords

def executar_tfidf(df_nlp):
    vetorizador = TfidfVectorizer(lowercase=True, strip_accents=None, stop_words=carregar_stopwords(), ngram_range=(1, 2), min_df=1)
    matriz = vetorizador.fit_transform(df_nlp["texto_limpo"].fillna("").tolist())
    termos = vetorizador.get_feature_names_out()
    similaridade = cosine_similarity(matriz)
    if similaridade.shape != (len(df_nlp), len(df_nlp)):
        raise ValueError("Dimensões da matriz TF-IDF incompatíveis com a base NLP.")
    linhas, colunas = np.triu_indices(len(df_nlp), k=1)
    print("Dimensões da matriz TF-IDF:", matriz.shape)
    print("Quantidade de termos:", len(termos))
    print("Primeiros 50 termos:", termos[:50])
    palavras = ["inflação", "economia", "brasileira", "dólar", "selic", "juros", "mercado", "trabalho", "exportações", "emprego", "preços", "crescimento"]
    print("Verificação de vocabulário:")
    for palavra in palavras:
        print(f"{palavra}:", "Presente" if palavra in termos else "Ausente")
    pesos = np.asarray(matriz.mean(axis=0)).ravel()
    print("20 termos com maiores pesos médios:")
    for idx in pesos.argsort()[::-1][:20]:
        print(f"{termos[idx]}: {pesos[idx]:.4f}")
    return matriz, similaridade, linhas, colunas
