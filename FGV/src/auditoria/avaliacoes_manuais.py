from src.utils.funcoes_auxiliares import normalizar_par

# Avaliações manuais consolidadas no script original.
AVALIACOES_MANUAIS = {
    (32, 55): ("Possível republicação", "Possível duplicidade"),
    (9, 52): ("Possível republicação", "Possível duplicidade"),
    (8, 19): ("Notícias distintas", "Conteúdos distintos"),
    (1, 60): ("Notícias distintas", "Conteúdos distintos"),
    (19, 31): ("Notícias distintas", "Conteúdos distintos"),
    (15, 56): ("Notícias distintas", "Conteúdos distintos"),
    (12, 46): ("Notícias distintas", "Conteúdos distintos"),
    (8, 31): ("Notícias distintas", "Conteúdos distintos"),
    (19, 59): ("Notícias distintas", "Conteúdos distintos"),
    (2, 63): ("Relação temática - Mercado de trabalho", "Relação temática"),
    (24, 36): ("Relação temática - Setor externo", "Relação temática"),
    (36, 50): ("Relação temática - Contas externas", "Relação temática"),
    (28, 33): ("Relação temática - Mercado de trabalho", "Relação temática"),
    (6, 22): ("Relação temática - Câmbio", "Relação temática"),
    (51, 56): ("Relação temática - Inflação e alimentos", "Relação temática"),
    (24, 38): ("Relação temática - Comércio exterior", "Relação temática"),
    (7, 24): ("Relação temática - Setor externo", "Relação temática"),
    (4, 51): ("Relação temática - Economia e consumo", "Relação temática"),
    (50, 54): ("Notícias distintas - Contas externas e públicas", "Conteúdos distintos"),
    (39, 54): ("Relação temática - Resultado fiscal", "Relação temática"),
    (3, 14): ("Relação temática - Expectativas da Selic", "Relação temática"),
    (39, 40): ("Relação temática - Déficit primário", "Relação temática"),
    (18, 24): ("Relação temática - Exportações", "Relação temática"),
    (8, 51): ("Relação temática - Inflação", "Relação temática"),
    (21, 24): ("Contexto econômico relacionado - Juros e comércio", "Contexto econômico relacionado"),
    (44, 50): ("Contexto econômico relacionado - Investimento e contas externas", "Contexto econômico relacionado"),
}

def consolidar_avaliacoes(comparacao):
    avaliacao = {normalizar_par(a, b): {"avaliacao_manual": v[0], "tipo_relacao": v[1]} for (a, b), v in AVALIACOES_MANUAIS.items()}
    resultado = comparacao.copy()
    resultado["chave_par"] = resultado.apply(lambda row: normalizar_par(row.id_1, row.id_2), axis=1)
    resultado["avaliacao_manual"] = resultado["chave_par"].map(lambda k: avaliacao.get(k, {}).get("avaliacao_manual", "Não avaliado"))
    resultado["tipo_relacao"] = resultado["chave_par"].map(lambda k: avaliacao.get(k, {}).get("tipo_relacao", "Pendente de avaliação"))
    manual = resultado[resultado.avaliacao_manual != "Não avaliado"].copy()
    sem_par = [chave for chave in avaliacao if chave not in set(resultado.chave_par)]
    print("Quantidade de pares com avaliação manual associada:", len(manual))
    print("Distribuição das avaliações:\n", manual["tipo_relacao"].value_counts())
    if sem_par:
        print("Pares avaliados manualmente sem correspondência na base NLP:", sem_par)
    else:
        print("Todas as avaliações manuais foram associadas a pares da base NLP.")
    return resultado, manual, sem_par
