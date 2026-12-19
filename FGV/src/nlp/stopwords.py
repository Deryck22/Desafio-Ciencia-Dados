import warnings
STOPWORDS_PT_FALLBACK = """
a à agora ainda alguém algum alguma algumas alguns ampla amplas amplo amplos ante antes ao aos após aquela aquelas aquele aqueles aquilo as até através cada coisa coisas com como contra contudo cuja cujas cujo cujos da das de dela delas dele deles depois dessa dessas desse desses desta destas deste destes disso disto dito diversos diversas do dos durante e é ela elas ele eles em enquanto entre era eram essa essas esse esses esta estas este estes está estão estava estavam este eu fazendo fazer faz foi foram há isso isto já la lá lhe lhes lo mas me mesma mesmas mesmo mesmos meu meus minha minhas muita muitas muito muitos na não nas nem nenhum nenhuma nessa nessas nesse nesses nesta nestas neste nestes no nos nossa nossas nosso nossos num numa nunca o os ou outra outras outro outros para pela pelas pelo pelos perante pode poderão poderia poderiam pois por porém porque portanto próprio própria próprios próprias quais qual quando quanto quantos que quem quer se seja sejam sem sempre sendo será serão seu seus si sido só sob sobre sua suas também tampouco te tem tendo tenha ter teu teus toda todas todo todos trás tu tua tuas tudo um uma umas uns vai vais vão você vocês vos
""".split()
def carregar_stopwords():
    try:
        from nltk.corpus import stopwords
        return stopwords.words("portuguese")
    except (LookupError, ImportError):
        warnings.warn("Stopwords do NLTK indisponíveis; utilizando lista de contingência em português.")
        return STOPWORDS_PT_FALLBACK
