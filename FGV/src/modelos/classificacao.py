"""Classificação supervisionada de temas das notícias.

Esta funcionalidade é independente da classificação de níveis de similaridade
existente em ``src.utils.funcoes_auxiliares``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


COLUNAS_PREVISOES = ["id", "categoria_prevista"]


def _montar_textos(df: pd.DataFrame) -> list[str]:
    """Combina título e texto limpo sem descartar notícias curtas da base."""
    if "texto_limpo" not in df.columns:
        raise ValueError("A coluna 'texto_limpo' é necessária para classificar.")

    titulos = df.get("titulo", pd.Series("", index=df.index)).fillna("").astype(str)
    textos = df["texto_limpo"].fillna("").astype(str)
    return (titulos.str.strip() + " " + textos.str.strip()).str.strip().tolist()


def criar_pipeline_classificacao() -> Pipeline:
    """Cria TF-IDF + LinearSVC; o vetorizador é ajustado dentro de cada fold."""
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, 2),
                min_df=1,
                sublinear_tf=True,
                max_features=30000,
            ),
        ),
        ("classificador", LinearSVC(C=1.0, class_weight="balanced", random_state=42)),
    ])


def _calcular_metricas(y_real, y_predito) -> dict:
    return {
        "acuracia": float(accuracy_score(y_real, y_predito)),
        "acuracia_balanceada": float(balanced_accuracy_score(y_real, y_predito)),
        "precisao_macro": float(precision_score(y_real, y_predito, average="macro", zero_division=0)),
        "revocacao_macro": float(recall_score(y_real, y_predito, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_real, y_predito, average="macro", zero_division=0)),
        "f1_ponderado": float(f1_score(y_real, y_predito, average="weighted", zero_division=0)),
    }


def treinar_avaliar_classificador(df_tratado: pd.DataFrame) -> dict:
    """Avalia por validação cruzada estratificada e ajusta o modelo final.

    A avaliação out-of-fold mantém cada notícia avaliada por um modelo que não
    recebeu aquele registro no treinamento. Todo o TF-IDF fica dentro do Pipeline,
    evitando vazamento de vocabulário entre treino e validação.
    """
    obrigatorias = {"id", "categoria", "texto_limpo"}
    faltantes = obrigatorias.difference(df_tratado.columns)
    if faltantes:
        raise ValueError(f"Colunas ausentes para classificação: {sorted(faltantes)}")

    rotulados = df_tratado.loc[df_tratado["categoria"].notna()].copy().reset_index(drop=True)
    sem_rotulo = df_tratado.loc[df_tratado["categoria"].isna()].copy().reset_index(drop=True)
    if rotulados.empty:
        raise ValueError("Não há notícias com categoria conhecida para treinar o modelo.")

    y = rotulados["categoria"].astype(str)
    classes = sorted(y.unique())
    if len(classes) < 2:
        raise ValueError("O classificador supervisionado requer pelo menos duas categorias.")

    contagem = y.value_counts()
    menor_classe = int(contagem.min())
    if menor_classe < 2:
        raise ValueError(
            "Validação cruzada estratificada inviável: cada categoria precisa ter "
            "pelo menos dois exemplos rotulados."
        )

    n_splits = min(5, menor_classe)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    textos_rotulados = _montar_textos(rotulados)
    modelo = criar_pipeline_classificacao()

    # Previsões out-of-fold: cada exemplo é avaliado sem participar do seu treino.
    previsoes_oof = cross_val_predict(modelo, textos_rotulados, y, cv=cv, method="predict")
    metricas_modelo = _calcular_metricas(y, previsoes_oof)

    # Baseline explícito: sempre prever a categoria mais frequente.
    baseline = DummyClassifier(strategy="most_frequent")
    indices = np.arange(len(y)).reshape(-1, 1)
    previsoes_baseline = cross_val_predict(baseline, indices, y, cv=cv, method="predict")
    metricas_baseline = _calcular_metricas(y, previsoes_baseline)

    relatorio = pd.DataFrame(
        classification_report(
            y, previsoes_oof, output_dict=True, zero_division=0
        )
    ).transpose().rename_axis("categoria").reset_index()
    matriz_confusao = pd.DataFrame(
        confusion_matrix(y, previsoes_oof, labels=classes),
        index=[f"real_{c}" for c in classes],
        columns=[f"prevista_{c}" for c in classes],
    ).rename_axis("categoria_real").reset_index()

    erros = rotulados.loc[previsoes_oof != y.to_numpy(), ["id", "titulo", "categoria", "texto_limpo"]].copy()
    erros = erros.rename(columns={"categoria": "categoria_real", "texto_limpo": "texto_analisado"})
    erros["categoria_prevista"] = previsoes_oof[previsoes_oof != y.to_numpy()]
    erros = erros[["id", "titulo", "categoria_real", "categoria_prevista", "texto_analisado"]]

    # Reajusta em todos os rótulos conhecidos somente depois de concluir a avaliação.
    modelo.fit(textos_rotulados, y)
    textos_sem_rotulo = _montar_textos(sem_rotulo) if not sem_rotulo.empty else []
    categorias_previstas = modelo.predict(textos_sem_rotulo) if textos_sem_rotulo else []
    previsoes = pd.DataFrame({
        "id": sem_rotulo["id"].to_numpy(),
        "categoria_prevista": categorias_previstas,
    }, columns=COLUNAS_PREVISOES)

    distribuicao = contagem.rename_axis("categoria").reset_index(name="quantidade")
    return {
        "modelo": modelo,
        "metricas_modelo": metricas_modelo,
        "metricas_baseline": metricas_baseline,
        "relatorio_por_categoria": relatorio,
        "matriz_confusao": matriz_confusao,
        "erros": erros,
        "previsoes": previsoes,
        "distribuicao_categorias": distribuicao,
        "quantidade_rotulados": len(rotulados),
        "quantidade_sem_rotulo": len(sem_rotulo),
        "quantidade_folds": n_splits,
        "classes": classes,
    }
