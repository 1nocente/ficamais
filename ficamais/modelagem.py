"""Modelagem supervisionada de recompra para a Fase 2.

Avaliação temporal com folds pré-declarados, baselines suavizados, regressão
logística e HistGradientBoostingClassifier, calibração Platt fora do tempo,
métricas de ordenação/probabilidade/orçamento e bootstrap pareado por cliente.

Tudo aqui é reutilizável e testável com dados sintéticos; o script da Fase 2
conecta estas funções aos snapshots point-in-time da Fase 1.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .baselines import classificar_segmento_rfm
from .snapshots import DATA_FIM_OBSERVACAO

SEED = 42
ALPHA_SUAVIZACAO = 50.0
EPSILON_LOG_LOSS = 1e-15
TOP_FRACOES = (0.01, 0.05, 0.10)
N_BOOTSTRAP = 1000
LIMITES_RAZAO_CALIBRACAO = (0.80, 1.25)
N_DECIS_CALIBRACAO = 10

ID_CLIENTE = "customer_unique_id"
ALVO = "rotulo_recompra"
COLUNA_CORTE = "data_corte"

COLUNAS_NUMERICAS_LOG1P = [
    "pedidos_historico",
    "valor_mercadorias_historico",
    "valor_frete_historico",
    "valor_pago_historico",
    "pedidos_entregues_historico",
    "recencia_dias",
    "tenure_dias",
    "ticket_medio_mercadoria",
    "frete_medio",
    "qtd_reviews_historico",
]
COLUNAS_NUMERICAS_BRUTAS = ["compra_unica_ate_corte"]
COLUNAS_NUMERICAS_COM_AUSENCIA = [
    "nota_media_historico",
    "atraso_medio_dias",
    "entrega_no_prazo_media",
]
COLUNAS_CATEGORICAS = ["grupo_cliente"]
COLUNAS_FEATURES = (
    COLUNAS_NUMERICAS_LOG1P
    + COLUNAS_NUMERICAS_BRUTAS
    + COLUNAS_NUMERICAS_COM_AUSENCIA
    + COLUNAS_CATEGORICAS
)

COLUNAS_EXCLUIDAS = {
    "customer_unique_id": "identificador individual do cliente; proibido como feature",
    "primeira_compra": "data bruta; informação temporal representada por tenure_dias/grupo",
    "ultima_compra": "data bruta; informação temporal representada por recencia_dias",
    "data_corte": "data bruta que define o fold; não é feature",
    "janela_completa": "metadado de maturidade/censura dependente do futuro",
    "tem_historico_antes_2017": "redundante com grupo_cliente e primeira_compra",
    "ja_recorrente_ate_corte": "complemento exato de compra_unica_ate_corte/pedidos",
    "compras_futuras": "desfecho futuro",
    "primeira_recompra": "data futura da recompra",
    "recomprou": "desfecho futuro",
    "censurado": "metadado de maturidade/censura",
    "rotulo_recompra": "alvo binário",
    "tempo_ate_recompra_dias": "tempo até o evento futuro; proibido",
}

FOLDS_TEMPORAIS: dict[int, dict[str, object]] = {
    180: {
        "selecao": [
            {
                "fold": "A",
                "treino": ("2017-02-01", "2017-04-01"),
                "calibracao": ("2017-05-01", "2017-06-01"),
                "teste": "2017-12-01",
            },
            {
                "fold": "B",
                "treino": ("2017-02-01", "2017-05-01"),
                "calibracao": ("2017-06-01", "2017-07-01"),
                "teste": "2018-02-01",
            },
        ],
        "final": {
            "fold": "final",
            "treino": ("2017-02-01", "2017-06-01"),
            "calibracao": ("2017-07-01", "2017-08-01"),
            "teste": "2018-03-01",
        },
    },
    90: {
        "selecao": [
            {
                "fold": "A",
                "treino": ("2017-02-01", "2017-07-01"),
                "calibracao": ("2017-08-01", "2017-09-01"),
                "teste": "2017-12-01",
            },
            {
                "fold": "B",
                "treino": ("2017-02-01", "2017-09-01"),
                "calibracao": ("2017-10-01", "2017-11-01"),
                "teste": "2018-02-01",
            },
            {
                "fold": "C",
                "treino": ("2017-02-01", "2017-11-01"),
                "calibracao": ("2017-12-01", "2018-01-01"),
                "teste": "2018-04-01",
            },
        ],
        "final": {
            "fold": "final",
            "treino": ("2017-02-01", "2018-01-01"),
            "calibracao": ("2018-02-01", "2018-03-01"),
            "teste": "2018-06-01",
        },
    },
}

CANDIDATOS_LOGISTICA = tuple(
    {
        "nome": f"logistica_C_{C}",
        "familia": "logistica",
        "configuracao": {"C": C},
    }
    for C in (0.01, 0.1, 1.0, 10.0)
)

CANDIDATOS_HIST_GB = tuple(
    {
        "nome": f"hist_gb_{indice}",
        "familia": "hist_gb",
        "configuracao": config,
    }
    for indice, config in enumerate(
        (
            {
                "max_iter": 100,
                "learning_rate": 0.05,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 40,
                "l2_regularization": 0.0,
            },
            {
                "max_iter": 200,
                "learning_rate": 0.05,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 40,
                "l2_regularization": 0.0,
            },
            {
                "max_iter": 100,
                "learning_rate": 0.10,
                "max_leaf_nodes": 31,
                "min_samples_leaf": 60,
                "l2_regularization": 1.0,
            },
            {
                "max_iter": 200,
                "learning_rate": 0.05,
                "max_leaf_nodes": 31,
                "min_samples_leaf": 60,
                "l2_regularization": 1.0,
            },
        ),
        start=1,
    )
)

CANDIDATOS_MODELO = CANDIDATOS_LOGISTICA + CANDIDATOS_HIST_GB

NOMES_BASELINES = (
    "baseline_constante",
    "baseline_recencia",
    "baseline_frequencia",
    "baseline_rfm",
)


def cortes_intervalo(inicio: str, fim: str) -> list[pd.Timestamp]:
    """Lista de cortes mensais (primeiro dia) no intervalo inclusivo."""
    return [pd.Timestamp(d) for d in pd.date_range(start=inicio, end=fim, freq="MS")]


def validar_folds(horizonte: int) -> list[dict]:
    """Valida maturidade, ordem e purga dos folds de um horizonte.

    Retorna metadados por fold, incluindo o fim máximo dos desfechos de treino
    e calibração. Levanta ValueError se qualquer regra for violada.
    """
    if horizonte not in FOLDS_TEMPORAIS:
        raise ValueError(f"horizonte sem folds definidos: {horizonte}")

    definicao = FOLDS_TEMPORAIS[horizonte]
    folds = list(definicao["selecao"]) + [definicao["final"]]
    metadados: list[dict] = []
    delta = pd.Timedelta(days=horizonte)

    for fold in folds:
        treino = cortes_intervalo(*fold["treino"])
        calibracao = cortes_intervalo(*fold["calibracao"])
        teste = pd.Timestamp(fold["teste"])

        if not treino or not calibracao:
            raise ValueError(f"fold {fold['fold']} sem cortes de treino/calibração")
        if len(set(treino)) != len(treino) or len(set(calibracao)) != len(calibracao):
            raise ValueError(f"fold {fold['fold']} contém cortes duplicados")
        if max(treino) >= min(calibracao):
            raise ValueError(f"fold {fold['fold']} mistura treino e calibração")
        if max(calibracao) >= teste:
            raise ValueError(f"fold {fold['fold']} tem calibração no/after teste")
        if teste in treino or teste in calibracao:
            raise ValueError(f"fold {fold['fold']} repete corte de teste")

        todos = treino + calibracao + [teste]
        imaturos = [c for c in todos if c + delta > DATA_FIM_OBSERVACAO]
        if imaturos:
            raise ValueError(
                f"fold {fold['fold']} usa corte imaturo para h={horizonte}: "
                f"{[str(c.date()) for c in imaturos]}"
            )

        fim_max_treino = max(treino) + delta
        fim_max_calibracao = max(calibracao) + delta
        if fim_max_treino > teste:
            raise ValueError(
                f"fold {fold['fold']}: desfecho de treino termina após o teste "
                f"({fim_max_treino.date()} > {teste.date()})"
            )
        if fim_max_calibracao > teste:
            raise ValueError(
                f"fold {fold['fold']}: desfecho de calibração termina após o teste "
                f"({fim_max_calibracao.date()} > {teste.date()})"
            )

        metadados.append(
            {
                "horizonte_dias": horizonte,
                "fold": fold["fold"],
                "tipo_fold": "final" if fold["fold"] == "final" else "selecao",
                "treino_inicio": str(treino[0].date()),
                "treino_fim": str(treino[-1].date()),
                "treino_cortes": [str(c.date()) for c in treino],
                "calibracao_inicio": str(calibracao[0].date()),
                "calibracao_fim": str(calibracao[-1].date()),
                "calibracao_cortes": [str(c.date()) for c in calibracao],
                "teste_corte": str(teste.date()),
                "fim_max_desfecho_treino": str(fim_max_treino.date()),
                "fim_max_desfecho_calibracao": str(fim_max_calibracao.date()),
                "purga_treino_ok": bool(fim_max_treino <= teste),
                "purga_calibracao_ok": bool(fim_max_calibracao <= teste),
                "maturidade_ok": True,
            }
        )

    return metadados


class AgrupadorCategorias(BaseEstimator, TransformerMixin):
    """Agrupa categorias raras usando somente o treino e cria explícitas.

    Valores vistos no treino com frequência menor que ``min_frequencia`` viram
    ``__rara__``; valores não vistos no treino viram ``__desconhecida__``;
    ausência vista no treino permanece ``__ausente__``.
    """

    RARA = "__rara__"
    DESCONHECIDA = "__desconhecida__"
    AUSENTE = "__ausente__"

    def __init__(self, min_frequencia: int = 30):
        self.min_frequencia = min_frequencia

    @staticmethod
    def _para_dataframe(X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        return pd.DataFrame(X)

    def _series_texto(self, serie: pd.Series) -> pd.Series:
        return serie.where(serie.notna(), self.AUSENTE).astype(str)

    def fit(self, X, y=None):
        df = self._para_dataframe(X)
        self.colunas_ = list(df.columns)
        self.categorias_mantidas_: dict[str, set[str]] = {}
        self.categorias_treino_: dict[str, set[str]] = {}
        self.ausente_visto_: dict[str, bool] = {}
        for coluna in self.colunas_:
            texto = self._series_texto(df[coluna])
            contagens = texto.value_counts()
            self.categorias_treino_[coluna] = set(contagens.index.tolist())
            self.ausente_visto_[coluna] = self.AUSENTE in self.categorias_treino_[coluna]
            self.categorias_mantidas_[coluna] = set(
                contagens[
                    (contagens >= self.min_frequencia) & (contagens.index != self.AUSENTE)
                ].index.tolist()
            )
        return self

    def transform(self, X):
        df = self._para_dataframe(X)
        resultado: dict[str, list[str]] = {}
        for coluna in self.colunas_:
            texto = self._series_texto(df[coluna])
            mantidas = self.categorias_mantidas_[coluna]
            vistas = self.categorias_treino_[coluna]
            ausente_visto = self.ausente_visto_[coluna]
            valores: list[str] = []
            for valor in texto.tolist():
                if valor == self.AUSENTE and ausente_visto:
                    # Ausência vista no treino é categoria própria, não "rara".
                    valores.append(self.AUSENTE)
                elif valor in mantidas:
                    valores.append(valor)
                elif valor in vistas:
                    valores.append(self.RARA)
                else:
                    valores.append(self.DESCONHECIDA)
            resultado[coluna] = valores
        return pd.DataFrame(resultado, index=df.index)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.colunas_, dtype=object)


class OneHotCategorias(BaseEstimator, TransformerMixin):
    """One-hot denso com colunas explícitas para rara, desconhecida e ausente.

    As categorias observadas são aprendidas somente no treino. As três
    sentinelas sempre existem na saída, mesmo que ausentes no treino, para que
    uma categoria nova no teste tenha indicador próprio em vez de virar apenas
    vetor de zeros.
    """

    SENTINELAS = (
        AgrupadorCategorias.RARA,
        AgrupadorCategorias.DESCONHECIDA,
        AgrupadorCategorias.AUSENTE,
    )

    @staticmethod
    def _para_dataframe(X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        return pd.DataFrame(X)

    def fit(self, X, y=None):
        df = self._para_dataframe(X)
        self.colunas_ = list(df.columns)
        self.categorias_: list[list[str]] = []
        for coluna in self.colunas_:
            observadas = set(df[coluna].astype(str).unique().tolist())
            self.categorias_.append(sorted(observadas | set(self.SENTINELAS)))
        return self

    def transform(self, X):
        df = self._para_dataframe(X)
        if len(df) == 0:
            total = sum(len(c) for c in self.categorias_)
            return np.empty((0, total), dtype=float)
        blocos: list[np.ndarray] = []
        for coluna, categorias in zip(self.colunas_, self.categorias_, strict=True):
            serie = df[coluna].astype(str)
            for categoria in categorias:
                blocos.append((serie == categoria).to_numpy(dtype=float))
        return np.column_stack(blocos)

    def get_feature_names_out(self, input_features=None):
        nomes = [
            f"{coluna}={categoria}"
            for coluna, categorias in zip(self.colunas_, self.categorias_, strict=True)
            for categoria in categorias
        ]
        return np.asarray(nomes, dtype=object)


def _transformar_log1p(X):
    return np.log1p(np.asarray(X, dtype=float))


def construir_preprocessador() -> ColumnTransformer:
    """Pré-processamento ajustável apenas no treino de cada fold."""
    pipeline_log = Pipeline(
        [
            ("log1p", FunctionTransformer(_transformar_log1p, feature_names_out="one-to-one")),
            ("imputacao", SimpleImputer(strategy="median", add_indicator=True)),
            ("escala", StandardScaler()),
        ]
    )
    pipeline_bruto = Pipeline(
        [
            ("imputacao", SimpleImputer(strategy="median")),
            ("escala", StandardScaler()),
        ]
    )
    pipeline_ausencia = Pipeline(
        [
            ("imputacao", SimpleImputer(strategy="median", add_indicator=True)),
            ("escala", StandardScaler()),
        ]
    )
    pipeline_categorica = Pipeline(
        [
            ("agrupador", AgrupadorCategorias(min_frequencia=30)),
            ("onehot", OneHotCategorias()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num_log", pipeline_log, COLUNAS_NUMERICAS_LOG1P),
            ("num_bruto", pipeline_bruto, COLUNAS_NUMERICAS_BRUTAS),
            ("num_ausencia", pipeline_ausencia, COLUNAS_NUMERICAS_COM_AUSENCIA),
            ("categorica", pipeline_categorica, COLUNAS_CATEGORICAS),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def criar_modelo_logistico(C: float) -> Pipeline:
    """Regressão logística L2 com pré-processamento próprio do fold."""
    return Pipeline(
        [
            ("preprocessamento", construir_preprocessador()),
            (
                "modelo",
                LogisticRegression(
                    C=float(C),
                    l1_ratio=0.0,
                    solver="lbfgs",
                    max_iter=2000,
                    random_state=SEED,
                ),
            ),
        ]
    )


def criar_modelo_hist_gb(configuracao: dict) -> Pipeline:
    """HistGradientBoostingClassifier com grade pequena pré-declarada."""
    parametros = dict(configuracao)
    return Pipeline(
        [
            ("preprocessamento", construir_preprocessador()),
            (
                "modelo",
                HistGradientBoostingClassifier(
                    random_state=SEED,
                    early_stopping=False,
                    class_weight=None,
                    **parametros,
                ),
            ),
        ]
    )


def criar_modelo(candidato: dict) -> Pipeline:
    """Instancia um candidato declarado em CANDIDATOS_MODELO."""
    if candidato["familia"] == "logistica":
        return criar_modelo_logistico(candidato["configuracao"]["C"])
    if candidato["familia"] == "hist_gb":
        return criar_modelo_hist_gb(candidato["configuracao"])
    raise ValueError(f"família de modelo inválida: {candidato['familia']}")


def _faixa_recencia(recencia: pd.Series) -> np.ndarray:
    rec = pd.to_numeric(recencia, errors="coerce")
    return np.select(
        [rec.isna(), rec <= 30, rec <= 90, rec <= 180, rec <= 365],
        ["__desconhecida__", "0-30", "31-90", "91-180", "181-365"],
        default=">365",
    )


def _faixa_frequencia(frequencia: pd.Series) -> np.ndarray:
    freq = pd.to_numeric(frequencia, errors="coerce")
    return np.select(
        [freq.isna(), freq == 1, freq == 2, freq >= 3],
        ["__desconhecida__", "1", "2", "3+"],
        default="__desconhecida__",
    )


def classificar_grupo_baseline(df: pd.DataFrame, nome_grupo: str) -> np.ndarray:
    """Grupo do baseline usando as mesmas regras pré-declaradas da Fase 1."""
    if nome_grupo == "recencia":
        return _faixa_recencia(df["recencia_dias"])
    if nome_grupo == "frequencia":
        return _faixa_frequencia(df["pedidos_historico"])
    if nome_grupo == "rfm":
        return classificar_segmento_rfm(df).to_numpy()
    raise ValueError(f"grupo de baseline inválido: {nome_grupo}")


class BaselineConstante:
    """Baseline constante: prevalência do treino."""

    def fit(self, df: pd.DataFrame):
        self.p_global_ = float(df[ALVO].astype(float).mean())
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return np.full(len(df), self.p_global_, dtype=float)


class BaselineSuavizado:
    """Baseline por grupo com suavização explícita para a prevalência global.

    Probabilidade do grupo g no treino:
    (positivos_g + alpha * p_global) / (n_g + alpha).
    Grupo ausente no treino recebe p_global.
    """

    def __init__(self, nome_grupo: str, alpha: float = ALPHA_SUAVIZACAO):
        self.nome_grupo = nome_grupo
        self.alpha = float(alpha)

    def fit(self, df: pd.DataFrame):
        y = df[ALVO].astype(float).to_numpy()
        self.p_global_ = float(y.mean())
        grupos = classificar_grupo_baseline(df, self.nome_grupo)
        resumo = (
            pd.DataFrame({"grupo": grupos, "y": y})
            .groupby("grupo")["y"]
            .agg(["size", "sum"])
        )
        self.probabilidades_ = {
            str(grupo): float((linha["sum"] + self.alpha * self.p_global_) / (linha["size"] + self.alpha))
            for grupo, linha in resumo.iterrows()
        }
        self.grupos_treino_ = set(self.probabilidades_.keys())
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        grupos = classificar_grupo_baseline(df, self.nome_grupo)
        return np.asarray(
            [self.probabilidades_.get(str(g), self.p_global_) for g in grupos],
            dtype=float,
        )


def treinar_baselines(treino: pd.DataFrame) -> dict[str, object]:
    """Ajusta os quatro baselines obrigatórios somente no treino."""
    return {
        "baseline_constante": BaselineConstante().fit(treino),
        "baseline_recencia": BaselineSuavizado("recencia").fit(treino),
        "baseline_frequencia": BaselineSuavizado("frequencia").fit(treino),
        "baseline_rfm": BaselineSuavizado("rfm").fit(treino),
    }


def validar_probabilidades(probabilidades: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(probabilidades, dtype=float)
    if arr.size == 0:
        raise ValueError("probabilidades vazias")
    if not np.all(np.isfinite(arr)):
        raise ValueError("probabilidades contêm NaN/infinito")
    if np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError("probabilidades fora de [0, 1]")
    return arr


class CalibradorPlatt:
    """Calibração logística sobre o logito da probabilidade do modelo.

    Ajustado exclusivamente no conjunto de calibração. O clipping em
    [EPSILON_LOG_LOSS, 1 - EPSILON_LOG_LOSS] ocorre apenas na construção do
    score logito, como proteção numérica; a saída é validada em [0, 1].
    """

    def __init__(self, epsilon: float = EPSILON_LOG_LOSS, C: float = 1e6):
        self.epsilon = float(epsilon)
        self.C = float(C)

    def _score(self, probabilidades: Sequence[float] | np.ndarray) -> np.ndarray:
        p = validar_probabilidades(probabilidades).clip(self.epsilon, 1.0 - self.epsilon)
        return np.log(p / (1.0 - p)).reshape(-1, 1)

    def fit(self, probabilidades: Sequence[float] | np.ndarray, y: Sequence[int]):
        score = self._score(probabilidades)
        alvo = np.asarray(y, dtype=int)
        if len(np.unique(alvo)) < 2:
            raise ValueError("calibração Platt exige as duas classes no conjunto de calibração")
        self.modelo_ = LogisticRegression(
            C=self.C,
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=1000,
            random_state=SEED,
        )
        self.modelo_.fit(score, alvo)
        self.coeficiente_ = float(self.modelo_.coef_[0, 0])
        self.intercepto_ = float(self.modelo_.intercept_[0])
        return self

    def predict_proba(self, probabilidades: Sequence[float] | np.ndarray) -> np.ndarray:
        score = self._score(probabilidades)
        saida = self.modelo_.predict_proba(score)[:, 1]
        return validar_probabilidades(saida)


def _pr_auc(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) == 0 or y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    return float(average_precision_score(y, p))


def _roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    if len(y) == 0 or y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    return float(roc_auc_score(y, p))


def log_loss_com_epsilon(y: np.ndarray, p: np.ndarray, epsilon: float = EPSILON_LOG_LOSS) -> float:
    """Log loss com proteção numérica documentada apenas no cálculo."""
    p_arr = validar_probabilidades(p)
    p_clip = np.clip(p_arr, epsilon, 1.0 - epsilon)
    y_arr = np.asarray(y, dtype=float)
    return float(-np.mean(y_arr * np.log(p_clip) + (1.0 - y_arr) * np.log(1.0 - p_clip)))


def calcular_metricas(
    y_true: Sequence[int] | np.ndarray,
    probabilidades: Sequence[float] | np.ndarray,
    p_constante_treino: float,
) -> dict:
    """Métricas pré-especificadas de ordenação, probabilidade e calibração."""
    y = np.asarray(y_true, dtype=int)
    p = validar_probabilidades(probabilidades)
    if len(y) != len(p) or len(y) == 0:
        raise ValueError("y_true e probabilidades devem ter o mesmo tamanho positivo")
    if np.any((y != 0) & (y != 1)):
        raise ValueError("y_true deve ser binário")

    n = len(y)
    positivos = int(y.sum())
    prevalencia = float(positivos / n)
    pr_auc = _pr_auc(y, p)
    roc_auc = _roc_auc(y, p)
    brier = float(np.mean((y.astype(float) - p) ** 2))
    p_const = float(np.clip(p_constante_treino, 0.0, 1.0))
    brier_constante = float(np.mean((y.astype(float) - p_const) ** 2))
    brier_skill = (
        float(1.0 - brier / brier_constante) if brier_constante > 0.0 else float("nan")
    )
    prob_media = float(p.mean())
    return {
        "n_linhas": n,
        "positivos": positivos,
        "prevalencia": prevalencia,
        "p_constante_treino": p_const,
        "pr_auc": pr_auc,
        "pr_auc_prevalencia": float(pr_auc / prevalencia)
        if prevalencia > 0.0 and np.isfinite(pr_auc)
        else float("nan"),
        "roc_auc": roc_auc,
        "brier": brier,
        "brier_constante": brier_constante,
        "brier_skill": brier_skill,
        "log_loss": log_loss_com_epsilon(y, p),
        "probabilidade_media": prob_media,
        "prevalencia_observada": prevalencia,
        "diferenca_calibracao": float(prob_media - prevalencia),
        "razao_observado_esperado": float(prevalencia / prob_media)
        if prob_media > 0.0
        else float("nan"),
    }


def metricas_orcamento(
    y_true: Sequence[int] | np.ndarray,
    probabilidades: Sequence[float] | np.ndarray,
    fracoes: Sequence[float] = TOP_FRACOES,
) -> list[dict]:
    """Lift, precisão e recall nos top k% ordenados por probabilidade."""
    y = np.asarray(y_true, dtype=int)
    p = validar_probabilidades(probabilidades)
    if len(y) != len(p) or len(y) == 0:
        raise ValueError("y_true e probabilidades devem ter o mesmo tamanho positivo")

    n = len(y)
    positivos_total = int(y.sum())
    prevalencia = positivos_total / n
    ordem = np.argsort(-p, kind="stable")
    linhas: list[dict] = []
    for fracao in fracoes:
        if fracao <= 0.0 or fracao > 1.0:
            raise ValueError("fração de orçamento deve estar em (0, 1]")
        k = min(n, max(1, math.ceil(fracao * n)))
        selecionados = y[ordem[:k]]
        positivos_top = int(selecionados.sum())
        precisao = positivos_top / k
        recall = positivos_top / positivos_total if positivos_total > 0 else float("nan")
        lift = precisao / prevalencia if prevalencia > 0.0 else float("nan")
        linhas.append(
            {
                "orcamento": float(fracao),
                "n_contatados": k,
                "positivos_no_top": positivos_top,
                "precisao": float(precisao),
                "recall": float(recall),
                "lift": float(lift),
                "limiar": float(p[ordem[k - 1]]),
            }
        )
    return linhas


def tabela_calibracao_decis(
    y_true: Sequence[int] | np.ndarray,
    probabilidades: Sequence[float] | np.ndarray,
    n_faixas: int = N_DECIS_CALIBRACAO,
) -> list[dict]:
    """Faixas por decis de probabilidade prevista (ou menos por empates)."""
    y = np.asarray(y_true, dtype=int)
    p = validar_probabilidades(probabilidades)
    if len(y) != len(p) or len(y) == 0:
        raise ValueError("y_true e probabilidades devem ter o mesmo tamanho positivo")
    if n_faixas <= 0:
        raise ValueError("n_faixas deve ser positivo")

    q = min(n_faixas, len(np.unique(p)))
    if q <= 1:
        grupos = np.zeros(len(p), dtype=int)
    else:
        grupos = pd.qcut(p, q=q, labels=False, duplicates="drop")
        grupos = np.asarray(grupos, dtype=int)

    linhas: list[dict] = []
    for indice in sorted(np.unique(grupos).tolist()):
        mascara = grupos == indice
        y_faixa = y[mascara]
        p_faixa = p[mascara]
        n = int(mascara.sum())
        positivos = int(y_faixa.sum())
        obs = positivos / n
        media = float(p_faixa.mean())
        linhas.append(
            {
                "faixa": int(indice) + 1,
                "n": n,
                "positivos": positivos,
                "prevalencia_observada": float(obs),
                "probabilidade_media_prevista": media,
                "diferenca": float(media - obs),
                "razao_observado_esperado": float(obs / media) if media > 0.0 else float("nan"),
                "probabilidade_minima": float(p_faixa.min()),
                "probabilidade_maxima": float(p_faixa.max()),
            }
        )
    return linhas


def bootstrap_pareado_por_cliente(
    y_true: Sequence[int] | np.ndarray,
    probabilidades_modelo: Sequence[float] | np.ndarray,
    probabilidades_baseline: Sequence[float] | np.ndarray,
    clientes: Sequence[object] | np.ndarray,
    n_reamostragens: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> dict:
    """Bootstrap pareado por cliente para diferenças de PR-AUC e Brier.

    Reamostra clientes com reposição; todas as linhas do mesmo cliente entram
    juntas. Retorna intervalos percentuais de 95% (2,5% e 97,5%).
    """
    y = np.asarray(y_true, dtype=int)
    p_modelo = validar_probabilidades(probabilidades_modelo)
    p_base = validar_probabilidades(probabilidades_baseline)
    clientes_arr = np.asarray(clientes, dtype=str)
    if not (len(y) == len(p_modelo) == len(p_base) == len(clientes_arr)):
        raise ValueError("entradas do bootstrap com tamanhos diferentes")
    if len(y) == 0:
        raise ValueError("bootstrap sem linhas")
    if n_reamostragens < 1:
        raise ValueError("n_reamostragens deve ser positivo")

    clientes_unicos, inverso = np.unique(clientes_arr, return_inverse=True)
    grupos = [np.flatnonzero(inverso == i) for i in range(len(clientes_unicos))]
    um_por_cliente = all(len(g) == 1 for g in grupos)
    if um_por_cliente:
        linha_da_cliente = np.asarray([g[0] for g in grupos], dtype=int)

    rng = np.random.default_rng(seed)
    difs_pr: list[float] = []
    difs_brier: list[float] = []
    for _ in range(n_reamostragens):
        amostra = rng.integers(0, len(clientes_unicos), size=len(clientes_unicos))
        if um_por_cliente:
            indices = linha_da_cliente[amostra]
        else:
            indices = np.concatenate([grupos[i] for i in amostra])
        yb = y[indices]
        pm = p_modelo[indices]
        pb = p_base[indices]
        dif_brier = float(np.mean((yb - pm) ** 2) - np.mean((yb - pb) ** 2))
        difs_brier.append(dif_brier)
        ap_m = _pr_auc(yb, pm)
        ap_b = _pr_auc(yb, pb)
        if np.isfinite(ap_m) and np.isfinite(ap_b):
            difs_pr.append(float(ap_m - ap_b))

    def _resumo(valores: list[float]) -> dict:
        if not valores:
            return {"n_validos": 0, "media": float("nan"), "ic95_inf": float("nan"),
                    "ic95_sup": float("nan")}
        arr = np.asarray(valores, dtype=float)
        return {
            "n_validos": len(arr),
            "media": float(arr.mean()),
            "ic95_inf": float(np.percentile(arr, 2.5)),
            "ic95_sup": float(np.percentile(arr, 97.5)),
        }

    resumo_pr = _resumo(difs_pr)
    resumo_brier = _resumo(difs_brier)
    return {
        "n_reamostragens": int(n_reamostragens),
        "seed": int(seed),
        "n_clientes": len(clientes_unicos),
        "n_linhas": len(y),
        "pr_auc_diferenca": resumo_pr,
        "brier_diferenca": resumo_brier,
    }


def avaliar_regra_adocao(
    pr_auc_modelo_selecao_media: float,
    pr_auc_baseline_selecao_media: float,
    pr_auc_diferenca_final: float,
    pr_auc_diferenca_ic95_inf: float,
    brier_modelo_final: float,
    brier_baseline_final: float,
    razao_obs_esp_final: float,
) -> dict:
    """Aplica a regra de adoção pré-declarada, critério por critério."""
    criterios = {
        "1_supera_baseline_pr_auc_media_selecao": bool(
            pr_auc_modelo_selecao_media > pr_auc_baseline_selecao_media
        ),
        "2_pr_auc_final_positivo_e_ic_inf_maior_zero": bool(
            pr_auc_diferenca_final > 0.0 and pr_auc_diferenca_ic95_inf > 0.0
        ),
        "3_brier_calibrado_nao_pior_que_baseline": bool(
            brier_modelo_final <= brier_baseline_final
        ),
        "4_razao_obs_esp_entre_0_80_e_1_25": bool(
            np.isfinite(razao_obs_esp_final)
            and LIMITES_RAZAO_CALIBRACAO[0] <= razao_obs_esp_final <= LIMITES_RAZAO_CALIBRACAO[1]
        ),
    }
    todos = all(criterios.values())
    return {
        "criterios": criterios,
        "todos_atendidos": bool(todos),
        "decisao": "modelo_adotado" if todos else "baseline_vencedor",
    }


def carregar_snapshots_principais(
    horizonte: int,
    base_dir: str | Path = "data/processed/fase1/principal",
) -> dict[pd.Timestamp, pd.DataFrame]:
    """Carrega snapshots principais da Fase 1 para um horizonte."""
    diretorio = Path(base_dir)
    padrao = f"snapshot_*_h{horizonte}.csv.gz"
    colunas = [
        ID_CLIENTE,
        ALVO,
        "janela_completa",
        *COLUNAS_FEATURES,
    ]
    snapshots: dict[pd.Timestamp, pd.DataFrame] = {}
    for caminho in sorted(diretorio.glob(padrao)):
        data_txt = caminho.name.removeprefix("snapshot_").removesuffix(f"_h{horizonte}.csv.gz")
        corte = pd.Timestamp(data_txt)
        df = pd.read_csv(caminho, usecols=colunas)
        df[COLUNA_CORTE] = corte
        snapshots[corte] = df
    if not snapshots:
        raise FileNotFoundError(f"nenhum snapshot encontrado em {diretorio} para h={horizonte}")
    return snapshots


def montar_particao(
    snapshots: dict[pd.Timestamp, pd.DataFrame],
    cortes: Sequence[pd.Timestamp | str],
    horizonte: int,
    exigir_maduro: bool = True,
) -> pd.DataFrame:
    """Concatena cortes de uma partição e valida maturidade/rótulo binário."""
    partes: list[pd.DataFrame] = []
    for corte_bruto in cortes:
        corte = pd.Timestamp(corte_bruto)
        if corte not in snapshots:
            raise KeyError(f"snapshot ausente para corte {corte.date()} h={horizonte}")
        if exigir_maduro and corte + pd.Timedelta(days=horizonte) > DATA_FIM_OBSERVACAO:
            raise ValueError(f"corte imaturo {corte.date()} para h={horizonte}")
        partes.append(snapshots[corte])
    df = pd.concat(partes, ignore_index=True)
    if exigir_maduro:
        if not df["janela_completa"].fillna(False).astype(bool).all():
            raise ValueError("partição contém janela incompleta")
        if df[ALVO].isna().any():
            raise ValueError("partição madura contém rótulo ausente")
        df[ALVO] = df[ALVO].astype(int)
    return df.reset_index(drop=True)


def montar_folds_dados(
    snapshots: dict[pd.Timestamp, pd.DataFrame],
    horizonte: int,
) -> dict[str, dict[str, pd.DataFrame]]:
    """Monta as partições de todos os folds de um horizonte."""
    validar_folds(horizonte)
    definicao = FOLDS_TEMPORAIS[horizonte]
    folds = list(definicao["selecao"]) + [definicao["final"]]
    resultado: dict[str, dict[str, pd.DataFrame]] = {}
    for fold in folds:
        treino_cortes = cortes_intervalo(*fold["treino"])
        cal_cortes = cortes_intervalo(*fold["calibracao"])
        teste_corte = pd.Timestamp(fold["teste"])
        resultado[fold["fold"]] = {
            "treino": montar_particao(snapshots, treino_cortes, horizonte),
            "calibracao": montar_particao(snapshots, cal_cortes, horizonte),
            "teste": montar_particao(snapshots, [teste_corte], horizonte),
        }
    return resultado


def resumo_particao(df: pd.DataFrame) -> dict:
    """Linhas, clientes únicos, positivos e prevalência de uma partição."""
    y = df[ALVO].astype(int)
    return {
        "linhas": len(df),
        "clientes_unicos": int(df[ID_CLIENTE].nunique()),
        "positivos": int(y.sum()),
        "prevalencia": float(y.mean()) if len(y) else float("nan"),
    }
