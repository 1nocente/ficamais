from dataclasses import dataclass
from typing import Literal

import pandas as pd

MecanismoCusto = Literal["emissao", "resgate"]


@dataclass(frozen=True)
class CenarioIncentivo:
    """Cenário econômico hipotético; delta não é uplift observado."""

    probabilidade_natural: float
    delta: float
    contribuicao_por_recompra: float
    mecanismo: MecanismoCusto = "emissao"
    custo_emitido: float = 0.0
    desconto: float = 0.0
    taxa_resgate_condicional: float = 1.0
    outros_custos_esperados: float = 0.0
    outros_custos_maximos: float = 0.0

    @property
    def probabilidade_com_acao(self) -> float:
        return self.probabilidade_natural + self.delta

    def validar(self) -> None:
        if not 0 <= self.probabilidade_natural <= 1:
            raise ValueError("probabilidade_natural deve estar entre 0 e 1")
        if not 0 <= self.delta <= 1:
            raise ValueError("delta deve estar entre 0 e 1")
        if self.probabilidade_com_acao > 1:
            raise ValueError("probabilidade_natural + delta não pode passar de 1")
        if self.mecanismo not in ("emissao", "resgate"):
            raise ValueError("mecanismo deve ser 'emissao' ou 'resgate'")
        if not 0 <= self.taxa_resgate_condicional <= 1:
            raise ValueError("taxa_resgate_condicional deve estar entre 0 e 1")
        custos = [
            self.custo_emitido,
            self.desconto,
            self.outros_custos_esperados,
            self.outros_custos_maximos,
        ]
        if any(custo < 0 for custo in custos):
            raise ValueError("custos e desconto não podem ser negativos")


@dataclass(frozen=True)
class DecisaoRetencao:
    segmento: str
    acao: str
    ganho_esperado: float
    custo_esperado: float
    exposicao_maxima: float
    teto_incentivo: float


def custo_esperado(cenario: CenarioIncentivo) -> float:
    cenario.validar()
    if cenario.mecanismo == "emissao":
        return cenario.custo_emitido + cenario.outros_custos_esperados
    return (
        cenario.probabilidade_com_acao
        * cenario.taxa_resgate_condicional
        * cenario.desconto
        + cenario.outros_custos_esperados
    )


def exposicao_maxima(cenario: CenarioIncentivo) -> float:
    cenario.validar()
    if cenario.mecanismo == "emissao":
        return cenario.custo_emitido + cenario.outros_custos_maximos
    return cenario.desconto + cenario.outros_custos_maximos


def ganho_esperado(cenario: CenarioIncentivo) -> float:
    cenario.validar()
    return cenario.delta * cenario.contribuicao_por_recompra - custo_esperado(cenario)


def teto_incentivo(cenario: CenarioIncentivo) -> float:
    """Maior custo/desconto que ainda zera o ganho sob a premissa do cenário."""
    cenario.validar()
    margem_para_custo = (
        cenario.delta * cenario.contribuicao_por_recompra
        - cenario.outros_custos_esperados
    )
    if margem_para_custo <= 0:
        return 0.0
    if cenario.mecanismo == "emissao":
        return margem_para_custo
    denominador = cenario.probabilidade_com_acao * cenario.taxa_resgate_condicional
    if denominador <= 0:
        return 0.0
    return margem_para_custo / denominador


def classificar_cliente(
    probabilidade_natural: float,
    delta_assumido: float,
    clv_esperado: float,
    contribuicao_por_recompra: float,
    custo_incentivo: float,
    experiencia_ruim: bool = False,
    mecanismo: MecanismoCusto = "emissao",
    taxa_resgate_condicional: float = 1.0,
    limiar_volta_sozinho: float = 0.75,
) -> DecisaoRetencao:
    """Classifica a decisão usando a economia emissão/resgate do manual.

    probabilidade_natural é a chance estimada de recompra sem ação no horizonte.
    delta_assumido é premissa de simulação, não efeito causal estimado.
    """
    cenario = CenarioIncentivo(
        probabilidade_natural=probabilidade_natural,
        delta=delta_assumido,
        contribuicao_por_recompra=contribuicao_por_recompra,
        mecanismo=mecanismo,
        custo_emitido=custo_incentivo if mecanismo == "emissao" else 0.0,
        desconto=custo_incentivo if mecanismo == "resgate" else 0.0,
        taxa_resgate_condicional=taxa_resgate_condicional,
    )
    ganho = ganho_esperado(cenario)
    custo = custo_esperado(cenario)
    exposicao = exposicao_maxima(cenario)
    teto = teto_incentivo(cenario)

    if experiencia_ruim and probabilidade_natural >= 0.25 and clv_esperado > 0:
        return DecisaoRetencao(
            "experiencia_quebrou", "recuperacao_de_servico", ganho, custo, exposicao, teto
        )
    if probabilidade_natural >= limiar_volta_sozinho and clv_esperado > 0:
        return DecisaoRetencao(
            "volta_sozinha", "recomendacao_sem_incentivo", 0.0, 0.0, 0.0, 0.0
        )
    if probabilidade_natural >= 0.25 and clv_esperado > 0 and ganho > 0:
        return DecisaoRetencao(
            "recuperavel_valiosa", "incentivo_direcionado", ganho, custo, exposicao, teto
        )
    return DecisaoRetencao("provavelmente_foi", "nao_gastar", ganho, custo, exposicao, teto)


def selecionar_por_orcamento(
    candidatos: pd.DataFrame,
    orcamento: float,
    coluna_valor: str = "ganho_esperado",
    coluna_custo_esperado: str = "custo_esperado",
    coluna_exposicao_maxima: str = "exposicao_maxima",
    tipo_orcamento: Literal["esperado", "garantido"] = "esperado",
) -> pd.DataFrame:
    """Seleção gulosa por ganho/custo para simulação de orçamento.

    tipo_orcamento='esperado' limita custo esperado.
    tipo_orcamento='garantido' limita exposição máxima contratada.
    """
    if orcamento < 0:
        raise ValueError("orcamento não pode ser negativo")
    if tipo_orcamento not in ("esperado", "garantido"):
        raise ValueError("tipo_orcamento deve ser 'esperado' ou 'garantido'")

    coluna_restricao = (
        coluna_custo_esperado if tipo_orcamento == "esperado" else coluna_exposicao_maxima
    )
    faltantes = [
        coluna
        for coluna in (coluna_valor, coluna_custo_esperado, coluna_exposicao_maxima)
        if coluna not in candidatos.columns
    ]
    if faltantes:
        raise ValueError(f"candidatos: colunas faltantes: {', '.join(faltantes)}")

    df = candidatos.copy()
    df = df[
        (df[coluna_valor] > 0)
        & (df[coluna_custo_esperado] >= 0)
        & (df[coluna_exposicao_maxima] >= 0)
    ].copy()
    if df.empty:
        df["restricao_acumulada"] = pd.Series(dtype=float)
        df["custo_esperado_acumulado"] = pd.Series(dtype=float)
        df["exposicao_maxima_acumulada"] = pd.Series(dtype=float)
        return df

    df["_razao"] = df[coluna_valor] / df[coluna_restricao].replace(0, pd.NA)
    df["_razao"] = df["_razao"].fillna(float("inf"))
    df = df.sort_values(["_razao", coluna_valor], ascending=False)

    selecionados = []
    gasto = 0.0
    for indice, linha in df.iterrows():
        restricao = float(linha[coluna_restricao])
        if gasto + restricao <= orcamento:
            gasto += restricao
            selecionados.append(indice)

    resultado = df.loc[selecionados].drop(columns=["_razao"]).copy()
    resultado["restricao_acumulada"] = resultado[coluna_restricao].cumsum()
    resultado["custo_esperado_acumulado"] = resultado[coluna_custo_esperado].cumsum()
    resultado["exposicao_maxima_acumulada"] = resultado[coluna_exposicao_maxima].cumsum()
    return resultado.reset_index(drop=True)
