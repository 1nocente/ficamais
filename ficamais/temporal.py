import pandas as pd


def disponivel_no_corte(data_disponibilidade: object, data_corte: object) -> bool:
    """Uma feature só entra no snapshot se já existia antes do corte."""
    if pd.isna(data_disponibilidade):
        return False
    return pd.Timestamp(data_disponibilidade) < pd.Timestamp(data_corte)


def historico_antes_do_corte(
    eventos: pd.DataFrame,
    data_corte: object,
    coluna_data: str = "data_evento",
) -> pd.DataFrame:
    if coluna_data not in eventos.columns:
        raise ValueError(f"eventos: coluna faltante: {coluna_data}")
    corte = pd.Timestamp(data_corte)
    datas = pd.to_datetime(eventos[coluna_data], errors="raise")
    return eventos.loc[datas < corte].copy()


def eventos_na_janela_alvo(
    eventos: pd.DataFrame,
    data_corte: object,
    horizonte_dias: int,
    coluna_data: str = "data_evento",
) -> pd.DataFrame:
    """Janela semiaberta [corte, corte + horizonte)."""
    if horizonte_dias <= 0:
        raise ValueError("horizonte_dias deve ser positivo")
    if coluna_data not in eventos.columns:
        raise ValueError(f"eventos: coluna faltante: {coluna_data}")
    corte = pd.Timestamp(data_corte)
    fim = corte + pd.Timedelta(days=horizonte_dias)
    datas = pd.to_datetime(eventos[coluna_data], errors="raise")
    return eventos.loc[(datas >= corte) & (datas < fim)].copy()


def acompanhamento_completo(
    data_corte: object,
    horizonte_dias: int,
    fim_observacao: object,
) -> bool:
    if horizonte_dias <= 0:
        raise ValueError("horizonte_dias deve ser positivo")
    return pd.Timestamp(fim_observacao) >= pd.Timestamp(data_corte) + pd.Timedelta(
        days=horizonte_dias
    )


def validar_sem_sobreposicao(
    data_corte_treino: object,
    horizonte_dias: int,
    data_inicio_validacao: object,
) -> None:
    """O alvo do treino precisa estar conhecido antes da validação começar."""
    fim_alvo_treino = pd.Timestamp(data_corte_treino) + pd.Timedelta(days=horizonte_dias)
    if fim_alvo_treino > pd.Timestamp(data_inicio_validacao):
        raise ValueError(
            "horizonte do treino invade a validação: "
            f"alvo termina em {fim_alvo_treino.date()} e validação começa em "
            f"{pd.Timestamp(data_inicio_validacao).date()}"
        )
