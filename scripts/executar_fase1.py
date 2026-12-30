"""Script reproduzível da Fase 1 — preparação, coortes, censura, baselines e Kaplan-Meier.

Executa:
    python scripts/executar_fase1.py

Gera artefatos agregados (sem dados brutos nem IDs individuais versionáveis):
- artifacts/fase1_resumo.json
- artifacts/fase1_coortes.csv (agregado por corte/horizonte)
- artifacts/fase1_kaplan_meier.csv (curva KM por tempo de evento)
- artifacts/fase1_km_pontos.csv (pontos 30/90/180/365 dias)
- artifacts/fase1_reconciliacao.json (reconciliação da fato)
- artifacts/fase1_rfm_baseline.csv (agregado por segmento RFM)
- artifacts/fase1_sensibilidade_delivered_coortes.csv
- artifacts/fase1_sensibilidade_delivered_km_curva.csv
- artifacts/fase1_sensibilidade_delivered_km_pontos.csv
- artifacts/fase1_sensibilidade_delivered_rfm_baseline.csv

Grava também bases individuais locais em data/processed/fase1/ (ignorado pelo
Git) para reuso na Fase 2, sem versioná-las.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ficamais.baselines import (
    baseline_rfm_simples,
    baselines_por_segmento,
    classificar_segmento_rfm,
    taxa_recompra,
)
from ficamais.kaplan_meier import (
    kaplan_meier_puro,
    montar_tempos_eventos_km,
    preparar_dados_km,
)
from ficamais.preparacao import construir_fato_pedidos
from ficamais.snapshots import (
    DATA_FIM_OBSERVACAO,
    construir_todos_snapshots,
    cortes_mensais,
)

ARTIFACTS_DIR = Path("artifacts")
REPORTS_DIR = Path("reports")
PROCESSED_DIR = Path("data/processed/fase1")

COLUNAS_PROIBIDAS = {
    "order_id",
    "customer_id",
    "customer_unique_id",
    "review_id",
    "review_comment_message",
    "review_comment_title",
    "customer_zip_code_prefix",
}
PADRAO_ID_32_HEX = re.compile(r"\b[0-9a-f]{32}\b")


def _estatisticas_diff(sub: pd.DataFrame) -> dict:
    """Estatísticas da diferença pagamento - (mercadoria + frete)."""
    d = sub["diff_pagamento_menos_mercadoria_frete"].astype(float)
    if len(d) == 0:
        return {
            "n": 0,
            "zero_exato": 0,
            "negativa": 0,
            "positiva": 0,
            "pequena_abs_ate_1": 0,
            "grande_abs_acima_1": 0,
            "min": None,
            "p25": None,
            "mediana": None,
            "media": None,
            "p75": None,
            "p99": None,
            "max": None,
            "max_abs": None,
        }
    return {
        "n": len(d),
        "zero_exato": int((d == 0).sum()),
        "negativa": int((d < 0).sum()),
        "positiva": int((d > 0).sum()),
        "pequena_abs_ate_1": int(((d.abs() > 0) & (d.abs() <= 1.0)).sum()),
        "grande_abs_acima_1": int((d.abs() > 1.0).sum()),
        "min": round(float(d.min()), 2),
        "p25": round(float(d.quantile(0.25)), 2),
        "mediana": round(float(d.median()), 2),
        "media": round(float(d.mean()), 2),
        "p75": round(float(d.quantile(0.75)), 2),
        "p99": round(float(d.quantile(0.99)), 2),
        "max": round(float(d.max()), 2),
        "max_abs": round(float(d.abs().max()), 2),
    }


def reconciliar_fato(fatop: pd.DataFrame) -> dict:
    """Reconciliação da tabela fato: contagens, unicidade, ausências, valores."""
    n_pedidos = len(fatop)
    order_id_unico = bool(fatop["order_id"].is_unique)
    n_dup = int(fatop["order_id"].duplicated().sum())

    ausencias_chave = {}
    for c in ("order_id", "customer_id", "customer_unique_id", "order_status"):
        ausencias_chave[c] = int(fatop[c].isna().sum())

    soma_mercadorias = float(fatop["valor_mercadorias"].sum())
    soma_frete = float(fatop["valor_frete"].sum())
    soma_pagamento = float(fatop["valor_pago"].sum())

    diff = fatop["diff_pagamento_menos_mercadoria_frete"].astype(float)

    # Ausências de itens/pagamento/review e recorte por status
    ausencias = {}
    for flag in ("sem_itens", "sem_pagamento", "sem_review"):
        mascara = fatop[flag].fillna(False).astype(bool)
        por_status = (
            fatop.loc[mascara, "order_status"].value_counts().sort_index().to_dict()
            if mascara.any()
            else {}
        )
        ausencias[flag] = {
            "total": int(mascara.sum()),
            "por_status": {str(k): int(v) for k, v in por_status.items()},
        }

    # Diferença global e por recortes
    stats_global = _estatisticas_diff(fatop)
    por_status = {}
    for status, sub in fatop.groupby("order_status"):
        por_status[str(status)] = _estatisticas_diff(sub)

    def rotulo_tipo_pagamento(valor) -> str:
        if not isinstance(valor, list) or len(valor) == 0:
            return "sem_pagamento"
        if len(valor) == 1:
            return str(valor[0])
        return "multiplos"

    fatop_tipo = fatop.assign(
        tipo_pagamento_rotulo=fatop["tipos_pagamento_lista"].apply(rotulo_tipo_pagamento)
    )
    por_tipo_pagamento = {}
    for tipo, sub in fatop_tipo.groupby("tipo_pagamento_rotulo"):
        por_tipo_pagamento[str(tipo)] = _estatisticas_diff(sub)

    tipos = fatop["tipos_pagamento_lista"].dropna()
    tipos_explodidos = []
    for t in tipos:
        if isinstance(t, list):
            tipos_explodidos.extend(t)
    contagem_tipos = (
        {str(k): int(v) for k, v in pd.Series(tipos_explodidos).value_counts().items()}
        if tipos_explodidos
        else {}
    )

    sem_ausencia_itens_pag = fatop[~fatop["sem_itens"] & ~fatop["sem_pagamento"]]

    return {
        "n_pedidos": n_pedidos,
        "order_id_unico": order_id_unico,
        "order_id_duplicados": n_dup,
        "ausencias_chave": ausencias_chave,
        "ausencias_itens_pagamento_review": ausencias,
        "soma_valor_mercadorias": round(soma_mercadorias, 2),
        "soma_valor_frete": round(soma_frete, 2),
        "soma_valor_pago": round(soma_pagamento, 2),
        "diff_pagamento_menos_mercadoria_frete": {
            "definicao": "valor_pago - (valor_mercadorias + valor_frete), por pedido",
            "explicacao_zero": (
                "zero exato = valor_pago igual à soma de price + freight_value "
                "no ponto flutuante; é igualdade aritmética, não receita/lucro"
            ),
            **stats_global,
            "faixas_abs": {
                "zero": int((diff == 0).sum()),
                "pequena_abs_ate_1": int(((diff.abs() > 0) & (diff.abs() <= 1.0)).sum()),
                "grande_abs_acima_1": int((diff.abs() > 1.0).sum()),
            },
            "por_status": por_status,
            "por_tipo_pagamento": por_tipo_pagamento,
            "excluindo_sem_itens_e_sem_pagamento": _estatisticas_diff(sem_ausencia_itens_pag),
        },
        "contagem_tipos_pagamento": contagem_tipos,
    }


def _concatenar_snapshots(
    snapshots_por_corte: dict[tuple[pd.Timestamp, int], pd.DataFrame],
    horizonte_dias: int,
) -> pd.DataFrame:
    todos = []
    for (corte, h), df in snapshots_por_corte.items():
        if h == horizonte_dias and not df.empty:
            df_copia = df.copy()
            df_copia["data_corte"] = corte
            todos.append(df_copia)
    if not todos:
        return pd.DataFrame()
    return pd.concat(todos, ignore_index=True)


def gerar_artefatos_coortes(
    snapshots_por_corte: dict[tuple[pd.Timestamp, int], pd.DataFrame],
) -> pd.DataFrame:
    """Gera DataFrame agregado por corte/horizonte para o CSV de coortes."""
    linhas = []
    for (corte, h), df in snapshots_por_corte.items():
        if df.empty:
            continue
        t = taxa_recompra(df)
        linha = {
            "data_corte": corte.date().isoformat(),
            "horizonte_dias": h,
            "janela_completa": bool((corte + pd.Timedelta(days=h)) <= DATA_FIM_OBSERVACAO),
        }
        linha.update(t)
        linhas.append(linha)
    return pd.DataFrame(linhas)


def gerar_artefatos_km_curva(km: dict) -> pd.DataFrame:
    """Curva KM agregada por tempo de evento."""
    linhas = []
    for ponto in km.get("curva", []):
        linhas.append(
            {
                "tempo_dias": ponto["tempo"],
                "n_risco_antes": ponto["n_risco_antes"],
                "eventos": ponto["eventos"],
                "censurados": ponto["censurados"],
                "eventos_acumulados": ponto.get("eventos_acumulados"),
                "censurados_acumulados": ponto.get("censurados_acumulados"),
                "sobrevivencia": ponto["sobrevivencia"],
                "probabilidade_evento": 1 - ponto["sobrevivencia"],
                "variancia": ponto["variancia"],
            }
        )
    return pd.DataFrame(linhas)


def gerar_artefatos_km_pontos(km: dict) -> pd.DataFrame:
    """Pontos de avaliação 30/90/180/365 dias do KM."""
    linhas = []
    pontos = km.get("pontos_avaliacao", {})
    for tempo in sorted(pontos.keys()):
        p = pontos[tempo]
        linha = {"tempo_dias": tempo, "eventos_em_t0": km.get("eventos_em_t0")}
        linha.update(p)
        linhas.append(linha)
    return pd.DataFrame(linhas)


def gerar_artefatos_rfm(
    snapshots_por_corte: dict[tuple[pd.Timestamp, int], pd.DataFrame],
    horizontes: list[int],
) -> pd.DataFrame:
    """Gera DataFrame agregado por segmento RFM para os horizontes pedidos."""
    linhas = []
    for h in horizontes:
        base = _concatenar_snapshots(snapshots_por_corte, h)
        if base.empty:
            continue
        resultado = baseline_rfm_simples(base)
        for seg, t in resultado.items():
            linha = {"horizonte_dias": h, "segmento_rfm": seg}
            linha.update(t)
            linhas.append(linha)
    return pd.DataFrame(linhas)


def explicar_rfm_frio(
    snapshots_por_corte: dict[tuple[pd.Timestamp, int], pd.DataFrame],
    horizonte_dias: int = 180,
) -> dict:
    """Decomposição descritiva do segmento frio (sem mudar regras pré-declaradas)."""
    base = _concatenar_snapshots(snapshots_por_corte, horizonte_dias)
    if base.empty:
        return {}
    base = base.copy()
    base["segmento_rfm"] = classificar_segmento_rfm(base)
    base["faixa_frequencia"] = base["pedidos_historico"].apply(
        lambda n: "1" if n == 1 else ("2" if n == 2 else "3+")
    )
    frio = base[base["segmento_rfm"] == "frio"]
    decomposicao = {}
    for freq in ["1", "2", "3+"]:
        sub = frio[frio["faixa_frequencia"] == freq]
        t = taxa_recompra(sub)
        t["pct_do_frio"] = round(len(sub) / len(frio) * 100, 2) if len(frio) > 0 else 0.0
        decomposicao[freq] = t

    # Comparar composição de frequência nos segmentos
    composicao = {}
    for seg in ["alto_valor", "medio", "baixo", "frio"]:
        sub = base[base["segmento_rfm"] == seg]
        composicao[seg] = {
            "n": len(sub),
            "share_freq_1": (
                round((sub["pedidos_historico"] == 1).mean() * 100, 2) if len(sub) else None
            ),
            "share_freq_2_mais": (
                round((sub["pedidos_historico"] >= 2).mean() * 100, 2) if len(sub) else None
            ),
            "mediana_pedidos_historico": (
                float(sub["pedidos_historico"].median()) if len(sub) else None
            ),
            "mediana_recencia_dias": (
                float(sub["recencia_dias"].median()) if len(sub) else None
            ),
        }

    return {
        "horizonte_dias": horizonte_dias,
        "suporte_frio": len(frio),
        "frio_por_frequencia": decomposicao,
        "composicao_segmentos": composicao,
    }


def validar_dataframe_agregado(nome: str, df: pd.DataFrame) -> None:
    """Garante que artefatos agregados não tenham colunas de ID individual."""
    proibidas = [
        c
        for c in df.columns
        if c in COLUNAS_PROIBIDAS or c.endswith("_id")
    ]
    if proibidas:
        raise ValueError(f"artefato {nome} contém colunas individuais: {proibidas}")


def validar_artefato_texto(caminho: Path) -> None:
    """Garante que artefato agregado não contenha token de ID de 32 hex."""
    texto = caminho.read_text(encoding="utf-8")
    if PADRAO_ID_32_HEX.search(texto):
        raise ValueError(f"artefato {caminho} contém possível ID individual (32 hex)")


def salvar_csv_agregado(nome: str, df: pd.DataFrame) -> None:
    validar_dataframe_agregado(nome, df)
    caminho = ARTIFACTS_DIR / nome
    df.to_csv(caminho, index=False, encoding="utf-8")
    validar_artefato_texto(caminho)


def salvar_json_agregado(nome: str, dados: dict) -> None:
    caminho = ARTIFACTS_DIR / nome
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=2, default=str)
    validar_artefato_texto(caminho)


def salvar_snapshots_locais(
    snapshots_por_corte: dict[tuple[pd.Timestamp, int], pd.DataFrame],
    modo: str,
) -> list[str]:
    """Grava snapshots individuais em data/processed/fase1/<modo>/ (ignorado)."""
    destino = PROCESSED_DIR / modo
    destino.mkdir(parents=True, exist_ok=True)
    arquivos = []
    for (corte, h), df in sorted(snapshots_por_corte.items(), key=lambda x: (x[0][0], x[0][1])):
        if df.empty:
            continue
        caminho = destino / f"snapshot_{corte.date().isoformat()}_h{h}.csv.gz"
        df.to_csv(caminho, index=False, encoding="utf-8", compression="gzip")
        arquivos.append(str(caminho))
    return arquivos


def _resumo_km(km: dict) -> dict:
    return {
        "clientes": km["clientes"],
        "eventos": km["eventos"],
        "censurados": km["censurados"],
        "eventos_em_t0": km["eventos_em_t0"],
        "censurados_em_t0": km["censurados_em_t0"],
        "pontos_avaliacao": km["pontos_avaliacao"],
    }


def main() -> int:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    horizontes = [90, 180]
    arquivos_locais: list[str] = []

    # 1. Construir tabela fato
    fatop = construir_fato_pedidos()
    print(
        f"Fato construída: {len(fatop)} pedidos, "
        f"order_id único: {fatop['order_id'].is_unique}"
    )
    caminho_fato = PROCESSED_DIR / "fato_pedidos.pkl.gz"
    fatop.to_pickle(caminho_fato, compression="infer")
    arquivos_locais.append(str(caminho_fato))

    # 2. Reconciliação da fato
    recon = reconciliar_fato(fatop)
    salvar_json_agregado("fase1_reconciliacao.json", recon)
    print(f"Reconciliação: {recon['n_pedidos']} pedidos, únicos: {recon['order_id_unico']}")

    # 3. Snapshots principais (alvo principal)
    snapshots = construir_todos_snapshots(fatop, horizontes=horizontes, elegibilidade="principal")
    n_snapshots = sum(1 for df in snapshots.values() if not df.empty)
    print(f"Snapshots principais construídos: {n_snapshots} (cortes × horizontes)")

    df_coortes = gerar_artefatos_coortes(snapshots)
    salvar_csv_agregado("fase1_coortes.csv", df_coortes)
    print(f"Coortes principais: {len(df_coortes)} linhas agregadas")

    baselines = {h: baselines_por_segmento(snapshots, h) for h in horizontes}

    df_rfm = gerar_artefatos_rfm(snapshots, horizontes)
    salvar_csv_agregado("fase1_rfm_baseline.csv", df_rfm)
    explicacao_frio = explicar_rfm_frio(snapshots, 180)
    print(f"RFM principal: {len(df_rfm)} linhas (2 horizontes)")

    arquivos_locais.extend(salvar_snapshots_locais(snapshots, "principal"))
    del snapshots

    # 4. Sensibilidade delivered (separada; não mistura com principal)
    snapshots_del = construir_todos_snapshots(
        fatop, horizontes=horizontes, elegibilidade="delivered"
    )
    n_snapshots_del = sum(1 for df in snapshots_del.values() if not df.empty)
    print(f"Snapshots delivered construídos: {n_snapshots_del} (cortes × horizontes)")

    df_coortes_del = gerar_artefatos_coortes(snapshots_del)
    salvar_csv_agregado(
        "fase1_sensibilidade_delivered_coortes.csv", df_coortes_del
    )

    baselines_del = {h: baselines_por_segmento(snapshots_del, h) for h in horizontes}

    df_rfm_del = gerar_artefatos_rfm(snapshots_del, horizontes)
    salvar_csv_agregado(
        "fase1_sensibilidade_delivered_rfm_baseline.csv", df_rfm_del
    )

    arquivos_locais.extend(salvar_snapshots_locais(snapshots_del, "delivered"))
    del snapshots_del

    # 5. Kaplan-Meier principal (tempos de censura corretos, sem NaN)
    df_km = preparar_dados_km(fatop, modo="principal")
    tempos, eventos = montar_tempos_eventos_km(df_km)
    km = kaplan_meier_puro(
        tempos=tempos,
        eventos=eventos,
        tempos_avaliacao=[30, 90, 180, 365],
    )
    df_km.to_csv(
        PROCESSED_DIR / "km_clientes_principal.csv.gz",
        index=False,
        compression="gzip",
    )
    arquivos_locais.append(str(PROCESSED_DIR / "km_clientes_principal.csv.gz"))
    salvar_csv_agregado("fase1_kaplan_meier.csv", gerar_artefatos_km_curva(km))
    salvar_csv_agregado("fase1_km_pontos.csv", gerar_artefatos_km_pontos(km))
    print(
        f"Kaplan-Meier principal: {km['clientes']} clientes, {km['eventos']} eventos "
        f"({km['eventos_em_t0']} em t=0), {km['censurados']} censurados"
    )

    # 6. Kaplan-Meier sensibilidade delivered
    df_km_del = preparar_dados_km(fatop, modo="delivered")
    tempos_del, eventos_del = montar_tempos_eventos_km(df_km_del)
    km_del = kaplan_meier_puro(
        tempos=tempos_del,
        eventos=eventos_del,
        tempos_avaliacao=[30, 90, 180, 365],
    )
    df_km_del.to_csv(
        PROCESSED_DIR / "km_clientes_delivered.csv.gz",
        index=False,
        compression="gzip",
    )
    arquivos_locais.append(str(PROCESSED_DIR / "km_clientes_delivered.csv.gz"))
    salvar_csv_agregado(
        "fase1_sensibilidade_delivered_km_curva.csv",
        gerar_artefatos_km_curva(km_del),
    )
    salvar_csv_agregado(
        "fase1_sensibilidade_delivered_km_pontos.csv",
        gerar_artefatos_km_pontos(km_del),
    )
    print(
        f"Kaplan-Meier delivered: {km_del['clientes']} clientes, "
        f"{km_del['eventos']} eventos ({km_del['eventos_em_t0']} em t=0), "
        f"{km_del['censurados']} censurados"
    )

    # 7. Resumo consolidado
    resumo = {
        "gerado_em": str(pd.Timestamp.now()),
        "fase": "1",
        "fato": recon,
        "janelas": {
            "janela_principal_inicio": "2017-01-01",
            "janela_principal_fim": "2018-08-31",
            "fim_observacao": str(DATA_FIM_OBSERVACAO.date()),
            "horizontes_dias": horizontes,
            "cortes": [c.date().isoformat() for c in cortes_mensais()],
        },
        "definicoes": {
            "elegivel_principal": "status diferente de canceled e unavailable",
            "elegivel_delivered": (
                "somente status delivered com order_delivered_customer_date "
                "não nula; história exige entrega < corte; alvo exige compra em "
                "[corte, corte+horizonte) e entrega confirmada < min(corte+horizonte, "
                "2018-09-01) (janela de confirmação explícita)"
            ),
            "unidade_observacao_baselines": (
                "cliente × corte (a mesma pessoa pode aparecer em vários cortes)"
            ),
            "rfm_regras_predeclaradas": (
                "alto_valor: recencia<=30 e pedidos_historico>=2; "
                "frio: recencia>365; medio: recencia<=90 ou pedidos_historico>=2; "
                "baixo: restante (recencia>90 e pedidos_historico==1); "
                "ordem de avaliação: alto_valor, frio, medio, baixo"
            ),
        },
        "baselines_por_horizonte": {str(h): baselines[h] for h in horizontes},
        "rfm_180_explicacao_frio": explicacao_frio,
        "kaplan_meier": _resumo_km(km),
        "sensibilidade_delivered": {
            "baselines_por_horizonte": {str(h): baselines_del[h] for h in horizontes},
            "kaplan_meier": _resumo_km(km_del),
        },
        "snapshots_construidos": n_snapshots,
        "snapshots_delivered_construidos": n_snapshots_del,
        "arquivos_processados_locais": arquivos_locais,
    }
    salvar_json_agregado("fase1_resumo.json", resumo)
    print("Resumo salvo em artifacts/fase1_resumo.json")
    print(f"Arquivos individuais locais (ignorados): {len(arquivos_locais)}")
    print("\nFase 1 concluída com sucesso.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
