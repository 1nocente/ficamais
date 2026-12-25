from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class ConfigProjeto:
    """Decisões centrais do desenho metodológico."""

    janela_inicio: date = date(2017, 1, 1)
    janela_fim: date = date(2018, 8, 31)
    horizontes_dias: tuple[int, ...] = (90, 180)
    status_compra_valida: str = "delivered"
    identificador_cliente: str = "customer_unique_id"


CONFIG = ConfigProjeto()
