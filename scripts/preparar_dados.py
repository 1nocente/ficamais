import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ficamais.dados import arquivos_faltantes, resumo_arquivos


def main() -> int:
    pasta = Path(__file__).resolve().parents[1] / "data" / "raw"
    faltantes = arquivos_faltantes(pasta)
    if faltantes:
        print("Arquivos faltantes em data/raw/:")
        for nome in faltantes:
            print(f"- {nome}")
        print("\nBaixe a base Olist no Kaggle e coloque os CSVs em data/raw/.")
        print("Não versione os CSVs brutos: a licença é CC BY-NC-SA 4.0.")
        return 1

    print(resumo_arquivos(pasta).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
