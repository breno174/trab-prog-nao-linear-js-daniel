"""Compara normas quadráticas nos problemas da Parte 1."""

from pathlib import Path

import numpy as np

from metodos._descida import Vetor
from metodos.descida_mais_ingreme import descida_mais_ingreme

from .graficos import salvar_graficos, salvar_graficos_com_tentativas
from .problemas import Experimento, exemplos_exponenciais, exemplos_quadraticos


def comparar_matrizes(
    experimento: Experimento,
    matrizes: tuple[tuple[str, Vetor], ...],
    destino: Path,
    *,
    legenda_externa: bool = False,
) -> None:
    H_inicial = experimento.hessiana(experimento.x0)
    H_otimo = experimento.hessiana(experimento.otimo)
    f_otimo = experimento.objetivo(experimento.otimo)
    print(f"{experimento.titulo} | cond(H) início/ótimo: "
          f"{np.linalg.cond(H_inicial):.3f} / {np.linalg.cond(H_otimo):.3f}")

    resultados = []
    for nome, P in matrizes:
        resultado = descida_mais_ingreme(
            experimento.objetivo, experimento.gradiente, experimento.x0, P,
            registrar_tentativas=True,
        )
        if not resultado.convergiu:
            raise RuntimeError(f"{experimento.titulo}: {nome} atingiu o limite de iterações.")
        resultados.append((nome, resultado))
        autovalores, autovetores = np.linalg.eigh(P)
        raiz_inversa = (autovetores / np.sqrt(autovalores)) @ autovetores.T
        cond_inicial = np.linalg.cond(raiz_inversa @ H_inicial @ raiz_inversa)
        cond_otimo = np.linalg.cond(raiz_inversa @ H_otimo @ raiz_inversa)
        erro = resultado.valores[-1] - f_otimo
        print(
            f"  {nome:<12} {resultado.iteracoes:3d} iterações | erro {erro:.3e}"
            f" | cond(P) {np.linalg.cond(P):.3f}"
            f" | cond(H transformada) início/ótimo: {cond_inicial:.3f} / {cond_otimo:.3f}"
        )

    salvar_graficos(experimento, resultados, destino, legenda_externa=legenda_externa)
    salvar_graficos_com_tentativas(
        experimento, resultados, destino, tuple(f"Rejeição · {nome}" for nome, _ in matrizes),
    )


def main() -> None:
    destino = Path(__file__).resolve().parents[1] / "resultados" / "descida-mais-ingreme"
    destino.mkdir(parents=True, exist_ok=True)
    for experimento in exemplos_quadraticos():
        matrizes = (
            ("Identidade (P = I)", np.eye(2)),
            ("Hessiana (P = H)", experimento.hessiana(experimento.x0)),
            ("P diagonal (4 em x1, 1 em x2)", np.diag([4.0, 1.0])),
        )
        comparar_matrizes(experimento, matrizes, destino, legenda_externa=True)

    for experimento in exemplos_exponenciais():
        matrizes = (
            ("P1 (2, 8)", np.diag([2.0, 8.0])),
            ("P2 (8, 2)", np.diag([8.0, 2.0])),
            ("H no ótimo", experimento.hessiana(experimento.otimo)),
        )
        comparar_matrizes(experimento, matrizes, destino)


if __name__ == "__main__":
    main()
