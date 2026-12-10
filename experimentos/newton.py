"""Aplica Newton com retrocesso aos exemplos sem restrições da Parte 1."""

from pathlib import Path

import numpy as np

from metodos.newton import newton

from .graficos import salvar_graficos, salvar_graficos_com_tentativas
from .problemas import exemplos_exponenciais, exemplos_quadraticos


def main() -> None:
    destino = Path(__file__).resolve().parents[1] / "resultados" / "newton"
    destino.mkdir(parents=True, exist_ok=True)
    for experimento in exemplos_quadraticos() + exemplos_exponenciais():
        resultado = newton(
            experimento.objetivo, experimento.gradiente, experimento.hessiana, experimento.x0,
            registrar_tentativas=True,
        )
        if not resultado.convergiu:
            raise RuntimeError(f"{experimento.titulo}: Newton atingiu o limite de iterações.")

        erro = resultado.valores[-1] - experimento.objetivo(experimento.otimo)
        cond_inicio = np.linalg.cond(experimento.hessiana(experimento.x0))
        cond_final = np.linalg.cond(experimento.hessiana(resultado.pontos[-1]))
        rejeicoes = sum(map(len, resultado.tentativas))
        print(
            f"{experimento.titulo} | {resultado.iteracoes} iterações | {rejeicoes} rejeições"
            f" | erro {erro:.3e} | decremento²/2 {resultado.medida_parada:.3e}"
            f" | cond(H) início/final: {cond_inicio:.3f} / {cond_final:.3f}"
        )

        resultados = [("Newton com retrocesso", resultado)]
        salvar_graficos(experimento, resultados, destino)
        salvar_graficos_com_tentativas(experimento, resultados, destino, ("Passo rejeitado",))


if __name__ == "__main__":
    main()
