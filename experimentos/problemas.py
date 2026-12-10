"""Funções e configurações dos exemplos de Boyd e Vandenberghe."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from metodos._descida import Vetor


@dataclass
class Experimento:
    arquivo: str
    titulo: str
    objetivo: Callable[[Vetor], float]
    gradiente: Callable[[Vetor], Vetor]
    hessiana: Callable[[Vetor], Vetor]
    x0: Vetor
    otimo: Vetor
    passo_exato: Callable[[Vetor, Vetor], float] | None = None


def quadratica(gama: float, arquivo: str) -> Experimento:
    H = np.diag([1.0, gama])

    def objetivo(x):
        return 0.5 * np.sum(x * (H @ x), axis=0)

    def gradiente(x):
        return H @ x

    def hessiana(_x):
        return H

    def passo_exato(g, d):
        return -(g @ d) / (d @ H @ d)

    return Experimento(
        arquivo, f"Quadrática · gama = {gama:g}", objetivo, gradiente, hessiana,
        np.array([10.0, 1.0]), np.zeros(2), passo_exato,
    )


def exponencial(x0: tuple[float, float], arquivo: str, *, escala_x2: float = 3.0) -> Experimento:
    coeficientes = np.array([[1.0, escala_x2], [1.0, -escala_x2], [-1.0, 0.0]])

    def termos(x):
        return np.exp(coeficientes @ x - 0.1)

    def objetivo(x):
        return np.sum(termos(x), axis=0)

    def gradiente(x):
        return coeficientes.T @ termos(x)

    def hessiana(x):
        return coeficientes.T @ (termos(x)[:, None] * coeficientes)

    return Experimento(
        arquivo, f"Exponencial · início em ({x0[0]:g}, {x0[1]:g})",
        objetivo, gradiente, hessiana, np.array(x0), np.array([-0.5 * np.log(2), 0.0]),
    )


def exemplos_quadraticos() -> tuple[Experimento, ...]:
    return (
        quadratica(10, "quadratica-gama10"),
        quadratica(50, "quadratica-gama50"),
    )


def exemplos_exponenciais() -> tuple[Experimento, ...]:
    return (
        exponencial((-1, 1), "exponencial-livro"),
        exponencial((1, 1), "exponencial-inicio-alternativo"),
    )
