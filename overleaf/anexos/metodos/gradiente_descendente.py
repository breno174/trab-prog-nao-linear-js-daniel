"""Gradiente descendente com busca em reta exata ou por retrocesso."""

from collections.abc import Callable
from typing import Literal

from ._descida import Resultado, Vetor, minimizar_por_descida


def gradiente_descendente(
    objetivo: Callable[[Vetor], float],
    gradiente: Callable[[Vetor], Vetor],
    x0: Vetor,
    *,
    busca: Literal["exata", "retrocesso"],
    passo_exato: Callable[[Vetor, Vetor], float] | None = None,
    alfa: float = 0.1,
    beta: float = 0.7,
    passo_inicial: float = 1.0,
    tolerancia: float = 1e-6,
    max_iteracoes: int = 3000,
    registrar_tentativas: bool = False,
) -> Resultado:
    """Minimiza o objetivo na direção oposta ao gradiente."""
    return minimizar_por_descida(
        objetivo,
        gradiente,
        x0,
        calcular_direcao=lambda _x, g: -g,
        busca=busca,
        passo_exato=passo_exato,
        alfa=alfa,
        beta=beta,
        passo_inicial=passo_inicial,
        tolerancia=tolerancia,
        max_iteracoes=max_iteracoes,
        registrar_tentativas=registrar_tentativas,
    )
