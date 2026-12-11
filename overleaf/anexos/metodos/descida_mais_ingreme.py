"""Descida mais íngreme na norma quadrática induzida por P."""

from collections.abc import Callable

import numpy as np

from ._descida import Resultado, Vetor, minimizar_por_descida


def descida_mais_ingreme(
    objetivo: Callable[[Vetor], float],
    gradiente: Callable[[Vetor], Vetor],
    x0: Vetor,
    P: Vetor,
    *,
    alfa: float = 0.1,
    beta: float = 0.7,
    passo_inicial: float = 1.0,
    tolerancia: float = 1e-6,
    max_iteracoes: int = 3000,
    registrar_tentativas: bool = False,
) -> Resultado:
    """Usa a direção dada por P d = -gradiente e busca por retrocesso."""
    P = np.asarray(P, dtype=float)
    dimensao = len(x0)
    if P.shape != (dimensao, dimensao) or not np.isfinite(P).all():
        raise ValueError("P deve ser uma matriz finita com dimensão compatível com x0.")
    if not np.array_equal(P, P.T):
        raise ValueError("P deve ser simétrica.")
    try:
        np.linalg.cholesky(P)
    except np.linalg.LinAlgError as erro:
        raise ValueError("P deve ser definida positiva.") from erro

    def direcao(_x: Vetor, g: Vetor) -> Vetor:
        return np.linalg.solve(P, -g)

    return minimizar_por_descida(
        objetivo,
        gradiente,
        x0,
        calcular_direcao=direcao,
        busca="retrocesso",
        alfa=alfa,
        beta=beta,
        passo_inicial=passo_inicial,
        tolerancia=tolerancia,
        max_iteracoes=max_iteracoes,
        registrar_tentativas=registrar_tentativas,
    )
