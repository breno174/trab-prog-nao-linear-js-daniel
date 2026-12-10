"""Método de Newton com retrocesso para minimização sem restrições."""

from collections.abc import Callable

import numpy as np

from ._descida import Resultado, Vetor, minimizar_por_descida


def newton(
    objetivo: Callable[[Vetor], float],
    gradiente: Callable[[Vetor], Vetor],
    hessiana: Callable[[Vetor], Vetor],
    x0: Vetor,
    *,
    alfa: float = 0.1,
    beta: float = 0.7,
    passo_inicial: float = 1.0,
    tolerancia: float = 5e-9,
    max_iteracoes: int = 3000,
    registrar_tentativas: bool = False,
) -> Resultado:
    """Resolve H(x)d = -g e usa -gᵀd/2 como medida de parada."""

    def direcao(x: Vetor, g: Vetor) -> Vetor:
        H = np.asarray(hessiana(x), dtype=float)
        if H.shape != (x.size, x.size) or not np.isfinite(H).all():
            raise ValueError("A Hessiana deve ser uma matriz finita e compatível com x.")
        escala = np.max(np.abs(H))
        if np.max(np.abs(H - H.T)) > 1e-12 * escala:
            raise ValueError("A Hessiana deve ser simétrica.")
        H = 0.5 * H + 0.5 * H.T
        try:
            np.linalg.cholesky(H)
        except np.linalg.LinAlgError as erro:
            raise ValueError("O método requer Hessiana definida positiva.") from erro
        return np.linalg.solve(H, -g)

    return minimizar_por_descida(
        objetivo,
        gradiente,
        x0,
        calcular_direcao=direcao,
        busca="retrocesso",
        medir_parada_na_direcao=lambda g, d: 0.5 * float(d @ -g),
        alfa=alfa,
        beta=beta,
        passo_inicial=passo_inicial,
        tolerancia=tolerancia,
        max_iteracoes=max_iteracoes,
        registrar_tentativas=registrar_tentativas,
    )
