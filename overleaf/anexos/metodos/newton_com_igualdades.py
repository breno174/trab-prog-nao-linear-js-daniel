"""Newton com início factível para problemas convexos sujeitos a Ax = b."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ._descida import Resultado, Vetor, minimizar_por_descida


@dataclass
class ResultadoFactivel:
    iterados: Resultado
    multiplicadores: Vetor
    medidas_de_parada: Vetor


def newton_com_igualdades(
    objetivo: Callable[[Vetor], float],
    gradiente: Callable[[Vetor], Vetor],
    hessiana: Callable[[Vetor], Vetor],
    A: Vetor,
    b: Vetor,
    x0: Vetor,
    *,
    alfa: float = 0.1,
    beta: float = 0.7,
    passo_inicial: float = 1.0,
    tolerancia: float = 1e-14,
    max_iteracoes: int = 100,
    registrar_tentativas: bool = False,
) -> ResultadoFactivel:
    """Aplica o Algoritmo 10.1. O objetivo deve retornar infinito fora do domínio."""
    A, b, x0 = (np.asarray(v, dtype=float) for v in (A, b, x0))
    if A.ndim != 2:
        raise ValueError("A deve ter duas dimensões.")
    p, n = A.shape
    if not 0 < p < n or b.shape != (p,) or x0.shape != (n,):
        raise ValueError("A, b e x0 devem ter dimensões compatíveis, com 0 < p < n.")
    if not all(np.isfinite(v).all() for v in (A, b, x0)):
        raise ValueError("A, b e x0 devem ser finitos.")
    if np.linalg.matrix_rank(A) != p:
        raise ValueError("As linhas de A devem ser linearmente independentes.")
    if not np.allclose(A @ x0, b, atol=1e-10, rtol=1e-12):
        raise ValueError("O início factível exige A @ x0 = b.")

    # A última avaliação da direção também fornece o multiplicador e o decremento finais.
    multiplicadores = []
    decrementos = []
    kkt = np.zeros((n + p, n + p))
    kkt[:n, n:] = A.T
    kkt[n:, :n] = A
    rhs = np.zeros(n + p)

    def direcao(x: Vetor, g: Vetor) -> Vetor:
        H = np.asarray(hessiana(x), dtype=float)
        if H.shape != (n, n) or not np.isfinite(H).all():
            raise ValueError("A Hessiana deve ser uma matriz finita de ordem n.")
        kkt[:n, :n] = H
        rhs[:n] = -g
        solucao = np.linalg.solve(kkt, rhs)
        d, w = solucao[:n], solucao[n:]
        multiplicadores.append(w)
        decrementos.append(0.5 * float(d @ H @ d))
        return d

    resultado = minimizar_por_descida(
        objetivo, gradiente, x0,
        calcular_direcao=direcao,
        busca="retrocesso",
        medir_parada_na_direcao=lambda _g, _d: decrementos[-1],
        alfa=alfa, beta=beta, passo_inicial=passo_inicial, tolerancia=tolerancia,
        max_iteracoes=max_iteracoes, registrar_tentativas=registrar_tentativas,
    )
    return ResultadoFactivel(resultado, np.array(multiplicadores), np.array(decrementos))
