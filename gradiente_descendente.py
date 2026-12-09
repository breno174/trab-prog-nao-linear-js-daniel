"""Gradiente descendente para objetivos diferenciáveis sem restrições."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray


Vetor = NDArray[np.float64]


@dataclass
class Resultado:
    pontos: Vetor
    valores: Vetor
    norma_gradiente: float
    convergiu: bool

    @property
    def iteracoes(self) -> int:
        return len(self.valores) - 1


def _busca_exata(
    gradiente: Callable[[Vetor], Vetor], x: Vetor, direcao: Vetor
) -> float:
    """Minimiza f(x + t*d) encontrando a raiz da derivada em t."""
    inferior, superior = 0.0, 1.0
    for _ in range(100):
        derivada = gradiente(x + superior * direcao) @ direcao
        if derivada >= 0:
            break
        if np.isnan(derivada):
            raise ValueError("Derivada indefinida durante a busca em reta.")
        superior *= 2
    else:
        raise RuntimeError("Não foi possível delimitar o mínimo na busca em reta.")

    for _ in range(100):
        passo = (inferior + superior) / 2
        derivada = gradiente(x + passo * direcao) @ direcao
        if np.isnan(derivada):
            raise ValueError("Derivada indefinida durante a busca em reta.")
        if derivada == 0 or superior - inferior <= 1e-12 * max(1.0, passo):
            return passo
        if derivada < 0:
            inferior = passo
        else:
            superior = passo
    raise RuntimeError("A bisseção atingiu o limite de iterações.")


def _retrocesso(
    objetivo: Callable[[Vetor], float],
    x: Vetor,
    valor: float,
    direcao: Vetor,
    derivada: float,
    alfa: float,
    beta: float,
) -> float:
    passo = 1.0
    for _ in range(100):
        candidato = objetivo(x + passo * direcao)
        if np.isfinite(candidato) and candidato <= valor + alfa * passo * derivada:
            return passo
        passo *= beta
    raise RuntimeError("O retrocesso atingiu o limite de reduções do passo.")


def gradiente_descendente(
    objetivo: Callable[[Vetor], float],
    gradiente: Callable[[Vetor], Vetor],
    x0: Vetor,
    *,
    busca: Literal["exata", "retrocesso"],
    passo_exato: Callable[[Vetor, Vetor], float] | None = None,
    alfa: float = 0.1,
    beta: float = 0.7,
    tolerancia: float = 1e-6,
    max_iteracoes: int = 3000,
) -> Resultado:
    """Registra o ponto inicial e cada atualização até a parada."""
    if busca not in ("exata", "retrocesso"):
        raise ValueError("A busca deve ser 'exata' ou 'retrocesso'.")
    if busca == "retrocesso" and not (0 < alfa < 0.5 and 0 < beta < 1):
        raise ValueError("O retrocesso exige 0 < alfa < 0,5 e 0 < beta < 1.")
    if not np.isfinite(tolerancia) or tolerancia <= 0 or max_iteracoes < 0:
        raise ValueError("Use uma tolerância positiva e um limite não negativo.")

    x = np.array(x0, dtype=float, copy=True)
    pontos, valores = [], []
    for k in range(max_iteracoes + 1):
        valor = objetivo(x)
        g = gradiente(x)
        norma = float(np.linalg.norm(g))
        if not np.isfinite(valor) or not np.isfinite(norma):
            raise ValueError("O objetivo e o gradiente devem ser finitos no iterado.")

        pontos.append(x)
        valores.append(valor)
        if norma <= tolerancia or k == max_iteracoes:
            return Resultado(np.array(pontos), np.array(valores), norma, norma <= tolerancia)

        direcao = -g
        if busca == "retrocesso":
            passo = _retrocesso(objetivo, x, valor, direcao, g @ direcao, alfa, beta)
        elif passo_exato is not None:
            passo = passo_exato(g, direcao)
        else:
            passo = _busca_exata(gradiente, x, direcao)

        if not np.isfinite(passo) or passo <= 0:
            raise ValueError("O passo deve ser finito e positivo.")
        x = x + passo * direcao
