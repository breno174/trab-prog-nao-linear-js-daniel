"""Iterações e buscas em reta compartilhadas pelos métodos de descida."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray


Vetor = NDArray[np.float64]


@dataclass
class Tentativa:
    ponto: Vetor
    valor: float


@dataclass
class Resultado:
    pontos: Vetor
    valores: Vetor
    norma_gradiente: float
    convergiu: bool
    tentativas: list[list[Tentativa]] = field(default_factory=list)
    medida_parada: float = float("nan")
    passos_aceitos: list[float] = field(default_factory=list)

    @property
    def iteracoes(self) -> int:
        return len(self.valores) - 1


def _busca_exata(
    gradiente: Callable[[Vetor], Vetor],
    x: Vetor,
    direcao: Vetor,
    sondagens: list[Vetor] | None = None,
) -> float:
    """Minimiza f(x + t*d) encontrando a raiz da derivada em t."""
    def derivada_em(passo: float) -> float:
        ponto = x + passo * direcao
        if sondagens is not None:
            sondagens.append(ponto)
        return gradiente(ponto) @ direcao

    inferior, superior = 0.0, 1.0
    for _ in range(100):
        derivada = derivada_em(superior)
        if derivada >= 0:
            break
        if np.isnan(derivada):
            raise ValueError("Derivada indefinida durante a busca em reta.")
        superior *= 2
    else:
        raise RuntimeError("Não foi possível delimitar o mínimo na busca em reta.")

    for _ in range(100):
        passo = (inferior + superior) / 2
        derivada = derivada_em(passo)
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
    tentativas: list[Tentativa] | None = None,
    *,
    passo_inicial: float = 1.0,
) -> float:
    passo = passo_inicial
    for _ in range(100):
        ponto = x + passo * direcao
        candidato = objetivo(ponto)
        if np.isfinite(candidato) and candidato <= valor + alfa * passo * derivada:
            return passo
        if tentativas is not None:
            tentativas.append(Tentativa(ponto, candidato))
        passo *= beta
    raise RuntimeError("O retrocesso atingiu o limite de reduções do passo.")


def minimizar_por_descida(
    objetivo: Callable[[Vetor], float],
    gradiente: Callable[[Vetor], Vetor],
    x0: Vetor,
    *,
    calcular_direcao: Callable[[Vetor, Vetor], Vetor],
    busca: Literal["exata", "retrocesso"],
    passo_exato: Callable[[Vetor, Vetor], float] | None = None,
    medir_parada_na_direcao: Callable[[Vetor, Vetor], float] | None = None,
    alfa: float = 0.1,
    beta: float = 0.7,
    passo_inicial: float = 1.0,
    tolerancia: float = 1e-6,
    max_iteracoes: int = 3000,
    registrar_tentativas: bool = False,
) -> Resultado:
    """Registra as atualizações e, opcionalmente, as tentativas entre elas."""
    if busca not in ("exata", "retrocesso"):
        raise ValueError("A busca deve ser 'exata' ou 'retrocesso'.")
    if busca == "retrocesso" and not (0 < alfa < 0.5 and 0 < beta < 1):
        raise ValueError("O retrocesso exige 0 < alfa < 0,5 e 0 < beta < 1.")
    if busca == "retrocesso" and (not np.isfinite(passo_inicial) or passo_inicial <= 0):
        raise ValueError("O passo inicial do retrocesso deve ser positivo e finito.")
    if not np.isfinite(tolerancia) or tolerancia <= 0 or max_iteracoes < 0:
        raise ValueError("Use uma tolerância positiva e um limite não negativo.")

    x = np.array(x0, dtype=float, copy=True)
    pontos, valores = [], []
    passos_aceitos = []
    tentativas_por_iteracao: list[list[Tentativa]] = []
    for k in range(max_iteracoes + 1):
        valor = objetivo(x)
        g = gradiente(x)
        norma = float(np.linalg.norm(g))
        if not np.isfinite(valor) or not np.isfinite(norma):
            raise ValueError("O objetivo e o gradiente devem ser finitos no iterado.")

        pontos.append(x)
        valores.append(valor)
        medida = norma
        direcao = None
        if medir_parada_na_direcao is not None:
            direcao = calcular_direcao(x, g)
            medida = medir_parada_na_direcao(g, direcao)
            if not np.isfinite(medida) or medida < 0:
                raise ValueError("A medida de parada deve ser não negativa e finita.")

        if medida <= tolerancia or k == max_iteracoes:
            return Resultado(
                np.array(pontos), np.array(valores), norma, medida <= tolerancia,
                tentativas=tentativas_por_iteracao, medida_parada=medida,
                passos_aceitos=passos_aceitos,
            )

        if direcao is None:
            direcao = calcular_direcao(x, g)
        tentativas = [] if registrar_tentativas else None
        if busca == "retrocesso":
            passo = _retrocesso(
                objetivo, x, valor, direcao, g @ direcao, alfa, beta, tentativas,
                passo_inicial=passo_inicial,
            )
        elif passo_exato is not None:
            passo = passo_exato(g, direcao)
        else:
            sondagens = [] if registrar_tentativas else None
            passo = _busca_exata(gradiente, x, direcao, sondagens)
            if tentativas is not None and sondagens is not None:
                # A última sondagem fornece o iterado aceito, registrado no laço externo.
                tentativas.extend(Tentativa(ponto, objetivo(ponto)) for ponto in sondagens[:-1])

        if tentativas is not None:
            tentativas_por_iteracao.append(tentativas)

        if not np.isfinite(passo) or passo <= 0:
            raise ValueError("O passo deve ser finito e positivo.")
        passos_aceitos.append(float(passo))
        x = x + passo * direcao
