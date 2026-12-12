"""Compara tolerâncias de parada nas instâncias usadas no relatório."""

from functools import partial

import numpy as np

from metodos.descida_mais_ingreme import descida_mais_ingreme
from metodos.gradiente_descendente import gradiente_descendente
from metodos.newton_com_igualdades import newton_com_igualdades

from .newton_com_igualdades import (
    entropia_negativa, gerar_instancia, gradiente, hessiana, resolver_dual,
)
from .problemas import exemplos_exponenciais, quadratica


def comparar_sem_restricoes() -> None:
    quadratica_50 = quadratica(50, "")
    exponencial = exemplos_exponenciais()[0]
    for problema, P in ((quadratica_50, np.diag([4.0, 1.0])),
                        (exponencial, np.diag([2.0, 8.0]))):
        metodos = (
            ("Gradiente exata", partial(gradiente_descendente, busca="exata",
                                        passo_exato=problema.passo_exato)),
            ("Gradiente retrocesso", partial(gradiente_descendente, busca="retrocesso")),
            ("Descida mais íngreme", partial(descida_mais_ingreme, P=P)),
        )
        for nome, metodo in metodos:
            for tolerancia in (1e-4, 1e-6, 1e-8):
                r = metodo(problema.objetivo, problema.gradiente, problema.x0,
                           tolerancia=tolerancia)
                distancia = np.linalg.norm(r.pontos[-1] - problema.otimo)
                print(f"{problema.titulo} | {nome} | tolerância {tolerancia:.0e} "
                      f"| {r.iteracoes:4d} atualizações | convergiu: {r.convergiu}"
                      f" | norma do gradiente {r.medida_parada:.3e} | distância {distancia:.3e}")


def comparar_com_igualdades() -> None:
    A, b, x0 = gerar_instancia()
    for tolerancia in (1e-8, 1e-12, 1e-14, 1e-16):
        resultado = newton_com_igualdades(
            entropia_negativa, gradiente, hessiana, A, b, x0,
            tolerancia=tolerancia,
        )
        r = resultado.iterados
        dual, x_dual = resolver_dual(A, b, tolerancia)
        x_final = r.pontos[-1]
        residuo = np.linalg.norm(gradiente(x_final) + A.T @ resultado.multiplicadores[-1])
        distancia = np.linalg.norm(x_final - x_dual)
        print(f"Semente 42 | tolerância {tolerancia:.0e} "
              f"| atualizações primal/dual {r.iteracoes}/{dual.iteracoes}"
              f" | convergiram: {r.convergiu and dual.convergiu}"
              f" | estacionariedade primal {residuo:.3e}"
              f" | distância entre as soluções {distancia:.3e}")


if __name__ == "__main__":
    comparar_sem_restricoes()
    comparar_com_igualdades()
