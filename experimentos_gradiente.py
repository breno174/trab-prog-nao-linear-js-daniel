"""Compara as duas buscas nas funções das páginas 469 e 470 do livro."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

from gradiente_descendente import Resultado, Vetor, gradiente_descendente

matplotlib.use("Agg")
from matplotlib import pyplot as plt


@dataclass
class Experimento:
    arquivo: str
    titulo: str
    objetivo: Callable[[Vetor], float]
    gradiente: Callable[[Vetor], Vetor]
    x0: Vetor
    otimo: Vetor
    passo_exato: Callable[[Vetor, Vetor], float] | None = None


def quadratica(gama: float, arquivo: str) -> Experimento:
    hessiana = np.diag([1.0, gama])

    def objetivo(x):
        return 0.5 * np.sum(x * (hessiana @ x), axis=0)

    def gradiente(x):
        return hessiana @ x

    def passo_exato(g, d):
        return -(g @ d) / (d @ hessiana @ d)

    return Experimento(
        arquivo, f"Quadrática · gama = {gama:g}", objetivo, gradiente,
        np.array([10.0, 1.0]), np.zeros(2), passo_exato,
    )


def exponencial(x0: tuple[float, float], arquivo: str) -> Experimento:
    coeficientes = np.array([[1.0, 3.0], [1.0, -3.0], [-1.0, 0.0]])

    def termos(x):
        return np.exp(coeficientes @ x - 0.1)

    def objetivo(x):
        return np.sum(termos(x), axis=0)

    def gradiente(x):
        return coeficientes.T @ termos(x)

    return Experimento(
        arquivo, f"Exponencial · início em ({x0[0]:g}, {x0[1]:g})",
        objetivo, gradiente, np.array(x0), np.array([-0.5 * np.log(2), 0.0]),
    )


def salvar_graficos(
    experimento: Experimento, resultados: list[tuple[str, Resultado]], destino: Path
) -> None:
    f_otimo = experimento.objetivo(experimento.otimo)
    pontos = np.vstack([experimento.otimo, *(r.pontos for _, r in resultados)])
    inferior, superior = pontos.min(axis=0), pontos.max(axis=0)
    margem = 0.2 * (superior - inferior)
    eixos = [np.linspace(a, b, 300) for a, b in zip(inferior - margem, superior + margem)]
    xx, yy = np.meshgrid(*eixos)
    zz = experimento.objetivo(np.array([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    lacuna_inicial = experimento.objetivo(experimento.x0) - f_otimo
    niveis = f_otimo + lacuna_inicial * np.array([0.025, 0.075, 0.2, 0.45, 0.75, 1, 1.5])

    fig, (trajetoria, erros) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    trajetoria.contour(xx, yy, zz, levels=niveis, colors="#a0aab6", linewidths=0.9)
    estilos = [("#0072b2", "o"), ("#b84c00", "s")]
    for (nome, resultado), (cor, marcador) in zip(resultados, estilos):
        trajetoria.plot(
            *resultado.pontos.T, color=cor, marker=marcador, markersize=3,
            markevery=max(1, resultado.iteracoes // 16), linewidth=1.25, label=nome,
        )
        erro = resultado.valores - f_otimo
        positivos = erro > 0
        erros.semilogy(np.flatnonzero(positivos), erro[positivos], color=cor, label=nome)

    trajetoria.scatter(*experimento.x0, color="#253243", s=35, zorder=4, label="Início")
    trajetoria.scatter(
        *experimento.otimo, color="#253243", marker="*", s=90, zorder=4, label="Ótimo"
    )
    trajetoria.set(title="Percurso nas curvas de nível", xlabel=r"$x_1$", ylabel=r"$x_2$")
    trajetoria.legend(loc="best")
    erros.set(
        title="Erro por iteração", xlabel=r"Iteração $k$",
        ylabel=r"$f(x^{(k)}) - f(x^\star)$",
    )
    erros.grid(True, which="major", alpha=0.25)
    erros.legend()
    fig.suptitle(experimento.titulo)
    fig.savefig(destino / f"{experimento.arquivo}.png", dpi=170)
    plt.close(fig)


def main() -> None:
    destino = Path(__file__).resolve().parent / "resultados" / "gradiente"
    destino.mkdir(parents=True, exist_ok=True)
    experimentos = [
        quadratica(10, "quadratica-gama10"),
        quadratica(50, "quadratica-gama50"),
        exponencial((-1, 1), "exponencial-livro"),
        exponencial((1, 1), "exponencial-inicio-alternativo"),
    ]
    for experimento in experimentos:
        resultados = []
        print(experimento.titulo)
        for busca, nome in [("exata", "Busca exata"), ("retrocesso", "Retrocesso")]:
            resultado = gradiente_descendente(
                experimento.objetivo, experimento.gradiente, experimento.x0,
                busca=busca, passo_exato=experimento.passo_exato,
            )
            if not resultado.convergiu:
                raise RuntimeError(f"{experimento.titulo}: {nome} atingiu o limite de iterações.")
            resultados.append((nome, resultado))
            erro = resultado.valores[-1] - experimento.objetivo(experimento.otimo)
            print(
                f"  {nome:<12} {resultado.iteracoes:3d} iterações"
                f" | erro {erro:.3e} | norma do gradiente {resultado.norma_gradiente:.3e}"
            )
        salvar_graficos(experimento, resultados, destino)


if __name__ == "__main__":
    main()
