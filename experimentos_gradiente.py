"""Compara as duas buscas nas funções das páginas 469 e 470 do livro."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.ticker import LogLocator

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


def _desenhar_contornos(eixo, experimento: Experimento, resultados: list[tuple[str, Resultado]]):
    f_otimo = experimento.objetivo(experimento.otimo)
    pontos = np.vstack([experimento.otimo, *(r.pontos for _, r in resultados)])
    inferior, superior = pontos.min(axis=0), pontos.max(axis=0)
    margem = 0.2 * (superior - inferior)
    eixos = [np.linspace(a, b, 300) for a, b in zip(inferior - margem, superior + margem)]
    xx, yy = np.meshgrid(*eixos)
    zz = experimento.objetivo(np.array([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    lacuna_inicial = experimento.objetivo(experimento.x0) - f_otimo
    niveis = f_otimo + lacuna_inicial * np.array([0.025, 0.075, 0.2, 0.45, 0.75, 1, 1.5])
    eixo.contour(xx, yy, zz, levels=niveis, colors="#a0aab6", linewidths=0.9)
    return eixos


def salvar_graficos(
    experimento: Experimento, resultados: list[tuple[str, Resultado]], destino: Path
) -> None:
    f_otimo = experimento.objetivo(experimento.otimo)
    fig, (trajetoria, erros) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    _desenhar_contornos(trajetoria, experimento, resultados)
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


def salvar_graficos_com_tentativas(
    experimento: Experimento, resultados: list[tuple[str, Resultado]], destino: Path
) -> None:
    fig, ((percurso, erros), (percurso_zoom, erros_zoom)) = plt.subplots(
        2, 2, figsize=(12, 8), layout="constrained",
    )
    x, y = _desenhar_contornos(percurso_zoom, experimento, resultados)
    percurso_zoom.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))

    f_otimo = experimento.objetivo(experimento.otimo)
    estilos = [("#0072b2", "o", "Sondagem da busca exata"), ("#b84c00", "s", "Retrocesso rejeitado")]
    erro_nao_positivo = False
    for (nome, resultado), (cor, marcador, legenda_tentativa) in zip(resultados, estilos):
        indices = np.arange(len(resultado.valores))
        erros_aceitos = resultado.valores - f_otimo
        # As frações só posicionam cada tentativa entre dois iterados, na ordem da busca.
        tentativas = [
            (k + j / (len(grupo) + 1), tentativa)
            for k, grupo in enumerate(resultado.tentativas)
            for j, tentativa in enumerate(grupo, 1)
        ]
        indices_tentativas = np.array([indice for indice, _ in tentativas])
        erros_tentativas = np.array([tentativa.valor - f_otimo for _, tentativa in tentativas])

        for eixo in (percurso, percurso_zoom):
            if tentativas:
                pontos = np.array([tentativa.ponto for _, tentativa in tentativas])
                eixo.scatter(*pontos.T, marker="x", color=cor, s=17, alpha=0.55, label=legenda_tentativa)
            eixo.plot(*resultado.pontos.T, color=cor, marker=marcador, markersize=3, label=nome)

        indices_completos = np.concatenate((indices, indices_tentativas))
        erros_completos = np.concatenate((erros_aceitos, erros_tentativas))
        erro_nao_positivo |= bool(np.any(erros_completos <= 0))
        ordem = np.argsort(indices_completos)
        for eixo, fim in ((erros, resultado.iteracoes), (erros_zoom, 3)):
            trecho = ordem[indices_completos[ordem] <= fim]
            aceitos = indices <= fim
            sondados = indices_tentativas <= fim
            eixo.plot(indices_completos[trecho], erros_completos[trecho], color=cor, alpha=0.35)
            eixo.plot(
                indices[aceitos], erros_aceitos[aceitos], color=cor,
                marker=marcador, markersize=3, linewidth=1.35,
            )
            eixo.scatter(
                indices_tentativas[sondados], erros_tentativas[sondados],
                marker="x", color=cor, s=17, alpha=0.55,
            )

    for eixo in (percurso, percurso_zoom):
        eixo.scatter(*experimento.x0, color="#253243", s=35, zorder=4, label="Início")
        eixo.scatter(*experimento.otimo, color="#253243", marker="*", s=90, zorder=4, label="Ótimo")
        eixo.set(xlabel=r"$x_1$", ylabel=r"$x_2$")
    percurso.set_title("Percurso e tentativas no plano")
    percurso_zoom.set_title("Ampliação nas curvas de nível")

    for eixo in (erros, erros_zoom):
        if erro_nao_positivo:
            eixo.set_yscale("symlog", linthresh=1e-15)
        else:
            eixo.set_yscale("log")
            eixo.yaxis.set_major_locator(LogLocator(numticks=10))
        eixo.set(xlabel="Iteração (tentativas entre inteiros)", ylabel=r"$f(x) - f(x^\star)$")
        eixo.grid(True, which="major", alpha=0.25)
    erros.set_title("Erro em todos os pontos avaliados")
    erros_zoom.set_title("Ampliação das três primeiras iterações")
    erros_zoom.set_xticks([0, 1, 2, 3])

    simbolos, legendas = percurso.get_legend_handles_labels()
    fig.legend(simbolos, legendas, loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle(f"{experimento.titulo} · com tentativas")
    fig.savefig(destino / f"{experimento.arquivo}-com-tentativas.png", dpi=170)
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
                registrar_tentativas=True,
            )
            if not resultado.convergiu:
                raise RuntimeError(f"{experimento.titulo}: {nome} atingiu o limite de iterações.")
            resultados.append((nome, resultado))
            erro = resultado.valores[-1] - experimento.objetivo(experimento.otimo)
            print(
                f"  {nome:<12} {resultado.iteracoes:3d} iterações"
                f" | erro {erro:.3e} | norma do gradiente {resultado.norma_gradiente:.3e}"
                f" | {sum(map(len, resultado.tentativas))} tentativas intermediárias"
            )
        salvar_graficos(experimento, resultados, destino)
        salvar_graficos_com_tentativas(experimento, resultados, destino)


if __name__ == "__main__":
    main()
