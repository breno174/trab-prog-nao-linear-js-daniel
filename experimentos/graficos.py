"""Figuras de convergência e de tentativas da busca em reta."""

from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.ticker import LogLocator, MaxNLocator

from metodos._descida import Resultado, Vetor

from .problemas import Experimento

matplotlib.use("Agg")
from matplotlib import pyplot as plt


ESTILOS = (("#0072b2", "o"), ("#b84c00", "s"), ("#008563", "^"), ("#7b4aa3", "D"))


def _desenhar_contornos(
    eixo,
    experimento: Experimento,
    resultados: list[tuple[str, Resultado]],
    *,
    transformacao: Vetor | None = None,
    pontos_adicionais: Vetor | None = None,
    escala_igual: bool = False,
):
    f_otimo = experimento.objetivo(experimento.otimo)
    pontos = np.vstack([experimento.otimo, *(r.pontos for _, r in resultados)])
    if pontos_adicionais is not None:
        pontos = np.vstack([pontos, pontos_adicionais])
    if transformacao is not None:
        pontos = pontos @ transformacao.T

    inferior, superior = pontos.min(axis=0), pontos.max(axis=0)
    margem = 0.2 * (superior - inferior)
    if transformacao is not None or escala_igual:
        centro = (inferior + superior) / 2
        raio = 0.65 * np.max(superior - inferior)
        inferior, superior = centro - raio, centro + raio
        margem = np.zeros(2)
        eixo.set_aspect("equal")

    eixos = [np.linspace(a, b, 300) for a, b in zip(inferior - margem, superior + margem)]
    xx, yy = np.meshgrid(*eixos)
    grade = np.array([xx.ravel(), yy.ravel()])
    if transformacao is not None:
        grade = np.linalg.solve(transformacao, grade)
    zz = experimento.objetivo(grade).reshape(xx.shape)
    lacuna_inicial = experimento.objetivo(experimento.x0) - f_otimo
    niveis = f_otimo + lacuna_inicial * np.array([0.025, 0.075, 0.2, 0.45, 0.75, 1, 1.5])
    eixo.contour(xx, yy, zz, levels=niveis, colors="#a0aab6", linewidths=0.9)
    return eixos


def desenhar_rejeicoes(eixo_plano, eixo_erro, resultado: Resultado, f_otimo: float, cor: str):
    tentativas = [
        (k + j / (len(grupo) + 1), tentativa)
        for k, grupo in enumerate(resultado.tentativas)
        for j, tentativa in enumerate(grupo, 1)
    ]
    if not tentativas:
        return

    pontos = np.array([tentativa.ponto for _, tentativa in tentativas])
    indices = np.array([indice for indice, _ in tentativas])
    erros = np.array([tentativa.valor - f_otimo for _, tentativa in tentativas])
    eixo_plano.scatter(*pontos.T, marker="x", s=13, color=cor, alpha=0.3, zorder=2)
    locais = np.concatenate((np.arange(len(resultado.valores)), indices))
    valores = np.concatenate((resultado.valores - f_otimo, erros))
    ordem = np.argsort(locais)
    eixo_erro.plot(locais[ordem], valores[ordem], color=cor, linewidth=0.8, alpha=0.3)
    eixo_erro.scatter(indices, erros, marker="x", s=13, color=cor, alpha=0.3, zorder=2)


def salvar_graficos(
    experimento: Experimento,
    resultados: list[tuple[str, Resultado]],
    destino: Path,
    *,
    legenda_externa: bool = False,
) -> None:
    f_otimo = experimento.objetivo(experimento.otimo)
    altura = 4.8 if legenda_externa else 4.4
    fig, (trajetoria, erros) = plt.subplots(1, 2, figsize=(10, altura), layout="constrained")
    _desenhar_contornos(trajetoria, experimento, resultados)
    # A escala simétrica permite mostrar o erro exatamente zero na quadrática.
    incluir_zero = any(np.any(resultado.valores <= f_otimo) for _, resultado in resultados)
    for (nome, resultado), (cor, marcador) in zip(resultados, ESTILOS):
        trajetoria.plot(
            *resultado.pontos.T, color=cor, marker=marcador, markersize=3,
            markevery=max(1, resultado.iteracoes // 16), linewidth=1.25, label=nome,
        )
        erro = resultado.valores - f_otimo
        if incluir_zero:
            erros.plot(np.arange(len(erro)), erro, color=cor, marker=marcador, markersize=3, label=nome)
        else:
            erros.semilogy(np.arange(len(erro)), erro, color=cor, label=nome)

    if incluir_zero:
        erros.set_yscale("symlog", linthresh=1e-13)

    trajetoria.scatter(*experimento.x0, color="#253243", s=35, zorder=4, label="Início")
    trajetoria.scatter(
        *experimento.otimo, color="#253243", marker="*", s=90, zorder=4, label="Ótimo"
    )
    trajetoria.set(title="Percurso nas curvas de nível", xlabel=r"$x_1$", ylabel=r"$x_2$")
    erros.set(
        title="Erro por iteração", xlabel=r"Iteração $k$",
        ylabel=r"$f(x^{(k)}) - f(x^\star)$",
    )
    erros.grid(True, which="major", alpha=0.25)
    if max(resultado.iteracoes for _, resultado in resultados) < 3:
        erros.xaxis.set_major_locator(MaxNLocator(integer=True))
    if legenda_externa:
        simbolos, legendas = trajetoria.get_legend_handles_labels()
        fig.legend(simbolos, legendas, loc="outside lower center", ncols=3, frameon=False)
    else:
        trajetoria.legend(loc="best")
        erros.legend()
    fig.suptitle(experimento.titulo)
    fig.savefig(destino / f"{experimento.arquivo}.png", dpi=170)
    plt.close(fig)


def salvar_graficos_com_tentativas(
    experimento: Experimento,
    resultados: list[tuple[str, Resultado]],
    destino: Path,
    legendas_tentativas: tuple[str, ...],
    *,
    apenas_ampliacoes: bool = False,
) -> None:
    linhas = 1 if apenas_ampliacoes else 2
    fig, paineis = plt.subplots(
        linhas, 2, squeeze=False, figsize=(12, 4.3 if apenas_ampliacoes else 8),
        layout="constrained",
    )
    percurso_zoom, erros_zoom = paineis[-1]
    x, y = _desenhar_contornos(percurso_zoom, experimento, resultados)
    percurso_zoom.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))

    f_otimo = experimento.objetivo(experimento.otimo)
    erro_nao_positivo = False
    for (nome, resultado), (cor, marcador), legenda_tentativa in zip(
        resultados, ESTILOS[:len(resultados)], legendas_tentativas, strict=True,
    ):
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

        for eixo in paineis[:, 0]:
            if tentativas:
                pontos = np.array([tentativa.ponto for _, tentativa in tentativas])
                eixo.scatter(*pontos.T, marker="x", color=cor, s=17, alpha=0.55, label=legenda_tentativa)
            eixo.plot(*resultado.pontos.T, color=cor, marker=marcador, markersize=3, label=nome)

        indices_completos = np.concatenate((indices, indices_tentativas))
        erros_completos = np.concatenate((erros_aceitos, erros_tentativas))
        erro_nao_positivo |= bool(np.any(erros_completos <= 0))
        ordem = np.argsort(indices_completos)
        limites = (3,) if apenas_ampliacoes else (resultado.iteracoes, 3)
        for eixo, fim in zip(paineis[:, 1], limites, strict=True):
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

    for eixo in paineis[:, 0]:
        eixo.scatter(*experimento.x0, color="#253243", s=35, zorder=4, label="Início")
        eixo.scatter(*experimento.otimo, color="#253243", marker="*", s=90, zorder=4, label="Ótimo")
        eixo.set(xlabel=r"$x_1$", ylabel=r"$x_2$")
    percurso_zoom.set_title("Ampliação nas curvas de nível")

    for eixo in paineis[:, 1]:
        if erro_nao_positivo:
            eixo.set_yscale("symlog", linthresh=1e-15)
        else:
            eixo.set_yscale("log")
            eixo.yaxis.set_major_locator(LogLocator(numticks=10))
        eixo.set(xlabel="Iteração (tentativas entre inteiros)", ylabel=r"$f(x) - f(x^\star)$")
        eixo.grid(True, which="major", alpha=0.25)
    fim_zoom = min(3, max(resultado.iteracoes for _, resultado in resultados))
    if fim_zoom < 3:
        erros_zoom.set_title(f"Ampliação até a iteração {fim_zoom}")
    else:
        erros_zoom.set_title("Ampliação das três primeiras iterações")
    erros_zoom.set_xticks(range(fim_zoom + 1))

    simbolos, legendas = paineis[0, 0].get_legend_handles_labels()
    fig.legend(simbolos, legendas, loc="outside lower center", ncols=3, frameon=False)
    if not apenas_ampliacoes:
        percurso, erros = paineis[0]
        percurso.set_title("Percurso e tentativas no plano")
        erros.set_title("Erro em todos os pontos avaliados")
        if fim_zoom < 3:
            erros.xaxis.set_major_locator(MaxNLocator(integer=True))
        fig.suptitle(f"{experimento.titulo} · com tentativas")
    sufixo = "passos-rejeitados" if apenas_ampliacoes else "com-tentativas"
    fig.savefig(destino / f"{experimento.arquivo}-{sufixo}.png", dpi=170)
    plt.close(fig)
