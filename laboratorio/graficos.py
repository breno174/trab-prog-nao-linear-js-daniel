"""Figuras compactas para a interface do laboratório."""

from base64 import b64encode
from io import BytesIO

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import LogLocator, MaxNLocator

from metodos._descida import Resultado, Vetor


PRINCIPAL = "#116b56"
SECUNDARIA = "#a3462c"


def criar_painel():
    figura = Figure(figsize=(5.6, 3.05), layout="constrained")
    eixo = figura.subplots()
    eixo.spines[["top", "right"]].set_visible(False)
    eixo.tick_params(labelsize=9)
    eixo.grid(True, color="#dbe4df", alpha=0.65, linewidth=0.7)
    eixo.set_axisbelow(True)
    return figura, eixo


def imagem(figura: Figure) -> str:
    saida = BytesIO()
    figura.savefig(saida, format="png", dpi=125)
    return "data:image/png;base64," + b64encode(saida.getvalue()).decode("ascii")


def tentativas_indexadas(resultado: Resultado):
    return [
        (k + j / (len(grupo) + 1), tentativa)
        for k, grupo in enumerate(resultado.tentativas)
        for j, tentativa in enumerate(grupo, 1)
    ]


def convergencia(resultado: Resultado, referencia: float, mostrar_tentativas: bool) -> str:
    figura, eixo = criar_painel()
    k = np.arange(len(resultado.valores))
    diferenca = np.abs(resultado.valores - referencia)
    valores = diferenca
    if mostrar_tentativas:
        pontos = [
            (indice, abs(item.valor - referencia))
            for indice, item in tentativas_indexadas(resultado) if np.isfinite(item.valor)
        ]
        if pontos:
            indices, erros = np.array(pontos).T
            valores = np.concatenate((diferenca, erros))
            ordem = np.argsort(np.concatenate((k, indices)))
            eixo.plot(np.concatenate((k, indices))[ordem], valores[ordem],
                      color=SECUNDARIA, alpha=0.28, linewidth=1)
            eixo.scatter(indices, erros, color=SECUNDARIA, s=13, marker="x",
                         alpha=0.6, label="Tentativas")
    eixo.plot(k, diferenca, color=PRINCIPAL, marker="o", markersize=3,
              markevery=max(1, len(k) // 22), label="Iterados aceitos")
    if np.all(valores > 0):
        eixo.set_yscale("log")
        eixo.yaxis.set_major_locator(LogLocator(numticks=8))
    elif np.any(valores > 0):
        eixo.set_yscale("symlog", linthresh=1e-13)
        eixo.set_ylim(0, max(valores) * 2)
        eixo.yaxis.get_major_locator().set_params(numticks=8)
    eixo.xaxis.set_major_locator(MaxNLocator(integer=True))
    eixo.set(xlabel="Iteração", ylabel="Diferença absoluta de custo")
    eixo.legend(fontsize=8)
    return imagem(figura)


def trajetoria(
    resultado: Resultado, objetivo_grade, otimo: Vetor, referencia: float,
    mostrar_tentativas: bool, *, reta_factivel: bool = False,
) -> str:
    figura, eixo = criar_painel()
    pontos = np.vstack((resultado.pontos, otimo))
    a, b = pontos.min(axis=0), pontos.max(axis=0)
    margem = np.maximum((b - a) * 0.18, 0.22)
    x, y = np.meshgrid(*[np.linspace(i, j, 140) for i, j in zip(a - margem, b + margem)])
    z = objetivo_grade(np.array([x.ravel(), y.ravel()])).reshape(x.shape)
    finitos = z[np.isfinite(z)]
    amplitude = abs(resultado.valores[0] - referencia)
    if amplitude == 0 and finitos.size:
        amplitude = max(float(np.median(finitos)) - referencia, 0)
    niveis = np.unique(referencia + amplitude * np.array([0.04, 0.13, 0.3, 0.6, 1.0, 1.5]))
    if niveis.size > 1 and finitos.size and np.ptp(finitos) > 0:
        eixo.contour(x, y, z, levels=niveis, colors="#a4b4ab",
                     linewidths=0.9, linestyles="solid")
    if reta_factivel:
        s = np.linspace(0, 1, 100)
        eixo.plot(s, 1 - s, "--", color="#83968d", label=r"$x_1+x_2=1$")
    if mostrar_tentativas:
        tentativas = [item.ponto for _, item in tentativas_indexadas(resultado)
                      if np.isfinite(item.ponto).all()]
        if tentativas:
            eixo.scatter(*np.array(tentativas).T, marker="x", s=14,
                         color=SECUNDARIA, alpha=0.35, label="Tentativas")
    eixo.plot(*resultado.pontos.T, "o-", color=PRINCIPAL, markersize=3,
              markevery=max(1, resultado.iteracoes // 20))
    eixo.scatter(*resultado.pontos[0], color=PRINCIPAL, s=27, zorder=4, label="Início")
    eixo.scatter(*otimo, color="#20312a", marker="*", s=68, zorder=4, label="Ótimo")
    eixo.set(xlabel=r"$x_1$", ylabel=r"$x_2$")
    eixo.legend(fontsize=8)
    return imagem(figura)


def residuos_factibilidade(primal: Vetor, estacionariedade: Vetor) -> str:
    figura, eixo = criar_painel()
    eixo.plot(primal, "o-", color=PRINCIPAL, markersize=3, label=r"$\|Ax-b\|_2$")
    eixo.plot(estacionariedade, "s--", color=SECUNDARIA, markersize=3,
              label=r"$\|\nabla f(x)+A^\top w\|_2$")
    if np.all(primal > 0) and np.all(estacionariedade > 0):
        eixo.set_yscale("log")
        eixo.yaxis.set_major_locator(LogLocator(numticks=8))
    elif np.any(primal > 0) or np.any(estacionariedade > 0):
        eixo.set_yscale("symlog", linthresh=1e-14)
        eixo.set_ylim(0, 2 * max(np.max(primal), np.max(estacionariedade)))
    eixo.xaxis.set_major_locator(MaxNLocator(integer=True))
    eixo.set(xlabel="Iteração", ylabel="Norma do resíduo")
    eixo.legend(fontsize=8)
    return imagem(figura)


def retrocesso_factivel(resultado: Resultado, passo_inicial: float, beta: float) -> str:
    figura, eixo = criar_painel()
    eixo.plot(resultado.passos_aceitos, "o-", color=PRINCIPAL, label="Aceito", markersize=4)
    precisao = {"Fora do domínio": ([], []), "Rejeitado por Armijo": ([], [])}
    for k, grupo in enumerate(resultado.tentativas):
        for j, item in enumerate(grupo):
            causa = "Fora do domínio" if np.any(item.ponto <= 0) else "Rejeitado por Armijo"
            posicoes, passos = precisao[causa]
            posicoes.append(k)
            passos.append(passo_inicial * beta ** j)
    for (causa, (posicoes, passos)), cor in zip(precisao.items(), (SECUNDARIA, "#745895")):
        if passos:
            eixo.scatter(posicoes, passos, color=cor, marker="x", label=causa)
    eixo.xaxis.set_major_locator(MaxNLocator(integer=True))
    eixo.set(xlabel="Atualização k → k+1", ylabel="Passo t")
    eixo.legend(fontsize=8)
    return imagem(figura)
