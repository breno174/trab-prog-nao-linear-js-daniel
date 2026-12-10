"""Aplica Newton com retrocesso aos exemplos sem restrições da Parte 1."""

from pathlib import Path

import numpy as np
from matplotlib.ticker import MaxNLocator

from metodos._descida import Resultado
from metodos.newton import newton

from .graficos import _desenhar_contornos, desenhar_rejeicoes, plt
from .problemas import Experimento, exemplos_exponenciais, exemplos_quadraticos


def salvar_diagnostico(
    experimento: Experimento,
    resultado: Resultado,
    destino: Path,
    beta: float,
    tolerancia: float,
    *,
    com_tentativas: bool,
) -> None:
    fig, ((plano, erros), (modelo, retrocesso)) = plt.subplots(
        2, 2, figsize=(12, 8.6), layout="constrained",
    )
    cor = "#0072b2"
    cor_modelo = "#b84c00"
    f_otimo = experimento.objetivo(experimento.otimo)
    hessianas = [experimento.hessiana(x) for x in resultado.pontos]
    gradientes = [experimento.gradiente(x) for x in resultado.pontos]
    direcoes = [np.linalg.solve(H, -g) for H, g in zip(hessianas, gradientes)]
    decrementos = np.array([-0.5 * (g @ d) for g, d in zip(gradientes, direcoes)])

    angulos = np.linspace(0, 2 * np.pi, 180)
    circulo = np.array([np.cos(angulos), np.sin(angulos)])
    elipses = []
    for x, H in zip(resultado.pontos[:2], hessianas[:2]):
        autovalores, autovetores = np.linalg.eigh(H)
        elipses.append(x[:, None] + (autovetores / np.sqrt(autovalores)) @ circulo)
    _desenhar_contornos(
        plano, experimento, [("Newton", resultado)],
        pontos_adicionais=np.hstack(elipses).T, escala_igual=True,
    )
    tem_rejeicoes = com_tentativas and any(resultado.tentativas)
    if tem_rejeicoes:
        desenhar_rejeicoes(plano, erros, resultado, f_otimo, cor)
        plano.scatter([], [], color=cor, marker="x", alpha=0.45, label="Tentativa rejeitada")

    plano.plot(*resultado.pontos.T, "o-", color=cor, markersize=4, label="Iterados")
    for k, (elipse, cor_elipse) in enumerate(zip(elipses, [cor_modelo, "#8465a5"])):
        plano.plot(*elipse, "--", color=cor_elipse, linewidth=1.5, label=rf"Elipse de $H_{k}$")
    plano.scatter(*experimento.x0, color="#253243", s=28, zorder=4, label="Início")
    plano.scatter(*experimento.otimo, color="#253243", marker="*", s=75, zorder=4, label="Ótimo")
    plano.set(title="Trajetória e curvatura local", xlabel=r"$x_1$", ylabel=r"$x_2$")
    plano.legend(ncols=2, fontsize=9, loc="best")

    iteracoes = np.arange(resultado.iteracoes + 1)
    lacunas = resultado.valores - f_otimo
    erros.plot(iteracoes, lacunas, "o-", color=cor, label=r"Erro real $f(x^{(k)})-f^\star$")
    erros.plot(
        iteracoes, decrementos, "s--", color=cor_modelo, markersize=4, alpha=0.8,
        label=r"Decremento $\lambda^2/2$",
    )
    erros.axhline(tolerancia, color="#6b7280", linestyle=":", label="Tolerância de parada")
    if np.any(lacunas <= 0) or np.any(decrementos <= 0):
        erros.set_yscale("symlog", linthresh=1e-13)
        if not tem_rejeicoes and np.all(lacunas >= 0) and np.all(decrementos >= 0):
            erros.set_ylim(0, 2 * max(np.max(lacunas), np.max(decrementos), tolerancia))
    else:
        erros.set_yscale("log")
    erros.yaxis.get_major_locator().set_params(numticks=9)
    erros.xaxis.set_major_locator(MaxNLocator(integer=True))
    erros.set(
        title="Convergência e critério de parada",
        xlabel="Iteração (tentativas entre inteiros)" if tem_rejeicoes else r"Iteração $k$",
    )
    erros.grid(True, alpha=0.24)
    erros.legend(fontsize=9)

    x, d, g, H = resultado.pontos[0], direcoes[0], gradientes[0], hessianas[0]
    t = np.linspace(0, 1.15, 180)
    valores_reais = experimento.objetivo(x[:, None] + d[:, None] * t)
    valores_modelo = resultado.valores[0] + (g @ d) * t + 0.5 * (d @ H @ d) * t**2
    modelo.plot(t, valores_reais, color=cor, linewidth=2.3, label="Custo real")
    modelo.plot(t, valores_modelo, "--", color=cor_modelo, linewidth=1.6, label="Modelo de Taylor")
    passos = np.array([beta ** len(grupo) for grupo in resultado.tentativas])
    if passos.size:
        modelo.scatter(passos[0], resultado.valores[1], color="#253243", zorder=4, label="Passo aceito")
    modelo.set(title="Modelo quadrático no primeiro passo", xlabel=r"Passo $t$", ylabel="Custo")
    modelo.grid(True, alpha=0.24)
    modelo.legend(fontsize=9)

    retrocesso.axhline(1, color="#6b7280", linestyle=":", label="Passo inicial do teste")
    retrocesso.plot(iteracoes[:-1], passos, "o-", color=cor, label="Passo aceito")
    if tem_rejeicoes:
        for k, grupo in enumerate(resultado.tentativas):
            if grupo:
                retrocesso.scatter(np.full(len(grupo), k), beta ** np.arange(len(grupo)),
                                   marker="x", color=cor_modelo, alpha=0.55)
        retrocesso.scatter([], [], color=cor_modelo, marker="x", label="Passo rejeitado")
    if resultado.iteracoes <= 12:
        retrocesso.set_xticks(iteracoes[:-1])
    else:
        retrocesso.xaxis.set_major_locator(MaxNLocator(integer=True))
    titulo_retrocesso = r"Retrocesso com $t=1$ em todas as atualizações" if (
        passos.size and np.all(passos == 1)
    ) else "Passos escolhidos pelo retrocesso"
    retrocesso.set(
        title=titulo_retrocesso,
        xlabel=r"Atualização $k\ \to\ k+1$", ylabel=r"Passo $t$", ylim=(0, 1.12),
    )
    retrocesso.grid(True, alpha=0.24)
    retrocesso.legend(fontsize=9)
    detalhe = " · com tentativas" if com_tentativas else ""
    fig.suptitle(f"Newton · {experimento.titulo}{detalhe}")
    sufixo = "-com-tentativas" if com_tentativas else ""
    fig.savefig(destino / f"{experimento.arquivo}{sufixo}.png", dpi=170)
    plt.close(fig)


def main() -> None:
    destino = Path(__file__).resolve().parents[1] / "resultados" / "newton"
    destino.mkdir(parents=True, exist_ok=True)
    beta = 0.7
    tolerancia = 5e-9
    for experimento in exemplos_quadraticos() + exemplos_exponenciais():
        resultado = newton(
            experimento.objetivo, experimento.gradiente, experimento.hessiana, experimento.x0,
            beta=beta, tolerancia=tolerancia, registrar_tentativas=True,
        )
        if not resultado.convergiu:
            raise RuntimeError(f"{experimento.titulo}: Newton atingiu o limite de iterações.")

        erro = resultado.valores[-1] - experimento.objetivo(experimento.otimo)
        cond_inicio = np.linalg.cond(experimento.hessiana(experimento.x0))
        cond_final = np.linalg.cond(experimento.hessiana(resultado.pontos[-1]))
        rejeicoes = sum(map(len, resultado.tentativas))
        print(
            f"{experimento.titulo} | {resultado.iteracoes} iterações | {rejeicoes} rejeições"
            f" | erro {erro:.3e} | decremento²/2 {resultado.medida_parada:.3e}"
            f" | cond(H) início/final: {cond_inicio:.3f} / {cond_final:.3f}"
        )

        for com_tentativas in (False, True):
            salvar_diagnostico(experimento, resultado, destino, beta, tolerancia, com_tentativas=com_tentativas)


if __name__ == "__main__":
    main()
