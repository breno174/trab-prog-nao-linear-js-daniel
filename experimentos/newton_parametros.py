"""Compara parâmetros de Newton na quadrática com gama 50."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.ticker import MaxNLocator

from metodos._descida import Resultado
from metodos.newton import newton

from .graficos import _desenhar_contornos, plt
from .problemas import Experimento, exemplos_exponenciais, quadratica


@dataclass(frozen=True)
class Configuracao:
    passo: float
    alfa: float = 0.1
    beta: float = 0.7
    tolerancia: float = 5e-9


CASOS = {
    "unitario": Configuracao(1),
    "curto": Configuracao(0.5),
    "alem": Configuracao(1.5),
    "longo": Configuracao(80),
    "beta07": Configuracao(2),
    "beta05": Configuracao(2, beta=0.5),
    "alfa04": Configuracao(1.5, alfa=0.4),
    "tol6": Configuracao(0.5, tolerancia=1e-6),
    "tol12": Configuracao(0.5, tolerancia=1e-12),
}


def salvar_passos(
    problema: Experimento, resultados: dict[str, Resultado], destino: Path
) -> None:
    fig, ((plano, posicao), (custo, busca)) = plt.subplots(
        2, 2, figsize=(11.5, 8), layout="constrained",
    )
    estilos = [
        ("unitario", "1", "#253243", "o"),
        ("curto", "0,5", "#0072b2", "s"),
        ("alem", "1,5", "#008563", "^"),
        ("longo", "80", "#b84c00", "D"),
    ]
    _desenhar_contornos(
        plano, problema, [(nome, resultados[nome]) for nome, *_ in estilos],
    )
    plano.plot(*np.column_stack((-0.75 * problema.x0, problema.x0)), "--",
               color="#a0aab6", linewidth=1)
    plano.scatter(*problema.x0, color="#253243", s=55, label="Início", zorder=4)
    plano.scatter(*problema.otimo, color="#253243", marker="*", s=95, label="Ótimo", zorder=4)
    plano.set(title="Primeiro iterado nas curvas de nível", xlabel=r"$x_1$", ylabel=r"$x_2$")

    for nome, passo, cor, marcador in estilos:
        resultado = resultados[nome]
        eixo_k = np.arange(resultado.iteracoes + 1)
        rotulo = rf"$t_{{\mathrm{{inicial}}}}={passo.replace(',', '{,}')}$"
        plano.scatter(*resultado.pontos[1], marker=marcador, facecolors="none", edgecolors=cor,
                      linewidths=1.5, s=105, label=rotulo, zorder=5)
        posicao.plot(eixo_k, resultado.pontos[:, 0], color=cor, marker=marcador, markersize=3,
                     linewidth=1.2, label=rotulo)
        if nome != "alem":
            rotulo_custo = rotulo + r" ou $1{,}5$" if nome == "curto" else rotulo
            custo.plot(eixo_k, resultado.valores, color=cor, marker=marcador, markersize=3,
                       linewidth=1.4, label=rotulo_custo)

    plano.legend(ncols=2, loc="upper left", fontsize=8.5)
    posicao.axhline(0, linestyle=":", color="#83908f")
    posicao.set(title="Posição dos iterados na primeira coordenada",
                xlabel=r"Iteração $k$", ylabel=r"$x_1^{(k)}$")
    custo.set_yscale("symlog", linthresh=1e-9)
    custo.axhline(CASOS["unitario"].tolerancia, linestyle=":", color="#83908f", label="Tolerância")
    custo.set(title="Erro de custo dos iterados aceitos", xlabel=r"Iteração $k$",
              ylabel=r"$f(x^{(k)})-f^\star$")
    custo.legend(ncols=2, fontsize=8.5)
    for eixo in (posicao, custo):
        eixo.xaxis.set_major_locator(MaxNLocator(integer=True))
        eixo.grid(True, alpha=0.25)

    longo = resultados["longo"]
    config = CASOS["longo"]
    indices = np.arange(len(longo.tentativas[0]))
    busca.scatter(indices + 1, config.passo * config.beta ** indices, marker="x", color="#b84c00",
                  label="Rejeitado")
    busca.scatter(len(indices) + 1, longo.passos_aceitos[0], color="#008563", label="Aceito")
    busca.axhline(1, linestyle=":", color="#83908f", label=r"Passo unitário $t=1$")
    busca.set_yscale("log")
    busca.set(title="Primeira atualização com passo inicial 80", xlabel="Ordem da tentativa",
              ylabel=r"Passo testado $t$")
    busca.xaxis.set_major_locator(MaxNLocator(integer=True))
    busca.grid(True, alpha=0.25)
    busca.legend(fontsize=8.5)

    fig.suptitle(r"Newton na quadrática com $\gamma=50$ · Efeito do passo inicial")
    fig.savefig(destino / "newton-passo-inicial.png", dpi=170)
    plt.close(fig)


def comparar_primeira_busca(eixo, resultados: dict[str, Resultado], nomes: tuple[str, str],
                            rotulos: tuple[str, str], titulo: str) -> None:
    for linha, nome in enumerate(nomes):
        resultado = resultados[nome]
        config = CASOS[nome]
        quantidade = len(resultado.tentativas[0])
        rejeitados = config.passo * config.beta ** np.arange(quantidade)
        eixo.scatter(rejeitados, np.full(quantidade, linha), marker="x", s=62,
                     color="#b84c00", label="Rejeitado" if linha == 0 else None)
        eixo.scatter(resultado.passos_aceitos[0], linha, s=53, color="#008563",
                     label="Aceito" if linha == 0 else None)
    eixo.axvline(1, linestyle=":", color="#83908f")
    eixo.set(xlim=(0.9, 2.11), ylim=(-0.55, 1.55), xlabel=r"Passo testado $t$", title=titulo)
    eixo.set_yticks([0, 1], rotulos)
    eixo.legend(loc="upper right", fontsize=8.5)
    eixo.grid(axis="x", alpha=0.25)


def salvar_comparacao(resultados: dict[str, Resultado], destino: Path) -> None:
    fig, (beta, alfa, parada) = plt.subplots(1, 3, figsize=(12.6, 3.8), layout="constrained")
    comparar_primeira_busca(
        beta, resultados, ("beta07", "beta05"), (r"$\beta=0{,}7$", r"$\beta=0{,}5$"),
        "Variação de β · passo inicial 2",
    )
    comparar_primeira_busca(
        alfa, resultados, ("alem", "alfa04"), (r"$\alpha=0{,}1$", r"$\alpha=0{,}4$"),
        "Variação de α · passo inicial 1,5",
    )

    longo = resultados["tol12"]
    parada.semilogy(np.arange(longo.iteracoes + 1), longo.valores,
                    color="#536578", linewidth=1.5)
    for nome, rotulo, cor in (
        ("tol6", r"$10^{-6}$", "#0072b2"),
        ("curto", r"$5\times10^{-9}$", "#008563"),
        ("tol12", r"$10^{-12}$", "#b84c00"),
    ):
        resultado = resultados[nome]
        parada.scatter(resultado.iteracoes, resultado.valores[-1], color=cor, s=38,
                       zorder=3, label=rotulo)
    parada.set(title="Tolerância · passo inicial 0,5", xlabel=r"Iteração $k$",
               ylabel=r"$f(x^{(k)})-f^\star$")
    parada.xaxis.set_major_locator(MaxNLocator(integer=True))
    parada.grid(True, alpha=0.25)
    parada.legend(title="Tolerância de parada", fontsize=8.5)
    fig.suptitle("Newton · Primeira atualização e critério de parada")
    fig.savefig(destino / "newton-retrocesso-e-parada.png", dpi=170)
    plt.close(fig)


def comparar_beta_exponencial() -> None:
    problema = exemplos_exponenciais()[0]
    print(f"{problema.titulo} | passo inicial 3")
    for beta in (0.7, 0.5):
        resultado = newton(
            problema.objetivo, problema.gradiente, problema.hessiana, problema.x0,
            passo_inicial=3, alfa=0.1, beta=beta, tolerancia=5e-9,
            registrar_tentativas=True,
        )
        if not resultado.convergiu:
            raise RuntimeError(f"O teste exponencial com beta={beta} atingiu o limite.")
        rejeicoes = sum(map(len, resultado.tentativas))
        print(f"  beta={beta:g} | {resultado.iteracoes} iterações"
              f" | {rejeicoes} rejeições | primeiro passo {resultado.passos_aceitos[0]:g}")


def main() -> None:
    problema = quadratica(50, "quadratica-gama50")
    destino = Path(__file__).resolve().parents[1] / "resultados" / "newton" / "parametros"
    destino.mkdir(parents=True, exist_ok=True)
    resultados = {}
    print("Caso       t inicial    alfa  beta   Tolerancia    Iter.   Rejeit.   Primeiro t    Custo final")
    for nome, config in CASOS.items():
        resultado = newton(
            problema.objetivo, problema.gradiente, problema.hessiana, problema.x0,
            passo_inicial=config.passo, alfa=config.alfa, beta=config.beta,
            tolerancia=config.tolerancia, registrar_tentativas=True,
        )
        if not resultado.convergiu:
            raise RuntimeError(f"O caso {nome} atingiu o limite de iterações.")
        resultados[nome] = resultado
        print(
            f"{nome:<10} {config.passo:>9g} {config.alfa:>7g} {config.beta:>5g}"
            f" {config.tolerancia:>12.1e} {resultado.iteracoes:>8}"
            f" {sum(map(len, resultado.tentativas)):>9} {resultado.passos_aceitos[0]:>12.6g}"
            f" {resultado.valores[-1]:>14.3e}"
        )
    salvar_passos(problema, resultados, destino)
    salvar_comparacao(resultados, destino)
    comparar_beta_exponencial()


if __name__ == "__main__":
    main()
