"""Compara as buscas em reta no gradiente descendente."""

from pathlib import Path

from metodos.gradiente_descendente import gradiente_descendente

from .graficos import salvar_graficos, salvar_graficos_com_tentativas
from .problemas import exemplos_exponenciais, exemplos_quadraticos


def main() -> None:
    destino = Path(__file__).resolve().parents[1] / "resultados" / "gradiente"
    destino.mkdir(parents=True, exist_ok=True)
    experimentos = exemplos_quadraticos() + exemplos_exponenciais()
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
        salvar_graficos_com_tentativas(
            experimento, resultados, destino,
            ("Sondagem da busca exata", "Retrocesso rejeitado"),
        )
        if experimento.arquivo == "quadratica-gama10":
            salvar_graficos_com_tentativas(
                experimento, resultados, destino,
                ("Sondagem da busca exata", "Retrocesso rejeitado"),
                apenas_ampliacoes=True,
            )


if __name__ == "__main__":
    main()
