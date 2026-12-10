"use strict";

const $ = (id) => document.getElementById(id);
const formulario = $("parametros");
const campo = (nome) => formulario.elements.namedItem(nome);
const problemasComIgualdade = new Set(["entropia", "exemplo"]);
const metodosLivres = [
  ["gradiente_retrocesso", "Gradiente · retrocesso"],
  ["gradiente_exata", "Gradiente · busca exata"],
  ["ingreme", "Descida mais íngreme"],
  ["newton", "Newton"],
];
const formulas = {
  entropia: "f(x) = Σ xᵢ log(xᵢ) com Ax = b e xᵢ > 0",
  exemplo: "f(x) = x₁ log(x₁) + x₂ log(x₂) com x₁ + x₂ = 1",
  quadratica: "f(x) = ½(x₁² + γx₂²)",
  exponencial: "f(x) = exp(x₁ + ax₂ − 0,1) + exp(x₁ − ax₂ − 0,1) + exp(−x₁ − 0,1)",
};
const matrizes = {p1: [2, 0, 8], p2: [8, 0, 2], p3: [5, 3, 5], identidade: [1, 0, 1]};
const decimal = new Intl.NumberFormat("pt-BR", {maximumSignificantDigits: 8});
let atual;
let referencia;

function elemento(tag, texto) {
  const item = document.createElement(tag);
  if (texto !== undefined) item.textContent = texto;
  return item;
}

function mostrar(id, visivel) {
  const painel = $(id);
  painel.hidden = !visivel;
  for (const controle of painel.querySelectorAll("input, select")) controle.disabled = !visivel;
}

function formatar(valor) {
  if (Array.isArray(valor)) return "(" + valor.map(formatar).join(", ") + ")";
  if (valor === null) return "—";
  if (typeof valor !== "number") return String(valor);
  const abs = Math.abs(valor);
  return abs > 1e6 || (abs > 0 && abs < 1e-4)
    ? valor.toExponential(3).replace(".", ",")
    : decimal.format(valor);
}

function atualizarX2() {
  const texto = campo("x1_exemplo").value;
  const x1 = Number(texto);
  $("x2-exemplo").textContent = texto && x1 > 0 && x1 < 1
    ? "x₂ inicial = " + formatar(1 - x1)
    : "Use 0 < x₁ < 1 para garantir x₂ positivo.";
}

function atualizarMetodo(restaurar = false) {
  const metodo = campo("metodo").value;
  mostrar("campos-p", metodo === "ingreme");
  mostrar("campos-retrocesso", metodo !== "gradiente_exata");
  const factivel = metodo === "newton_factivel";
  const newton = factivel || metodo === "newton";
  $("criterio").textContent = newton
    ? "Parada quando λ²/2 fica abaixo da tolerância."
    : "Parada quando a norma do gradiente fica abaixo da tolerância.";
  if (restaurar) {
    campo("tolerancia").value = factivel ? "1e-14" : newton ? "5e-9" : "1e-6";
    campo("limite").value = factivel ? "100" : "3000";
  }
}

function atualizarProblema(restaurar = false) {
  const problema = campo("problema").value;
  const factivel = problemasComIgualdade.has(problema);
  const anterior = campo("metodo").value;
  const metodos = factivel ? [["newton_factivel", "Newton com início factível"]] : metodosLivres;
  campo("metodo").replaceChildren(...metodos.map(([valor, rotulo]) => new Option(rotulo, valor)));
  if (metodos.some(([valor]) => valor === anterior)) campo("metodo").value = anterior;
  $("formula").textContent = formulas[problema];
  mostrar("campos-entropia", problema === "entropia");
  mostrar("campos-exemplo", problema === "exemplo");
  mostrar("campos-sem-restricoes", !factivel);
  mostrar("campo-gama", problema === "quadratica");
  mostrar("campo-escala", problema === "exponencial");
  if (restaurar && !factivel) {
    campo("x1").value = problema === "quadratica" ? "10" : "-1";
    campo("x2").value = "1";
  }
  atualizarMetodo(restaurar);
  atualizarX2();
}

function adicionarLinha(tabela, valores, cabecalho = false) {
  const linha = elemento("tr");
  for (const valor of valores) linha.append(elemento(cabecalho ? "th" : "td", formatar(valor)));
  tabela.append(linha);
}

function exibirComparacao() {
  const area = $("comparacao");
  area.replaceChildren();
  area.hidden = !referencia;
  $("ajuda-comparacao").hidden = Boolean(referencia);
  $("fixar").textContent = referencia ? "Atualizar referência" : "Fixar como referência";
  if (!referencia) return;
  const tabela = elemento("table");
  const topo = elemento("thead");
  adicionarLinha(topo, ["Medida", "Referência · " + referencia.metodo, "Atual · " + atual.metodo], true);
  const corpo = elemento("tbody");
  for (const metrica of Object.keys(atual.resumo)) {
    adicionarLinha(corpo, [metrica, referencia.resumo[metrica], atual.resumo[metrica]]);
  }
  for (const parametro of new Set([...Object.keys(referencia.parametros), ...Object.keys(atual.parametros)])) {
    const antes = referencia.parametros[parametro] ?? null;
    const depois = atual.parametros[parametro] ?? null;
    if (JSON.stringify(antes) !== JSON.stringify(depois)) adicionarLinha(corpo, [parametro, antes, depois]);
  }
  tabela.append(topo, corpo);
  const rolagem = elemento("div");
  rolagem.style.overflowX = "auto";
  rolagem.append(tabela);
  const comparavel = JSON.stringify(atual.problema) === JSON.stringify(referencia.problema);
  const nota = elemento("p", comparavel
    ? "Referência fixada: " + referencia.titulo + "."
    : "Os custos da comparação se referem a funções ou instâncias diferentes.");
  nota.className = "auxiliar";
  area.append(rolagem, nota);
}

function exibir(resultado) {
  atual = resultado;
  $("titulo-resultado").textContent = resultado.titulo;
  $("metodo-resultado").textContent = resultado.metodo;
  const estado = $("estado-resultado");
  estado.hidden = false;
  estado.textContent = resultado.convergiu ? "Convergiu" : "Limite de iterações";
  estado.classList.toggle("alerta", !resultado.convergiu);

  const indicadores = $("indicadores");
  indicadores.replaceChildren();
  for (const [rotulo, valor] of Object.entries(resultado.resumo)) {
    const grupo = elemento("dl");
    grupo.className = "indicador";
    grupo.append(elemento("dt", rotulo), elemento("dd", formatar(valor)));
    indicadores.append(grupo);
  }

  const graficos = $("graficos");
  graficos.replaceChildren();
  for (const [titulo, fonte] of resultado.graficos) {
    const figura = elemento("figure");
    const img = elemento("img");
    img.alt = titulo;
    img.src = fonte;
    figura.append(elemento("figcaption", titulo), img);
    graficos.append(figura);
  }
  $("detalhes").replaceChildren();
  for (const [rotulo, valor] of resultado.detalhes) {
    $("detalhes").append(elemento("dt", rotulo), elemento("dd", formatar(valor)));
  }
  $("iterados").replaceChildren();
  for (const linha of resultado.iterados) adicionarLinha($("iterados"), linha);
  exibirComparacao();
  $("resultado").hidden = false;
}

async function rodar() {
  const dados = Object.fromEntries(new FormData(formulario));
  dados.tentativas = campo("tentativas").checked;
  const botao = $("rodar");
  const mensagem = $("mensagem");
  botao.disabled = true;
  mensagem.hidden = false;
  mensagem.classList.remove("erro");
  mensagem.textContent = "Executando o experimento…";
  try {
    const resposta = await fetch("/calcular", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(dados),
    });
    const resultado = await resposta.json();
    if (!resposta.ok) throw new Error(resultado.erro ?? "Falha ao executar.");
    exibir(resultado);
    mensagem.hidden = true;
  } catch (erro) {
    mensagem.classList.add("erro");
    mensagem.textContent = erro.message;
  } finally {
    botao.disabled = false;
  }
}

campo("problema").addEventListener("change", () => atualizarProblema(true));
campo("metodo").addEventListener("change", () => atualizarMetodo(true));
campo("x1_exemplo").addEventListener("input", atualizarX2);
campo("n").addEventListener("input", () => { campo("p").max = Number(campo("n").value) - 1; });
$("matriz-p").addEventListener("change", () => {
  const valores = matrizes[$("matriz-p").value];
  if (valores) ["p11", "p12", "p22"].forEach((nome, i) => { campo(nome).value = valores[i]; });
});
for (const nome of ["p11", "p12", "p22"]) {
  campo(nome).addEventListener("input", () => { $("matriz-p").value = "personalizada"; });
}
$("restaurar").addEventListener("click", () => {
  const problema = campo("problema").value;
  formulario.reset();
  campo("problema").value = problema;
  campo("p").max = 149;
  atualizarProblema(true);
});
$("fixar").addEventListener("click", () => { referencia = atual; exibirComparacao(); });
formulario.addEventListener("submit", (evento) => { evento.preventDefault(); rodar(); });

atualizarProblema(true);
formulario.requestSubmit();
