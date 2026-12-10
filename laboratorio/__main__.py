"""Servidor HTTP local do laboratório."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from .execucao import executar


ARQUIVOS = Path(__file__).with_name("interface")
ROTAS = {
    "/": ("index.html", "text/html"),
    "/estilo.css": ("estilo.css", "text/css"),
    "/laboratorio.js": ("laboratorio.js", "text/javascript"),
}


class LaboratorioHTTP(BaseHTTPRequestHandler):
    def enviar(self, estado: int, conteudo: bytes, tipo: str) -> None:
        self.send_response(estado)
        self.send_header("Content-Type", f"{tipo}; charset=utf-8")
        self.send_header("Content-Length", str(len(conteudo)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(conteudo)

    def do_GET(self) -> None:
        recurso = ROTAS.get(urlsplit(self.path).path)
        if recurso is None:
            self.send_error(404)
            return
        arquivo, tipo = recurso
        self.enviar(200, (ARQUIVOS / arquivo).read_bytes(), tipo)

    def do_POST(self) -> None:
        if self.path != "/calcular":
            self.send_error(404)
            return
        try:
            tamanho = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 0 < tamanho <= 16384:
                raise ValueError("Envie uma configuração válida do experimento.")
            dados = json.loads(self.rfile.read(tamanho))
            if not isinstance(dados, dict):
                raise ValueError("A configuração deve ser um objeto JSON.")
            resposta = json.dumps(executar(dados), ensure_ascii=False, allow_nan=False)
        except (ValueError, RuntimeError, OverflowError, np.linalg.LinAlgError) as erro:
            resposta = json.dumps({"erro": str(erro)}, ensure_ascii=False)
            self.enviar(400, resposta.encode("utf-8"), "application/json")
        else:
            self.enviar(200, resposta.encode("utf-8"), "application/json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inicia o laboratório de otimização na máquina local.")
    parser.add_argument("--porta", type=int, default=8765)
    args = parser.parse_args()
    with HTTPServer(("127.0.0.1", args.porta), LaboratorioHTTP) as servidor:
        print(f"Laboratório em http://127.0.0.1:{servidor.server_port}/", flush=True)
        try:
            servidor.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
