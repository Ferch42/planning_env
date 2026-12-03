"""Gera a página: python forja/base/viz/build.py <trace.json> <saida.html> [e3_resumo.json]"""
import sys
from pathlib import Path
here = Path(__file__).parent
blob = Path(sys.argv[1]).read_text()
e3 = Path(sys.argv[3]).read_text() if len(sys.argv) > 3 else (here.parent / "results" / "e3_resumo.json").read_text()
e2 = (here.parent / "results" / "e2_resumo.json").read_text()
Path(sys.argv[2]).write_text((here / "template.html").read_text().replace("__DATA__", blob).replace("__E3__", e3).replace("__E2__", e2))
