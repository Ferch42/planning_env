"""Gera a página: python forja/base/viz/build.py <trace.json> <saida.html>"""
import sys
from pathlib import Path
here = Path(__file__).parent
blob = Path(sys.argv[1]).read_text()
Path(sys.argv[2]).write_text((here / "template.html").read_text().replace("__DATA__", blob))
