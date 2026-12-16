"""Build the GitHub Pages site from the paper's LaTeX source.

    python site/build.py            # writes _site/

The web page and the PDF come from the same paper/bytewise.tex, so they
cannot drift apart. Needs pandoc (3.x) and a compiled paper (paper/bytewise.aux
for figure and section numbers, paper/bytewise.pdf for the download).
"""

import html
import pathlib
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
SITE = ROOT / "site"
OUT = ROOT / "_site"


def labels():
    """Label -> number from the LaTeX .aux file."""
    aux = (PAPER / "bytewise.aux").read_text()
    out = {}
    for name, num in re.findall(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", aux):
        out[name] = num
    return out


def preprocess(tex, nums):
    """Turn the LaTeX into something pandoc renders well on the web."""
    body = tex[tex.index(r"\begin{document}"):]
    preamble_macros = "\n".join(
        line for line in tex[: tex.index(r"\begin{document}")].splitlines()
        if line.startswith(r"\newcommand"))
    # Cross-references: write out what cleveref would print.
    kinds = {"fig": "Fig.", "sec": "Section", "tab": "Table", "alg": "Algorithm",
             "thm": "Theorem", "eq": "Eq."}

    roman = {"I": 1, "V": 5, "X": 10, "L": 50}

    def arabic(num):
        # IEEEtran numbers sections I, II, ... and subsections IX-A; the web
        # page numbers them 1, 2, ... and 9.1.
        head, _, sub = num.partition("-")
        if not head or any(c not in roman for c in head):
            return num
        v = 0
        for a, b in zip(head, head[1:] + " "):
            v += -roman[a] if b in roman and roman[b] > roman[a] else roman[a]
        return f"{v}.{ord(sub) - 64}" if sub else str(v)

    def ref(m):
        out = []
        for key in m.group(2).split(","):
            kind = key.split(":")[0]
            num = nums.get(key, "?")
            if kind == "sec":
                num = arabic(num)
            out.append(f"{kinds.get(kind, '')}~{num}".strip("~"))
        return " and ".join(out)

    body = re.sub(r"\\(c|C)ref\{([^}]*)\}", ref, body)
    body = re.sub(r"\\eqref\{([^}]*)\}", lambda m: f"({nums.get(m.group(1), '?')})", body)
    # Figures: SVG on the web.
    body = re.sub(r"\\includegraphics(\[[^\]]*\])?\{([^}]*)\}",
                  lambda m: f"\\includegraphics{{{m.group(2)}.svg}}", body)
    # The algorithm block becomes a listing.
    def alg(_m):
        # Written by hand: algorithmicx does not survive pandoc.
        return r"""\begin{verbatim}
Algorithm 1: cover of an open piece u (Theorem 1)

input: prefix-closed segmenter E, open piece u, longest token length L
C = {}
for i in max(0, |u| - L) .. |u| - 1:
    b = E(u[:i])                          # cached, reused across i
    if b does not spell u[:i]: continue   # <unk> in the base
    for t in trie walk of u[i:] with surf(t) extending u[i:]:
        if PairValid(last(b), t) and Holds(u[:i] + surf(t)):
            add b + [t] to C
return C grouped by context b into branches
\end{verbatim}"""

    body = re.sub(r"\\begin\{algorithm\}.*?\\end\{algorithm\}", alg, body, flags=re.S)
    body = body.replace(r"$\textsc{PrefixSplit}\{\mathit{closed}, \mathit{open}, \mathit{anchor}\}$",
                        r"\texttt{PrefixSplit\{closed, open, anchor\}}")
    # Things pandoc does not need.
    body = re.sub(r"\\begin\{IEEEkeywords\}.*?\\end\{IEEEkeywords\}", "", body, flags=re.S)
    body = re.sub(r"\\maketitle", "", body)
    body = body.replace(r"\begin{IEEEproof}", r"\begin{proof}").replace(r"\end{IEEEproof}", r"\end{proof}")
    body = body.replace(r"\bibliographystyle{IEEEtran}", "")
    body = body.replace(r"\bibliography{refs}", "")
    body = body.replace(r"\begin{figure*}", r"\begin{figure}").replace(r"\end{figure*}", r"\end{figure}")
    body = re.sub(r"\\paragraph\*\{([^}]*)\}", r"\\textbf{\1.}", body)
    counters = {}

    def thm(m):
        kind, name = m.group(1), m.group(2)
        counters[kind] = counters.get(kind, 0) + 1
        title = f"{kind.capitalize()} {counters[kind]}"
        if name:
            title += f" ({name})"
        return f"\\begin{{{kind}}}\\textbf{{{title}.}} "

    body = re.sub(r"\\begin\{(theorem|definition|proposition)\}(?:\[([^\]]*)\])?", thm, body)
    return preamble_macros + "\n" + body


def pandoc(tex):
    csl = SITE / "ieee.csl"
    cmd = ["pandoc", "-f", "latex", "-t", "html5", "--katex", "--section-divs",
           "--number-sections", "--citeproc", f"--bibliography={PAPER / 'refs.bib'}",
           f"--csl={csl}", "--metadata", "link-citations=true",
           "--metadata", "reference-section-title=References", "--wrap=none"]
    res = subprocess.run(cmd, input=tex, capture_output=True, text=True, check=True)
    if res.stderr.strip():
        print(res.stderr, file=sys.stderr)
    return res.stdout


def postprocess(body):
    # Abstract gets its own block; pandoc renders \begin{abstract} as a div.
    body = body.replace('<div class="abstract">', '<div class="abstract"><h2 class="abstract-title">Abstract</h2>')
    # Lazy-load figures.
    body = body.replace("<img ", '<img loading="lazy" ')
    return body


def toc(body):
    items = re.findall(r'<section id="([^"]+)" class="level1"[^>]*>\s*<h1[^>]*><span class="header-section-number">([^<]*)</span>\s*(.*?)</h1>', body, re.S)
    lis = "\n".join(f'<li><a href="#{i}"><span>{n}</span>{t}</a></li>' for i, n, t in items)
    return f'<ol class="toc">\n{lis}\n<li><a href="#bibliography"><span></span>References</a></li>\n</ol>'


def main():
    nums = labels()
    tex = (PAPER / "bytewise.tex").read_text()
    body = postprocess(pandoc(preprocess(tex, nums)))
    template = (SITE / "template.html").read_text()
    page = template.replace("{{BODY}}", body).replace("{{TOC}}", toc(body))
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    (OUT / "index.html").write_text(page)
    shutil.copy(SITE / "style.css", OUT / "style.css")
    shutil.copy(SITE / "favicon.svg", OUT / "favicon.svg")
    shutil.copytree(SITE / "vendor", OUT / "vendor")
    for sub in ("figures", "diagrams"):
        (OUT / sub).mkdir()
        for f in (PAPER / sub).glob("*.svg"):
            shutil.copy(f, OUT / sub / f.name)
    shutil.copy(PAPER / "bytewise.pdf", OUT / "bytewise-paper.pdf")
    shutil.copy(PAPER / "refs.bib", OUT / "bytewise-refs.bib")
    demo = OUT / "demo"
    demo.mkdir()
    for f in ("index.html", "bytewise.js", "bytewise.wasm"):
        shutil.copy(ROOT / "web" / f, demo / f)
    (OUT / ".nojekyll").write_text("")
    print("site written to", OUT, f"({len(page) // 1024} KB html)")


if __name__ == "__main__":
    main()
