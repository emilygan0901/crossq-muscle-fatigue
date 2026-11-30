"""SAC versus CrossQ critic update, typeset with LaTeX (after Fig. 3 of Bhatt et al.).

    python scripts/make_critic_figure.py   # -> figures/critic_update.{pdf,png,svg}

Needs pdflatex (amsmath, xcolor), pdftoppm and pdftocairo.
"""
import os
import shutil
import subprocess
import tempfile

TEX = r"""\documentclass[border=3pt]{standalone}
\usepackage{amsmath,amssymb,xcolor}
\usepackage[scaled]{helvet}
\definecolor{tgt}{HTML}{C71585}\definecolor{bn}{HTML}{1F6FC5}\definecolor{note}{HTML}{6B6A66}
\begin{document}\small
\begin{tabular}{@{}c@{\hspace{14pt}}c@{}}
{\sffamily\bfseries SAC} & {\sffamily\bfseries CrossQ}\\[5pt]
$\begin{array}{c}
Q_\theta(s_t,a_t)=q_t\\[3pt]
{\color{tgt}Q_{\bar\theta}(s_{t+1},a')=\bar q_{t+1}}
\end{array}$
&
${\color{bn}Q_\theta}\!\left(\begin{bmatrix}s_t\\ s_{t+1}\end{bmatrix}\!,\begin{bmatrix}a_t\\ a'\end{bmatrix}\right)=\begin{bmatrix}q_t\\ q_{t+1}\end{bmatrix}$\\[4pt]
\rule{0pt}{15pt}$\mathcal{L}_\theta=\big(q_t-r_t-\gamma\,{\color{tgt}\bar q_{t+1}}\big)^2$
&
$\mathcal{L}_\theta=\big(q_t-r_t-\gamma\,\lfloor q_{t+1}\rfloor_{\mathrm{sg}}\big)^2$\\[6pt]
{\sffamily\scriptsize\color{note}\begin{tabular}{c}{\color{tgt}target network}, Polyak $\tau$ = 0.005\\ critic width 256, no normalisation\end{tabular}}
&
{\sffamily\scriptsize\color{note}\begin{tabular}{c}{\color{bn}BRN critic}, one joint forward pass\\ no target network, width 2048\end{tabular}}
\end{tabular}
\end{document}
"""

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
d = tempfile.mkdtemp()
open(os.path.join(d, "f.tex"), "w").write(TEX)
subprocess.run(["pdflatex", "-interaction=nonstopmode", "f.tex"], cwd=d, check=True, stdout=subprocess.DEVNULL)
shutil.copy(os.path.join(d, "f.pdf"), os.path.join(out, "critic_update.pdf"))
subprocess.run(["pdftoppm", "-png", "-r", "400", "-singlefile", os.path.join(out, "critic_update.pdf"),
                os.path.join(out, "critic_update")], check=True)
subprocess.run(["pdftocairo", "-svg", os.path.join(out, "critic_update.pdf"), os.path.join(out, "critic_update.svg")], check=True)
shutil.rmtree(d)
print("figures/critic_update.{pdf,png,svg}")
