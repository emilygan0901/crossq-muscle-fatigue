"""Method figure, typeset with TikZ/pgfplots for a consistent journal look.

    python scripts/make_method_figure.py      # -> figures/method_figure.{pdf,png,svg}

a  agent-environment loop with the replay buffer, and inside the environment our fatigue
   schedule, which sets the fatigued fraction MF of every muscle from the training step
b  fatigue level of the body versus the expected level in a uniformly sampled training batch:
   the 1M buffer never fills in a 500k-step run, so a batch's expected level is the running
   mean of l(t) so far and lags the body.
Needs pdflatex (tikz, pgfplots, sansmath), pdftoppm and pdftocairo.
"""
import os
import shutil
import subprocess
import tempfile

TEX = r"""\documentclass[border=2pt]{standalone}
\usepackage[scaled]{helvet}\renewcommand\familydefault{\sfdefault}
\usepackage[T1]{fontenc}\usepackage{sansmath}\sansmath
\usepackage{tikz,pgfplots}\pgfplotsset{compat=1.17}
\usetikzlibrary{arrows.meta,positioning,fit,backgrounds,calc}
\usepgfplotslibrary{groupplots}
\definecolor{agent}{HTML}{178F65}\definecolor{agentF}{HTML}{EAF6F0}
\definecolor{env}{HTML}{2A6FBF}\definecolor{envF}{HTML}{EEF3FA}
\definecolor{ours}{HTML}{E0602A}\definecolor{oursF}{HTML}{FDEEE5}
\definecolor{grey}{HTML}{6F6E69}\definecolor{greyF}{HTML}{F2F1EE}\definecolor{ink}{HTML}{222222}
\definecolor{drift}{HTML}{EB6834}\definecolor{sudden}{HTML}{EDA100}\definecolor{fixed}{HTML}{2A78D6}
\begin{document}\footnotesize\color{ink}
\begin{tikzpicture}[
  box/.style={draw, rounded corners=3pt, line width=0.6pt, align=center, inner sep=3pt},
  arr/.style={-{Latex[length=3.2pt,width=2.6pt]}, line width=0.55pt, color=grey},
  lab/.style={font=\scriptsize, align=center, text=ink},
  note/.style={font=\tiny, text=grey}]
% ---------------------------------------------------------------- panel a
\node[font=\bfseries\normalsize] at (-0.25,1.55) {a};
\node[box, draw=agent, fill=agentF, minimum width=2.55cm, minimum height=1.35cm] (agent) at (1.25,0.55)
  {{\bfseries\color{agent}Agent (CrossQ)}\\[1pt] actor $\pi_\phi(a\mid s)$\\ critic $Q_\theta(s,a)$};
\node[box, draw=ours, fill=oursF, minimum width=2.95cm] (fat) at (6.45,1.0)
  {{\bfseries\color{ours}Fatigue schedule}\\ $\ell(t)$, \ $t$ = training step};
\node[box, draw=env, fill=white, minimum width=2.95cm] (dyn) at (6.45,-0.1)
  {{\bfseries\color{env}Hand Reach}, 39 muscles\\ activation $\le 1-\mathrm{MF}$};
\coordinate (envtop) at ($(fat.north)+(0,0.36)$);
\draw[-{Latex[length=3.2pt,width=2.6pt]}, line width=0.7pt, ours] (fat) -- node[right, font=\tiny, text=ours, xshift=1pt] {MF $=\ell(t)$ at reset} (dyn);
\begin{scope}[on background layer]
  \node[box, draw=env, fill=envF, fit=(fat)(dyn)(envtop), inner xsep=5pt, inner ysep=5pt,
        ] (env) {};
  \node[anchor=north west, font=\bfseries\scriptsize, text=env, inner sep=0pt] at ([xshift=4pt,yshift=-3pt]env.north west) {Environment};
\end{scope}
\node[box, draw=grey, fill=greyF, minimum width=2.55cm] (buf) at (3.85,-1.7)
  {{\bfseries\color{grey}Replay buffer}\\ 1M transitions};
\draw[arr] ([yshift=5pt]agent.east) -- node[lab, above] {$a_t$, 39 activations} ([yshift=5pt]agent.east -| env.west);
\draw[arr] ([yshift=-9pt]agent.east -| env.west) -- node[lab, below] {$s_{t+1}$, $r_{t+1}$} ([yshift=-9pt]agent.east);
\draw[arr] (env.south) |- node[lab, pos=0.25, right] {$(s_t, a_t, r_{t+1}, s_{t+1})$} (buf.east);
\draw[arr] (buf.west) -| node[lab, pos=0.75, left] {uniform\\batch of 256} (agent.south);
% ---------------------------------------------------------------- panel b
\node[font=\bfseries\normalsize] at (-0.25,-2.45) {b};
\begin{scope}[shift={(0.75cm,-4.75cm)}]
\begin{groupplot}[group style={group size=2 by 1, horizontal sep=0.45cm, y descriptions at=edge left},
  width=4.75cm, height=3.05cm,
  xmin=0, xmax=500, ymin=-0.02, ymax=0.56, axis lines*=left, axis line style={line width=0.4pt, grey},
  tick style={line width=0.4pt, grey}, tick align=outside, major tick length=2pt,
  xtick={0,250,500}, xticklabels={0,250k,500k}, ytick={0,0.25,0.5},
  yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2},
  ticklabel style={font=\tiny}, label style={font=\scriptsize},
  xlabel={training step}, xlabel style={yshift=3pt}, ylabel={fatigued fraction MF}, ylabel style={yshift=-4pt},
  title style={font=\bfseries\scriptsize, at={(0,1)}, anchor=south west, yshift=-1pt},
  every axis plot/.append style={line width=1.0pt}, samples=120, clip=false]
\nextgroupplot[title=Drift]
  \addplot[fixed, line width=0.6pt, domain=0:500] {0.5};
  \addplot[drift, domain=0:500] {0.5*min(x/400,1)};
  \addplot[drift, dashed, dash pattern=on 2.4pt off 1.4pt, domain=1:500] {x<=400 ? x/1600 : 0.5-100/x};
  \node[font=\tiny, anchor=south east, text=fixed] at (axis cs:500,0.505) {Fixed};
  \node[font=\tiny, anchor=east, align=right] at (axis cs:215,0.33) {body $\ell(t)$};
  \node[font=\tiny, anchor=west] at (axis cs:150,0.05) {training batch (buffer mean)};
  \node[font=\tiny, anchor=south east, text=drift] at (axis cs:500,0.305) {0.30 at 500k};
\nextgroupplot[title=Sudden]
  \addplot[fixed, line width=0.6pt, domain=0:500] {0.5};
  \addplot[sudden] coordinates {(0,0) (250,0) (250,0.5) (500,0.5)};
  \addplot[sudden, dashed, dash pattern=on 2.4pt off 1.4pt, domain=250:500] {0.5*(x-250)/x};
  \addplot[sudden, dashed, dash pattern=on 2.4pt off 1.4pt] coordinates {(0,0.004) (250,0.004)};
  \node[font=\tiny, anchor=south east, text=sudden!80!black] at (axis cs:500,0.26) {0.25 at 500k};
\end{groupplot}
\end{scope}
\end{tikzpicture}
\end{document}
"""

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
d = tempfile.mkdtemp()
open(os.path.join(d, "f.tex"), "w").write(TEX)
r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "f.tex"], cwd=d,
                   stdout=subprocess.PIPE, text=True)
if r.returncode:
    print(r.stdout[-3000:])
    raise SystemExit("pdflatex failed")
pdf = os.path.join(OUT, "method_figure.pdf")
shutil.copy(os.path.join(d, "f.pdf"), pdf)
subprocess.run(["pdftoppm", "-png", "-r", "400", "-singlefile", pdf, os.path.join(OUT, "method_figure")], check=True)
subprocess.run(["pdftocairo", "-svg", pdf, os.path.join(OUT, "method_figure.svg")], check=True)
shutil.rmtree(d)
print("figures/method_figure.{pdf,png,svg}")
