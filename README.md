# Finite-window quantum recurrence near a three-dark-state resonance

[Download the v0.1 paper](https://github.com/R1kieL/three-dark-state-recurrence/releases/download/v0.1/three_dark_states.pdf) · [Tagged source](https://github.com/R1kieL/three-dark-state-recurrence/tree/v0.1) · [![Reproduce paper](https://github.com/R1kieL/three-dark-state-recurrence/actions/workflows/reproduce.yml/badge.svg?branch=main)](https://github.com/R1kieL/three-dark-state-recurrence/actions/workflows/reproduce.yml?query=branch%3Amain)

Three dark states can appear when four eigenphases merge, when a triplet and a pair merge at separate angles, or when three separate pairs merge. This research note gives the restarted mean detection count, the mean conditioned on success before a cutoff, and the time-resolved first-detection amplitude for all three cases. The model uses a finite closed system, repeated rank-one projective measurements of its initial state, and positive limiting weights on the participating levels.

For each of the three closing angular gaps, solve the real interlacing equation (2) of the manuscript to obtain a decay rate $\Gamma_a$. If $w$ is the off-resonance cyclic dimension and $T$ the maximum number of attempts per run, the restarted mean is $w-\sum_a e^{-T\Gamma_a}+o(1)$. The conditional mean is $w-\sum_a(1+T\Gamma_a)e^{-T\Gamma_a}+o(1)$. These are joint large-window, near-resonance asymptotics. Equation (7) supplies an exact finite-window calculation.

For four equal weights and linearly split slopes $(-3,-1,1,3)$, the restart half width at half depth is asymptotically $0.64524894/\sqrt{T}$. Conditioning on success gives $1.00404888/\sqrt{T}$. When two pairs separate linearly and their internal separations are quadratic in detuning, the restart mean passes through a plateau at two and the overall half width is $0.61584398\,T^{-1/4}$. The last exponent refers to the detuning path in Eq. (11).

## Manuscript and figures

- [Seven-page working manuscript](output/pdf/three_dark_states.pdf)
- [Editable LaTeX source](paper/three_dark_states.tex)
- [Linear splitting and temporal interference](paper/figures/return_profiles.pdf)
- [Nested splitting and the two width exponents](paper/figures/nested_widths.pdf) · [PNG preview](paper/figures/nested_widths.png)
- [Numerical verification and figure generation](verify.py) · [Pinned dependencies](requirements.txt)

## Reproduction

Use Python 3.12 in a fresh environment. From the project root run

~~~shell
python -m pip install -r requirements.txt
python -I -B verify.py --figures paper/figures
python -c "from pathlib import Path; Path('output/pdf').mkdir(parents=True, exist_ok=True)"
tectonic --outdir output/pdf paper/three_dark_states.tex
~~~

Run the script without the figure option to perform just the mathematical and numerical checks. The reference build used Python 3.12.5, Tectonic 0.17.0 and the environment variable SOURCE_DATE_EPOCH set to 1796688000. Tectonic can use its standard font and macro cache with the option --only-cached.

The checks compare direct projected-state iteration, scalar quantum renewal and the finite-window matrix identity on 24 systems and 64 cutoffs. They test all three collision geometries with unequal weights, a defective fast block, the conditional-mean fringe, and the recovery of three decay rates from three mean values. A separate 75-digit full-space density calculation reaches a cutoff of 12,345,679,012 by binary composition.

On GitHub Actions the rebuilt manuscript and both vector figures must match the committed text and every rendered pixel at 96 dpi. For the separate PNG preview, the workflow checks the dimensions and reports the pixel differences. It permits a mean change of 0.02 levels per 8-bit channel and at most 0.02% of pixels with a channel change greater than eight levels. The reference Windows build compares all four files byte for byte.

## Citation and licensing

Cite the unsigned manuscript by title using the [manuscript BibTeX](CITATION.bib). GitHub’s **Cite this repository** provides the separate [software citation](CITATION.cff) for the verification code maintained by R1kieL. [Research portfolio](https://github.com/R1kieL)

The manuscript, LaTeX source, original figures and documentation carry [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with attribution to R1kieL. The Python verification and figure-generation code carries the MIT License. [License text](LICENSE)

## Relation to earlier results

The one-mode restart crossover and the higher-drop question originate in work by Yin and collaborators. Thiel and Kessler previously gave the coherent multimode amplitude for the full linear Zeno limit. Wang, Yin and Barkai treated two-dark-state interference. The present note supplies a finite-window law uniform in three independent closing gaps, a subleading fringe in the conditional mean, and a nested-splitting example with two width scales. This is an unsigned, AI-assisted working manuscript awaiting independent review. [One-mode restart](https://doi.org/10.1073/pnas.2402912121) · [Higher-drop question, Section IX](https://doi.org/10.1063/5.0265944) · [Multimode Zeno limit](https://doi.org/10.1103/PhysRevA.102.012218) · [Two-dark-state interference](https://arxiv.org/abs/2607.27045v2)
