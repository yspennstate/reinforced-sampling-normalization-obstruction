# A normalization obstruction for size-biased reinforced sampling under strict condensation

[Paper (PDF)](paper/main.pdf)

Zenodo: [doi:10.5281/zenodo.24728382](https://doi.org/10.5281/zenodo.24728382) (all versions).

Yitzchak Shmalo

Open Problem 9 of Aletti et al. asks for the fluctuations of the sum of the observations in a reinforced sampling
model with innovation probability beta, in the regime where the limiting law condenses at the top of its support.
For every beta in (0,1) we construct an admissible law in the strict condensation regime for which the sum, centred
at its limiting mean q = 1 - beta, has no nondegenerate weak limit under any deterministic positive normalization.
The same construction makes the convergence slower than any prescribed sublinear rate along deterministic times.
The proof uses a law of large numbers for laws with finitely many atoms, an exact coupling bound for two such
processes up to a fixed time, and a sharp upper bound on the finite-law limiting mean. This is a partial, negative
answer: it concerns arbitrary laws, and it leaves open fluctuation limits after an additional additive centring,
random normalizations, and laws with regular tails.

Contents

- `paper/main.tex`, `paper/main.pdf`: the paper.
- `explore.py`: the finite checks of the section on computations. It enumerates sample paths exactly in rational
  arithmetic for small cases and compares them with an independent count recursion, checks the root inequality and
  the two-type formula, the rational Lyapunov identities, the error budgets of the construction over 40 stages, and
  computes a rigorous lower bound for the probability of the first-stage event at n = 576. These checks are not part
  of any proof.
- `checks/results.json`: its output.

The script needs Python 3 with `numpy` and `mpmath`. Run `python explore.py`; it rewrites `checks/results.json`
and takes about fifteen seconds.
