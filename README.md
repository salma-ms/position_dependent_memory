# Memory kernels from molecular dynamics: position-dependent GLE analysis of Ala9

Code accompanying my work on coarse-grained modelling of protein folding dynamics with a
position-dependent generalized Langevin equation (GLE) and a modified Mori–Zwanzig formalism.
Paper: **https://arxiv.org/abs/2609.28113**



The analysis takes a long molecular dynamics (MD) trajectory of a 1D collective
coordinate `A` (HB4 coordinate of Alanine 9 polypeptide) and extracts the memory kernel Γ(t) that determines the frictional force on the coordinate. In this work we find  Γ(t, A0) conditioned on the position `A0` to study local friction effects. I include in the repository three stages of the analysis:



1. **Conditional mean-square displacement** – MSD of `A` computed only from time
origins where the trajectory sits at `A0`. MD is compared with GLE simulations.
2. **Conditional correlation functions** – ⟨v(0) x(t)⟩, ⟨v(0) v(t)⟩, ⟨v(0) a(t)⟩ and
⟨v(0) j(t)⟩ (x: position, v: velocity, a: acceleration, j: jerk), again conditioned on `A(0) ≈ A0`.
3. **Memory kernel extraction and fitting** – free energy, position-dependent mass
M(A0) and K(A0) from the trajectory, then the kernel Γ(t) from the correlations, and exponential fits giving the total friction γ and memory time τ.



## Repository layout

```
code/
  01\\\_msd.py                  # stage 1: conditional MSD (numba, parallel)
  02\\\_correlations.py         # stage 2: conditional correlations (numba, parallel)
  03\\\_memory\\\_extraction.ipynb     # stage 3: M(A0), K(A0), kernels, fits, plots
figures/

&#x20; ala9\\\_correlations.pdf

&#x20; ala9\\\_mem.pdf

&#x20; ala9\\\_msd\\\_combined.pdf
requirements.txt
```

## Usage

```bash
pip install -r requirements.txt
export ALA9\\\_DATA\\\_DIR=/path/to/trajectories     # default: ./data

python code/01\\\_msd.py -p 10000 -t 0.25         # GLE-simulation MSDs
python code/02\\\_correlations.py --corr cxv      # cxv | cvv | cav | cjv
```

Both scripts write `.npy` files to the working directory, which the notebooks read.

## Data

The MD and GLE trajectories are large (\~10⁹ steps each) and belong to the research
group, so they are **not** included. The scripts expect one 1D `numpy` array per
trajectory: `hb4\\\_<i>.npy` (MD, 5 trajectories) and `ala9\\\_approx\\\_gle\\\_<i>.npy`
(GLE simulations, 15 trajectories). Any 1D time series in these formats can be used.

## Conventions

* Time is in **ps**: the MD time step is 0.001 ps, the GLE simulation time step 0.002 ps.
* Energies are in kJ/mol (k\_BT = 2.494 kJ/mol at 300 K), so mass is in u, since 1 kJ/mol = 1 u nm²/ps².
* A time origin counts as "at `A0`" if `|A − A0|` ≤ 0.005 nm (MSD of the GLE simulations)
or ≤ 0.01 nm (correlation functions). Averages over trajectories are equal-weighted;
trajectories that never visit the window are ignored.

## Requirements

Python ≥ 3.9, see `requirements.txt` (numpy, scipy ≥ 1.12, numba, numba-progress, matplotlib, adjustText).

