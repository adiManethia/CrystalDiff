# CrystalDiff: an E(3)-equivariant denoising model for perovskite units, with a live 3D demo

**Live demo:** [cryst-diff.streamlit.app](https://cryst-diff.streamlit.app)

A small, self-contained project: an E(n)-equivariant graph neural network (EGNN), written from
scratch in PyTorch, learns to turn random 3D points into the 5-atom unit of an ABO3 perovskite
(A, Ti, O, O, O). Training data come straight from the Materials Project, and a Streamlit app
lets you run the denoising interactively and inspect the result in 3D.

This was my first generative model for materials. My follow-up project,
[flow-matching-from-scratch](https://github.com/adiManethia/flow-matching-from-scratch),
addresses the limitations listed below (periodic cells, property conditioning, quantitative
benchmarks against published models).

![Noise to structure](result_plot.png)

## What it does

1. **Data** (`src/data_loader.py`): queries the Materials Project API for stable materials with
   exactly 5 sites and keeps formulas containing "O3" (ABO3 perovskites). Stores atomic numbers
   and Cartesian coordinates, centred at the origin.
2. **Model** (`src/layers.py`, `src/model.py`): an EGNN. Each layer builds edge messages from the
   two atoms' features and their squared distance (rotation invariant), updates positions along
   the relative vectors x_i − x_j weighted by those messages, and updates atom features. Rotating
   or translating the input rotates or translates the output in the same way.
   `check_invariant.py` tests this numerically.
3. **Training** (`train.py`): adds Gaussian noise of random strength t to real positions and
   trains the network to predict the clean positions (mean squared error), conditioned on the
   atom types and t.
4. **Generation** (`generate.py`): starts from random positions and runs 50 steps, each moving the
   atoms 10% of the way towards the model's prediction of the clean structure. Writes `.xyz`
   files of the trajectory.
5. **Checks**: `validate.py` reports the shortest and average Ti–O distances of a generated
   structure; `analysis.py` compares the pair-distance distribution of a generated BaTiO3 unit
   with that of random points (`rdf_analysis.png`).
6. **App** (`app.py`): choose the A-site cation (Ca, Sr, Ba, Pb), the number of steps and the
   initial noise level; watch the denoising and view the result with py3Dmol, including the
   average Ti–O distance.

## Results

![Pair-distance analysis](rdf_analysis.png)

- Generated units have no atom pairs closer than about 1.5 Å, unlike random points.
- The first peak of the pair-distance distribution lies near 1.9 Å, close to the Ti–O bond
  length in titanate perovskites (about 1.95 Å in cubic SrTiO3).

These are qualitative checks on single generated structures, not a benchmark (see Limitations).

## Limitations (and what I would do differently)

- **Not periodic.** Structures are isolated 5-atom clusters in Cartesian space, with no unit cell
  or periodic images. A real crystal needs a lattice and fractional coordinates on a torus, so
  the pair distances here describe one unit, not long-range order.
- **No property conditioning.** The model is conditioned on atom types and noise level only;
  it does not take a target property such as the band gap.
- **Simplified diffusion.** There is no noise schedule or stochastic reverse process; generation
  is a deterministic sequence of partial steps towards the predicted clean structure, closer to
  iterative denoising than to a full DDPM.
- **No quantitative evaluation.** There is no held-out test set, match rate or baseline, and the
  generated compositions (e.g. SrTiO3, BaTiO3) are likely in the training data, so
  generalisation is not measured.
- **Small-scale training.** One structure per training step; the time embedding is shared across
  the batch, so batched training would need a fix.
- The Ti–O "physically valid" badge in the app is a bond-length heuristic, not a stability check.

## Usage

```bash
git clone https://github.com/adiManethia/CrystalDiff.git
cd CrystalDiff
pip install -r requirements.txt

# Materials Project API key in a .env file:  MPI_API_KEY=...
python src/data_loader.py   # download the dataset (a copy is included in data/)
python train.py             # train (weights included as model_weights.pth)
python generate.py          # generate SrTiO3, writes gen_step_*.xyz and gen_final.xyz
python validate.py          # Ti-O distances of gen_final.xyz
python visualize.py         # result_plot.png
python analysis.py          # rdf_analysis.png
streamlit run app.py        # the interactive demo
```

## References

1. V. G. Satorras, E. Hoogeboom, M. Welling. *E(n) Equivariant Graph Neural Networks.* ICML 2021.
2. T. Xie et al. *Crystal Diffusion Variational Autoencoder for Periodic Material Generation.* ICLR 2022.
3. A. Merchant et al. *Scaling deep learning for materials discovery.* Nature 2023.

## License

MIT
