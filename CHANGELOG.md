# Changelog

## Unreleased

- New algorithm visualiser (`site/algorithms.html`): step-by-step SMO training of an RBF SVM with
  maximal-violating-pair selection, live decision function, support vectors, KKT gap and dual objective
  trace; random Fourier features and Nyström approximations of the kernel matrix with error-vs-size curves.
  Every control retrains immediately. The SMO solver matches scikit-learn's `SVC` (same support vectors,
  decision values within the 10⁻³ tolerance).
- The three pages show a picture when the link is shared; code comments and status labels have more contrast,
  and formulas, code and tables that scroll can be moved with the arrow keys.

## 1.0.0

- New `rbf_kernel` Python package: `rbf_kernel`, `pairwise_sq_dists`, `gamma_scale`, `median_heuristic_gamma`,
  `sigma_to_gamma` / `gamma_to_sigma`, `KernelRidgeRBF`, `RandomFourierFeatures`, `NystroemRBF`,
  `make_rbf_svc`, `tune_rbf_svc`, `gamma_grid` and optional plotting helpers.
- Test suite checking results against scikit-learn.
- Five runnable examples, including reproducible breast cancer and digits case studies.
- Rebuilt website: kernel profile, draggable similarity map, live kernel classifier playground
  with leave-one-out accuracy, tuning guide, light/dark themes, mobile layout.
- Site moved to `site/`; case studies page cleaned up (removed broken `/_sdk/` and injected scripts).
- CI (lint, tests on Python 3.11–3.13, example smoke tests), MIT license, contributing guide, issue templates.
