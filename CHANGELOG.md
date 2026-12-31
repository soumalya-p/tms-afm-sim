# Changelog

## 0.1.0

First release, status: experimental.

- One shared simulator replaces three copies in the earlier scripts, and gives the same numbers.
- The base model, first built by hand in PyMOL, is now built in code (9,031 atoms, within 0.001 Å).
- Particle tables are written in a fixed order. Before, the order depended on which worker finished first, which could change the cross-validation folds from run to run.
- PDB entry versions are recorded and checked. 9CBQ was replaced on 2026-11-18, so Fol-on models differ slightly from those built before that date.
- The power analysis is averaged over 20 random splits of the models and reports the spread. It used one split before, and the answer could move by 0.1 or more.
