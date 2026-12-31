# tms-afm-sim

[![tests](https://github.com/soumalya-p/tms-afm-sim/actions/workflows/tests.yml/badge.svg)](https://github.com/soumalya-p/tms-afm-sim/actions/workflows/tests.yml)

**Can an atomic force microscope tell the shapes of one flexible enzyme apart?** This pipeline answers that by simulation, before any microscope time is spent.

Methionine synthase is a B12-dependent enzyme with five modules that rearrange as it works. Crystal structures of the *Thermus thermophilus* enzyme (tMS) show six arrangements. The pipeline takes them from the Protein Data Bank, builds 2,400 full-length models, simulates how each would look under an AFM, and tests how well the six can be told apart.

![Three models of methionine synthase and their simulated AFM images](results/overview.png)

*Three of the 2,400 models, lying flat. Top: the structure, coloured by module. Middle: simulated in air, dried onto the surface, with settings tuned to a real image. Bottom: an assumed best case in liquid with a sharp tip.*

## What it shows

| Question | Air | Liquid (assumed settings) | Chance |
| --- | --- | --- | --- |
| Which of 6 conformations is this particle? | 23% correct | 32% | 17% |
| Which of 3 overall shapes? | 44% | 53% | 33% |
| Is the Act module docked or free? | 62% | 70% | 50% |

- **One particle is not enough.** Even with ideal liquid settings, two out of three particles are assigned to the wrong conformation.
- **Many particles can show a large change.** If every molecule went from Hcy-on to Cap-on, about 50 particles per condition would be enough in air. If only 30% did, it would take more than 300 in air, or a little over 100 in liquid (80% chance of detection).
- **Some changes stay hidden.** Hcy-on and pre-Hcy-on cannot be told apart in air, even with 1,000 particles.

![Chance of detecting a change against the number of particles, in air](results/air/power.png)

*Air settings. Lines are averages over 20 random splits of the models, bands run from the lowest to the highest split, and the grey line marks 80%.*

**Status: experimental.** These are simulations, not yet validated against molecules locked in a known conformation. Read [LIMITATIONS.md](LIMITATIONS.md) before using the numbers.

## Run it

Needs Python 3.10 or later.

```bash
git clone https://github.com/soumalya-p/tms-afm-sim
cd tms-afm-sim
pip install -e .

# check the installation (under a minute; far too small for conclusions)
tms-afm run --quick --imaging config/air_calibrated.yaml --out runs/quick

# repeat the published statistics from the saved particles (seconds)
tms-afm analyse results/air/particles.csv.gz --out runs/air_stats

# everything from scratch (about half an hour on 2 cores, 1.7 GB of models)
tms-afm run --imaging config/air_calibrated.yaml --out runs/air
```

To try other imaging conditions, copy a file in `config/` and change the pixel size, tip radius or noise.

## How it works

1. **Build** full-length models. The Act module hangs on a flexible linker, so it is placed in 400 allowed positions per conformation.
2. **Simulate** the image: random landing, drying, a tip of realistic size, the real pixel size, and noise.
3. **Measure** each particle with eight numbers, such as height, area and volume.
4. **Test** a classifier on models it has never seen, and estimate how many particles an experiment needs.

[docs/how_it_works.md](docs/how_it_works.md) explains each step and why it is done that way.

## How it was checked

- The simulated image of a ball under a round tip matches the exact formula.
- The statistics score at chance when there is no difference to find.
- The published tables are rebuilt from the published particles in the test suite.
- The rebuilt pipeline was compared with the original scripts: same models, same measurements and same accuracy from the same input.

Run the checks with `pip install -e ".[dev]"` and `pytest`.

## Related tools

This is the analysis behind one study, not a general AFM package. To simulate or fit AFM images of other proteins, start with [BioAFMviewer](https://doi.org/10.1371/journal.pcbi.1008444).

## Sources

- **Structures:** PDB [8SSC](https://www.rcsb.org/structure/8SSC), [9CBO](https://www.rcsb.org/structure/9CBO), [9CBP](https://www.rcsb.org/structure/9CBP), [9CBQ](https://www.rcsb.org/structure/9CBQ), [9CBR](https://www.rcsb.org/structure/9CBR). The versions used are listed in `config/tms.yaml`.
- **Tip model:** Villarrubia, *J. Res. NIST* 102, 425 (1997), [doi:10.6028/jres.102.030](https://doi.org/10.6028/jres.102.030).

## Author

Soumalya Pramanik, Department of Chemistry, University of Michigan. The code was written with AI assistance (Claude, Anthropic). Released under the [MIT licence](LICENSE).
