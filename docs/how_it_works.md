# How it works

Four steps, each in one short file under `src/afmsim/`.

## 1. Build the molecules (`models.py`)

Methionine synthase has five modules: Hcy, Fol, Cap, Cob and Act. Crystal structures show six arrangements of them, but only 8SSC contains the whole protein.

1. **Base model.** 8SSC lacks residues 1-36. Residues 1-35 come from 9CBP, after superposing the two on the Fol module.
2. **One core per conformation** (residues up to 872). Three crystals lack the Hcy module, so it is added from the base model, again superposed on Fol.
3. **Act positions.** Act hangs on a flexible linker, and only 8SSC shows where it sits. It is therefore placed at random, within reach of the linker and without clashes: 200 times touching the core and 200 times free, per conformation.

This gives 6 × 2 × 200 = 2,400 models.

## 2. Simulate the image (`imaging.py`)

1. The molecule lands in a random orientation.
2. Its top surface is computed from atoms drawn as hard spheres. For air imaging, heights are squeezed to mimic drying.
3. The tip is dragged over the surface. An AFM records where the tip *touches*, not the surface itself, so a blunt tip widens everything. Mathematically this is a grey-scale dilation (Villarrubia 1997).
4. The image is reduced to the real pixel size, and noise is added.

## 3. Measure the particle (`imaging.py`)

Pixels above a threshold form the particle. Eight numbers describe it: height, area, equivalent diameter, smallest and largest width, aspect ratio, volume and number of lobes. Particles that are too small or too low are dropped, as they would be in a real image.

## 4. Ask whether conformations can be told apart (`separability.py`)

- **Classifier.** Linear discriminant analysis: simple, fast and easy to inspect.
- **Fair testing.** Five-fold cross-validation, split by *model* and not by particle. Twenty views of one model are not independent. If some were used for training and others for testing, the score would be inflated.
- **Error bars.** 95% intervals come from resampling models, for the same reason.
- **Power.** Pretend experiments draw *n* particles per condition and count how often a Mann-Whitney test sees the change. The result is averaged over 20 random splits of the models, because one split alone can be lucky or unlucky.

## Why the runs repeat exactly

Every random number has a fixed seed. For the simulation the seed comes from the model's file name, so any subset gives the same particles as the full run.
