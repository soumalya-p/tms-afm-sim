# Limitations

**This is simulation. It has not been validated against tMS molecules locked in a known conformation.** The tests show the code does what it says. They do not show that real particles behave this way.

## What the results do not cover

- **Upper bounds.** Real data add variation between preparations, aggregates, merged neighbours, scan streaks and tip wear. Real experiments will do worse than the power curves suggest.
- **One crystal core per conformation.** All models of a state share the same core and differ only in where the Act module sits. The classifier is never tested on a new core.
- **Rigid molecules, random landing.** Modules do not bend, and the surface has no preferred side. The linker before Act (residues 873-896), two loops of 8SSC and the purification tag are left out.
- **Simple measurements.** Particles are described by eight numbers. A method that uses the whole image might do better, above all in liquid.

## Settings to treat with care

- **Air settings are provisional.** Drying factor, tip radius and noise were tuned to one unpublished image. The fit included particles larger than one tMS, so the first two are probably too large for single molecules.
- **Liquid settings are assumed.** None has been measured.
- **Drying factor.** With `drying_mode: atoms`, atom centres are squeezed but atom radii are not. In a check on the Hcy-on structure, a factor of 0.20 left 23% of the height. The air settings were tuned in this mode. Use `drying_mode: surface` for an exact ratio, and retune the factor if you do.
- **Grid spacing.** In the same check (40 orientations, against a 0.125 nm grid), the 0.5 nm grid gave heights 2% low and volumes 4% low, with no typical change in diameter. A 0.25 nm grid cut both to about 1% and ran about 15 times slower.

## Assignments

- **Cap-on is an interpretation.** PDB entry 9CBO is titled pre-Fol-on. It holds two arrangements, and we read chains D and F as Cap-on.
- **Shape groups** (compact, intermediate, elongated) are our own.
- **Changing entries.** Authors can replace PDB coordinates. The code warns when an entry is newer than the version used here.
