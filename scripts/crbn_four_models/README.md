# Four mechanical conditions for DDB1

Download **CRBN_DDB1_v1.zip** from [the versioned release](https://github.com/kangk1204/CRBN_soft/releases/tag/ddb1-v1.0.0). The GitHub source archive alone has no inputs. Check the ZIP hash against SHA256SUMS.txt. Extract it into an empty directory. From the directory containing CRBN_DDB1_v1, use a fresh Python 3.12 environment:

```sh
python -m venv env
# Activate env (Windows: env\Scripts\Activate.ps1, POSIX: source env/bin/activate)
python -m pip install -r CRBN_DDB1_v1/code/requirements.txt
python -B -X utf8 CRBN_DDB1_v1/code/reproduce.py CRBN_DDB1_v1 results
```

After installation the run is offline. Use a new output directory for each run. Allow a few GB of RAM. The corresponding Git script scripts/crbn_four_models/reproduce.py accepts the same arguments. Do not use Python optimization flags. The first step checks the complete input manifest, including the reference outputs, before any arithmetic. Only the validation step uses reference outcomes for comparison.

- **prepare.py** reads six mmCIF snapshots and the aligned 70-conformer reference with pickle disabled. It derives the unit axis from five open and 65 closed CRBN traces. It fits 269 shared Cα sites to the matching historical conformer, or to the historical mean for 9SVI. This is a known reference direction, not prospective ligand prediction.
- **solver.py** computes directional compliance C, mean core compliance M (trace divided by 801) and S = C/M. F fixes DDB1, R allows only its six rigid motions, I excludes just those motions, and U allows both. CRBN alone is not I. All four retain the same interface. The additional mapped CRBN sites relax in the expanded selection.
- **crosscheck.py** independently assembles a Cartesian Hessian and solves the joint system with equality constraints at 15 Å, uniform weighting and expanded coverage. This checks all four models for all six structures. It shares coordinates and the reference axis, not the reduced solver. This is numerical verification, not a second experiment.
- **validate.py** compares 168 rows (504 values), all 42 paired summaries and the 24 primary joint solves. Absolute and relative tolerances are 1e-7. The verification and completion JSON files link the outputs to their inputs. No result is selected by sign.

## Reading the output

In results/comparisons.csv compare rigid with internal_only at expanded, 15, uniform. The remaining settings vary the cutoff (13/15/18 Å) and weighting (uniform or inverse square). For 9SVI the original core-only selection is also included. The 42 settings are not independent experimental replicates. For apo structures 8CVP, 8D7X and 8D7Y from one study, S was higher under R than I. The separate ligand-bound ΔBPB example 9SVI has S of 35.90 versus 30.34. The 86.8–91.4% values are 100 ln(R/F) / ln(U/F) for the apo examples. Reversing the order gives 100 ln(U/I) / ln(U/F). A share is left blank for a negative step or negligible total gain. These are mathematical comparisons, not motion fractions.

The three apo rows in Figure 2 use F, R and U. The I comparison is in the four-condition output. Plots are regenerated from the supplied panel tables and reference data and checked against 35 source tables. The contact, assay, rotation and density-fit records are archived context. This command does not re-fit experimental maps, infer ligand effects or regenerate all prior contact calculations. For the separate five-structure comparison including **isolated** CRBN (240 rows and 480 rotation controls), see [R1.1.1](https://github.com/kangk1204/CRBN_soft/releases/tag/data-r1.1.1-20261118).

Code: MIT. Original data and curation: CC BY 4.0 where rights are held. PDB and other third-party material retain their own terms. See the release's rights directory and SOURCE.md.
