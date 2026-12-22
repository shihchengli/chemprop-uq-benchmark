# Data kept in the repository

## `chembl_hepatocyte_clearance_rat_human.csv`

An extract of **ChEMBL release 37**: every activity record of two assays of
AstraZeneca's deposition CHEMBL3301361, with ChEMBL molecule ids preserved:

- [CHEMBL3301371](https://www.ebi.ac.uk/chembl/assay_report_card/CHEMBL3301371/),
  intrinsic clearance in rat hepatocytes (837 rows);
- [CHEMBL3301372](https://www.ebi.ac.uk/chembl/assay_report_card/CHEMBL3301372/),
  intrinsic clearance in human hepatocytes (408 rows).

The column `assay_chembl_id` says which is which. Rows whose
`standard_relation` is `<` or `>` are censored at the assay limits.

**License.** ChEMBL data is distributed under the
[Creative Commons Attribution-ShareAlike 3.0 Unported](https://creativecommons.org/licenses/by-sa/3.0/)
license. This extract, and the cleaned `clearance` dataset derived from it, are
distributed under the same license.

**Attribution.** As requested by ChEMBL:

> Mendez D, Gaulton A, Bento AP, Chambers J, De Veij M, Félix E, Magariños MP,
> Mosquera JF, Mutowo P, Nowotka M, Gordillo-Marañón M, Hunter F, Junco L,
> Mugumbate G, Rodriguez-Lopez M, Atkinson F, Bosc N, Radoux CJ,
> Segura-Cabrera A, Hersey A, Leach AR. ChEMBL: towards direct deposition of
> bioassay data. *Nucleic Acids Res.* 2019, 47(D1), D930–D940.
> doi:10.1093/nar/gky1075

**How it was produced, and how to check it.** `uv run uqbench verify-chembl`
re-derives the extract from ChEMBL and compares it byte for byte. It uses the
ChEMBL web API, and refuses to if the API is serving a release other than 37.
In that case `uv run uqbench verify-chembl --from-dump` checks against the
archived ChEMBL 37 SQLite dump (a 5.8 GB download).

## `stokes_ecoli_growth_inhibition.csv` and `broad_drug_repurposing_hub_162.csv`

Extracts of the supplementary tables of Stokes et al., *A Deep Learning Approach to Antibiotic
Discovery*, Cell 2020, 180, 688
([doi:10.1016/j.cell.2020.01.021](https://doi.org/10.1016/j.cell.2020.01.021)):

- `stokes_ecoli_growth_inhibition.csv`: Table S1B, the 2,335 molecules with the growth inhibition
  of *Escherichia coli* (`Mean_Inhibition`, OD600) used to train the model of the paper. Every row,
  with the columns in another order.
- `broad_drug_repurposing_hub_162.csv`: the 162 rows of Table S2B (Drug Repurposing Hub molecules
  ranked by the prediction score of that model) that have a measured `Mean_Inhibition`, with the
  Hub identifier and structure and the `ClinTox` column of the table. The structures are those of
  the Hub's sample annotation of 2018-09-07.

`uv run uqbench verify-stokes` rebuilds both files from the supplementary workbooks and compares
them cell by cell, and `uv run uqbench verify-hub` checks the structures against the Hub (see the
main README). `Mean_Inhibition` agrees to 1e-12 (the digits are written differently). The file has
`ClinTox` rounded, to 9 decimals or to 3 significant digits, so it agrees to 1e-9 plus 0.5% of the value.

**License.** The terms under which the supplementary tables of the paper may be redistributed have
not been checked. The workbooks themselves are not in the repository.
