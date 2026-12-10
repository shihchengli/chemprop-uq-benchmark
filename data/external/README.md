# Data kept in the repository

## `chembl_CHEMBL3301371_rat_hepatocyte_clearance.csv`

An extract of **ChEMBL release 37**: every activity record of assay
[CHEMBL3301371](https://www.ebi.ac.uk/chembl/assay_report_card/CHEMBL3301371/)
(AstraZeneca, intrinsic clearance in rat hepatocytes; part of deposition
CHEMBL3301361), with ChEMBL molecule ids preserved. Rows whose
`standard_relation` is `<` or `>` are censored at the assay limits (3 and 150).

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
