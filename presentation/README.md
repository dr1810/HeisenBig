# Final project presentation

| File | Content |
|---|---|
| `Final_Project_Presentation.pptx` | 12 editable 16:9 slides (600 s): native shapes, tables and charts, speaker notes on every slide |
| `Final_Project_Presentation.pdf` | the same deck rendered with LibreOffice Impress (Carlito substitutes Calibri) |
| `Speaker_Script.md` | spoken script with per-slide timing and transitions (generated) |
| `Q_and_A_Preparation.md` | answers to 20+ likely questions, based on the implementation |
| `generate_presentation.py` | builds the PPTX and the script; `--check` compares the PINN/benchmark numbers with `data/processed/pinn` |
| `figures/` | project figures embedded in the deck (copied from `docs/figures/` by the generator) |

Regenerate (python-pptx 1.0.2, pinned in `docker/requirements.txt`):

```bash
python presentation/generate_presentation.py --check
```

PDF (any machine with LibreOffice):

```bash
soffice --headless --convert-to pdf --outdir presentation presentation/Final_Project_Presentation.pptx
```

The nuclear-data numbers are taken from `docs/experiments_report.md`, `docs/bigdata_architecture.md` and the saved
notebook outputs (`notebooks/04`–`10`); their raw run directories are git-ignored and were not on disk when the deck
was built, so `--check` covers only the PINN and benchmark values.

An earlier, shorter deck from phase 4 remains in `docs/presentation/`.
