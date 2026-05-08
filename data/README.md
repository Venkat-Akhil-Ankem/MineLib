# data/

## Directory Structure

```
data/
├── raw/           ← MineLib .upit / .cpit / .pcpsp files go here
├── processed/     ← Parsed JSON block models (auto-generated)
└── instances/     ← Small hand-crafted synthetic test instances
```

## Downloading MineLib Data

Run the download script:

```bash
python scripts/download_data.py --instance all
```

Or download manually from:
👉 https://mansci-web.uai.cl/minelib/Datasets.xhtml

Place `.upit`, `.cpit`, and `.pcpsp` files into `data/raw/`.

## File Format Notes

MineLib files use a plain-text format:
- First line: `n_blocks  n_precedences  [n_periods  n_destinations]`
- Block lines: `block_id  value  [x  y  z  tonnage  grade ...]`
- Precedence lines: `predecessor_id  block_id`
- Resource constraint lines (PCPSP only): lower/upper bounds per period

See `docs/problem_formulations.md` for full format details.

## Git Note

`data/raw/` and `data/processed/` are excluded from git (large files).
`data/instances/` with small toy instances can be committed.
