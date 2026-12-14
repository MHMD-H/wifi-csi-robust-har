"""Update and execute the canonical dataset notebook without nbconvert."""

import contextlib
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

NOTEBOOK = Path("notebooks/01_dataset_exploration.ipynb")


def set_source(cell, source):
    cell["source"] = source.splitlines(keepends=True)


def main():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    set_source(cells[0], """# REQ-01: Wallhack1.8k dataset exploration and Phase 2 audit

Run from the repository root with `python -m scripts.refresh_phase2_notebook`.
All data under `data/raw/` is read-only. The audit scans all 737,281 CSI rows and all 1,822 PNGs.
The source/target roles come from the independently validated raw-window manifest; supplied PNG split labels are inspected only.
""")
    set_source(cells[2], """## Exhaustive CSV audit

Validate all columns for missing/empty values and every 256-sample CSI payload. Record the exact zero-based packet indices of timestamp reversals and anomalous payloads. A 128-value payload still contains the selected 52 L-LTF subcarriers but differs from the expected 256-value format.
""")
    set_source(cells[3], """from src.wifi_csi_har.data.validation import audit_dataset

audit = audit_dataset()
raw = pd.DataFrame([dict(domain=r['domain'], recording=r['recording'], cls=r['class'],
                         packets=r['packets'], **r['issues']) for r in audit['recordings']]).fillna(0)
print('Full raw audit:', audit['totals'])
print(raw.groupby('domain').agg(recordings=('recording','size'), packets=('packets','sum')).to_string())
print('Anomalous recordings:')
for r in audit['recordings']:
    if r['issues']:
        print(r['domain'], r['recording'], r['issues'], r['examples'], r['reversals'])
""")
    set_source(cells[12], """## Provenance and interval overlap

The total physical PNG count equals the number of complete 400-packet raw windows, and every domain has an unlabeled `102.png`. These are clues, not a verified mapping. The supplied PNG-to-recording and packet-boundary provenance is unresolved; do not use their train/validation/test files as leakage-safe partitions. See `docs/phase1_provenance_and_splits.md` for the raw-window protocol and its limitations.
""")
    set_source(cells[13], """import json
from src.wifi_csi_har.data.splits import validate_manifest, role_for_window

manifest = json.loads((ROOT / 'configs/wallhack_raw_splits_v1.json').read_text(encoding='utf-8'))
checks = validate_manifest(manifest)
print('Raw-window manifest:', checks['windows'], 'windows,', checks['recordings'], 'recordings')
print('Duplicates:', checks['duplicate_payload_windows'])
for transfer, counts in checks['transfer_class_counts'].items():
    print(transfer, counts)
print('PNG provenance: unverified; supplied image split labels are inspection-only.')
""")
    set_source(cells[14], """## Audit summary and published-count comparison

The Wallhack1.8k Zenodo version 1.0.2 description lists 1,806 spectrograms; this local copy has 1,818 labeled PNGs and 1,822 physical files. The archive version and reason for this difference are unverified. Exact pixel equality does not establish interval independence. The four short CSI payloads have 128 numbers, enough for the selected 52 L-LTF subcarriers, but not the expected 256. The three timestamp reversals have the signature of signed 32-bit wraparound; raw ordering, not naive signed timestamp sort, defines packet boundaries.
""")
    set_source(cells[15], """published = {'LOS/BQ': (149,154,155), 'LOS/PIFA': (149,160,152),
             'NLOS/BQ': (148,150,152), 'NLOS/PIFA': (143,147,147)}
comparison = []
for item in audit['images']:
    observed = tuple(sum(item['balances'][split][str(cls)] for split in SPLITS) for cls in CLASSES)
    expected = published[item['domain']]
    comparison.append([item['domain'], *observed, *expected,
                       sum(observed)-sum(expected), item['png_files'], item['unlabeled_pngs']])
print(pd.DataFrame(comparison, columns=['domain','local_0','local_1','local_2',
    'Zenodo_0','Zenodo_1','Zenodo_2','labeled_delta','physical_PNGs','unlabeled']).to_string(index=False))
print('All rows / all PNGs:', audit['totals'])
print('Timestamp wrap candidates (zero-based packet boundaries):')
for item in audit['recordings']:
    for reversal in item['reversals']:
        print(item['domain'], item['recording'], reversal,
              'delta after +2**32:', reversal['difference'] + 2**32)
print('Source split verification:', checks['transfer_class_counts'])
""")

    # Execute every code cell in order. Preserve text and regenerated figures.
    namespace = {"__name__": "__main__"}
    execution_count = 0
    for index, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        execution_count += 1
        captured = io.StringIO()
        try:
            with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
                exec(compile("".join(cell["source"]), f"notebook cell {index}", "exec"), namespace)
        except Exception:
            import traceback
            traceback.print_exc(file=captured)
            raise RuntimeError(f"Notebook execution failed in cell {index}: {captured.getvalue()[-1500:]}")
        outputs = []
        if captured.getvalue():
            outputs.append({"output_type": "stream", "name": "stdout",
                            "text": captured.getvalue().splitlines(keepends=True)})
        if index in (10, 11):
            figure_path = Path("outputs") / ("phase2_raw_windows.png" if index == 10 else
                                              "phase2_supplied_png_examples.png")
            figure_path.parent.mkdir(exist_ok=True)
            namespace["fig"].savefig(figure_path, format="png", dpi=100)
            outputs.append({"output_type": "stream", "name": "stdout",
                            "text": [f"Saved figure: {figure_path} (ignored by Git)\n"]})
            import matplotlib.pyplot as plt
            plt.close(namespace["fig"])
        cell["execution_count"] = execution_count
        cell["outputs"] = outputs
        print(f"Executed notebook cell {index}: {len(outputs)} outputs", flush=True)
    NOTEBOOK.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
