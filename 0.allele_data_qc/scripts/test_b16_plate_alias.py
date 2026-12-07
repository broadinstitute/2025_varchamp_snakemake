"""Regression checks for the auxiliary B16 plate-name correction; no workflow runs."""
import ast
import csv
import json
from pathlib import Path
import unittest

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OLD = 'B16A1A2P1_R2'
NEW = 'B16A1A2P1_R1'


class B16PlateAliasTests(unittest.TestCase):
    def test_corrected_maps_and_combined_metadata(self):
        for batch in (15, 16):
            relative = f'2025_03_17_Batch_{batch}/platemap/B{batch}A1A2P1_R1.txt'
            for base in ('0.allele_data_qc/outputs/corrected_platemaps',
                         '2.snakemake_pipeline/inputs/metadata/platemaps'):
                with (ROOT / base / relative).open() as stream:
                    rows = list(csv.DictReader(stream, delimiter='\t'))
                self.assertEqual(len(rows), 323)
                self.assertEqual(len({r['well_position'] for r in rows}), 323)
                self.assertEqual({r['imaging_plate_R2'] for r in rows}, {NEW})
                self.assertEqual({r['plate_map_name'] for r in rows}, {Path(relative).stem})
        directory = ROOT / '2.snakemake_pipeline/inputs/metadata'
        with (directory / 'oneperc_platemaps.tsv').open() as stream:
            rows = list(csv.DictReader(stream, delimiter='\t'))
        paired = [r for r in rows if r['imaging_plate_R1'] == 'B15A1A2P1_R1']
        self.assertEqual(len(paired), 646)
        self.assertEqual({r['imaging_plate_R2'] for r in paired}, {NEW})
        with (directory / 'platemaps/2025_03_17_Batch_16/barcode_platemap.csv').open() as stream:
            links = list(csv.DictReader(stream))
        self.assertEqual(len(links), 4)
        self.assertEqual({r['Plate_Map_Name'] for r in links}, {NEW})

    def test_actual_exporter_correction_is_scoped_and_idempotent(self):
        notebook = json.loads((ROOT / '0.allele_data_qc/scripts/1_allele_seq_confirmation.ipynb').read_text())
        guards = [node for cell in notebook['cells'] if cell['cell_type'] == 'code'
                  for node in ast.walk(ast.parse(''.join(cell['source'])))
                  if isinstance(node, ast.If) and '2025_03_17_Batch_15' in ast.dump(node.test)]
        self.assertEqual(len(guards), 1)
        code = compile(ast.Module(body=guards, type_ignores=[]), '<exporter-plate-alias>', 'exec')
        for batch in (15, 16, 18):
            frame = pl.DataFrame({'imaging_plate_R2': [OLD, NEW, 'other'],
                                  'gene_allele': ['G', 'G_Ala1Val', 'H']})
            state = {'pl': pl, 'batch_dir': f'2025_03_17_Batch_{batch}', 'plate_map_df': frame}
            exec(code, state)
            expected = [NEW, NEW, 'other'] if batch in (15, 16) else [OLD, NEW, 'other']
            self.assertEqual(state['plate_map_df']['imaging_plate_R2'].to_list(), expected)
            self.assertEqual(state['plate_map_df']['gene_allele'].to_list(), frame['gene_allele'].to_list())
            first = state['plate_map_df'].to_dicts()
            exec(code, state)
            self.assertEqual(state['plate_map_df'].to_dicts(), first)


if __name__ == '__main__':
    unittest.main()
