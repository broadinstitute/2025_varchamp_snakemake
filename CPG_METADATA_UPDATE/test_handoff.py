import unittest
import hashlib
import json
from pathlib import Path
from prepare_handoff import BATCHES, PM, PREFIX, canonical_case, clean, table


class HandoffTests(unittest.TestCase):
    def test_case_only_no_position_or_gene_inference(self):
        self.assertEqual(canonical_case('GBA_ALA215ASP'), 'GBA_Ala215Asp')
        self.assertEqual(canonical_case('GBA_TRP179TER'), 'GBA_Trp179Ter')
        for name in ['USP10_Thr509Arg', 'USP10_Thr513Arg', 'GBA1', 'X_Thr243IIe', 'X_Arg1del']:
            self.assertEqual(canonical_case(name), name)

    def test_preserves_usp10_and_distinct_wells_while_retiring_conflicts(self):
        raw = b'plate_map_name\twell_position\tsymbol\tgene_allele\tnode_type\taa_change\nP\tA01\tGBA\tGBA_ALA215ASP\tallele\tALA215ASP\nP\tB01\tGBA\tGBA_Ala215Asp\tallele\tAla215Asp\nP\tG13\tUSP10\tUSP10_Thr513Arg\tallele\tThr509Arg\n'
        output, removed, changes, quarantine = clean(raw, 18)
        fields, rows = table(output)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[-1]['gene_allele'], 'USP10_Thr513Arg')
        self.assertEqual(len(changes), 1)
        self.assertEqual(removed, ['aa_change'])
        self.assertEqual(quarantine, [])
        self.assertEqual(clean(output, 18)[0], output)

    def test_only_exact_unassigned_template_rows_can_be_quarantined(self):
        raw = b'plate_map_name\twell_position\tsymbol\tgene_allele\tnode_type\tdest_plate\tdest_well\nP\tK11\t\t\t\tPIGN_GREGOR_Y2H_P01\tF06\nP\t\t\t\t\tPIGN_GREGOR_Y2H_P02\tF06\nP\t\t\t\t\tPIGN_GREGOR_Y2H_P03\tF06\n'
        output, _, _, quarantine = clean(raw, 20)
        self.assertEqual(len(table(output)[1]), 1)
        self.assertEqual(len(quarantine), 2)
        self.assertEqual(clean(output, 20)[0], output)
        with self.assertRaises(ValueError):
            clean(raw.replace(b'PIGN_GREGOR_Y2H_P03', b'unknown_plate'), 20)

    def test_b16_auxiliary_alias_only_and_idempotent(self):
        raw = b'plate_map_name\twell_position\tsymbol\tgene_allele\tnode_type\timaging_plate_R2\nP\tA01\tG\tG\tdisease_wt\tB16A1A2P1_R2\n'
        for batch in (15, 16):
            output, removed, changes, quarantine = clean(raw, batch)
            self.assertEqual(output, raw.replace(b'B16A1A2P1_R2', b'B16A1A2P1_R1'))
            self.assertEqual(removed, [])
            self.assertEqual(quarantine, [])
            self.assertEqual([c['column'] for c in changes], ['imaging_plate_R2'])
            self.assertEqual(clean(output, batch)[0], output)
            with self.assertRaises(ValueError):
                clean(raw.replace(b'B16A1A2P1_R2', b'unknown'), batch)
        self.assertEqual(clean(raw, 18)[0], raw)

    def test_sealed_real_payload(self):
        root = Path(__file__).resolve().parents[1]
        manifest_path = root / 'CPG_METADATA_UPDATE/manifest.json'
        if not manifest_path.exists():
            self.skipTest('Run preparation before the real-payload integration check')
        manifest = json.loads(manifest_path.read_text())
        objects = manifest['objects']
        self.assertEqual(len(objects), 34)
        self.assertEqual(len({x['path'] for x in objects}), 34)
        self.assertEqual(set(x['batch'] for x in objects), set(BATCHES))
        row_count = 0
        barcode_ids = []
        for obj in objects:
            relative = Path(obj['path']).relative_to(PM)
            data = (root / obj['path']).read_bytes()
            source = (root / 'CPG_METADATA_UPDATE/evidence/source_before' / relative).read_bytes()
            remote = (root / 'CPG_METADATA_UPDATE/evidence/remote_before' / relative).read_bytes()
            self.assertEqual(obj['s3_key'], PREFIX + relative.as_posix())
            for content, expected in [(data, obj['proposed_sha256']), (source, obj['source_sha256']), (remote, obj['remote']['sha256'])]:
                self.assertEqual(hashlib.sha256(content).hexdigest(), expected)
            if obj['path'].endswith('.txt'):
                self.assertEqual(clean(source, obj['batch'])[0], data)
                self.assertEqual(clean(data, obj['batch'])[0], data)
                _, rows = table(data)
                self.assertEqual({r['plate_map_name'] for r in rows}, {relative.stem})
                row_count += len(rows)
            else:
                _, rows = table(data, ',')
                barcode_ids.extend(r['Assay_Plate_Barcode'] for r in rows)
                diff = obj['remote_diff']
                for field in ['removed_columns', 'added_columns', 'changed_retained_cells', 'removed_rows', 'added_rows']:
                    self.assertEqual(diff[field], [])
            if obj['batch'] in (15, 16) and obj['path'].endswith('.txt'):
                self.assertEqual(data, source.replace(b'B16A1A2P1_R2', b'B16A1A2P1_R1'))
                self.assertEqual(len(obj['source_cell_changes']), 323)
            elif obj['batch'] < 18:
                self.assertEqual(data, source, 'Previously reviewed metadata/policy must not change')
        self.assertEqual(row_count, 7274)
        self.assertEqual(len(barcode_ids), len(set(barcode_ids)))
        self.assertEqual(sum(x['action'] == 'replace_after_maintainer_approval' for x in objects), 23)
        self.assertEqual(sum(len(x['unassigned_source_rows']) for x in objects), 4)
        changes = [c for obj in objects for c in obj['source_cell_changes']]
        self.assertEqual(sum(c['column'] == 'gene_allele' for c in changes), 134)
        self.assertEqual(sum(c['column'] == 'imaging_plate_R2' for c in changes), 646)
        self.assertEqual(len(changes), 780)

    def test_reference_errors_and_duplicates_fail(self):
        raw = b'plate_map_name\twell_position\tsymbol\tgene_allele\tnode_type\nP\tA01\tG\tG\tallele\n'
        with self.assertRaises(ValueError):
            clean(raw, 18)
        with self.assertRaises(ValueError):
            table(b'a\ta\n1\t2\n')


if __name__ == '__main__':
    unittest.main()
