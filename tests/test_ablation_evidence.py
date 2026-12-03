import json
from pathlib import Path
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/global_interface'))
from evidence import pin_manifest, save_case, load_case, atomic_torch_save


class EvidenceTests(unittest.TestCase):
    def test_changed_manifest_is_rejected_and_original_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'manifest.json'
            pin_manifest(p,{'weight':'aaa','ridge':.0001})
            before=p.read_bytes()
            with self.assertRaises(ValueError): pin_manifest(p,{'weight':'bbb','ridge':.0001})
            self.assertEqual(before,p.read_bytes())

    def test_case_bundle_rejects_incomplete_point_records(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'c.json'; models=[('high',7)]
            rows=[{'case':'c','model':'high','seed':7}]
            points=[{'case':'c','model':'high','seed':7,'point':i//8,'field':i%8} for i in range(40)]
            save_case(p,'c',models,rows,points,[{'case':'c'}])
            self.assertEqual(len(load_case(p,'c',models)['points']),40)
            bundle=json.loads(p.read_text()); bundle['points'].pop(); p.write_text(json.dumps(bundle))
            with self.assertRaises(ValueError): load_case(p,'c',models)

    def test_atomic_torch_save_preserves_previous_on_failure(self):
        from unittest.mock import patch
        import torch
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'state.pt'; atomic_torch_save({'x':torch.tensor([1.])},p)
            before=p.read_bytes()
            def bad_save(obj,tmp):
                Path(tmp).write_bytes(b'incomplete')
                raise OSError('simulated interrupted storage')
            with patch('torch.save',bad_save),self.assertRaises(OSError): atomic_torch_save({'x':2},p)
            self.assertEqual(before,p.read_bytes())


if __name__=='__main__': unittest.main()
