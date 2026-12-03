import importlib
import unittest
import json
from pathlib import Path
import numpy as np

class EvaluationProtocol(unittest.TestCase):
    def test_fresh_holdout_and_seed_scope(self):
        from experiments.variational_ritz import solver
        try: module=importlib.import_module('experiments.variational_ritz.evaluate')
        except ModuleNotFoundError: module=None
        self.assertIsNotNone(module,'The paired Ritz evaluator is not implemented')
        cfg=json.loads((solver.ROOT/'configs/variational_ritz.json').read_text())
        cases=module.make_cases(cfg)
        self.assertEqual(len(cases),51)
        self.assertEqual(len({c['id'] for c in cases}),51)
        previous=json.loads((solver.ROOT/'results/global_interface/evaluation/evaluation_config.json').read_text())['cases']
        old_geometry={tuple(c['a'][:3]) for c in previous if c['group']=='new_ID'}
        ids=[c for c in cases if c['group']=='fresh_ID']; ood=[c for c in cases if c['group']=='fresh_OOD15']
        self.assertEqual(len(ids),12); self.assertEqual(len(ood),12)
        self.assertTrue(all(tuple(c['a'][:3]) not in old_geometry for c in ids))
        for a,b in zip(ids,ood):
            np.testing.assert_array_equal(a['a'][:3],b['a'][:3])
            self.assertEqual(b['a'][3:],[15.,15.])
        self.assertEqual(len(module.models_for(cases[0],cfg)),5)
        self.assertEqual(len(module.models_for(ids[0],cfg)),9)

if __name__=='__main__': unittest.main()
