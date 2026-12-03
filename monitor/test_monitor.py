import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from server import RunReader, sample_curve


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.clock = datetime(2026, 12, 3, 7, 0, tzinfo=timezone.utc)
        self.write('status.json', {'status': 'running', 'phase': 'training_cuda',
                                  'started': '2026-12-03T06:00:00+00:00',
                                  'phase_started': '2026-12-03T06:00:01+00:00',
                                  'updated': self.clock.isoformat(), 'launcher_pid': 123})
        self.write('run_manifest.json', {'train_command': ['python', '--base-steps', '30000',
                    '--basis-steps', '10000', '--low-modes', '6', '--high-modes', '12']})
        self.reader = RunReader(self.root, alive=lambda pid: True)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, value):
        (self.root / name).write_text(json.dumps(value), encoding='utf-8')

    def test_progress_is_confirmed_not_time_extrapolated(self):
        self.write('training_history.json', {'thermal_low': [0.2] * 30000,
                                            'thermal_high': [0.1] * 30000})
        (self.root / 'training_cuda.log').write_text(
            'thermal basis 2000/10000: query_ms=0.005 uncorrected_ms=0.03 diversity=0.1\n'
            'thermal basis 2000/10000: query_ms=0.005 uncorrected_ms=0.03 diversity=0.1\n', encoding='utf-8')
        data = self.reader.read(self.clock)
        self.assertEqual(data['confirmed_steps'], 62000)
        self.assertAlmostEqual(data['percent'], 62000 / 140000 * 100)
        self.assertEqual(data['active_stage'], 'thermal_basis')
        self.assertEqual(len(data['curves']['thermal_basis']), 1)

    def test_sparse_log_steps_keep_actual_positions(self):
        (self.root / 'training_cuda.log').write_text(
            'thermal base(K=6) 1/30000: fosls=0.18\n'
            'thermal base(K=6) 6000/30000: fosls=0.03\n', encoding='utf-8')
        data = self.reader.read(self.clock)
        self.assertEqual([p['iteration'] for p in data['curves']['thermal_low']], [1, 6000])
        self.assertEqual(data['confirmed_steps'], 6000)
        self.assertIsNone(data['curves']['thermal_low'][1]['mean_loss'])

    def test_training_complete_is_not_evaluation_complete(self):
        self.write('training_history.json', {k: [0.1] * (10000 if 'basis' in k else 30000)
                  for k in ('thermal_low', 'thermal_high', 'thermal_basis', 'mech_low', 'mech_high', 'mech_basis')})
        self.write('status.json', {'status': 'running', 'phase': 'evaluation_cpu',
                   'updated': self.clock.isoformat(), 'launcher_pid': 123})
        data = self.reader.read(self.clock)
        self.assertEqual(data['percent'], 100)
        self.assertEqual(data['phase'], 'evaluation_cpu')
        self.assertNotEqual(data['status'], 'completed')
        self.assertIsNone(data['active_stage'])

    def test_truncated_json_preserves_last_valid_history(self):
        self.write('training_history.json', {'thermal_low': [0.2] * 30000})
        self.assertEqual(self.reader.read(self.clock)['confirmed_steps'], 30000)
        (self.root / 'training_history.json').write_text('{"thermal_low": [', encoding='utf-8')
        data = self.reader.read(self.clock)
        self.assertEqual(data['confirmed_steps'], 30000)
        self.assertTrue(data['warnings'])

    def test_stale_heartbeat_is_not_claimed_live(self):
        self.write('status.json', {'status': 'running', 'phase': 'training_cuda',
                                  'updated': '2026-12-03T06:00:00+00:00', 'launcher_pid': 123})
        self.assertEqual(self.reader.read(self.clock)['status'], 'stale')

    def test_dead_launcher_is_not_claimed_live(self):
        data = RunReader(self.root, alive=lambda pid: False).read(self.clock)
        self.assertEqual(data['status'], 'interrupted')

    def test_failure_never_gets_eta(self):
        self.write('status.json', {'status': 'failed', 'phase': 'training_cuda',
                                  'updated': self.clock.isoformat(), 'error': 'CUDA OOM'})
        data = self.reader.read(self.clock)
        self.assertEqual(data['status'], 'failed')
        self.assertEqual(data['error'], 'CUDA OOM')
        self.assertIsNone(data['eta_training_seconds'])

    def test_completed_elapsed_time_stops_at_completion(self):
        self.write('status.json', {'status': 'completed', 'phase': 'completed',
                   'started': '2026-12-03T06:00:00+00:00',
                   'completed': '2026-12-03T06:30:00+00:00',
                   'updated': '2026-12-03T06:30:00+00:00'})
        self.assertEqual(self.reader.read(self.clock)['elapsed_seconds'], 1800)

    def test_decimation_keeps_endpoints_extremes_and_true_values(self):
        values = [0.01 + i / 10000 for i in range(10000)]
        values[1234], values[6789] = 100.0, 0.00001
        rows = sample_curve(values, limit=800)
        self.assertLessEqual(len(rows), 800)
        self.assertEqual(rows[0]['iteration'], 1)
        self.assertEqual(rows[-1]['iteration'], 10000)
        self.assertIn(1235, [p['iteration'] for p in rows])
        self.assertIn(6790, [p['iteration'] for p in rows])
        for p in rows:
            self.assertEqual(p['loss'], values[p['iteration'] - 1])
        self.assertAlmostEqual(rows[-1]['mean_loss'], sum(values[-250:]) / 250)


if __name__ == '__main__':
    unittest.main()
