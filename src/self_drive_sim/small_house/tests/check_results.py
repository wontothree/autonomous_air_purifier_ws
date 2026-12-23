"""Validate the timing and metrics in the historical regression fixtures."""

import csv
import json
from pathlib import Path
from statistics import median
import unittest

from tests.summarize import check_run

ROOT = Path(__file__).resolve().parents[1]


def read_run(name):
    return [
        json.loads((ROOT / 'tests/fixtures' / name / f'{file}.json').read_text())
        for file in ('mission', 'acceptance')
    ]


class EvidenceTest(unittest.TestCase):
    def test_paired_measurements_match_samples(self):
        root = ROOT / 'tests/fixtures/validation'
        summary = json.loads((root / 'measurements.json').read_text())
        for variant in ('before', 'after'):
            with self.subTest(variant=variant):
                stats = summary[variant]
                mission, probe = read_run(f'validation/{variant}')
                stops = check_run(mission, probe)
                self.assertEqual(stats['mission_sim_s'], mission['horizon_sim_s'])
                self.assertEqual(stats['dock_error_m'], probe['dock_error_m'])
                for stop in stops:
                    self.assertAlmostEqual(
                        stats['localization_error_m'][stop.room], stop.localization_error, 6
                    )
                with (root / variant / 'resources.csv').open() as stream:
                    samples = list(csv.DictReader(stream))
                self.assertEqual(stats['samples'], len(samples))
                elapsed = stats['window_end_sim_s'] - stats['window_start_sim_s']
                cpu = float(samples[-1]['process_cpu_delta_s'])
                wall = float(samples[-1]['elapsed_wall_s'])
                rss = median(float(row['rss_mib']) for row in samples)
                self.assertAlmostEqual(stats['cpu_ms_per_sim_s'], cpu * 1000 / elapsed, 3)
                self.assertAlmostEqual(stats['real_time_factor'], elapsed / wall, 5)
                self.assertAlmostEqual(stats['median_rss_mib'], rss, 3)

    def test_reported_dock_and_localization_distances(self):
        for run, docking, estimate in [
            ('showcase', 0.0885, 0.0818),
            ('acceptance', 0.0751, 0.0935),
        ]:
            with self.subTest(run=run):
                dock = check_run(*read_run(run))[-1]
                self.assertAlmostEqual(dock.truth_to_goal, docking, places=4)
                self.assertAlmostEqual(dock.localization_error, estimate, places=4)

    def test_missing_preemption_and_recorded_stop(self):
        mission, probe = read_run('acceptance')
        probe['manual_preemption'] = False
        with self.assertRaisesRegex(ValueError, 'interruption'):
            check_run(mission, probe)
        probe['manual_preemption'] = True
        mission['trace'].pop()
        with self.assertRaisesRegex(ValueError, 'AMCL sample'):
            check_run(mission, probe)

    def test_inconsistent_exposure_and_removal(self):
        for name in ('exposure_index_s', 'removed_index'):
            with self.subTest(name=name):
                mission, probe = read_run('showcase')
                mission['mobile'][name]['bedroom'] += 1
                with self.assertRaisesRegex(ValueError, name):
                    check_run(mission, probe)

    def test_wrong_event_time_cannot_select_a_different_sample(self):
        mission, probe = read_run('showcase')
        start = next(e for e in probe['transitions'] if e['state'] == 'cleaning')
        start['sim_s'] = next(t for t, *_ in mission['trace'] if t > start['sim_s'])
        with self.assertRaisesRegex(ValueError, 'stop time'):
            check_run(mission, probe)
