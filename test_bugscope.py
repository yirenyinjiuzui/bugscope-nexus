import csv
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from main import create_app, EXAMPLES
from model import describe, feature_vector
from verify import evaluate, report


class ReviewTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = Path(folder.name) / 'sample.sqlite3'
        self.api = self.enterContext(TestClient(create_app(self.db)))
        self.data = {key: EXAMPLES[0][key] for key in ('commit_message','code_diff')}

    def test_exact_replay(self):
        for example in EXAMPLES:
            result = self.api.post('/api/predict', json=example).json()
            self.assertEqual(result['source'], 'recorded')
            self.assertEqual(result['score'], example['recorded_score'])

    def test_edits_do_not_inherit_scores(self):
        for key in self.data:
            change = dict(self.data)
            change[key] += ' edited'
            result = self.api.post('/api/predict', json=change).json()
            self.assertIsNone(result['score'])
            self.assertEqual(self.api.post('/api/history/add', json=change).status_code, 422)
        self.assertEqual(self.api.get('/api/history/all').json(), [])

    def test_history_and_csv(self):
        self.api.post('/api/history/add', json={**self.data, 'score': .99}).raise_for_status()
        row = self.api.get('/api/history/all').json()[0]
        self.assertEqual(row['score'], EXAMPLES[0]['recorded_score'])
        self.assertEqual(set(row), {'id','time_utc','example','score','source'})
        response = self.api.get('/api/history/export')
        self.assertEqual(list(csv.DictReader(response.text.splitlines()))[0]['example'], row['example'])
        self.assertNotIn(self.data['commit_message'], response.text)

    def test_empty_input(self):
        self.assertEqual(self.api.post('/api/predict', json={}).status_code, 422)

    def test_headers_are_excluded(self):
        data, text = describe(self.data['commit_message'], self.data['code_diff'])
        self.assertEqual(data, dict(added=1, deleted=0, files=1, fix=True))
        self.assertEqual(len(feature_vector(data)), 14)
        self.assertNotIn('+++', text)

    def test_ties_and_ranking(self):
        self.assertEqual(evaluate([(.2,0),(.2,1)])['auc'], .5)
        self.assertEqual(evaluate([(.9,1),(.1,0)])['auc'], 1)
        self.assertEqual(evaluate([(.1,1),(.9,0)])['auc'], 0)
        with self.assertRaises(ValueError):
            evaluate([(.1,1)])

    def test_summary(self):
        with Path(__file__).with_name('summary.csv').open() as f:
            runs = [{k:float(v) for k,v in row.items()} for row in csv.DictReader(f)]
        self.assertEqual(report(runs), 'Mean F1 0.637 | Mean ROC-AUC 0.681\nTop quarter 71.7% | Overall 50.6%')

