"""Local FastAPI service with exact-example replay and optional live scoring."""
from contextlib import asynccontextmanager, closing
import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import sqlite3

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from model import LocalModel, describe

ROOT = Path(__file__).resolve().parent
EXAMPLES = json.loads((ROOT / "examples.json").read_text(encoding="utf-8"))


class Change(BaseModel):
    commit_message: str = Field(min_length=1, max_length=500)
    code_diff: str = Field(min_length=1, max_length=50000)


def create_app(database, model_path=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.model = LocalModel(model_path, os.getenv("BUGSCOPE_TOKENIZER") or
                                     "microsoft/codebert-base") if model_path else None
        with closing(sqlite3.connect(database)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS reviews (
                id INTEGER PRIMARY KEY, time_utc TEXT, example TEXT,
                score REAL, source TEXT)""")
        yield

    app = FastAPI(title="BugScope Nexus", lifespan=lifespan, docs_url=None, redoc_url=None)

    def evaluate(change):
        message, diff = change.commit_message, change.code_diff
        metrics, _ = describe(message, diff)
        match = next((r for r in EXAMPLES if r['commit_message'] == message
                      and r['code_diff'] == diff), None)
        if app.state.model is not None:
            number = app.state.model.score(message, diff)
            source = 'live'
        elif match:
            number = match['recorded_score']
            source = 'recorded'
        else:
            number, source = None, 'features'
        return dict(example=match['title'] if match else 'Custom change', metrics=metrics,
                    score=number, source=source)

    @app.post('/api/predict')
    def predict(change: Change):
        return evaluate(change)

    @app.post('/api/history/add')
    def save(change: Change):
        # Re-evaluate submitted inputs. Never accept a client-provided score.
        result = evaluate(change)
        if result['score'] is None:
            raise HTTPException(422, 'No model score is available for this input.')
        with closing(sqlite3.connect(database)) as db, db:
            cursor = db.execute(
                "INSERT INTO reviews(time_utc,example,score,source) VALUES (?,?,?,?)",
                (datetime.now(timezone.utc).isoformat(timespec='seconds'),
                 result['example'], result['score'], result['source']))
            return {'id': cursor.lastrowid}

    @app.get('/api/history/all')
    def history():
        with closing(sqlite3.connect(database)) as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute('SELECT * FROM reviews ORDER BY id DESC')]

    @app.get('/api/history/export')
    def export():
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=['id','time_utc','example','score','source'])
        writer.writeheader()
        writer.writerows(history())
        return Response(output.getvalue(), media_type='text/csv',
                        headers={'Content-Disposition': 'attachment; filename="reviews.csv"'})

    return app


app = create_app(os.getenv('BUGSCOPE_DB', str(ROOT / 'reviews.sqlite3')),
                 os.getenv('BUGSCOPE_WEIGHTS'))

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=int(os.getenv('BUGSCOPE_PORT', '8000')))

