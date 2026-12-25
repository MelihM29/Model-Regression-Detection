"""Local SQLite history and immutable, portable JSON run exports."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from pydantic import ValidationError

from model_regression.errors import EvaluationError
from model_regression.eval_models import EvalRun


class RunStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as db:
                db.execute("""
                    CREATE TABLE IF NOT EXISTS eval_runs (
                        sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                        id TEXT NOT NULL UNIQUE,
                        comparison_key TEXT NOT NULL,
                        finished_at TEXT NOT NULL,
                        body TEXT NOT NULL
                    )
                """)
                db.execute("""
                    CREATE INDEX IF NOT EXISTS compatible_runs
                    ON eval_runs(comparison_key, finished_at)
                """)
                db.execute("""
                    CREATE TABLE IF NOT EXISTS case_results (
                        run_id TEXT NOT NULL REFERENCES eval_runs(id),
                        case_id TEXT NOT NULL,
                        category TEXT NOT NULL,
                        category_match INTEGER NOT NULL,
                        passed INTEGER NOT NULL,
                        summary_score INTEGER,
                        status TEXT NOT NULL,
                        body TEXT NOT NULL,
                        PRIMARY KEY(run_id, case_id)
                    )
                """)
                db.execute("""
                    CREATE TABLE IF NOT EXISTS slack_deliveries (
                        run_id TEXT NOT NULL REFERENCES eval_runs(id),
                        target_sha256 TEXT NOT NULL,
                        report_url TEXT NOT NULL,
                        sent_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                        PRIMARY KEY(run_id, target_sha256)
                    )
                """)
        except (OSError, sqlite3.Error) as exc:
            raise EvaluationError("Cannot initialize the evaluation database.") from exc

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10)
        try:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def _parse(raw: str) -> EvalRun:
        try:
            return EvalRun.model_validate_json(raw)
        except ValidationError as exc:
            raise EvaluationError("Stored evaluation run has an invalid schema.") from exc

    def get(self, run_id: str) -> EvalRun:
        try:
            with self._connect() as db:
                row = db.execute("SELECT body FROM eval_runs WHERE id=?", (run_id,)).fetchone()
        except sqlite3.Error as exc:
            raise EvaluationError("Cannot read the evaluation database.") from exc
        if row is None:
            raise EvaluationError("Baseline run ID was not found in this database.")
        return self._parse(row[0])

    def previous(self, run: EvalRun) -> EvalRun | None:
        try:
            with self._connect() as db:
                row = db.execute(
                    "SELECT body FROM eval_runs WHERE comparison_key=? AND finished_at<=? "
                    "AND id<>? ORDER BY finished_at DESC, sequence DESC LIMIT 1",
                    (run.comparison_key, run.started_at.isoformat(), run.id),
                ).fetchone()
        except sqlite3.Error as exc:
            raise EvaluationError("Cannot find a compatible previous evaluation.") from exc
        return self._parse(row[0]) if row else None

    def compatible_history(self, run: EvalRun, limit: int = 20) -> list[EvalRun]:
        """Chronological predecessors plus current, without future or incompatible runs."""
        if not 1 <= limit <= 1000:
            raise EvaluationError("History limit must be between 1 and 1000.")
        try:
            with self._connect() as db:
                rows = db.execute(
                    "SELECT body FROM eval_runs WHERE comparison_key=? AND finished_at<=? "
                    "AND id<>? ORDER BY finished_at DESC, sequence DESC LIMIT ?",
                    (run.comparison_key, run.started_at.isoformat(), run.id, limit - 1),
                ).fetchall()
        except sqlite3.Error as exc:
            raise EvaluationError("Cannot read compatible evaluation history.") from exc
        return [self._parse(row[0]) for row in reversed(rows)] + [run]

    def history(self, limit: int = 20) -> list[dict]:
        try:
            with self._connect() as db:
                rows = db.execute(
                    "SELECT body FROM eval_runs ORDER BY sequence DESC LIMIT ?", (limit,)
                ).fetchall()
        except sqlite3.Error as exc:
            raise EvaluationError("Cannot read the evaluation history.") from exc
        return [
            {
                "id": r.id,
                "finished_at": r.finished_at.isoformat(),
                "model": r.model,
                "prompt_version": r.prompt_version,
                "cases": len(r.case_ids),
                "pass_rate": r.metrics["pass_rate"],
                "severity": r.comparison["severity"] if r.comparison else "no_baseline",
            }
            for r in (self._parse(row[0]) for row in rows)
        ]

    def save(self, run: EvalRun, output_dir: str | Path) -> Path:
        output = Path(output_dir) / f"{run.id}.json"
        created = False
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            # Never replace an existing export, including accidentally re-saving the same run.
            with output.open("x", encoding="utf-8") as file:
                created = True
                file.write(run.model_dump_json(indent=2) + "\n")
            with self._connect() as db:
                db.execute(
                    "INSERT INTO eval_runs(id,comparison_key,finished_at,body) VALUES(?,?,?,?)",
                    (
                        run.id,
                        run.comparison_key,
                        run.finished_at.isoformat(),
                        run.model_dump_json(),
                    ),
                )
                db.executemany(
                    "INSERT INTO case_results VALUES(?,?,?,?,?,?,?,?)",
                    [
                        (
                            run.id,
                            r.case.id,
                            r.case.expected_output.category,
                            int(r.category_match),
                            int(r.passed),
                            r.verdict.score if r.verdict else None,
                            r.status,
                            r.model_dump_json(),
                        )
                        for r in run.results
                    ],
                )
        except (OSError, sqlite3.Error) as exc:
            if created:
                output.unlink(missing_ok=True)
            raise EvaluationError(
                "Cannot save run; check database and export paths or duplicate ID."
            ) from exc
        return output

    def slack_was_sent(self, run_id: str, target: str) -> bool:
        try:
            with self._connect() as db:
                return (
                    db.execute(
                        "SELECT 1 FROM slack_deliveries WHERE run_id=? AND target_sha256=?",
                        (run_id, target),
                    ).fetchone()
                    is not None
                )
        except sqlite3.Error as exc:
            raise EvaluationError("Cannot check Slack delivery history.") from exc

    def record_slack_delivery(self, run_id: str, target: str, report_url: str) -> None:
        try:
            with self._connect() as db:
                db.execute(
                    "INSERT INTO slack_deliveries(run_id,target_sha256,report_url) VALUES(?,?,?)",
                    (run_id, target, report_url),
                )
        except sqlite3.Error as exc:
            raise EvaluationError(
                "Slack accepted the message, but delivery history could not be saved. "
                "Check before retrying."
            ) from exc
