"""Persistencia de sesiones en MongoDB con respaldo local y generación de IDs únicos."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.errors import PyMongoError

from cpt_ii.classifier import ClassificationResult, predict_adhd_profile
from cpt_ii.report import load_session_snapshot, save_session_snapshot
from cpt_ii.scoring import (
    CPTMetrics,
    TrialResult,
    compute_cpt_metrics,
    export_arc_compatible_csv,
)

DEFAULT_MONGO_URI = ""
DEFAULT_MONGO_DB = "cpt_ii_db"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _read_dotenv_var(var_name: str) -> str:
    """Lee una variable opcional desde .env en la raíz si no está en os.environ."""
    dotenv_path = PROJECT_ROOT / ".env"
    if not dotenv_path.exists():
        return ""
    for line in dotenv_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, val = stripped.split("=", 1)
        if key.strip() == var_name:
            return val.strip().strip('"').strip("'")
    return ""


def generate_unique_participant_id() -> str:
    """Genera un ID único libre de colisiones para sesiones concurrentes en red."""
    ts = datetime.now(UTC).strftime("%y%m%d%H%M%S")
    suffix = uuid.uuid4().hex[:6].upper()
    return f"CPT-{ts}-{suffix}"


def age_years_to_group(age_years: int) -> int:
    """Mapea edad en años al grupo etario (1–4) usado por HYPERAKTIV."""
    if age_years < 30:
        return 1
    if age_years < 40:
        return 2
    if age_years < 50:
        return 3
    return 4


class SessionRepository:
    """Repositorio de sesiones CPT-II respaldado por MongoDB y disco local."""

    def __init__(
        self,
        sessions_dir: Path,
        mongo_uri: str | None = None,
        db_name: str | None = None,
        timeout_ms: int = 1500,
    ) -> None:
        self.sessions_dir = sessions_dir
        if mongo_uri is not None:
            self.mongo_uri = mongo_uri.strip()
        else:
            self.mongo_uri = (
                os.getenv("MONGO_URI")
                or _read_dotenv_var("MONGO_URI")
                or DEFAULT_MONGO_URI
            ).strip()
        self.db_name = (
            db_name
            or os.getenv("MONGO_DB")
            or _read_dotenv_var("MONGO_DB")
            or DEFAULT_MONGO_DB
        ).strip()
        self.timeout_ms = timeout_ms

    def has_mongo_configured(self) -> bool:
        """Indica si existe una URI de MongoDB configurada explícitamente."""
        return bool(self.mongo_uri)

    @contextmanager
    def _collection_ctx(self) -> Iterator[Any]:
        if not self.mongo_uri:
            raise PyMongoError("MONGO_URI no configurado.")
        client: MongoClient[dict[str, Any]] = MongoClient(
            self.mongo_uri,
            serverSelectionTimeoutMS=self.timeout_ms,
        )
        try:
            client.admin.command("ping")
            db = client[self.db_name]
            collection = db["sessions"]
            collection.create_index([("session_key", ASCENDING)], unique=True)
            collection.create_index([("created_at", DESCENDING)])
            yield collection
        finally:
            client.close()

    def is_mongo_available(self) -> bool:
        """Verifica si MongoDB está configurado y responde dentro del timeout."""
        if not self.mongo_uri:
            return False
        try:
            with self._collection_ctx():
                return True
        except PyMongoError:
            return False

    def save_session(
        self,
        trials: list[TrialResult],
        metrics: CPTMetrics,
        classification: ClassificationResult | None,
        sex: int,
        age_group: int,
        mode: str,
        consent_accepted: bool,
        consent_timestamp: str,
        age_years: int | None = None,
        diagnosed_adhd: str = "No especificado",
        on_medication: str = "N/A",
        contact_info: str = "",
        is_simulated: bool = False,
    ) -> tuple[str, Path, bool]:
        """Guarda la sesión en disco local y en MongoDB (si está disponible)."""
        if is_simulated or mode.endswith("_simulated"):
            raise ValueError("No se permite almacenar sesiones simuladas.")

        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        safe_pid = (
            "".join(c for c in metrics.participant_id if c.isalnum() or c in ("-", "_"))
            or "anon"
        )
        session_key = f"{safe_pid}_{uuid.uuid4().hex[:4].upper()}"

        csv_bytes = export_arc_compatible_csv(trials, metrics)
        csv_path = self.sessions_dir / f"{session_key}.csv"
        csv_path.write_bytes(csv_bytes)

        save_session_snapshot(
            self.sessions_dir,
            session_key=session_key,
            trials=trials,
            participant_id=metrics.participant_id,
            duration_ms=metrics.assessment_duration_ms,
            sex=sex,
            age_group=age_group,
            age_years=age_years,
            diagnosed_adhd=diagnosed_adhd,
            on_medication=on_medication,
            contact_info=contact_info,
        )

        doc: dict[str, Any] = {
            "session_key": session_key,
            "participant_id": metrics.participant_id,
            "created_at": datetime.now(UTC).isoformat(),
            "mode": mode,
            "consent_accepted": bool(consent_accepted),
            "consent_timestamp": consent_timestamp,
            "sex": int(sex),
            "age_group": int(age_group),
            "age_years": int(age_years) if age_years is not None else None,
            "diagnosed_adhd": diagnosed_adhd,
            "on_medication": on_medication,
            "contact_info": contact_info.strip(),
            "duration_ms": int(metrics.assessment_duration_ms),
            "metrics": asdict(metrics),
            "classification": asdict(classification) if classification else None,
            "trials": [asdict(t) for t in trials],
        }

        mongo_saved = False
        if self.mongo_uri:
            try:
                with self._collection_ctx() as col:
                    col.replace_one({"session_key": session_key}, doc, upsert=True)
                mongo_saved = True
            except PyMongoError:
                mongo_saved = False

        return session_key, csv_path, mongo_saved

    def load_session(self, session_key: str) -> dict[str, Any] | None:
        """Carga una sesión desde MongoDB o, en su defecto, desde respaldo local."""
        safe_key = "".join(c for c in session_key if c.isalnum() or c in ("-", "_"))
        if not safe_key:
            return None

        if self.mongo_uri:
            try:
                with self._collection_ctx() as col:
                    doc = col.find_one({"session_key": safe_key}, {"_id": 0})
                if doc and "trials" in doc:
                    doc["trials"] = [TrialResult(**t) for t in doc["trials"]]
                    return doc
            except PyMongoError:
                pass

        return load_session_snapshot(self.sessions_dir, safe_key)

    def list_sessions(self, limit: int = 500) -> tuple[list[dict[str, Any]], str]:
        """Lista sesiones almacenadas desde MongoDB o desde snapshots locales."""
        if self.mongo_uri:
            try:
                with self._collection_ctx() as col:
                    docs = list(
                        col.find({}, {"_id": 0, "trials": 0})
                        .sort("created_at", DESCENDING)
                        .limit(limit)
                    )
                return docs, "mongodb"
            except PyMongoError:
                pass

        if not self.sessions_dir.exists():
            return [], "local"

        docs: list[dict[str, Any]] = []
        json_files = sorted(
            self.sessions_dir.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:limit]
        for path in json_files:
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                trials = [TrialResult(**t) for t in raw.get("trials", [])]
                if not trials:
                    continue
                metrics = compute_cpt_metrics(
                    trials,
                    participant_id=raw.get("participant_id", "anon"),
                    assessment_duration_ms=int(raw.get("duration_ms", 0)),
                )
                try:
                    cls_res = predict_adhd_profile(
                        trials,
                        sex=int(raw.get("sex", 0)),
                        age_group=int(raw.get("age_group", 1)),
                    )
                    cls_dict = asdict(cls_res)
                except FileNotFoundError:
                    cls_dict = None
                docs.append(
                    {
                        "session_key": raw.get("session_key", path.stem),
                        "participant_id": metrics.participant_id,
                        "created_at": datetime.fromtimestamp(
                            path.stat().st_mtime, tz=UTC
                        ).isoformat(),
                        "mode": raw.get("mode", "local"),
                        "sex": int(raw.get("sex", 0)),
                        "age_group": int(raw.get("age_group", 1)),
                        "age_years": raw.get("age_years"),
                        "diagnosed_adhd": raw.get("diagnosed_adhd", "No especificado"),
                        "on_medication": raw.get("on_medication", "N/A"),
                        "contact_info": raw.get("contact_info", ""),
                        "duration_ms": metrics.assessment_duration_ms,
                        "metrics": asdict(metrics),
                        "classification": cls_dict,
                    }
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
        return docs, "local"

    def delete_session(self, session_key: str) -> bool:
        """Elimina una sesión de MongoDB y del respaldo local (.json y .csv)."""
        safe_key = "".join(c for c in session_key if c.isalnum() or c in ("-", "_"))
        if not safe_key:
            return False

        deleted = False
        if self.mongo_uri:
            try:
                with self._collection_ctx() as col:
                    res = col.delete_one({"session_key": safe_key})
                if res.deleted_count > 0:
                    deleted = True
            except PyMongoError:
                pass

        for ext in (".json", ".csv"):
            target = self.sessions_dir / f"{safe_key}{ext}"
            if target.exists():
                target.unlink()
                deleted = True

        return deleted

    def delete_sessions(self, session_keys: list[str]) -> int:
        """Elimina múltiples sesiones por su session_key y retorna el total."""
        return sum(1 for key in session_keys if self.delete_session(key))


def sessions_to_summary_dataframe(sessions: list[dict[str, Any]]) -> pd.DataFrame:
    """Convierte una lista de sesiones almacenadas en un DataFrame tabular."""
    rows: list[dict[str, Any]] = []
    for doc in sessions:
        m = doc.get("metrics") or {}
        c = doc.get("classification") or {}
        rows.append(
            {
                "session_key": doc.get("session_key", ""),
                "participant_id": doc.get("participant_id", ""),
                "created_at": doc.get("created_at", ""),
                "mode": doc.get("mode", ""),
                "sex": doc.get("sex"),
                "age_group": doc.get("age_group"),
                "age_years": doc.get("age_years"),
                "diagnosed_adhd": doc.get("diagnosed_adhd", "No especificado"),
                "on_medication": doc.get("on_medication", "N/A"),
                "contact_info": doc.get("contact_info", ""),
                "total_trials": m.get("total_trials"),
                "is_valid_session": m.get("is_valid_session"),
                "raw_hit_rt": m.get("raw_hit_rt"),
                "raw_hit_se": m.get("raw_hit_se"),
                "raw_var_se": m.get("raw_var_se"),
                "raw_omissions": m.get("raw_omissions"),
                "percent_omissions": m.get("percent_omissions"),
                "raw_commissions": m.get("raw_commissions"),
                "percent_commissions": m.get("percent_commissions"),
                "raw_perseverations": m.get("raw_perseverations"),
                "raw_dprime": m.get("raw_dprime"),
                "raw_beta": m.get("raw_beta"),
                "raw_hit_rt_block": m.get("raw_hit_rt_block"),
                "raw_hit_rt_isi": m.get("raw_hit_rt_isi"),
                "predicted_class": c.get("predicted_class"),
                "predicted_label": c.get("predicted_label"),
                "probability_adhd": c.get("probability_adhd"),
                "risk_level": c.get("risk_level"),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty and "created_at" in df.columns:
        df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    return df
