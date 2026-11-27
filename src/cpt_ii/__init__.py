"""Paquete principal para la implementación propia de la prueba CPT-II."""

from cpt_ii.classifier import (
    AGE_GROUP_LABELS,
    SEX_LABELS,
    ClassificationResult,
    extract_mls_features,
    predict_adhd_profile,
)
from cpt_ii.protocol import CPTMode, TrialSpec, generate_cpt_session
from cpt_ii.report import (
    build_html_report,
    detect_share_base_url,
    generate_qr_png,
    load_session_snapshot,
    save_session_snapshot,
)
from cpt_ii.scoring import (
    CPTMetrics,
    TrialResult,
    compute_cpt_metrics,
    export_arc_compatible_csv,
    trials_to_dataframe,
)
from cpt_ii.storage import SessionRepository, generate_unique_participant_id

__all__ = [
    "AGE_GROUP_LABELS",
    "CPTMode",
    "CPTMetrics",
    "ClassificationResult",
    "SEX_LABELS",
    "SessionRepository",
    "TrialResult",
    "TrialSpec",
    "build_html_report",
    "compute_cpt_metrics",
    "detect_share_base_url",
    "export_arc_compatible_csv",
    "extract_mls_features",
    "generate_cpt_session",
    "generate_qr_png",
    "generate_unique_participant_id",
    "load_session_snapshot",
    "predict_adhd_profile",
    "save_session_snapshot",
    "trials_to_dataframe",
]
