"""Create validation-only SHAP figures for the frozen churn model."""

import json
from pathlib import Path

import joblib
import numpy as np

from .churn import _read_split
from .config import DATA_PROCESSED, MODELS_DIR, ROOT


def create_shap_figures():
    import matplotlib.pyplot as plt
    import shap

    model = joblib.load(MODELS_DIR / "churn_pipeline.joblib")
    validation = _read_split("val", DATA_PROCESSED / "features")
    features = validation["X"][model.feature_list]
    transformed = np.asarray(
        model.pipeline.named_steps["prep"].transform(features), dtype=np.float64
    )
    feature_names = model.pipeline.named_steps["prep"].get_feature_names_out()
    sample_size = min(1000, len(features))
    sample_indices = np.linspace(0, len(features) - 1, sample_size, dtype=int)
    explanation_data = transformed[sample_indices]
    background = transformed[
        np.linspace(0, len(transformed) - 1, min(200, len(transformed)), dtype=int)
    ]
    estimator = model.pipeline.named_steps["model"]
    explainer = shap.LinearExplainer(estimator, background)
    explanations = explainer(explanation_data, check_additivity=False)

    output_dir = ROOT / "docs" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        explanations.values,
        explanation_data,
        feature_names=feature_names,
        max_display=20,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(output_dir / "churn_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    for number, index in enumerate((0, sample_size // 2, sample_size - 1), start=1):
        figure = plt.figure(figsize=(10, 7))
        shap.plots.waterfall(explanations[index], max_display=12, show=False)
        figure.tight_layout()
        figure.savefig(
            output_dir / f"churn_shap_customer_{number}.png", dpi=150, bbox_inches="tight"
        )
        plt.close(figure)
    figures = [
        str(output_dir / "churn_shap_summary.png"),
        *[str(output_dir / f"churn_shap_customer_{number}.png") for number in range(1, 4)],
    ]
    report_path = ROOT / "metrics" / "churn_interpretation.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["shap_status"] = "created with validation-only logistic SHAP explanations"
        report["shap_figures"] = [str(Path(path).relative_to(ROOT)) for path in figures]
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return figures


if __name__ == "__main__":
    print("\n".join(create_shap_figures()))
