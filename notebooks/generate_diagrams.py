"""Generate architecture + ER diagrams for docs/ (PRD §14)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)


def architecture():
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14); ax.set_ylim(0, 8); ax.axis("off")

    boxes = [
        ("Data Layer",       0.5, 5.5, 3.0, 1.4, "#dbeafe"),
        ("Processing",       4.0, 5.5, 3.0, 1.4, "#d1fae5"),
        ("Modeling",         7.5, 5.5, 3.0, 1.4, "#fef3c7"),
        ("Serving Layer",   11.0, 5.5, 2.5, 1.4, "#fce7f3"),
        ("Raw CSV",          0.7, 3.2, 2.6, 0.9, "#bfdbfe"),
        ("Clean + Feat",     4.2, 3.2, 2.6, 0.9, "#a7f3d0"),
        ("Classical ML",     7.7, 3.6, 1.3, 0.8, "#fde68a"),
        ("DL (ANN/LSTM)",    9.2, 3.6, 1.3, 0.8, "#fde68a"),
        ("CLV + Autoenc",    7.7, 2.4, 1.3, 0.8, "#fde68a"),
        ("Segmentation",     9.2, 2.4, 1.3, 0.8, "#fde68a"),
        ("SHAP/LIME/PDP",    7.7, 1.2, 2.8, 0.9, "#fcd34d"),
        ("FastAPI :8000",   11.0, 3.6, 2.5, 0.9, "#fbcfe8"),
        ("Streamlit :8501", 11.0, 2.2, 2.5, 0.9, "#fbcfe8"),
    ]
    for label, x, y, w, h, color in boxes:
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                            facecolor=color, edgecolor="#334155", linewidth=1.2))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=10, fontweight="bold")

    arrows = [
        ((1.8, 5.5), (1.8, 4.1)),
        ((3.0, 3.65), (4.2, 3.65)),
        ((5.5, 4.1), (5.5, 5.4)),
        ((7.0, 6.2), (7.5, 6.2)),
        ((10.5, 6.2), (11.0, 6.2)),
        ((8.4, 5.5), (8.4, 4.4)),
        ((9.9, 5.5), (9.9, 4.4)),
        ((9.2, 2.4), (10.5, 2.5)),
        ((8.5, 2.4), (8.5, 2.1)),
        ((10.2, 1.6), (11.2, 2.2)),
    ]
    for (x1, y1), (x2, y2) in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#475569", lw=1.5))

    ax.set_title("Vantara Customer Intelligence — System Architecture", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(DOCS / "architecture_diagram.png", dpi=150)
    plt.close(fig)
    print("saved architecture_diagram.png")


def er():
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis("off")

    tables = {
        "customers": (1.0, 4.5, 3.0, 2.0,
                      ["PK Customer ID", "Country", "segments", "is_anomaly"]),
        "transactions": (5.0, 4.5, 3.0, 2.0,
                         ["PK line_id", "FK Customer ID", "Invoice", "StockCode", "Quantity",
                          "Price", "InvoiceDate", "is_return"]),
        "predictions": (9.0, 4.5, 2.6, 2.0,
                        ["PK pred_id", "FK Customer ID", "churn_prob", "clv_pred", "created_at"]),
        "segments": (1.0, 1.2, 3.0, 1.6,
                     ["PK segment_id", "label", "centroid_json"]),
        "model_runs": (5.0, 1.2, 3.0, 1.6,
                       ["PK run_id", "model_type", "metrics_json", "created_at"]),
    }
    for name, (x, y, w, h, cols) in tables.items():
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                            facecolor="#e2e8f0", edgecolor="#334155", lw=1.5))
        ax.text(x + w / 2, y + h - 0.25, name, ha="center", va="center",
                fontsize=11, fontweight="bold", color="#1e293b")
        for i, c in enumerate(cols):
            ax.text(x + 0.15, y + h - 0.55 - i * 0.28, c, ha="left", va="center",
                    fontsize=8.5, family="monospace")

    # Relationships
    rels = [
        ((4.0, 5.5), (5.0, 5.5), "1 : N"),
        ((4.0, 5.0), (9.0, 5.0), "1 : N"),
        ((2.5, 4.5), (2.5, 2.8), "assigns"),
    ]
    for (x1, y1), (x2, y2), label in rels:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#475569", lw=1.3))
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.15, label, ha="center", fontsize=8, color="#475569")

    ax.set_title("Vantara Customer Intelligence — ER schema", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(DOCS / "er_diagram.png", dpi=150)
    plt.close(fig)
    print("saved er_diagram.png")


if __name__ == "__main__":
    architecture()
    er()