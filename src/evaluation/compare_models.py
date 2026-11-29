from pathlib import Path

import re

import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parents[2]

RESULTS_DIR = BASE_DIR / "results"

OUTPUT_DIR = RESULTS_DIR / "model_comparison"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


OUTPUT_IMAGE = (
    OUTPUT_DIR /
    "model_comparison.png"
)

OUTPUT_TEXT = (
    OUTPUT_DIR /
    "model_comparison.txt"
)


MODELS = {
    "ResNet50 Transfer Learning": {
        "folder": "transfer_learning",
        "metrics_file": "evaluation_metrics.txt",
        "report_file": "classification_report.txt"
    },

    "EfficientNet-B3": {
        "folder": "efficientnet_b3_transfer",
        "metrics_file": "evaluation_metrics.txt",
        "report_file": "classification_report.txt"
    },

    "EfficientNet-B5": {
        "folder": "efficientnet_b5",
        "metrics_file": "evaluation_metrics.txt",
        "report_file": "classification_report.txt"
    }
}


CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]


def read_overall_metrics(file_path):

    metrics = {}

    with open(
        file_path,
        "r"
    ) as file:

        text = file.read()


    patterns = {
        "Accuracy": r"Accuracy\s*:\s*([0-9.]+)",
        "Precision": r"Precision\s*:\s*([0-9.]+)",
        "Recall": r"Recall\s*:\s*([0-9.]+)",
        "F1-score": r"F1-score\s*:\s*([0-9.]+)"
    }


    for metric, pattern in patterns.items():

        match = re.search(
            pattern,
            text
        )

        if match:

            metrics[metric] = float(
                match.group(1)
            )

        else:

            metrics[metric] = None


    return metrics


def read_classification_report(file_path):

    class_metrics = {}

    with open(
        file_path,
        "r"
    ) as file:

        lines = file.readlines()


    for class_name in CLASS_NAMES:

        for line in lines:

            stripped = line.strip()

            if stripped.startswith(class_name):

                parts = stripped.split()

                if len(parts) >= 5:

                    try:

                        precision = float(
                            parts[-4]
                        )

                        recall = float(
                            parts[-3]
                        )

                        f1 = float(
                            parts[-2]
                        )

                        support = int(
                            parts[-1]
                        )

                        class_metrics[class_name] = {
                            "Precision": precision,
                            "Recall": recall,
                            "F1-score": f1,
                            "Support": support
                        }

                    except ValueError:

                        pass

                break


    return class_metrics


all_metrics = {}

all_class_metrics = {}


print("=" * 70)
print("MODEL COMPARISON")
print("=" * 70)


for model_name, information in MODELS.items():

    model_dir = (
        RESULTS_DIR /
        information["folder"]
    )


    metrics_path = (
        model_dir /
        information["metrics_file"]
    )


    report_path = (
        model_dir /
        information["report_file"]
    )


    if not metrics_path.exists():

        print(
            f"\nWarning: Metrics file not found for {model_name}"
        )

        print(
            metrics_path
        )

        continue


    if not report_path.exists():

        print(
            f"\nWarning: Classification report not found for {model_name}"
        )

        print(
            report_path
        )

        continue


    all_metrics[model_name] = read_overall_metrics(
        metrics_path
    )


    all_class_metrics[model_name] = read_classification_report(
        report_path
    )


    print(
        f"\nLoaded: {model_name}"
    )


if not all_metrics:

    raise FileNotFoundError(
        "No model evaluation results were found."
    )


model_names = list(
    all_metrics.keys()
)


metric_names = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score"
]


# ==========================================================
# CREATE COMPARISON BAR GRAPHS
# ==========================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(14, 10)
)


axes = axes.flatten()


x = np.arange(
    len(model_names)
)


for index, metric in enumerate(metric_names):

    values = [
        all_metrics[model][metric] * 100
        for model in model_names
    ]


    bars = axes[index].bar(
        x,
        values
    )


    axes[index].set_title(
        f"{metric} Comparison",
        fontsize=14,
        fontweight="bold"
    )


    axes[index].set_ylabel(
        "Percentage (%)"
    )


    axes[index].set_xticks(
        x
    )


    axes[index].set_xticklabels(
        model_names,
        rotation=15,
        ha="right"
    )


    axes[index].set_ylim(
        0,
        100
    )


    axes[index].grid(
        axis="y",
        linestyle="--",
        alpha=0.4
    )


    for bar, value in zip(
        bars,
        values
    ):

        axes[index].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{value:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold"
        )


fig.suptitle(
    "Diabetic Retinopathy Model Comparison",
    fontsize=18,
    fontweight="bold"
)


fig.tight_layout(
    rect=[0, 0, 1, 0.95]
)


fig.savefig(
    OUTPUT_IMAGE,
    dpi=200,
    bbox_inches="tight"
)


plt.close(fig)


# ==========================================================
# CREATE TEXT REPORT
# ==========================================================

with open(
    OUTPUT_TEXT,
    "w"
) as file:

    file.write(
        "=" * 90 + "\n"
    )

    file.write(
        "DIABETIC RETINOPATHY MODEL COMPARISON\n"
    )

    file.write(
        "=" * 90 + "\n\n"
    )


    file.write(
        "Models Included\n"
    )

    file.write(
        "-" * 90 + "\n"
    )


    for model in model_names:

        file.write(
            f"- {model}\n"
        )


    file.write(
        "\n"
    )


    # ======================================================
    # OVERALL METRICS
    # ======================================================

    file.write(
        "=" * 90 + "\n"
    )

    file.write(
        "OVERALL PERFORMANCE METRICS\n"
    )

    file.write(
        "=" * 90 + "\n\n"
    )


    header = (
        f"{'Model':<30}"
        f"{'Accuracy':>15}"
        f"{'Precision':>15}"
        f"{'Recall':>15}"
        f"{'F1-score':>15}\n"
    )


    file.write(
        header
    )

    file.write(
        "-" * 90 + "\n"
    )


    for model in model_names:

        metrics = all_metrics[model]


        file.write(
            f"{model:<30}"
            f"{metrics['Accuracy'] * 100:>14.2f}%"
            f"{metrics['Precision'] * 100:>14.2f}%"
            f"{metrics['Recall'] * 100:>14.2f}%"
            f"{metrics['F1-score'] * 100:>14.2f}%\n"
        )


    file.write(
        "\n\n"
    )


    # ======================================================
    # CLASS LEVEL METRICS
    # ======================================================

    file.write(
        "=" * 90 + "\n"
    )

    file.write(
        "CLASS-LEVEL PERFORMANCE\n"
    )

    file.write(
        "=" * 90 + "\n\n"
    )


    for model in model_names:

        file.write(
            f"\nMODEL: {model}\n"
        )

        file.write(
            "-" * 90 + "\n"
        )


        file.write(
            f"{'Class':<25}"
            f"{'Precision':>15}"
            f"{'Recall':>15}"
            f"{'F1-score':>15}"
            f"{'Support':>15}\n"
        )


        file.write(
            "-" * 90 + "\n"
        )


        class_metrics = all_class_metrics.get(
            model,
            {}
        )


        for class_name in CLASS_NAMES:

            if class_name in class_metrics:

                values = class_metrics[
                    class_name
                ]


                file.write(
                    f"{class_name:<25}"
                    f"{values['Precision'] * 100:>14.2f}%"
                    f"{values['Recall'] * 100:>14.2f}%"
                    f"{values['F1-score'] * 100:>14.2f}%"
                    f"{values['Support']:>15}\n"
                )

            else:

                file.write(
                    f"{class_name:<25}"
                    f"{'N/A':>15}"
                    f"{'N/A':>15}"
                    f"{'N/A':>15}"
                    f"{'N/A':>15}\n"
                )


        file.write(
            "\n"
        )


    # ======================================================
    # METRIC DEFINITIONS
    # ======================================================

    file.write(
        "=" * 90 + "\n"
    )

    file.write(
        "METRIC DEFINITIONS\n"
    )

    file.write(
        "=" * 90 + "\n\n"
    )


    file.write(
        "Accuracy  : Overall proportion of correctly classified images.\n"
    )

    file.write(
        "Precision : Proportion of predicted positives that are correct.\n"
    )

    file.write(
        "Recall    : Proportion of actual positives correctly identified.\n"
    )

    file.write(
        "F1-score  : Harmonic mean of precision and recall.\n"
    )

    file.write(
        "Support   : Number of test samples belonging to each class.\n"
    )


    file.write(
        "\n"
    )


    file.write(
        "=" * 90 + "\n"
    )

    file.write(
        "END OF REPORT\n"
    )

    file.write(
        "=" * 90 + "\n"
    )


print()
print("=" * 70)
print("COMPARISON COMPLETED")
print("=" * 70)

print(
    "Comparison graph:",
    OUTPUT_IMAGE
)

print(
    "Comparison report:",
    OUTPUT_TEXT
)