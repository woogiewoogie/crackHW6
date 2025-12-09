"""
Pipeline Utilities
Utility functions for the mini AI pipeline.
"""

from datetime import datetime
import pytz
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def get_korean_time():
    """Get current time in Korea (Asia/Seoul)."""
    korea_tz = pytz.timezone("Asia/Seoul")
    return datetime.now(korea_tz)


def create_timestamp():
    """Create timestamp for filenames."""
    return get_korean_time().strftime("%Y%m%d_%H%M%S")


def create_timestamp_readable():
    """Create human-readable timestamp."""
    return get_korean_time().strftime("%Y-%m-%d %H:%M:%S")


def save_results_json(baseline_metrics, ai_metrics, output_path, timestamp_readable):
    """Save results as a JSON file."""
    results = {
        "timestamp": timestamp_readable,
        "baseline": {
            "model": "Brightness-based Classifier",
            "metrics": baseline_metrics
        },
        "ai_model": {
            "model": "MobileNetV2 Transfer Learning",
            "metrics": ai_metrics
        },
        "improvement": {
            "accuracy": f"{(ai_metrics['accuracy'] - baseline_metrics['accuracy']) * 100:.2f}%",
            "precision": f"{(ai_metrics['precision'] - baseline_metrics['precision']) * 100:.2f}%",
            "recall": f"{(ai_metrics['recall'] - baseline_metrics['recall']) * 100:.2f}%",
            "f1_score": f"{(ai_metrics['f1_score'] - baseline_metrics['f1_score']) * 100:.2f}%"
        }
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Results saved: {output_path}")
    return results


def create_comparison_plot(baseline_metrics, ai_metrics, output_path, timestamp_readable):
    """Generate comparison bar chart for model performance."""
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    baseline_values = [
        baseline_metrics["accuracy"],
        baseline_metrics["precision"],
        baseline_metrics["recall"],
        baseline_metrics["f1_score"]
    ]
    ai_values = [
        ai_metrics["accuracy"],
        ai_metrics["precision"],
        ai_metrics["recall"],
        ai_metrics["f1_score"]
    ]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width/2, baseline_values, width, label="Baseline", color="skyblue")
    bars2 = ax.bar(x + width/2, ai_values, width, label="AI Model", color="orange")

    ax.set_xlabel("Metrics", fontsize=12, fontweight="bold")
    ax.set_ylabel("Score", fontsize=12, fontweight="bold")
    ax.set_title(f"Performance Comparison - {timestamp_readable}", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend(fontsize=11)
    ax.set_ylim([0, 1.0])
    ax.grid(axis="y", alpha=0.3)

    # Display exact values above bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.,
                height,
                f"{height:.4f}",
                ha="center",
                va="bottom",
                fontsize=10
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Plot saved: {output_path}")
    plt.close()


def create_summary_text(baseline_metrics, ai_metrics, output_path, timestamp_readable,
                        num_samples_per_class=None, epochs=None, batch_size=None,
                        train_size=None, test_size=None):
    """Generate human-readable summary text file for results."""
    improvement_acc = (ai_metrics["accuracy"] - baseline_metrics["accuracy"]) * 100
    improvement_prec = (ai_metrics["precision"] - baseline_metrics["precision"]) * 100
    improvement_rec = (ai_metrics["recall"] - baseline_metrics["recall"]) * 100
    improvement_f1 = (ai_metrics["f1_score"] - baseline_metrics["f1_score"]) * 100

    # Hyperparameters Section
    hyperparams = ""
    if any([num_samples_per_class, epochs, batch_size, train_size, test_size]):
        hyperparams = f"""
HYPERPARAMETERS
{'='*70}
   - Samples per class: {num_samples_per_class if num_samples_per_class else 'N/A'}
   - Total samples: {num_samples_per_class * 2 if num_samples_per_class else 'N/A'}
   - Train samples: {train_size if train_size else 'N/A'}
   - Test samples: {test_size if test_size else 'N/A'}
   - Epochs: {epochs if epochs else 'N/A'}
   - Batch size: {batch_size if batch_size else 'N/A'}

"""

    summary = f"""
{'='*70}
CONCRETE CRACK DETECTION - RESULTS SUMMARY
{'='*70}
Execution Time: {timestamp_readable}
{hyperparams}
1. BASELINE MODEL (Brightness-based Classifier)
{'='*70}
   - Accuracy:  {baseline_metrics['accuracy']:.4f} ({baseline_metrics['accuracy']*100:.2f}%)
   - Precision: {baseline_metrics['precision']:.4f}
   - Recall:    {baseline_metrics['recall']:.4f}
   - F1-Score:  {baseline_metrics['f1_score']:.4f}

2. AI MODEL (MobileNetV2 Transfer Learning)
{'='*70}
   - Accuracy:  {ai_metrics['accuracy']:.4f} ({ai_metrics['accuracy']*100:.2f}%)
   - Precision: {ai_metrics['precision']:.4f}
   - Recall:    {ai_metrics['recall']:.4f}
   - F1-Score:  {ai_metrics['f1_score']:.4f}

3. IMPROVEMENT (AI Model vs Baseline)
{'='*70}
   - Accuracy:  {improvement_acc:+.2f}%
   - Precision: {improvement_prec:+.2f}%
   - Recall:    {improvement_rec:+.2f}%
   - F1-Score:  {improvement_f1:+.2f}%

4. CONCLUSION
{'='*70}
The AI model achieved an accuracy of {ai_metrics['accuracy']*100:.2f}%
compared to the baseline accuracy of {baseline_metrics['accuracy']*100:.2f}%.
Overall improvement: {improvement_acc:.2f}%p

{'='*70}
"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(summary)

    print(f"Summary saved: {output_path}")
    return summary
