#!/usr/bin/env python
"""
Compare training results across different approaches (stage2, baseline, boundary).
Generates comparison plots and summary tables.
"""

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Optional


def load_training_history(path: Path) -> Optional[Dict]:
    """Load training history from JSON file."""
    if path.exists():
        with open(path, 'r') as f:
            return json.load(f)
    return None


def load_evaluation_results(path: Path) -> Optional[Dict]:
    """Load evaluation results from JSON file."""
    if path.exists():
        with open(path, 'r') as f:
            return json.load(f)
    return None


def plot_training_curves(
    histories: Dict[str, Dict],
    output_dir: Path,
    metric: str = 'miou'
):
    """Plot training curves for all approaches."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    colors = {
        'stage2': '#3498db', 
        'baseline': '#e74c3c',
        'boundary': '#9b59b6',
    }
    markers = {
        'stage2': 's', 
        'baseline': '^',
        'boundary': 'D',
    }
    
    # Plot training loss
    ax = axes[0]
    for name, history in histories.items():
        if history and 'train_loss' in history:
            epochs = range(1, len(history['train_loss']) + 1)
            ax.plot(epochs, history['train_loss'], 
                   label=f'{name} (train)', color=colors.get(name, 'gray'),
                   marker=markers.get(name, '.'), markevery=max(1, len(epochs)//10),
                   linewidth=2, alpha=0.8)
            if 'val_loss' in history:
                ax.plot(epochs, history['val_loss'], 
                       label=f'{name} (val)', color=colors.get(name, 'gray'),
                       linestyle='--', linewidth=2, alpha=0.6)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')    
    
    ax = axes[1]
    for name, history in histories.items():
        if history and 'val_miou' in history:
            epochs = range(1, len(history['val_miou']) + 1)
            ax.plot(epochs, history['val_miou'], 
                   label=name, color=colors.get(name, 'gray'),
                   marker=markers.get(name, '.'), markevery=max(1, len(epochs)//10),
                   linewidth=2)

            best_idx = np.argmax(history['val_miou'])
            best_miou = history['val_miou'][best_idx]
            ax.scatter([best_idx + 1], [best_miou], s=100, 
                      color=colors.get(name, 'gray'), zorder=5, 
                      edgecolor='white', linewidth=2)
            ax.annotate(f'{best_miou:.4f}', (best_idx + 1, best_miou),
                       textcoords="offset points", xytext=(5, 5), fontsize=9)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('mIoU', fontsize=12)
    ax.set_title('Validation mIoU', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'training_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved training curves to {output_dir / 'training_curves.png'}")


def plot_class_iou_comparison(
    results: Dict[str, Dict],
    output_dir: Path
):
    """Plot per-class IoU comparison as grouped bar chart."""
    class_names = None
    for name, result in results.items():
        class_iou = result.get('per_class_iou') or result.get('class_iou')
        if result and class_iou:
            class_names = list(class_iou.keys())
            break
    
    if class_names is None:
        print("No per-class IoU data found")
        return
    
    fig, ax = plt.subplots(figsize=(16, 8))
    
    x = np.arange(len(class_names))
    width = 0.2
    colors = {
        'stage2': '#3498db', 
        'baseline': '#e74c3c',
        'boundary': '#9b59b6',
    }
    
    bars = []
    labels = []
    for i, (name, result) in enumerate(results.items()):
        class_iou = result.get('per_class_iou') or result.get('class_iou')
        if result and class_iou:
            values = [class_iou.get(cls, 0) for cls in class_names]
            bar = ax.bar(x + (i - 1) * width, values, width, 
                        label=name, color=colors.get(name, 'gray'), alpha=0.8)
            bars.append(bar)
            labels.append(name)
    
    ax.set_xlabel('Class', fontsize=12)
    ax.set_ylabel('IoU', fontsize=12)
    ax.set_title('Per-Class IoU Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=10)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'class_iou_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved class IoU comparison to {output_dir / 'class_iou_comparison.png'}")


def plot_metrics_radar(
    results: Dict[str, Dict],
    output_dir: Path
):
    """Plot radar chart comparing overall metrics."""
    metrics = ['miou', 'pixel_accuracy', 'mean_accuracy', 'frequency_weighted_iou']
    metric_labels = ['mIoU', 'Pixel Acc', 'Mean Acc', 'Freq-W IoU']
    
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # Complete the circle
    
    colors = {
        'stage2': '#3498db', 
        'baseline': '#e74c3c',
        'boundary': '#9b59b6',
    }
    
    for name, result in results.items():
        if result:
            values = [result.get(m, 0) for m in metrics]
            values += values[:1]  # Complete the circle
            ax.plot(angles, values, 'o-', linewidth=2, 
                   label=name, color=colors.get(name, 'gray'))
            ax.fill(angles, values, alpha=0.25, color=colors.get(name, 'gray'))
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels, fontsize=12)
    ax.set_ylim(0, 1)
    ax.set_title('Overall Metrics Comparison', fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    ax.grid(True)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'metrics_radar.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved metrics radar to {output_dir / 'metrics_radar.png'}")


def generate_summary_table(
    results: Dict[str, Dict],
    output_dir: Path
):
    """Generate markdown summary table."""
    lines = [
        "# Training Comparison Summary\n",
        "## Overall Metrics\n",
        "| Approach | mIoU | Pixel Acc | Mean Acc | Freq-W IoU |",
        "|----------|------|-----------|----------|------------|"
    ]
    
    for name, result in results.items():
        if result:
            lines.append(
                f"| {name} | {result.get('miou', 0):.4f} | "
                f"{result.get('pixel_accuracy', 0):.4f} | "
                f"{result.get('mean_accuracy', 0):.4f} | "
                f"{result.get('frequency_weighted_iou', 0):.4f} |"
            )
    
    best_miou = 0
    best_name = None
    for name, result in results.items():
        if result and result.get('miou', 0) > best_miou:
            best_miou = result.get('miou', 0)
            best_name = name
    
    lines.append(f"\n**Best Approach:** {best_name} (mIoU: {best_miou:.4f})\n")
    
    lines.append("\n## Per-Class IoU\n")
    
    class_names = None
    for name, result in results.items():
        class_iou = result.get('per_class_iou') or result.get('class_iou')
        if result and class_iou:
            class_names = list(class_iou.keys())
            break
    
    if class_names:
        header = "| Class |" + " | ".join(results.keys()) + " | Best |"
        separator = "|-------|" + "|".join(["------"] * len(results)) + "|------|"
        lines.append(header)
        lines.append(separator)
        
        for cls in class_names:
            values = []
            for name, result in results.items():
                class_iou = result.get('per_class_iou') or result.get('class_iou')
                if result and class_iou:
                    values.append(class_iou.get(cls, 0))
                else:
                    values.append(0)
            
            best_val = max(values)
            best_idx = values.index(best_val)
            best_approach = list(results.keys())[best_idx]
            
            row = f"| {cls} |"
            for i, v in enumerate(values):
                if i == best_idx:
                    row += f" **{v:.4f}** |"
                else:
                    row += f" {v:.4f} |"
            row += f" {best_approach} |"
            lines.append(row)
    
    
    with open(output_dir / 'comparison_summary.md', 'w') as f:
        f.write('\n'.join(lines))
    print(f"Saved comparison summary to {output_dir / 'comparison_summary.md'}")


def print_comparison_table(results: Dict[str, Dict]):
    """Print comparison table to console."""
    print("\n" + "=" * 70)
    print("COMPARISON SUMMARY")
    print("=" * 70)
    
    print(f"\n{'Approach':<15} {'mIoU':>10} {'Pixel Acc':>12} {'Mean Acc':>12} {'FW-IoU':>12}")
    print("-" * 70)
    
    for name, result in results.items():
        if result:
            print(f"{name:<15} {result.get('miou', 0):>10.4f} "
                  f"{result.get('pixel_accuracy', 0):>12.4f} "
                  f"{result.get('mean_accuracy', 0):>12.4f} "
                  f"{result.get('frequency_weighted_iou', 0):>12.4f}")
    
    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description='Compare training results')
    parser.add_argument('--outputs-dir', type=str, default='outputs',
                       help='Base outputs directory')
    parser.add_argument('--output-dir', type=str, default='comparison_results',
                       help='Directory to save comparison results')
    args = parser.parse_args()
    
    outputs_dir = Path(args.outputs_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)    
    histories = {}
    results = {}
    
    two_stage_results = load_evaluation_results(
        outputs_dir / 'two-stage' / 'training_results.json'
    )
    if two_stage_results:
        if 'stage2' in two_stage_results:
            histories['stage2'] = two_stage_results['stage2']
            print("Loaded stage2 training history from training_results.json")
    
    # Also try loading from separate history files
    stage2_history = load_training_history(
        outputs_dir / 'two-stage' / 'stage2' / 'training_history.json'
    )
    if stage2_history and 'stage2' not in histories:
        histories['stage2'] = stage2_history
        print("Loaded stage2 training history from stage2/training_history.json")
    
    
    baseline_history = load_training_history(
        outputs_dir / 'baseline' / 'training_history.json'
    )
    if baseline_history:
        histories['baseline'] = baseline_history
        print("Loaded baseline training history")
    
    # Boundary (two-stage_tanh) training history
    boundary_results = load_evaluation_results(
        outputs_dir / 'two-stage_tanh' / 'training_results.json'
    )
    if boundary_results:
        if 'stage2' in boundary_results:
            histories['boundary'] = boundary_results['stage2']
            print("Loaded boundary training history from training_results.json")
    
    # Also try from stage2 subdirectory
    boundary_history = load_training_history(
        outputs_dir / 'two-stage_tanh' / 'stage2' / 'training_history.json'
    )
    if boundary_history and 'boundary' not in histories:
        histories['boundary'] = boundary_history
        print("Loaded boundary training history from stage2/training_history.json")
    
    # Load evaluation results from evaluation_results/<approach>/ directories
    eval_base = Path('evaluation_results')
    for approach in ['stage2', 'baseline', 'stage2_tanh']:
        eval_path = eval_base / approach / 'evaluation_results.json'
        if eval_path.exists():
            eval_result = load_evaluation_results(eval_path)
            if eval_result:
                # Use friendlier name for display
                display_name = 'boundary' if approach == 'stage2_tanh' else approach
                results[display_name] = eval_result
                print(f"Loaded {display_name} evaluation results from {eval_path}")
    
    # Also check the root evaluation_results directory
    root_eval = eval_base / 'evaluation_results.json'
    if root_eval.exists():
        eval_result = load_evaluation_results(root_eval)
        if eval_result:
            # Determine which approach this belongs to based on checkpoint path
            checkpoint = eval_result.get('checkpoint', '')
            for approach in ['stage2', 'baseline']:
                if approach in checkpoint and approach not in results:
                    results[approach] = eval_result
                    print(f"Loaded {approach} evaluation results from {root_eval}")
                    break
    
    # Try to load from outputs directory as fallback
    for approach in ['stage2', 'baseline']:
        if approach not in results:
            possible_paths = [
                outputs_dir / approach / 'evaluation_results.json',
                outputs_dir / 'two-stage' / approach / 'evaluation_results.json',
            ]
            for path in possible_paths:
                if path.exists():
                    eval_result = load_evaluation_results(path)
                    if eval_result:
                        results[approach] = eval_result
                        print(f"Loaded {approach} evaluation results from {path}")
                        break
    
    # Extract results from training histories for approaches without evaluation results
    for name, history in histories.items():
        if name not in results and history:
            # Use best validation metrics from history
            if 'val_miou' in history:
                best_idx = np.argmax(history['val_miou'])
                results[name] = {
                    'miou': history['val_miou'][best_idx],
                    'pixel_accuracy': history.get('val_pixel_acc', [0])[min(best_idx, len(history.get('val_pixel_acc', [0]))-1)],
                    'mean_accuracy': history.get('val_mean_acc', [0])[min(best_idx, len(history.get('val_mean_acc', [0]))-1)] if 'val_mean_acc' in history else 0,
                    'frequency_weighted_iou': 0,
                }
                print(f"Extracted {name} results from training history")
    
    if not results:
        print("No results found to compare. Please ensure training has completed.")
        return
    
    print(f"\nFound results for: {list(results.keys())}")
    print(f"Found histories for: {list(histories.keys())}")
    
    # Print comparison to console
    print_comparison_table(results)
    
    # Generate plots
    if histories:
        plot_training_curves(histories, output_dir)
    
    if results:
        plot_class_iou_comparison(results, output_dir)
        plot_metrics_radar(results, output_dir)
        generate_summary_table(results, output_dir)
    
    print(f"\nComparison complete! Results saved to {output_dir}/")


if __name__ == '__main__':
    main()
