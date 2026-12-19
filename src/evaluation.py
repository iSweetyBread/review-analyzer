import math
import os

import matplotlib 
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score)

def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, format='jpg', dpi=150)
    plt.close(fig)
    
def _plot_confusion_matrix(cm, labels, title, path):
    cm_norm = cm/cm.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2)
    
    for ax, data, fmt, sub in ((axes[0], cm, 'd', 'Counts'), (axes[1], cm_norm, '.2f', 'Row-normalised (recall)')):
        im = ax.imshow(data, cmap='Blues')
    
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        ax.set_title(sub)
    
        for i in range(len(labels)):
            for j in range(len(labels)):
                color = 'white' if data[i, j] > data.max() / 2 else 'black'
                ax.text(j, i, format(data[i, j], fmt), ha='center', va='center', color=color)
    
        fig.colorbar(im, ax=ax, fraction=0.046)
    
    fig.suptitle(title)
    
    _save(fig, path)
    
def _plot_per_class_metrics(labels, prec, rec, f1, title, path):
    x = np.arange(len(labels))
    w = 0.25
    
    fig, ax = plt.subplots()
    
    for k, (vals, name) in enumerate(((prec, 'Precision'), (rec, 'Recall'), (f1, 'F1'))):
        bars = ax.bar(x + (k - 1) * w, vals, w, label=name)
        ax.bar_label(bars, fmt='%.2f', fontsize=8)
    
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.1)
    ax.set_title(title)
    ax.legend()
    
    _save(fig, path)
    
def _plot_training_curves(mlp, title, path) -> bool:
    loss = getattr(mlp, 'loss_curve_', None)
    val = getattr(mlp, 'validation_scores_', None)
    if loss is None: return False
    
    n_plots = 2 if val is not None else 1
    fig, axes = plt.subplots(1, n_plots, figsize=(5.5 * n_plots, 4.2), squeeze=False)
    
    axes = axes[0]
    axes[0].plot(range(1, len(loss) + 1), loss)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Training loss')
    axes[0].set_title('Training loss')
    axes[0].grid(alpha=0.3)
    
    if val is not None:
        axes[1].plot(range(1, len(val) + 1), val, color='tab:orange')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Validation accuracy')
        axes[1].set_title('Validation accuracy (early-stopping split)')
        axes[1].grid(alpha=0.3)
    
    fig.suptitle(title)
    
    _save(fig, path)
    return True

def evaluate(mlp, X_train, X_test, y_train, y_test, neurons, activation, solver, train_time, results_dir='results'):
    name = f"{'-'.join(map(str, neurons))}_{activation}_{solver}"
    folder = os.path.join(results_dir, name)
    os.makedirs(folder, exist_ok=True)

    labels = list(mlp.classes_)
    
    y_pred = mlp.predict(X_test)
    
    train_acc = accuracy_score(y_train, mlp.predict(X_train))
    test_acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average='macro')
    weighted_f1 = f1_score(y_test, y_pred, average='weighted')
    prec, rec, f1, support = precision_recall_fscore_support(y_test, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    
    try:
        auc = roc_auc_score(y_test, mlp.predict_proba(X_test), multi_class='ovr', average='macro', labels=labels)
    except Exception: 
        auc = float('nan')

    n_iter = int(mlp.n_iter_)
    max_iter = mlp.max_iter
    best_val = getattr(mlp, 'best_validation_score_', None)

    lines = [
        f"CONFIGURATION: {name}",
        "==============================================================",
        f"Hidden layers          : {neurons}",
        f"Activation             : {activation}",
        f"Solver                 : {solver}",
        f"Training time          : {train_time:.2f} s",
        f"Iterations / max_iter  : {n_iter} / {max_iter}"
        + ("  (hit max_iter - may not have converged)" if n_iter >= max_iter else ""),
        f"Final training loss    : {mlp.loss_:.4f}",
        f"Best validation score  : {best_val:.4f}" if best_val is not None
        else "Best validation score  : n/a (early stopping not used by this solver)",
        "",
        "OVERALL METRICS (test set)",
        "---------------------------------------------------------------",
        f"Train accuracy         : {train_acc:.4f}",
        f"Test accuracy          : {test_acc:.4f}",
        f"Overfitting gap        : {train_acc - test_acc:.4f}  (train acc - test acc)",
        f"Macro F1               : {macro_f1:.4f}",
        f"Weighted F1            : {weighted_f1:.4f}",
        f"ROC-AUC (macro, OvR)   : {auc:.4f}",
        "",
        "CLASSIFICATION REPORT",
        "---------------------------------------------------------------",
        classification_report(y_test, y_pred, labels=labels, digits=3, zero_division=0),
        "CONFUSION MATRIX (rows = true, columns = predicted)",
        "---------------------------------------------------------------",
        pd.DataFrame(cm, index=labels, columns=labels).to_string(),
        "",
    ]
    with open(os.path.join(folder, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    _plot_confusion_matrix(cm, labels, f"Confusion matrix - {name}", os.path.join(folder, 'confusion_matrix.jpg'))
    _plot_per_class_metrics(labels, prec, rec, f1, f"Per-class metrics - {name}", os.path.join(folder, 'per_class_metrics.jpg'))
    _plot_training_curves(mlp, f"Training curves - {name}", os.path.join(folder, 'training_curves.jpg'))

    record = {
        'config': name,
        'architecture': '-'.join(map(str, neurons)),
        'activation': activation,
        'solver': solver,
        'train_time_s': train_time,
        'n_iter': n_iter,
        'hit_max_iter': n_iter >= max_iter,
        'final_loss': mlp.loss_,
        'train_acc': train_acc,
        'test_acc': test_acc,
        'overfit_gap': train_acc - test_acc,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'roc_auc': auc,
    }
    for lab, p, r, f_ in zip(labels, prec, rec, f1):
        record[f'precision_{lab}'] = p
        record[f'recall_{lab}'] = r
        record[f'f1_{lab}'] = f_
    return record

def _heatmap_grid(df, value, title, cbar_label, path, fmt='.3f', cmap='viridis'):
    archs = list(dict.fromkeys(df['architecture']))
    solvers = list(dict.fromkeys(df['solver']))
    acts = list(dict.fromkeys(df['activation']))
    ncols = min(3, len(archs))
    nrows = math.ceil(len(archs) / ncols)
    vmin, vmax = df[value].min(), df[value].max()

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.6 * nrows), squeeze=False)
    im = None
    
    for ax in axes.flat:
        ax.axis('off')
    
    for ax, arch in zip(axes.flat, archs):
        ax.axis('on')
        sub = df[df['architecture'] == arch]
        grid = np.full((len(solvers), len(acts)), np.nan)
        
        for _, row in sub.iterrows():
            grid[solvers.index(row['solver']), acts.index(row['activation'])] = row[value]
        
        im = ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')
        ax.set_xticks(range(len(acts)), acts, rotation=30)
        ax.set_yticks(range(len(solvers)), solvers)
        ax.set_title(f"Hidden layers: {arch}")
        
        for i in range(len(solvers)):
            for j in range(len(acts)):
                if not np.isnan(grid[i, j]):
                    frac = (grid[i, j] - vmin) / (vmax - vmin) if vmax > vmin else 0.5
                    ax.text(j, i, format(grid[i, j], fmt), ha='center', va='center', fontsize=8, color='white' if frac < 0.6 else 'black')
    
    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=(0, 0, 0.92, 0.95))
    cax = fig.add_axes((0.93, 0.15, 0.015, 0.7))
    fig.colorbar(im, cax=cax, label=cbar_label)
    
    fig.savefig(path, format='jpg', dpi=150)
    plt.close(fig)
    
def _plot_f1_vs_time(df, path):
    colors = {'adam': 'tab:blue', 'sgd': 'tab:green', 'lbfgs': 'tab:red'}
    markers = dict(zip(dict.fromkeys(df['activation']), 'os^Dvp'))
    fig, ax = plt.subplots(figsize=(9, 6))
    
    for (solver, act), sub in df.groupby(['solver', 'activation']):
        ax.scatter(sub['train_time_s'], sub['macro_f1'], c=colors.get(solver, 'gray'), marker=markers[act], s=60, alpha=0.8, edgecolors='black', linewidths=0.4)

    for s, c in colors.items():
        if s in set(df['solver']): ax.scatter([], [], c=c, label=f"solver: {s}")
    
    for a, m in markers.items():
        ax.scatter([], [], c='lightgray', marker=m, edgecolors='black', label=f"activation: {a}")
    
    best = df.loc[df['macro_f1'].idxmax()]
    ax.annotate(best['config'], (best['train_time_s'], best['macro_f1']), textcoords='offset points', xytext=(8, -12), fontsize=8, arrowprops=dict(arrowstyle='-', color='gray'))
    ax.set_xscale('log')
    ax.set_xlabel('Training time [s] (log scale)')
    ax.set_ylabel('Macro F1 (test set)')
    ax.set_title('Performance vs. training cost')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='best')
    
    _save(fig, path)
    
def _plot_top_n(df, path, n=10):
    top = df.nlargest(n, 'macro_f1').iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(top['config'], top['macro_f1'])
    
    ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=8)
    ax.set_xlim(top['macro_f1'].min() * 0.95, top['macro_f1'].max() * 1.02)
    ax.set_xlabel('Macro F1 (test set)')
    ax.set_title(f'Top {min(n, len(df))} configurations')
    
    _save(fig, path)
    
def plot_summary(records, results_dir='results'):
    folder = os.path.join(results_dir, 'summary')
    os.makedirs(folder, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(os.path.join(folder, 'all_results.csv'), index=False)

    cols = ['config', 'train_time_s', 'n_iter', 'train_acc', 'test_acc', 'overfit_gap', 'macro_f1', 'weighted_f1', 'roc_auc']
    ranked = df.sort_values('macro_f1', ascending=False)[cols]
    
    with open(os.path.join(folder, 'summary.txt'), 'w', encoding='utf-8') as f:
        f.write("ALL CONFIGURATIONS RANKED BY MACRO F1 (test set)\n")
        f.write("=" * 60 + "\n")
        f.write(ranked.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        f.write("\n\nMEAN MACRO F1 BY FACTOR\n" + "=" * 60 + "\n")
        for factor in ('architecture', 'activation', 'solver'):
            f.write(f"\n{factor}:\n")
            f.write(df.groupby(factor)['macro_f1'].agg(['mean', 'max', 'min']).sort_values('mean', ascending=False).to_string(float_format=lambda x: f"{x:.4f}"))
            f.write("\n")

    _heatmap_grid(df, 'macro_f1', 'Macro F1 by configuration', 'Macro F1', os.path.join(folder, 'f1_heatmaps.jpg'))
    _heatmap_grid(df, 'train_time_s', 'Training time by configuration', 'Seconds', os.path.join(folder, 'training_time_heatmaps.jpg'), fmt='.1f', cmap='magma_r')
    _heatmap_grid(df, 'overfit_gap', 'Overfitting gap (train acc - test acc)', 'Gap', os.path.join(folder, 'overfitting_gap_heatmaps.jpg'), cmap='coolwarm')
    _plot_f1_vs_time(df, os.path.join(folder, 'f1_vs_training_time.jpg'))
    _plot_top_n(df, os.path.join(folder, 'top10_configurations.jpg'))
    
    return df