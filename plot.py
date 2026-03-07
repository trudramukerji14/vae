import numpy as np
import matplotlib.pyplot as plt


def save_grid(samples, path):
    """Save a tensor of generated images (n, 28, 28) as a horizontal grid."""
    combined = np.hstack([s for s in samples])
    fig, ax = plt.subplots(figsize=(len(samples) * 1.5, 1.5))
    ax.imshow(combined, cmap='gray')
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"Saved to {path}")


def plot_sample_evolution_grid(results_dict, exp_keys, exp_titles, epochs=[0, 4, 10, 14, 19]):
    num_cols = len(exp_keys)
    num_rows = len(epochs)

    fig, axes = plt.subplots(num_rows, num_cols, figsize=(num_cols * 3.5, num_rows * 1.5))

    for col_idx, key in enumerate(exp_keys):
        history = results_dict[key]['sample_history']

        for row_idx, epoch in enumerate(epochs):
            ax = axes[row_idx, col_idx]
            samples = history[epoch]
            combined_strip = np.hstack([s for s in samples])

            ax.imshow(combined_strip, cmap='gray')
            ax.axis('off')

            if row_idx == 0:
                ax.set_title(exp_titles[col_idx], fontweight='bold', pad=10)
            if col_idx == 0:
                ax.text(-15, 14, f"Epoch {epoch}", va='center', ha='right', fontsize=11, fontweight='bold')

    plt.tight_layout()
    plt.show()


def plot_annealing_study(results_dict):
    dataset_names = ['mnist2', 'mnist10']
    metrics = [
        ('train_total', 'Total Train Loss'),
        ('train_recon', 'Reconstruction Loss (MSE)'),
        ('train_kl', 'KL Divergence')
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Impact of KL Annealing on VAE Optimization ($d=20$)', fontsize=16, y=1.02)

    for row_idx, ds in enumerate(dataset_names):
        key_no_ann = next((k for k in results_dict if ds in k and "d20" in k and "no_anneal" in k), None)
        key_ann = next((k for k in results_dict if ds in k and "d20" in k and "anneal" in k and "no_anneal" not in k), None)

        if not key_no_ann or not key_ann:
            print(f"Skipping {ds}: missing d20 files for comparison.")
            continue

        for col_idx, (m_key, m_name) in enumerate(metrics):
            ax = axes[row_idx, col_idx]
            data_no_ann = results_dict[key_no_ann]['losses'][m_key]
            data_ann = results_dict[key_ann]['losses'][m_key]
            epochs = range(len(data_no_ann))

            ax.plot(epochs, data_no_ann, label='Fixed $\\beta=1$ (No Anneal)',
                    color='#d62728', linestyle='--', linewidth=2)
            ax.plot(epochs, data_ann, label='Linear Annealing',
                    color='#1f77b4', linewidth=2)

            if row_idx == 0:
                ax.set_title(m_name, fontsize=14, fontweight='bold')
            if col_idx == 0:
                ax.set_ylabel(f"{ds.upper()}\n\nLoss Value", fontsize=12, fontweight='bold')

            ax.set_xlabel('Epoch')
            ax.legend(frameon=True, facecolor='white', framealpha=0.8)
            ax.grid(True, which='both', linestyle='--', alpha=0.5)
            if m_key == 'train_kl':
                ax.set_facecolor('#f9f9f9')

    plt.tight_layout()
    plt.savefig('annealing_comparison_grid.png', bbox_inches='tight', dpi=300)
    plt.show()


def plot_active_dim_comparison(results_dict):
    mnist2_keys = [
        ('mnist2_d1_legacy_no_anneal', 'd=1 Legacy'),
        ('mnist2_d20_legacy_no_anneal', 'd=20 No-Ann'),
        ('mnist2_d20_legacy_anneal', 'd=20 Anneal')
    ]
    mnist10_keys = [
        ('mnist10_d5_legacy_no_anneal', 'd=5 Legacy'),
        ('mnist10_d20_legacy_no_anneal', 'd=20 No-Ann'),
        ('mnist10_d20_legacy_anneal', 'd=20 Anneal')
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    def draw_bars(ax, keys, title):
        labels = [item[1] for item in keys]
        counts = [results_dict[item[0]]['active_counts'] for item in keys]
        colors = ['#aec7e8', '#ff7f0e', '#1f77b4']

        bars = ax.bar(labels, counts, color=colors)
        ax.set_title(title, fontweight='bold', fontsize=14)
        ax.set_ylabel('Active Dimensions', fontsize=12)
        ax.set_ylim(0, 22)
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height + 0.3,
                    f'{int(height)}', ha='center', va='bottom', fontweight='bold')

    draw_bars(ax1, mnist2_keys, 'MNIST-2 Active Dimensions')
    draw_bars(ax2, mnist10_keys, 'MNIST-10 Active Dimensions')

    plt.tight_layout()
    plt.show()
