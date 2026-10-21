"""
PyFibre
Figuras ilustrativas do fluxo de segmentação célula / fibra.

Gera, a partir do dicionário `debug` preenchido por
`shg_pl_trans_segmentation`:
    * <nome>_seg_kmeans.png  -> gráfico do K-means
    * <nome>_seg_steps.png   -> painel com todas as etapas
    * <nome>_seg_XX_*.png    -> cada máscara intermediária isolada
"""
import logging

import numpy as np

logger = logging.getLogger(__name__)

FEATURE_NAMES = [r'$\theta_x$ (SHG)', r'$\theta_y$ (PL)',
                 r'$\theta_z$ (Trans)', 'Intensidade']


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def _norm(image):
    image = np.asarray(image, dtype=float)
    rng = image.max() - image.min()
    return (image - image.min()) / rng if rng > 0 else image * 0


def _change_map(before, after):
    """RGB: cinza = fibra mantida, verde = virou fibra,
    magenta = deixou de ser fibra"""
    before = np.asarray(before, dtype=bool)
    after = np.asarray(after, dtype=bool)
    rgb = np.zeros(before.shape + (3,))
    rgb[before & after] = (0.7, 0.7, 0.7)
    rgb[~before & after] = (0.1, 0.9, 0.2)
    rgb[before & ~after] = (0.9, 0.1, 0.9)
    return rgb


def create_kmeans_figure(debug, filename, n_samples=20000, ext='png'):
    """Gráfico do K-means usado na binarização."""
    plt = _plt()
    from matplotlib.lines import Line2D

    kdebug = debug['kmeans']
    centres = np.asarray(kdebug['centres'])
    cell_clusters = np.asarray(kdebug['cell_clusters'], dtype=bool)
    n_clusters = len(centres)
    cmap = plt.get_cmap('tab10' if n_clusters <= 10 else 'tab20')
    colours = [cmap(i % cmap.N) for i in range(n_clusters)]

    fig, axes = plt.subplots(2, 2, figsize=(14, 13))

    # (a) Imagem RGB falsa usada como entrada
    axes[0, 0].imshow(_norm(debug['rgb_stack']))
    axes[0, 0].set_title('(a) Stack RGB falso\n'
                         'R = SHG, G = sqrt(PL·Trans), B = CLAHE(Trans)')
    axes[0, 0].axis('off')

    # (b) Mapa de rótulos dos clusters
    labels = np.asarray(kdebug['labels'])
    label_rgb = np.array(colours)[labels][..., :3]
    axes[0, 1].imshow(label_rgb)
    axes[0, 1].set_title(f'(b) Rótulos K-means ({n_clusters} clusters)')
    axes[0, 1].axis('off')
    handles = [
        Line2D([], [], marker='s', ls='', color=colours[i],
               label=f'{i}: {"célula" if cell_clusters[i] else "fibra"}')
        for i in range(n_clusters)]
    axes[0, 1].legend(handles=handles, loc='center left',
                      bbox_to_anchor=(1.0, 0.5), fontsize=9)

    # (c) Espaço de intensidades: pixels coloridos pelo cluster
    scaled = np.asarray(kdebug['scaled_image'], dtype=float)
    values = scaled.reshape(-1, scaled.shape[-1])
    rng = np.random.RandomState(0)
    idx = rng.choice(len(values), min(n_samples, len(values)),
                     replace=False)
    sample = values[idx]
    # Rótulo = centróide mais próximo (equivalente ao predict do K-means)
    dists = ((sample[:, None, :] - centres[None, :, :]) ** 2).sum(-1)
    sample_labels = dists.argmin(axis=1)

    ax = axes[1, 0]
    ax.scatter(sample[:, 0], sample[:, 1], s=2, alpha=0.3,
               c=np.array(colours)[sample_labels])
    for i, c in enumerate(centres):
        ax.scatter(c[0], c[1], s=220,
                   marker='X' if cell_clusters[i] else 'o',
                   color=colours[i], edgecolor='k', linewidth=1.5)
        ax.annotate(str(i), (c[0], c[1]), xytext=(6, 6),
                    textcoords='offset points', fontweight='bold')
    ax.set_xlabel('Canal R (SHG)')
    ax.set_ylabel('Canal G (sqrt(PL·Trans))')
    ax.set_title('(c) Pixels no espaço de intensidades\n'
                 'X = centróide célula, o = centróide fibra')
    ax.legend(handles=[
        Line2D([], [], marker='X', ls='', color='grey', mec='k',
               ms=12, label='célula'),
        Line2D([], [], marker='o', ls='', color='grey', mec='k',
               ms=12, label='fibra')], loc='best')

    # (d) Regra de decisão: features dos centróides vs limiar
    ax = axes[1, 1]
    classifier = kdebug.get('classifier')
    if classifier is not None:
        feats = np.asarray(classifier['features'])
        boundary = np.asarray(classifier['boundary'])
        n_feat = feats.shape[1]
        for j in range(n_feat):
            ax.hlines(boundary[j], j - 0.4, j + 0.4, colors='r',
                      linestyles='--', linewidth=2,
                      label='limiar' if j == 0 else None)
            jitter = np.linspace(-0.25, 0.25, n_clusters)
            for i in range(n_clusters):
                ax.scatter(j + jitter[i], feats[i, j], s=80,
                           marker='X' if cell_clusters[i] else 'o',
                           color=colours[i], edgecolor='k')
        ax.set_xticks(range(n_feat))
        ax.set_xticklabels(FEATURE_NAMES[:n_feat])
        ax.legend(loc='best')
    ax.set_title('(d) Classificação dos centróides\n'
                 'célula se TODAS as features <= limiar')

    costs = kdebug.get('all_costs')
    if costs is not None:
        fig.suptitle('Binarização por K-means  |  custo por execução: '
                     + ', '.join(f'{c:.2f}' for c in costs)
                     + '  (escolhida: menor custo)', fontsize=13)

    fig.tight_layout()
    fig.savefig(f'{filename}.{ext}', dpi=150, bbox_inches='tight')
    plt.close(fig)


FIBRE_COLOUR = (1.0, 0.15, 0.15)   # vermelho
CELL_COLOUR = (0.0, 0.85, 1.0)     # ciano


def _base_image(debug):
    """Imagem de fundo: soma SHG + PL normalizada (tons de cinza RGB)"""
    combined = _norm(debug['shg_image'])
    if 'pl_image' in debug:
        combined = _norm(combined + _norm(debug['pl_image']))
    return np.repeat(combined[..., None], 3, axis=-1)


def _overlay(base, masks_colours, alpha=0.45):
    """Pinta cada máscara com sua cor, de forma transparente,
    sobre a imagem base. masks_colours: lista de (máscara, cor)"""
    out = base.copy()
    for mask, colour in masks_colours:
        mask = np.asarray(mask, dtype=bool)
        out[mask] = (1 - alpha) * out[mask] + alpha * np.array(colour)
    return np.clip(out, 0, 1)


def _stages(debug):
    """Lista ordenada (sufixo, título, imagem, cmap) das etapas"""
    kdebug = debug['kmeans']
    base = _base_image(debug)

    def fibre(mask):
        return _overlay(base, [(mask, FIBRE_COLOUR)])

    def fibre_cell(fibre_mask, cell_mask):
        return _overlay(base, [(fibre_mask, FIBRE_COLOUR),
                               (cell_mask, CELL_COLOUR)])

    pre = np.asarray(debug['pre_swap_fibre'], dtype=bool)
    post = np.asarray(debug['post_swap_fibre'], dtype=bool)
    changes = _overlay(base, [
        (pre & post, (0.7, 0.7, 0.7)),
        (~pre & post, (0.1, 0.9, 0.2)),
        (pre & ~post, (0.9, 0.1, 0.9))], alpha=0.6)

    return [
        ('00_shg_pl', 'SHG + PL (normalizado)', base, None),
        ('01_graph_mask',
         '1. Máscara dos grafos\n(dilatação + gaussiano)',
         fibre(debug['graph_binary']), None),
        ('02_rgb_stack', '2. Stack RGB falso',
         _norm(debug['rgb_stack']), None),
        ('03_kmeans_raw',
         '3. K-means bruto',
         fibre_cell(~kdebug['raw_cell_mask'], kdebug['raw_cell_mask']),
         None),
        ('04_kmeans_clean',
         '3b. K-means após abertura/\npreenchimento',
         fibre_cell(~kdebug['clean_cell_mask'],
                    kdebug['clean_cell_mask']), None),
        ('05_pre_refinement',
         '4. ANTES do refinamento',
         fibre_cell(debug['pre_swap_fibre'], debug['pre_swap_cell']),
         None),
        ('06_pre_morphology',
         '5. Após refinamento\n(ANTES da morfologia)',
         fibre_cell(debug['post_swap_fibre'], debug['post_swap_cell']),
         None),
        ('07_refinement_changes',
         'Mudanças do refinamento\n(verde: +fibra, magenta: -fibra)',
         changes, None),
        ('08_post_morphology_fibre',
         '6. Fibra após dilatação +\nfechamento',
         fibre(debug['post_morph_fibre']), None),
        ('09_final_fibre',
         '7. Máscara final de fibras\n(consenso grafos + K-means)',
         fibre(debug['final_fibre']), None),
        ('10_final_cell', 'Máscara final de células',
         _overlay(base, [(debug['final_cell'], CELL_COLOUR)]), None),
        ('11_final_overlay',
         'Final\n(vermelho: fibra, ciano: célula)',
         fibre_cell(debug['final_fibre'], debug['final_cell']), None),
    ]


def create_segmentation_figures(debug, filename, ext='png'):
    """Salva o gráfico do K-means, o painel de etapas e cada etapa
    individualmente. `filename` é o prefixo (sem extensão)."""
    if not debug or 'kmeans' not in debug:
        logger.info('Sem dados intermediários de segmentação '
                    '(segmentação carregada do disco?)')
        return

    from pyfibre.model.tools.figures import create_figure
    plt = _plt()

    create_kmeans_figure(debug, filename + '_seg_kmeans', ext=ext)

    stages = _stages(debug)
    n_cols = 4
    n_rows = int(np.ceil(len(stages) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4.5 * n_cols, 4.8 * n_rows))
    for ax in axes.flat:
        ax.axis('off')
    for ax, (suffix, title, image, cmap) in zip(axes.flat, stages):
        image = np.asarray(image)
        if image.dtype == bool:
            image = image.astype(float)
        ax.imshow(image, cmap=cmap)
        ax.set_title(title, fontsize=11)

        create_figure(image, f'{filename}_seg_{suffix}',
                      ext=ext, cmap=cmap or 'viridis')

    fig.suptitle('Fluxo de segmentação célula / fibra (PyFibre)',
                 fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=3.5)
    fig.savefig(f'{filename}_seg_steps.{ext}', dpi=150,
                bbox_inches='tight')
    plt.close(fig)
