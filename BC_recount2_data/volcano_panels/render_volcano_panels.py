# Builds the 4-row Fig 3 (WT) / Fig 4 (G527R) panels straight from the CSVs in WT/ and G527R/,
# at print size (<= 6.5 x 8 in) with the shared style in ../fig_style.py.
# Run: python render_volcano_panels.py [out_dir]
import os, sys, ast, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
VP = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(VP)                                   # all_posthoc_and_plotting
sys.path[:0] = [VP, ROOT]
import fig_style as fs
import volcano_panels as vp
# pull the stats function out of volcano.py without running its usage cells
src = open(os.path.join(VP, 'volcano.py'), encoding='utf-8').read()
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)
          and n.name == 'calculate_expression_vs_shuffled_volcano_statistics')
ns = {}; exec(ast.get_source_segment(src, fn), ns)
ID = os.path.join(os.path.dirname(ROOT), 'update_naming')   # all_posthoc_and_plotting/update_naming
eg = {'Unperturbed': os.path.join(ID, 'unperturbed_with_motif.txt'),
      'MYT1L-bound, no motif': os.path.join(ID, 'unperturbed_noMotif.txt'),
      'Open Chromatin Control': os.path.join(ID, 'openChrom_v3.txt')}
out = sys.argv[1] if len(sys.argv) > 1 else VP   # figures land next to this script

COL_W = 2.1                         # 3 columns -> 6.36 in
ROW_H = (1.95, 1.45, 1.9)           # volcano, counts, boxplots
STEP_H = 2.05                       # RFP -> bin1-1 step row

for g in ['WT', 'G527R']:
    d = vp.load_genotype_csvs(os.path.join(VP, g))
    for name, cm, _ in d['step_groups']:
        print(g, name, len(cm))
    with fs.style():
        res = vp.plot_three_group_panel(
            element_groups=eg, normalized_motif_exp=d['normalized_motif_exp'],
            normalized_element_ids=d['normalized_element_ids'],
            normalization_results=d['normalization_results'],
            sample_names=d['sample_names'], conditions=d['conditions'],
            volcano_stat_fn=ns['calculate_expression_vs_shuffled_volcano_statistics'],
            step_groups=d['step_groups'], col_width=COL_W, row_heights=ROW_H,
            step_row_height=STEP_H, step_compact=True, annotate='stars',
            panel_letters=False, savepath=None, show=False)
        fig = res['_figure']
        fig.subplots_adjust(left=0.1, right=0.985, top=0.965, bottom=0.05,
                            hspace=0.95, wspace=0.32)
        axes = fig.get_axes()
        # volcanoes: the colour key is the Activated / Repressed legend of D
        for ax in axes[:3]:
            if ax.get_legend():
                ax.get_legend().remove()
        # rows with a shared y scale keep the y label on the first column only
        for ax in (axes[1], axes[2], axes[7], axes[8]):
            ax.set_ylabel('')
        axes[6].set_ylabel('Normalized expression\n[log$_2$(RNA/DNA) − shuffled]')
        # shorter titles / labels so neighbouring columns don't collide
        for ax in axes[3:6]:
            n = ax.get_title().split('(')[-1]
            ax.set_title('Significant elements\n(' + n)
        for ax in axes[:3]:
            ax.set_xlabel('Mean normalized expression\n[log$_2$(RNA/DNA) − shuffled]')
        # K: legend under the x tick labels (L's longer tick labels set the row depth)
        axK = axes[10]
        h, lab = axK.get_legend_handles_labels()
        axK.legend(h, lab, loc='upper center', bbox_to_anchor=(0.5, -0.36), ncol=2,
                   handlelength=1.6, columnspacing=0.8)
        # G-I: cell widths in proportion to the number of boxed elements, so a
        # group with many activated elements gets the room it needs
        row = axes[6:9]
        n_el = [max(len(ax.get_xticks()), 4) + 1.5 for ax in row]
        x0, x1 = row[0].get_position().x0, row[-1].get_position().x1
        gap = 0.035
        avail = x1 - x0 - gap * (len(row) - 1)
        x = x0
        for ax, n in zip(row, n_el):
            p = ax.get_position()
            w = avail * n / sum(n_el)
            ax.set_position([x, p.y0, w, p.height])
            x += w + gap
        # cells no longer sit under their volcano column: name the group in a
        # left title, and show the condition key once, above the widest cell
        names = ['Unperturbed', 'MYT1L-bound,\nno motif', 'Open Chromatin\nControl']
        widest = max(row, key=lambda a: a.get_position().width)
        for ax, nm in zip(row, names):
            ax.set_title('')
            ax.set_title(nm, loc='left')
            leg = ax.get_legend()
            if leg is not None:
                h, lab = leg.legend_handles, [t.get_text() for t in leg.get_texts()]
                leg.remove()
                if ax is widest:
                    ax.legend(h, lab, loc='lower center', bbox_to_anchor=(0.6, 1.0), ncol=2,
                              title='No MYT1L-activated elements',
                              handlelength=1.2, borderaxespad=0.1)
        # boxes in the element type's colour: no MYT1L solid, MYT1L bin 1 the same
        # colour shaded (the two conditions share each cell)
        import matplotlib.colors as mcolors
        def _recolour_boxes(ax, colour):
            full = mcolors.to_rgba(colour)
            light = (*full[:3], fs.G527R_ALPHA)
            leg = ax.get_legend()
            arts = list(ax.patches) + (list(leg.get_patches()) if leg else [])
            for p in arts:
                fc = mcolors.to_hex(p.get_facecolor(), keep_alpha=False).upper()
                if fc == mcolors.to_hex(fs.COND_A).upper():
                    p.set_alpha(None); p.set_facecolor(full)
                elif fc == mcolors.to_hex(fs.COND_B).upper():
                    p.set_alpha(None); p.set_facecolor(light)
        for ax, t in zip(row, eg):
            _recolour_boxes(ax, fs.TYPE[t])
        for ax in row[1:]:            # shared y scale: tick labels on the first cell only
            ax.tick_params(labelleft=False)
        for ax in row:
            for t in ax.get_xticklabels():
                t.set_rotation(90); t.set_ha('center'); t.set_rotation_mode('default')
        dense = [ax for ax in row if len(ax.get_xticks()) > 14]
        keep = []
        for ax in dense:          # many elements: smaller tick labels and stars
            for t in ax.get_xticklabels():
                t.set_fontsize(fs.MIN_SIZE); keep.append(t)
            for t in ax.texts:
                t.set_fontsize(fs.MIN_SIZE); keep.append(t)
        # L: one-line group names, angled
        axL = axes[11]
        axL.set_xticklabels([t.get_text().replace('\n', ' ') for t in axL.get_xticklabels()],
                            rotation=35, ha='right', rotation_mode='anchor')
        # marks drawn for a 17 in canvas -> print size
        for ax in axes[:3]:                               # volcano points
            for coll in ax.collections:
                coll.set_sizes([3])
                coll.set_alpha(0.85)    # few overlaps at print size
        for ax in axes[6:9]:                              # boxplot jitter points
            for coll in ax.collections:
                coll.set_sizes([2])
            for ln in ax.lines:
                ln.set_linewidth(min(ln.get_linewidth(), 0.7))
        fs.normalize_fonts(fig, keep=keep)
        letters = fs.panel_letters(fig, axes)
        for t in letters[7:9]:        # H, I have no y tick labels: clear the left title
            x, y = t.get_position()
            t.set_position((x - 0.14 / fig.get_size_inches()[0], y))
        fs.save(fig, out, f'{g}_panel')
        plt.close(fig)
