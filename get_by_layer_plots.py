""" FILE TO GET BY-LAYER PLOTS. sorry didn't include main file or args for this"""

import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns 
my_colors = ["#257de0", "#f47230", "#00b894"]
custom_palette = sns.color_palette(my_colors)

df = pd.read_csv('/Users/joselyn/Documents/Work/umich/ssl-attention/cues_L2_hubert/results_seoul/hubert-english/stimulus_decisions_by_layer.csv')

cols_to_melt = ['p_aspirated', 'p_lenis', 'p_fortis']
df_melted = df.melt(
    id_vars=[col for col in df.columns if col not in cols_to_melt],
    value_vars=cols_to_melt,
    var_name='sound_type',
    value_name="probability",
    col_level=None,
    ignore_index=True,
)

df_melted = df_melted.loc[df_melted['layer'] == 10]


plt.figure(dpi=400, figsize=(4,4))

g = sns.lineplot(data = df_melted, x='vot', y='probability', hue='sound_type', palette = custom_palette, marker='o', errorbar='se')
g.set(ylim=(0, 1), xlabel="Voice Onset Time (ms)", ylabel="Probability")

plt.figure(dpi=400, figsize=(4,4))

g = sns.lineplot(data = df_melted, x='f0', y='probability', hue='sound_type', palette = custom_palette, marker='o', errorbar='se')
g.set(ylim=(0, 1), xlabel="Fundamental Frequency (hz)", ylabel="Probability")

plt.figure(dpi=400, figsize=(4,4))

g = sns.lineplot(data = df_melted, x='closure', y='probability', hue='sound_type', palette = custom_palette, marker='o', errorbar='se')
g.set(ylim=(0, 1), xlabel="Closure Duration (ms)", ylabel="Probability")

