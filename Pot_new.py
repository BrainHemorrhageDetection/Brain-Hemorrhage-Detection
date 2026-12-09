import matplotlib.pyplot as plt
import numpy as np


def Plot_new():
    for a in range(3):
        Eval= np.load('Eval_Act.npy',allow_pickle = True)[a]
        Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'Dice Coefficient', 'IoU']
        Dataset = ['Dataset 1', 'Dataset 2', 'Dataset 3']
        Graph_term = [0, 4, 5]  # Can be used for filtering if needed
        for b in range(len(Graph_term)):

            labels = ['Linear', 'Relu', 'Tanh', 'Softmax', 'Sigmoid']
            values = Eval[:,4,Graph_term[b]]
            colors = ['#c3d200', '#55c2c7', '#00394f', '#d62f56', '#fab611']

            # Y-axis tick values and their background colors
            # y_ticks = [10, 12, 14, 16, 18, 20]
            y_colors = {
                values[0]: colors[0],
                values[1]: colors[1],
                values[2]: colors[2],
                values[3]: colors[3],
                values[4]: colors[4],
            }

            # Plot setup
            fig, ax = plt.subplots(figsize=(10, 6))
            bars = ax.bar(labels, values, color=colors, width=0.2)

            # Add text boxes above bars
            nmbr = 0
            for bar in bars:
                nmbr = nmbr
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2.0, height+0.05 , round(values[nmbr], 3),
                        ha='center', va='bottom', fontsize=9,fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', fc=colors[nmbr], ec='none', alpha=0.9), color='white')
                nmbr = nmbr+1

            # Set y-limits and ticks
            ax.set_ylim(0, 1.1)

            # Formatting
            ax.set_axisbelow(True)
            ax.yaxis.grid(True, linestyle='-', color='lightgray')
            ax.spines['right'].set_visible(False)
            ax.spines['top'].set_visible(False)
            plt.xticks(rotation=15)
            plt.xlabel('Activation Function', fontsize=12)
            plt.ylabel(Terms[Graph_term[b]], fontsize=12)
            plt.title('RVU-FLO-FDATEU++('+Dataset[a]+')')
            plt.tight_layout()
            path = './Results/Dataset_'+str(a+1)+'-'+Terms[Graph_term[b]]+'New_plot.png'
            plt.savefig(path)
            plt.show()

Plot_new()

