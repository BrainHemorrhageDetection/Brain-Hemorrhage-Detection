import numpy as np
import matplotlib.pyplot as plt
from prettytable import PrettyTable

def statistical_analysis(v):
    a = np.zeros((5))
    a[0] = np.min(v)
    a[1] = np.max(v)
    a[2] = np.mean(v)
    a[3] = np.median(v)
    a[4] = np.std(v)
    return a

no_of_dataset = 3
def plot_results_seg():
    Eval_all = np.load('Eval_Act.npy', allow_pickle=True)
    Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'Dice Coefficient', 'IoU']
    Dataset = ['Dataset 1', 'Dataset 2', 'Dataset 3']
    Graph_term = [0, 4, 5]  # Can be used for filtering if needed

    colors_algo = ['#4e79a7', '#59a14f', '#e15759', '#76b7b2', '#edc948']  # Better contrast
    colors_model = ['#9c755f', '#bab0ab', '#f28e2c', '#b07aa1', '#000000']

    labels_algo = ["AOA-FDATEU++", "SCO-FDATEU++", "SAA-FDATEU++", "FLO-FDATEU++", "RVU-FLO-FDATEU++"]
    labels_model = ["ResAttUNet", "UNet", "CNN-YOLO", "FDATEU++", "RVU-FLO-FDATEU++"]
    hatch_styles = ['/', '\\', '|', '-', '*']

    for n in range(Eval_all.shape[0]):
        value_all = Eval_all[n, :]
        stats = np.zeros((value_all.shape[2], value_all.shape[1], 5))

        for i in range(len(Terms)):
            for j in range(value_all.shape[1]):
                stats[i, j, 0] = np.max(value_all[:,j, i])
                stats[i, j, 1] = np.min(value_all[:,j, i])
                stats[i, j, 2] = np.mean(value_all[:,j, i])
                stats[i, j, 3] = np.median(value_all[:,j, i])
                stats[i, j, 4] = np.std(value_all[:,j, i])

        for k in range(3):
            X = np.arange(stats.shape[2])
            bar_width = 0.13

            # ======= ALGORITHMS COMPARISON ========
            plt.figure(figsize=(10, 6))
            for idx, (label, color, hatch) in enumerate(zip(labels_algo, colors_algo, hatch_styles)):
                plt.bar(X + idx * bar_width, stats[Graph_term[k], idx, :], width=bar_width,
                        color=color, edgecolor='black', hatch=hatch, label=label)

            plt.xticks(X + 2 * bar_width, ['BEST', 'WORST', 'MEAN', 'MEDIAN', 'STD'])
            plt.xlabel('Statistical Measures', fontsize=12)
            plt.ylabel(Terms[Graph_term[k]], fontsize=12)
            # plt.title(f'{Terms[Graph_term[k]]} Comparison - {Dataset[n]} (Algorithms)', fontsize=14)
            plt.grid(axis='y', linestyle='--', alpha=0.7)
            plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15),
                       ncol=3, fancybox=True, shadow=True)
            plt.tight_layout()
            plt.savefig(f"./Results/Dataset_{n + 1}_seg_{Terms[Graph_term[k]]}_Alg.png", dpi=300, bbox_inches='tight')
            plt.show()

            # ======= METHODS COMPARISON ========
            plt.figure(figsize=(10, 6))
            for idx, (label, color, hatch) in enumerate(zip(labels_model, colors_model, hatch_styles)):
                plt.bar(X + idx * bar_width, stats[Graph_term[k], idx, :], width=bar_width,
                        color=color, edgecolor='black', hatch=hatch, label=label)

            plt.xticks(X + 2 * bar_width, ['BEST', 'WORST', 'MEAN', 'MEDIAN', 'STD'])
            plt.xlabel('Statistical Measures', fontsize=12)
            plt.ylabel(Terms[Graph_term[k]], fontsize=12)
            # plt.title(f'{Terms[Graph_term[k]]} Comparison - {Dataset[n]} (Methods)', fontsize=14)
            plt.grid(axis='y', linestyle='--', alpha=0.7)
            plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15),
                       ncol=3, fancybox=True, shadow=True)
            plt.tight_layout()
            plt.savefig(f"./Results/Dataset_{n + 1}_seg_{Terms[Graph_term[k]]}_Met.png", dpi=300, bbox_inches='tight')
            plt.show()


def Plot_new():
    for a in range(3):
        Eval = np.load('Eval_Act.npy', allow_pickle=True)[a]
        Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'Dice Coefficient', 'IoU']
        Dataset = ['Dataset 1', 'Dataset 2', 'Dataset 3']
        Graph_term = [0, 4, 5]  # Can be used for filtering if needed
        for b in range(len(Graph_term)):

            labels = ['Linear', 'Relu', 'Tanh', 'Softmax', 'Sigmoid']
            values = Eval[:, 4, Graph_term[b]]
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
                ax.text(bar.get_x() + bar.get_width() / 2.0, height + 0.05, round(values[nmbr], 3),
                        ha='center', va='bottom', fontsize=9, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', fc=colors[nmbr], ec='none', alpha=0.9), color='white')
                nmbr = nmbr + 1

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
            plt.title('RVU-FLO-FDATEU++(' + Dataset[a] + ')')
            plt.tight_layout()
            path = './Results/Dataset_' + str(a + 1) + '-' + Terms[Graph_term[b]] + 'New_plot.png'
            plt.savefig(path)
            plt.show()


def Plot_Fitness():
    for a in range(3):
        conv = np.load('Fitness.npy', allow_pickle=True)[a]
        Statistics = ['BEST', 'WORST', 'MEAN', 'MEDIAN', 'STD']
        Algorithm = ["AOA-FDATEU++", "SCO-FDATEU++", "SAA-FDATEU++", "FLO-FDATEU++", "RVU-FLO-FDATEU++"]
        Value = np.zeros((conv.shape[0], 5))
        for j in range(conv.shape[0]):
            Value[j, 0] = np.min(conv[j, :])
            Value[j, 1] = np.max(conv[j, :])
            Value[j, 2] = np.mean(conv[j, :])
            Value[j, 3] = np.median(conv[j, :])
            Value[j, 4] = np.std(conv[j, :])

        Table = PrettyTable()
        Table.add_column("ALGORITHMS", Statistics)
        for j in range(len(Algorithm)):
            Table.add_column(Algorithm[j], Value[j, :])
        print('-------------------------------------------------- Statistical Analysis--------------------------------------------------')
        print(Table)

        iteration = np.arange(conv.shape[1])
        plt.plot(iteration, conv[0, :], color='r', linewidth=3, marker='>', markerfacecolor='blue', markersize=8,
                 label="AOA-FDATEU++")
        plt.plot(iteration, conv[1, :], color='g', linewidth=3, marker='>', markerfacecolor='red', markersize=8,
                 label="SCO-FDATEU++")
        plt.plot(iteration, conv[2, :], color='b', linewidth=3, marker='>', markerfacecolor='green', markersize=8,
                 label="SAA-FDATEU++")
        plt.plot(iteration, conv[3, :], color='m', linewidth=3, marker='>', markerfacecolor='yellow', markersize=8,
                 label="FLO-FDATEU++")
        plt.plot(iteration, conv[4, :], color='k', linewidth=3, marker='>', markerfacecolor='cyan', markersize=8,
                 label="RVU-FLO-FDATEU++")
        plt.xlabel('Iteration')
        plt.ylabel('Cost Function')
        plt.legend(loc=1)
        path1 = "./Results/conv_%s.png" %(str(a+1))
        plt.savefig(path1)
        plt.show()


if __name__ == '__main__':
    plot_results_seg()
    Plot_new()
    Plot_Fitness()
