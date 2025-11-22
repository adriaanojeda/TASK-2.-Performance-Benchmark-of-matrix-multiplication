import matplotlib.pyplot as plt
import numpy as np
import os

base_dir = os.path.dirname(os.path.abspath(__file__))
output_img = os.path.join(base_dir, "../results/spmv_benchmark_results.png")

labels = ['Naive (32-bit)', 'Optimized (16-bit)']
times = [1.8608, 1.9803] 
bandwidth = [14.0, 15.91] 

x = np.arange(len(labels))
width = 0.35

fig, ax1 = plt.subplots(figsize=(10, 6))

rects1 = ax1.bar(x - width/2, times, width, label='Tiempo (ms)', color='#FF6F61')
ax1.set_ylabel('Tiempo de Ejecución (ms) - Menor es mejor', color='#FF6F61', fontweight='bold')
ax1.set_title('Comparativa SpMV: Naive vs 16-bit Optimized', fontsize=14)
ax1.set_xticks(x)
ax1.set_xticklabels(labels)
ax1.tick_params(axis='y', labelcolor='#FF6F61')
ax1.set_ylim(0, max(times) * 1.3)

ax2 = ax1.twinx()
rects2 = ax2.bar(x + width/2, bandwidth, width, label='Ancho de Banda (GB/s)', color='#45B7D1')
ax2.set_ylabel('Ancho de Banda Efectivo (GB/s) - Mayor es mejor', color='#45B7D1', fontweight='bold')
ax2.set_ylim(0, max(bandwidth) * 1.3)

def autolabel(rects, ax):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.2f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold')

autolabel(rects1, ax1)
autolabel(rects2, ax2)

fig.legend(loc='upper right', bbox_to_anchor=(0.9, 0.9))

plt.tight_layout()

os.makedirs(os.path.dirname(output_img), exist_ok=True)

plt.savefig(output_img)
print(f"Gráfico guardado exitosamente en: {os.path.abspath(output_img)}")
plt.show() # comentar o descomentar si quieres verlo en ventana emergente