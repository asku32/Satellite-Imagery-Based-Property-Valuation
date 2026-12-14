#!/usr/bin/env python
# coding: utf-8

# In[16]:


import matplotlib.pyplot as plt
import matplotlib.patches as patches

def draw_architecture_diagram():
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis('off')

    
    def draw_box(x, y, width, height, text, color='#E6F3FF'):
        rect = patches.FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.1", 
                                      linewidth=2, edgecolor='black', facecolor=color)
        ax.add_patch(rect)
        ax.text(x + width/2, y + height/2, text, ha='center', va='center', fontsize=10, fontweight='bold')
        return x + width, y + height/2  

    
    draw_box(0.5, 6, 2.5, 1, "Satellite Images\n(Lat/Long)", '#FFDDC1')
    ax.arrow(3.1, 6.5, 1, 0, head_width=0.15, head_length=0.2, fc='k', ec='k')
    
    draw_box(4.5, 6, 2.5, 1, "CNN (ResNet50)\nFeature Extractor", '#FFABAB')
    ax.arrow(7.1, 6.5, 1, 0, head_width=0.15, head_length=0.2, fc='k', ec='k')
    
    draw_box(8.5, 6, 2.5, 1, "Visual Embeddings\n(2048 Vectors)", '#FFC3A0')
    
    
    draw_box(0.5, 2, 2.5, 1, "Tabular Data\n(Bedrooms, SqFt)", '#C1E1C1')
    ax.arrow(3.1, 2.5, 4.5, 0, head_width=0.15, head_length=0.2, fc='k', ec='k') # Long arrow
    
    
    ax.arrow(9.75, 6, 0, -1.8, head_width=0.15, head_length=0.2, fc='k', ec='k') # From Image
    ax.arrow(7.8, 2.5, 1.8, 0.8, head_width=0.15, head_length=0.2, fc='k', ec='k') # From Tabular (approx)

    draw_box(8.5, 3.5, 2.5, 1, "Feature Fusion\n(Concatenation)", '#D5AAFF')
    ax.arrow(9.75, 3.5, 0, -1, head_width=0.15, head_length=0.2, fc='k', ec='k')
    
    
    draw_box(8.5, 1, 2.5, 1, "Regressor Model\n(XGBoost / RF)", '#85E3FF')
    ax.arrow(9.75, 1, 0, -0.6, head_width=0.15, head_length=0.2, fc='k', ec='k')
    
    ax.text(9.75, 0.2, "Final Price Prediction", ha='center', va='center', fontsize=12, fontweight='bold', color='green')

    plt.title("Multimodal Regression Pipeline", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('architecture_diagram.png', dpi=300)
    print("Diagram saved as 'architecture_diagram.png'")
    plt.show()

draw_architecture_diagram()


# In[ ]:




