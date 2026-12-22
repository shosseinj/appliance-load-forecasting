"""Compare overall and high-load error, with separate labelled scales."""
import matplotlib.pyplot as plt
import pandas as pd
from forecast import ROOT

def main():
    df = pd.read_csv(ROOT/'results'/'scores.csv',index_col=0)
    plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'load','font.size':10})
    fig,axs = plt.subplots(1,2,figsize=(9.6,3.45))
    fig.subplots_adjust(left=.17,right=.98,top=.79,bottom=.17,wspace=.19)
    for i,(metric,title,limit) in enumerate([('MAE_Wh','All 672 hours',315),
                              ('high_load_MAE_Wh','62 high-load hours',1150)]):
        ax=axs[i]
        vals=df[metric]
        bars=ax.barh(range(len(vals)),vals,height=.6,
                     color=['#9FAFBF']*3+['#007871','#C65B28'])
        ax.bar_label(bars,fmt='%.1f',padding=4)
        ax.set_yticks(range(5),['Last hour','Yesterday','Last week','Ridge','Boosted trees'] if not i else [])
        ax.set(xlabel='Mean absolute error (Wh)',xlim=(0,limit))
        ax.set_title(title,loc='left',weight='bold',pad=13)
        ax.invert_yaxis()
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=5)
        ax.grid(axis='x',color='#dde4e9')
        ax.set_axisbelow(True)
    fig.savefig(ROOT/'results'/'error.svg',metadata={'Date':None})

if __name__ == '__main__':
    main()
