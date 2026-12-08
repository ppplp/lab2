from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from download_data import ensure_data
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"plots"
FEATURES=["FSIQ","VIQ","PIQ","Weight","Height"]
def main():
    ensure_data(); OUT.mkdir(exist_ok=True)
    brain=pd.read_csv(ROOT/"brainsize.txt",sep="\t",na_values=["NA"])
    brain["Gender"]=brain["Gender"].astype("string").str.strip()
    for gender in ("Female","Male"):
        group=brain[brain["Gender"].str.lower()==gender.lower()]
        for feature in FEATURES:
            fig,ax=plt.subplots(figsize=(7,5)); sns.scatterplot(data=group,x=feature,y="MRI_Count",ax=ax)
            ax.set_title(f"{gender}: {feature} и MRI_Count"); fig.tight_layout()
            fig.savefig(OUT/f"scatter_{gender.lower()}_{feature.lower()}.png",dpi=150); plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,6)); corr=group[FEATURES+["MRI_Count"]].corr(method="pearson")
        sns.heatmap(corr,annot=True,cmap="coolwarm",center=0,fmt=".2f",ax=ax)
        ax.set_title(f"Матрица корреляций: {gender}"); fig.tight_layout()
        fig.savefig(OUT/f"heatmap_{gender.lower()}.png",dpi=150); plt.close(fig)
    print(f"Графики сохранены: {OUT}")
if __name__=="__main__": main()
