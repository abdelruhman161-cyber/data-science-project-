#block 1
import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error as mse
from sklearn.cluster import KMeans
import warnings; warnings.filterwarnings('ignore')
#block 2
class Project:
    def __init__(self, path):
        self.df = pd.read_csv("C:\\Users\\NEWVISION\\OneDrive\\Desktop\\project DS\\customer_segmentation_dirty.csv")
    def handle_missing(self):
        num = self.df.select_dtypes(include=np.number).columns
        cat = self.df.select_dtypes(exclude=np.number).columns
        if len(num): self.df[num] = SimpleImputer(strategy='mean').fit_transform(self.df[num])
        if len(cat): self.df[cat] = SimpleImputer(strategy='most_frequent').fit_transform(self.df[cat])

    def eda(self):
        num = self.df.select_dtypes(include=np.number).columns
        cat = self.df.select_dtypes(exclude=np.number).columns
        if len(num) >= 2: sns.scatterplot(x=self.df[num[0]], y=self.df[num[1]]); plt.show()
        if len(cat): sns.countplot(x=self.df[cat[0]]); plt.show(); self.df[cat[0]].value_counts().plot.pie(); plt.show()
#block 3
    def preprocess(self, target):
        self.target = target
        for c in self.df.select_dtypes(exclude=np.number).columns:
            self.df[c] = LabelEncoder().fit_transform(self.df[c].astype(str))
        self.X = StandardScaler().fit_transform(self.df.drop(columns=[target]))
        self.y = self.df[target]
        self.X_tr, self.X_te, self.y_tr, self.y_te = train_test_split(self.X, self.y, test_size=0.2, random_state=42)

    def regress(self):
        for name, M in [('Linear', LinearRegression), ('Ridge', Ridge), ('Lasso', Lasso)]:
            preds = M().fit(self.X_tr, self.y_tr).predict(self.X_te)
            print(f"{name} | MSE: {mse(self.y_te, preds):.2f} | RMSE: {np.sqrt(mse(self.y_te, preds)):.2f}")
#block 4
    def cluster(self):
        plt.plot(range(1, 11), [KMeans(k, random_state=42).fit(self.X).inertia_ for k in range(1, 11)], 'o--')
        plt.show()
        self.df['Cluster'] = KMeans(3, random_state=42).fit_predict(self.X)
        num = self.df.select_dtypes(include=np.number).columns
        if len(num) >= 2:
            sns.scatterplot(x=self.df[num[0]], y=self.df[num[1]], hue=self.df['Cluster'], palette='Set1')
            plt.show()
        
if __name__ == "__main__":
    path = "C:\\Users\\NEWVISION\\OneDrive\\Desktop\\project DS\\customer_segmentation_dirty.csv"
    try: 
        pd.read_csv(path)
#block 5
    except: 
        pd.DataFrame({'Area':[50, np.nan, 200, 150], 'Type':['U','S',np.nan,'U'], 'Customer_Score':[100, 200, 300, 250]}).to_csv(path, index=False)
    
    p = Project("C:\\Users\\NEWVISION\\OneDrive\\Desktop\\project DS\\customer_segmentation_dirty.csv")
    p.handle_missing()
    p.eda()
    p.preprocess('Customer_Score')
    p.regress()
    p.cluster()