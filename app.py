from flask import Flask, render_template
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

app = Flask(__name__)
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "Dataset", "Online_Consumer_Spending_Responses.xlsx")
STATIC = os.path.join(ROOT, "static")

spending = {"Below ₹1,000":500,"₹1,000–₹2,000":1500,"₹2,001–₹5,000":3500,"₹5,001–₹10,000":7500,"Above ₹10,000":12500}
orders = {"1–2":1.5,"3–5":4,"6–10":8,"11–15":13,"Above 15":18}
average = {"Below ₹500":250,"₹500–₹1,000":750,"₹1,001–₹2,000":1500,"₹2,001–₹5,000":3500,"Above ₹5,000":6000}

@app.route("/")
def home():
    df = pd.read_excel(DATA, sheet_name="Form responses 1").drop_duplicates().dropna().copy()
    df["Spending"] = df.iloc[:,3].astype(str).str.strip().map(spending)
    df["Orders"] = df.iloc[:,7].astype(str).str.strip().map(orders)
    df["Average"] = df.iloc[:,8].astype(str).str.strip().map(average)
    if df[["Spending","Orders","Average"]].isnull().any().any():
        return "Check survey response categories in the Excel file.", 500

    stats = {}
    for col, label, prefix in [("Spending","Monthly Spending","₹"),("Orders","Orders per Month",""),("Average","Average Order Spending","₹")]:
        s=df[col]
        stats[label]={"mean":f"{prefix}{s.mean():,.2f}","median":f"{prefix}{s.median():,.2f}",
          "mode":", ".join(f"{prefix}{v:g}" for v in s.mode()),"variance":f"{s.var():,.2f}","std":f"{s.std():,.2f}"}

    x=df["Orders"].to_numpy(); y=df["Spending"].to_numpy()
    a,b,c=np.polyfit(x,y,2); corr=df["Orders"].corr(df["Spending"])
    rate=2*a*x.mean()+b

    plt.figure(figsize=(8,4)); plt.bar(range(1,len(y)+1),y); plt.title("Monthly Consumer Spending")
    plt.xlabel("Consumer Number"); plt.ylabel("Estimated Spending (INR)"); plt.tight_layout()
    plt.savefig(STATIC+"/monthly_spending.png",dpi=130); plt.close()

    plt.figure(figsize=(6,5)); df.iloc[:,2].value_counts().plot(kind="pie",autopct="%1.1f%%",startangle=90)
    plt.title("Online Shopping Frequency"); plt.ylabel(""); plt.tight_layout()
    plt.savefig(STATIC+"/shopping_frequency.png",dpi=130); plt.close()

    plt.figure(figsize=(8,4)); plt.scatter(x,y,label="Survey responses")
    line=np.linspace(x.min(),x.max(),100); plt.plot(line,a*line**2+b*line+c,label="Quadratic fit")
    plt.title("Consumer Spending Analysis"); plt.xlabel("Monthly Orders (midpoint estimate)")
    plt.ylabel("Monthly Spending (INR, midpoint estimate)"); plt.legend(); plt.tight_layout()
    plt.savefig(STATIC+"/spending_scatter.png",dpi=130); plt.close()

    return render_template("index.html", total=len(df), stats=stats, corr=f"{corr:.2f}",
      model=f"S(x) = {a:.2f}x² + {b:.2f}x + {c:.2f}",
      derivative=f"S'(x) = {2*a:.2f}x + {b:.2f}", rate=f"{rate:.2f}",
      frequency=df.iloc[:,2].value_counts().to_dict(),
      categories=df.iloc[:,4].value_counts().to_dict(),
      payments=df.iloc[:,5].value_counts().to_dict(),
      spending_ranges=df.iloc[:,3].value_counts().to_dict())

if __name__ == "__main__":
    app.run(host="127.0.0.1",port=5000,debug=False)
