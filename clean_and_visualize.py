import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

def python_basics_demo():
    columns = ["Duration", "Date", "Pulse", "Maxpulse", "Calories"]  
    units = {"Duration": "min", "Pulse": "bpm", "Maxpulse": "bpm",
             "Calories": "kcal"}                                        
    numeric = tuple(units)                                             
    unique_units = set(units.values())                                  
    labels = [f"{c} ({units[c]})" for c in columns if c in units]       
    print("Columns:", columns)
    print("Units dict:", units)
    print("Numeric columns tuple:", numeric)
    print("Distinct units set:", unique_units)
    print("Labels:", labels)

def describe_column(series):
   
    return {"count": int(series.count()), "missing": int(series.isna().sum()),
            "mean": round(float(series.mean()), 2), "min": float(series.min()), "max": float(series.max())}

def load(path):
    df = pd.read_csv(path)
    print("Shape:", df.shape)
    print(df.head(), "\n")
    print(df.dtypes, "\n")
    print("Missing values:\n", df.isna().sum(), "\n")
    print("Duplicate rows:", df.duplicated().sum())
    return df

def clean(df):
    log = []                                   
    df = df.copy()

   
    df["Date"] = (df["Date"].astype("string").str.replace("'", "", regex=False)
                  .str.replace("/", "", regex=False))
    df["Date"] = pd.to_datetime(df["Date"], format="%Y%m%d", errors="coerce")
    log.append("Date: removed quotes, parsed '2020/12/01' and '20201226' formats to datetime")

   
    n = df.duplicated().sum()
    df = df.drop_duplicates().reset_index(drop=True)
    log.append(f"Duplicates: removed {n} duplicate row (2020-12-12)")

   
    n = df["Date"].isna().sum()
    df["Date"] = df["Date"].interpolate()
    log.append(f"Date: filled {n} missing value by interpolation (2020-12-22)")

   
    bad = df["Duration"] > 300
    log.append(f"Duration: corrected {int(bad.sum())} outlier 450 -> 45 (typo)")
    df.loc[bad, "Duration"] = 45

   
    swap = df["Pulse"] > df["Maxpulse"]
    log.append(f"Pulse/Maxpulse: swapped values in {int(swap.sum())} row where Pulse > Maxpulse")
    df.loc[swap, ["Pulse", "Maxpulse"]] = df.loc[swap, ["Maxpulse", "Pulse"]].values

   
    n = df["Calories"].isna().sum()
    df["Calories"] = df["Calories"].fillna(df.groupby("Duration")["Calories"].transform("median"))
    log.append(f"Calories: filled {n} missing values with the median for the same Duration")
    return df, log

def add_columns(df):
    df = df.copy()
    df["Weekday"] = df["Date"].dt.day_name()
    df["Week"] = ((df["Date"].dt.day - 1) // 7 + 1)                 # week of month 1-5
    df["Calories_per_min"] = (df["Calories"] / df["Duration"]).round(2)
    df["Pulse_gap"] = df["Maxpulse"] - df["Pulse"]
    df["Intensity"] = np.select(
        [df["Maxpulse"] < 120, df["Maxpulse"] < 135],
        ["Light", "Moderate"], default="Hard")
    df["Long_session"] = df["Duration"] >= 60
    return df

def merge_weekly(df):
    
    weekly = (df.groupby("Week")
                .agg(Week_calories=("Calories", "sum"),
                     Week_avg_pulse=("Pulse", "mean"),
                     Sessions=("Date", "count"))
                .round(1).reset_index())
    merged = df.merge(weekly, on="Week", how="left")
    merged["Pct_of_week_calories"] = (merged["Calories"] / merged["Week_calories"] * 100).round(1)
    return merged, weekly

def plot_all(df, weekly):
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    fig.suptitle("Workout Log, December 2020", fontsize=16, fontweight="bold")

    ax[0, 0].plot(df["Date"], df["Calories"], marker="o", color="#2F5597")        
    ax[0, 0].set_title("Calories burned per day"); ax[0, 0].set_ylabel("Calories")
    ax[0, 0].tick_params(axis="x", rotation=45)

    sns.histplot(df["Calories"], bins=8, kde=True, color="#548235", ax=ax[0, 1])    
    ax[0, 1].set_title("Distribution of calories")

    sns.scatterplot(data=df, x="Duration", y="Calories", hue="Intensity",
                    hue_order=["Light", "Moderate", "Hard"], s=70, ax=ax[0, 2])     
    ax[0, 2].set_title("Duration vs calories")

    sns.boxplot(data=df, x="Intensity", y="Calories_per_min",
                order=["Light", "Moderate", "Hard"], hue="Intensity",
                palette="Set2", legend=False, ax=ax[1, 0])                           
    ax[1, 0].set_title("Calories per minute by intensity")

    ax[1, 1].bar(weekly["Week"].astype(str), weekly["Week_calories"], color="#7030A0") 
    ax[1, 1].set_title("Total calories per week"); ax[1, 1].set_xlabel("Week of month")

    corr = df[["Duration", "Pulse", "Maxpulse", "Calories"]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax[1, 2]) 
    ax[1, 2].set_title("Correlation matrix")

    fig.tight_layout()
    fig.savefig("dashboard.png", dpi=150)


def main():
    print("=== PYTHON BASICS ===");  python_basics_demo()
    print("\n=== LOAD AND INSPECT ==="); raw = load("data.csv")
    print("\nColumn summary (before cleaning):")
    for c in ["Duration", "Pulse", "Maxpulse", "Calories"]:
        print(f"  {c}: {describe_column(raw[c])}")

    print("\n=== CLEAN ===")
    df, log = clean(raw)
    for line in log: print(" -", line)
    print("Missing values after cleaning:", int(df.isna().sum().sum()))

    print("\n=== NEW COLUMNS ===")
    df = add_columns(df)
    print(df.head().to_string(index=False))

    print("\n=== FILTER ROWS ===")
    hard = df[(df["Intensity"] == "Hard") & (df["Calories"] > 300)]
    print(f"Hard sessions with more than 300 calories: {len(hard)}")
    print(hard[["Date", "Duration", "Maxpulse", "Calories"]].to_string(index=False))
    print("\nSessions of 45 minutes or less:", len(df[df["Duration"] <= 45]))
    print("Weekend sessions:", len(df[df["Weekday"].isin(["Saturday", "Sunday"])]))
    top = df.nlargest(3, "Calories_per_min")[["Date", "Duration", "Calories", "Calories_per_min"]]
    print("\nTop 3 sessions by calories per minute:\n", top.to_string(index=False))

    print("\n=== MERGE ===")
    merged, weekly = merge_weekly(df)
    print(weekly.to_string(index=False))

    print("\n=== INTENSITY SUMMARY ===")
    print(df.groupby("Intensity").agg(sessions=("Date", "count"),
          avg_calories=("Calories", "mean"), avg_cal_per_min=("Calories_per_min", "mean")).round(2))

    plot_all(df, weekly)
    merged.to_csv("data_clean.csv", index=False)
    print("\nSaved: data_clean.csv, dashboard.png")

if __name__ == "__main__":
    main()
