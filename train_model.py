"""Train an ML regressor for objective vibration severity.
Training labels are generated from the physics model under varied scenarios.
When real labelled comfort ratings are available, replace these proxy labels.
"""
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, classification_report
from physics_twin import simulate_quarter_car, rms

def build_training_data(n=500):
    rng = np.random.default_rng(42)
    rows=[]
    roads=["Smooth","Bumpy","Rough","Pothole"]
    for _ in range(n):
        speed=float(rng.uniform(20,100))
        load=float(rng.uniform(220,420))
        damping=float(rng.uniform(900,3200))
        road=str(rng.choice(roads))
        t=np.arange(0,8,0.01)
        sim=simulate_quarter_car(t, road_kind=road, speed_kmh=speed,
                                 sprung_mass=load, damping_c=damping)
        a=sim["body_acc_mps2"]
        # Objective proxy: frequency-weighted acceleration is approximated here by
        # RMS vertical acceleration. Not a certified ISO 2631 evaluation.
        severity=rms(a)
        rows.append([speed,load,damping,roads.index(road),severity,
                     float(np.max(np.abs(a))),float(np.std(a))])
    return pd.DataFrame(rows,columns=["speed_kmh","sprung_mass_kg","damping_ns_m",
                                      "road_code","rms_accel","peak_accel","std_accel"])

def main():
    df=build_training_data()
    X=df[["speed_kmh","sprung_mass_kg","damping_ns_m","road_code"]]
    y=df["rms_accel"]
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
    model=RandomForestRegressor(n_estimators=250,random_state=42,min_samples_leaf=2)
    model.fit(Xtr,ytr)
    pred=model.predict(Xte)
    print("MAE:",mean_absolute_error(yte,pred),"R2:",r2_score(yte,pred))
    joblib.dump(model,"models/comfort_model.pkl")
    print("Saved models/comfort_model.pkl")
    df.to_csv("data/training_scenarios.csv",index=False)

if __name__=="__main__":
    main()
