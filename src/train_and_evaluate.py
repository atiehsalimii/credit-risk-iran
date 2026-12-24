# -*- coding: utf-8 -*-
"""Reproducible model training. See README for the full data-generation assumptions."""
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,confusion_matrix
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'data'/'Iran_Synthetic_Credit_Dataset.csv'; OUT=ROOT/'outputs'; MODELS=ROOT/'models'
df=pd.read_csv(DATA); y=df.pop('default_12m'); X=df
num=[c for c in X if X[c].dtype!='object']; cat=[c for c in X if X[c].dtype=='object']
prep=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('ohe',OneHotEncoder(handle_unknown='ignore'))]),cat)])
models={'Logistic Regression':LogisticRegression(max_iter=1500,class_weight='balanced'),'Decision Tree':DecisionTreeClassifier(max_depth=6,min_samples_leaf=60,class_weight='balanced',random_state=42),'Random Forest':RandomForestClassifier(n_estimators=220,min_samples_leaf=12,max_features='sqrt',class_weight='balanced_subsample',n_jobs=-1,random_state=42),'Gradient Boosting':GradientBoostingClassifier(n_estimators=140,learning_rate=.045,max_depth=2,min_samples_leaf=50,random_state=42)}
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,stratify=y,random_state=42); rows=[]; pipes={}
for name,model in models.items():
 p=Pipeline([('prep',prep),('model',model)]); p.fit(Xtr,ytr); prob=p.predict_proba(Xte)[:,1]; pred=(prob>=.5).astype(int); tn,fp,fn,tp=confusion_matrix(yte,pred,labels=[0,1]).ravel(); rows.append({'model':name,'accuracy':accuracy_score(yte,pred),'precision':precision_score(yte,pred,zero_division=0),'recall':recall_score(yte,pred,zero_division=0),'f1':f1_score(yte,pred,zero_division=0),'roc_auc':roc_auc_score(yte,prob),'pr_auc':average_precision_score(yte,prob),'tn':tn,'fp':fp,'fn':fn,'tp':tp}); pipes[name]=p
res=pd.DataFrame(rows).sort_values('roc_auc',ascending=False); OUT.mkdir(exist_ok=True); res.to_csv(OUT/'Model_Comparison.csv',index=False); best=res.iloc[0]['model']; joblib.dump(pipes[best],MODELS/'iran_synthetic_credit_model.joblib'); import json; (MODELS/'model_metadata.json').write_text(json.dumps({'model':best,'features':list(X.columns),'target':'default_12m','training_data':'synthetic, simulated Iran-context records'},ensure_ascii=False,indent=2),encoding='utf-8'); print(res.to_string(index=False)); print('Selected:',best)
