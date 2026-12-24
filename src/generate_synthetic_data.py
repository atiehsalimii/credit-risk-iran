# -*- coding: utf-8 -*-
"""Generate an illustrative Iran-context synthetic credit dataset. No real bank data."""
from pathlib import Path
import numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'data'; OUT.mkdir(exist_ok=True)
rng=np.random.default_rng(1405); n=15000
income=np.clip(rng.lognormal(np.log(42_000_000),.62,n),12_000_000,350_000_000)
essential=np.clip(income*rng.uniform(.28,.72,n),4_000_000,250_000_000)
existing=np.clip(income*rng.beta(1.6,5.0,n)*.9,0,180_000_000)
loan=np.clip(rng.lognormal(np.log(180_000_000),.75,n),20_000_000,1_500_000_000)
term=rng.choice([6,12,18,24,36,48,60],n,p=[.05,.10,.10,.18,.30,.15,.12]); rate=rng.uniform(18,30,n); r=rate/1200
pmt=loan*r*(1+r)**term/((1+r)**term-1); delay=np.clip(rng.poisson(1.2,n),0,12)
maxdpd=np.where(delay==0,0,np.clip(rng.gamma(2,12,n),1,180)); bounced=rng.binomial(2,.10,n)
job=np.clip(rng.gamma(3,24,n),1,360); employment=rng.choice(['حقوق‌بگیر','آزاد','قراردادی','بازنشسته'],n,p=[.48,.24,.20,.08])
collateral=np.clip(rng.lognormal(np.log(.65),.7,n),0,3); prior=rng.poisson(1.7,n)
ratio=(existing+pmt)/income; free=(income-essential-existing-pmt)/income
logit=(-2.7+2.4*np.clip(ratio,0,2)+.17*delay+.018*maxdpd+1.0*bounced-.006*np.minimum(job,180)-.9*np.clip(collateral,0,2)-.25*np.minimum(prior,5)+.9*np.maximum(0,.15-free)+np.where(employment=='آزاد',.25,0)+np.where(employment=='قراردادی',.18,0)+rng.normal(0,.35,n))
prob=1/(1+np.exp(-logit)); y=rng.binomial(1,prob)
df=pd.DataFrame({'income_toman':income.round().astype(int),'essential_expense_toman':essential.round().astype(int),'existing_debt_toman':existing.round().astype(int),'requested_loan_toman':loan.round().astype(int),'term_months':term,'annual_rate_pct':rate.round(2),'late_payments_12m':delay,'max_days_past_due_12m':maxdpd.round().astype(int),'bounced_checks_24m':bounced,'employment_months':job.round().astype(int),'employment_type':employment,'collateral_coverage_ratio':collateral.round(3),'previous_loans_count':prior,'default_12m':y})
df.to_csv(OUT/'Iran_Synthetic_Credit_Dataset.csv',index=False,encoding='utf-8-sig'); print('Saved',len(df),'synthetic records')
