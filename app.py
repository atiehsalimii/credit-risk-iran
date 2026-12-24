# -*- coding: utf-8 -*-
from pathlib import Path
import math, json
import joblib, numpy as np, pandas as pd, streamlit as st
ROOT=Path(__file__).resolve().parent
MODEL=joblib.load(ROOT/'models'/'iran_synthetic_credit_model.joblib')
META=json.loads((ROOT/'models'/'model_metadata.json').read_text(encoding='utf-8'))
MIN_WAGE_DAILY_RIAL=5_541_850
MIN_WAGE_MONTHLY_TOMAN=MIN_WAGE_DAILY_RIAL*30/10
st.set_page_config(page_title='همراه مالی | ریسک اعتباری',page_icon='🇮🇷',layout='wide')
st.markdown('''<style>@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;600;700;800&display=swap');html,body,[class*="css"]{font-family:Vazirmatn,Tahoma,sans-serif}.stApp{background:linear-gradient(130deg,#071827,#10364b 60%,#0b514f);color:#fff}.block-container{max-width:1300px;padding-top:1.4rem}[data-testid="stMetric"]{background:#123d50;border:1px solid #2d7880;padding:14px;border-radius:14px}.stButton>button{background:#36d3b2;color:#062331;border:0;border-radius:10px;font-weight:800}</style>''',unsafe_allow_html=True)
st.markdown('# 🇮🇷 همراه مالی | سامانه تصمیم‌یار ریسک اعتباری')
st.caption('پروژه تمرین ۶ بانکداری دیجیتال | تحلیل ریسک اعتباری با مدل‌های آماری و یادگیری ماشین')
st.warning('مدل با داده مصنوعیِ شبیه‌سازی‌شده و ویژگی‌های سناریوی ایران آموزش دیده است؛ داده واقعی بانکی نیست و PD آن برای اعطای واقعی وام معتبر نیست.')
with st.expander('مبنای مزد و محدودیت‌ها'):
 st.write(f'حداقل مزد پایه روزانه ۱۴۰۵: {MIN_WAGE_DAILY_RIAL:,.0f} ریال؛ معادل ماه ۳۰روزه {MIN_WAGE_MONTHLY_TOMAN:,.0f} تومان، بدون مزایا و کسورات. این عدد حداقل مزد پایه است، نه دریافتی خالص همه افراد.')
 st.write('نرخ ارز و قیمت گوشی را خودتان با نرخ روز وارد کنید. سناریوهای ارز پیش‌بینی قطعی نیستند. نرخ وام نیز فرضی است و باید کارمزد، بیمه و هزینه‌های جانبی بررسی شود.')

t1,t2,t3,t4=st.tabs(['🏦 اعتبارسنجی وام','📱 خرید آیفون','💱 سناریوی ارز','🧠 روش و نتایج'])
def pmt(principal,annual,months):
 if months<=0:return 0
 r=annual/1200
 return principal/months if r==0 else principal*r*(1+r)**months/((1+r)**months-1)
with t1:
 st.subheader('پرونده اعتباری مشتری')
 c1,c2,c3=st.columns(3)
 income=c1.number_input('درآمد خالص ماهانه (تومان)',min_value=0,value=45_000_000,step=1_000_000)
 essential=c2.number_input('هزینه ضروری ماهانه (تومان)',min_value=0,value=20_000_000,step=1_000_000)
 existing=c3.number_input('اقساط و بدهی فعلی (تومان)',min_value=0,value=6_000_000,step=500_000)
 c4,c5,c6=st.columns(3)
 loan=c4.number_input('مبلغ وام درخواستی (تومان)',min_value=0,value=200_000_000,step=5_000_000)
 months=c5.selectbox('مدت بازپرداخت (ماه)',[6,12,18,24,36,48,60],index=4)
 rate=c6.number_input('نرخ سالانه فرضی (%)',min_value=0.0,max_value=100.0,value=23.0,step=.5)
 c7,c8,c9=st.columns(3)
 late=c7.number_input('تعداد تأخیر در ۱۲ ماه',0,12,1)
 dpd=c8.number_input('بیشترین روز تأخیر',0,180,15)
 bounced=c9.number_input('چک برگشتی در ۲۴ ماه',0,2,0)
 c10,c11,c12=st.columns(3)
 job=c10.number_input('سابقه اشتغال (ماه)',0,360,36)
 employment=c11.selectbox('نوع اشتغال',['حقوق‌بگیر','آزاد','قراردادی','بازنشسته'])
 collateral=c12.slider('پوشش وثیقه نسبت به وام',0.0,3.0,.6,.05)
 previous=st.number_input('تعداد تسهیلات قبلی',0,15,1)
 if st.button('تحلیل پرونده',use_container_width=True):
  pay=pmt(loan,rate,months); burden=(existing+pay)/income if income else 1
  row=pd.DataFrame([{'income_toman':income,'essential_expense_toman':essential,'existing_debt_toman':existing,'requested_loan_toman':loan,'term_months':months,'annual_rate_pct':rate,'late_payments_12m':late,'max_days_past_due_12m':dpd,'bounced_checks_24m':bounced,'employment_months':job,'employment_type':employment,'collateral_coverage_ratio':collateral,'previous_loans_count':previous}])
  pdv=float(MODEL.predict_proba(row)[0,1]); el=pdv*.4*loan; residual=income-essential-existing-pay
  a,b,c=st.columns(3); a.metric('احتمال نکول مدل شبیه‌سازی',f'{pdv:.1%}'); b.metric('قسط ماهانه',f'{pay:,.0f} تومان'); c.metric('زیان مورد انتظار فرضی',f'{el:,.0f} تومان')
  st.write(f'نسبت اقساط به درآمد: **{burden:.1%}** | مانده پس از هزینه ضروری و اقساط: **{residual:,.0f} تومان**')
  if residual<0: st.error('در این سناریو جریان نقدی ماهانه منفی است.')
  elif burden>.4: st.warning('فشار اقساط بالاست؛ سناریوهای مبلغ کمتر یا مدت متفاوت را بررسی کنید.')
  else: st.success('در این سناریو جریان نقدی مثبت است؛ این به معنی تأیید وام نیست.')
  st.caption('LGD در محاسبه EL برابر ۴۰٪ فرض شده است. EAD در این مثال برابر مبلغ درخواستی در نظر گرفته شده؛ در مدل واقعی باید مانده در معرض نکول محاسبه شود.')
with t2:
 st.subheader('آیفون بخرم، وام بگیرم یا صبر کنم؟')
 a,b=st.columns(2)
 price=a.number_input('قیمت نهایی گوشی با رجیستری (تومان)',min_value=1_000_000,value=300_000_000,step=5_000_000)
 savings=a.number_input('پس‌انداز فعلی (تومان)',min_value=0,value=100_000_000,step=5_000_000)
 salary=b.number_input('حقوق خالص ماهانه (تومان)',min_value=0,value=45_000_000,step=1_000_000)
 living=b.number_input('هزینه ضروری ماهانه (تومان)',min_value=0,value=20_000_000,step=1_000_000)
 debt=b.number_input('اقساط دیگر ماهانه (تومان)',min_value=0,value=5_000_000,step=500_000)
 a2,b2,c2=st.columns(3)
 rate2=a2.number_input('نرخ وام فرضی (%)',0.0,100.0,23.0,.5,key='rate2')
 months2=b2.selectbox('مدت وام (ماه)',[6,12,18,24,36,48,60],index=3,key='months2')
 usd=b2.number_input('نرخ دلار برای مقایسه (تومان)',1000,10_000_000,290300,1000)
 usdprice=c2.number_input('قیمت دلاری تقریبی گوشی',100,10000,1000,50)
 short=max(price-savings,0); pay=pmt(short,rate2,months2); burden=(pay+debt)/salary if salary else 1; remain=salary-living-debt-pay
 savecap=max(salary-living-debt,0); wait=short/savecap if savecap else math.inf; total=pay*months2
 q1,q2,q3=st.columns(3); q1.metric('کسری خرید',f'{short/1e6:,.1f} میلیون'); q2.metric('قسط ماهانه',f'{pay/1e6:,.2f} میلیون'); q3.metric('هزینه مالی وام',f'{(total-short)/1e6:,.1f} میلیون')
 st.write(f'مانده ماهانه پس از هزینه و اقساط: **{remain/1e6:,.2f} میلیون تومان** | نسبت اقساط به حقوق: **{burden:.1%}**')
 if math.isfinite(wait): st.info(f'با ظرفیت پس‌انداز فعلی، جمع‌کردن کسری حدود {wait:.1f} ماه طول می‌کشد؛ فرض شده قیمت و درآمد ثابت بمانند.')
 else: st.warning('با مفروضات فعلی ظرفیت پس‌انداز مثبت نیست.')
 st.metric('ارزش ریالی قیمت دلاری واردشده با نرخ انتخابی',f'{usd*usdprice:,.0f} تومان')
 if remain<0 or burden>.4: st.error('سناریوی وام فشار مالی بالایی دارد؛ مبلغ کمتر یا پس‌انداز بیشتر را مقایسه کنید.')
 else: st.success('در این سناریوی ساده، جریان نقدی مثبت است؛ تصمیم نهایی به ریسک‌ها و هزینه‌های واقعی بستگی دارد.')
 st.caption('قیمت گوشی، نرخ ارز، نرخ وام و هزینه‌ها ورودی قابل ویرایش‌اند؛ خروجی توصیه قطعی خرید یا سرمایه‌گذاری نیست.')
with t3:
 st.subheader('سناریوسازی نرخ ارز')
 spot=st.number_input('نرخ فعلی دلار (تومان؛ دستی به‌روزرسانی شود)',1000,10_000_000,290300,1000,key='spot')
 usd_amt=st.number_input('ارزش دلاری کالا/قطعه',1,1_000_000,1200,50)
 scen=[('کاهش ۵٪',-.05),('کاهش ۲٪',-.02),('ثبات',0),('افزایش ۲٪',.02),('افزایش ۵٪',.05)]
 st.dataframe(pd.DataFrame([{'سناریو':n,'نرخ فرضی':round(spot*(1+d)),'ارزش ریالی کالا':f'{spot*(1+d)*usd_amt:,.0f} تومان'} for n,d in scen]),hide_index=True,use_container_width=True)
 st.caption('این جدول تحلیل حساسیت است، نه پیش‌بینی نرخ دلار در فردا یا پس‌فردا.')
with t4:
 st.subheader('روش، داده و معیارها')
 st.write('داده مصنوعی ۱۵ هزار پرونده‌ای؛ ویژگی‌های ایران‌محور؛ برچسب نکول با سازوکار شبیه‌سازی‌شده. هیچ داده شخصی یا بانکی واقعی استفاده نشده است.')
 st.write('مدل منتخب بر اساس ROC-AUC:',META['model'])
 met=pd.read_csv(ROOT/'outputs'/'Model_Comparison.csv'); st.dataframe(met,use_container_width=True,hide_index=True)
 st.write('فرمول زیان مورد انتظار: EL = PD × LGD × EAD')
 st.write('فرمول قسط مساوی: PMT = P × r(1+r)^n / ((1+r)^n − 1)')
 st.caption('این پروژه آموزشی است و خروجی PD برای تصمیم واقعی اعطای تسهیلات معتبر نیست.')
