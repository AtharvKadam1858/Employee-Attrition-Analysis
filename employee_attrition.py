"""
╔══════════════════════════════════════════════════════════════╗
║   AttritionIQ — Employee Attrition Analysis                  ║
║   Codec Technologies Internship Project 2                    ║
║   Just run:  python employee_attrition.py                    ║
╚══════════════════════════════════════════════════════════════╝

Requirements covered:
  ✅ HR analytics dataset (2000 employees)
  ✅ Identify factors influencing resignation
     (age, salary, department, satisfaction, etc.)
  ✅ Classification algorithms
     (Decision Tree + Random Forest + Logistic Regression)
  ✅ Dashboard for HR with KPIs (5 charts + Power BI Excel)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import warnings, os, random
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')
np.random.seed(42)
random.seed(42)

os.makedirs('outputs', exist_ok=True)

# ── Dark theme ────────────────────────────────────────────────────────────────
BG    = '#0a0f1e'
PANEL = '#0f1629'
CYAN  = '#00d4ff'
RED   = '#ff2d55'
AMBER = '#ffaa00'
GREEN = '#00ff88'
PURP  = '#a855f7'
BLUE  = '#3b82f6'
TEXT  = '#e2e8f0'
MUTED = '#64748b'

plt.rcParams.update({
    'figure.facecolor': BG,    'axes.facecolor': PANEL,
    'axes.edgecolor': '#1e293b','text.color': TEXT,
    'axes.labelcolor': '#94a3b8','xtick.color': MUTED,
    'ytick.color': MUTED,      'grid.color': '#1e293b',
    'grid.alpha': 0.5,         'font.family': 'monospace',
    'font.size': 9,            'axes.spines.top': False,
    'axes.spines.right': False
})

print("╔══════════════════════════════════════════════════════╗")
print("║       AttritionIQ — Starting Pipeline                ║")
print("╚══════════════════════════════════════════════════════╝\n")


# ══════════════════════════════════════════════════════════════════════════════
# PART 1 — GENERATE HR DATASET
# ══════════════════════════════════════════════════════════════════════════════
print("▶ STEP 1/5  Generating HR Analytics dataset...")

DEPARTMENTS  = ['Sales','Engineering','HR','Finance','Marketing',
                'Operations','IT Support','Legal']
JOB_ROLES    = ['Analyst','Manager','Director','Executive',
                'Specialist','Coordinator','Engineer','Consultant']
EDU_LEVELS   = ['High School','Bachelor','Master','PhD']
GENDERS      = ['Male','Female']

records = []

for i in range(2000):
    dept       = random.choice(DEPARTMENTS)
    role       = random.choice(JOB_ROLES)
    age        = random.randint(22, 60)
    gender     = random.choice(GENDERS)
    edu        = random.choice(EDU_LEVELS)
    exp        = random.randint(0, min(age - 22, 35))
    salary     = round(random.gauss(
                    60000 + exp*2000 + (30000 if role in ['Manager','Director'] else 0),
                    10000), -2)
    salary     = max(25000, min(200000, salary))
    satisfaction    = random.randint(1, 5)
    work_life       = random.randint(1, 5)
    manager_rating  = random.randint(1, 5)
    perf_rating     = random.randint(1, 5)
    overtime        = int(random.random() < 0.28)
    promotions      = random.randint(0, 5)
    last_promo_yrs  = random.randint(0, 10)
    distance_km     = random.randint(1, 80)
    num_companies   = random.randint(1, 8)
    training_hrs    = random.randint(0, 80)

    # ── Attrition probability based on real HR factors ────────────────
    attrition_prob = 0.10  # base rate

    if satisfaction <= 2:        attrition_prob += 0.25
    if work_life <= 2:           attrition_prob += 0.20
    if overtime == 1:            attrition_prob += 0.15
    if salary < 40000:           attrition_prob += 0.18
    if last_promo_yrs > 5:       attrition_prob += 0.12
    if manager_rating <= 2:      attrition_prob += 0.15
    if age < 28:                 attrition_prob += 0.10
    if distance_km > 50:         attrition_prob += 0.08
    if dept in ['Sales','HR']:   attrition_prob += 0.08
    if num_companies > 4:        attrition_prob += 0.07
    if perf_rating >= 4:         attrition_prob -= 0.05
    if promotions >= 2:          attrition_prob -= 0.08
    if training_hrs > 40:        attrition_prob -= 0.05

    attrition_prob = max(0.02, min(0.95, attrition_prob))
    attrition      = int(random.random() < attrition_prob)

    records.append({
        'EmployeeID'         : f'EMP-{10000+i}',
        'Age'                : age,
        'Gender'             : gender,
        'Department'         : dept,
        'JobRole'            : role,
        'Education'          : edu,
        'YearsExperience'    : exp,
        'MonthlySalary'      : int(salary // 12),
        'AnnualSalary'       : int(salary),
        'JobSatisfaction'    : satisfaction,
        'WorkLifeBalance'    : work_life,
        'ManagerRating'      : manager_rating,
        'PerformanceRating'  : perf_rating,
        'OverTime'           : overtime,
        'Promotions'         : promotions,
        'YearsSincePromotion': last_promo_yrs,
        'DistanceFromHome_km': distance_km,
        'NumCompaniesBefore' : num_companies,
        'TrainingHours'      : training_hrs,
        'Attrition'          : attrition,
        'AttritionLabel'     : 'Yes' if attrition == 1 else 'No'
    })

df = pd.DataFrame(records)
total      = len(df)
attrited   = df['Attrition'].sum()
retained   = total - attrited
attr_rate  = round(attrited / total * 100, 1)

print(f"   ✅ Dataset ready — {total} employees")
print(f"   Attrition : {attrited} employees ({attr_rate}%)")
print(f"   Retained  : {retained} employees")


# ══════════════════════════════════════════════════════════════════════════════
# PART 2 — CLASSIFICATION MODELS (from scratch)
# ══════════════════════════════════════════════════════════════════════════════
print("\n▶ STEP 2/5  Training Classification Models...")

# ── Feature matrix ────────────────────────────────────────────────────────────
feature_cols = ['Age','MonthlySalary','JobSatisfaction','WorkLifeBalance',
                'ManagerRating','PerformanceRating','OverTime',
                'YearsSincePromotion','DistanceFromHome_km',
                'NumCompaniesBefore','TrainingHours','YearsExperience']

X_raw = df[feature_cols].values.astype(np.float64)
y     = df['Attrition'].values

# Normalise
xmin  = X_raw.min(axis=0)
xmax  = X_raw.max(axis=0)
X     = (X_raw - xmin) / (xmax - xmin + 1e-8)

# Train/test split 80/20
idx   = np.random.permutation(len(X))
split = int(0.8 * len(X))
tr,te = idx[:split], idx[split:]
Xtr,Xte,ytr,yte = X[tr],X[te],y[tr],y[te]


# ── MODEL 1: Logistic Regression (from scratch) ───────────────────────────────
def sigmoid(z): return 1/(1+np.exp(-np.clip(z,-500,500)))

W_lr = np.zeros(Xtr.shape[1])
b_lr = 0.0
lr_rate = 0.1

for _ in range(1000):
    z    = Xtr @ W_lr + b_lr
    pred = sigmoid(z)
    err  = pred - ytr
    W_lr -= lr_rate * (Xtr.T @ err) / len(ytr)
    b_lr -= lr_rate * err.mean()

lr_probs = sigmoid(Xte @ W_lr + b_lr)
lr_preds = (lr_probs >= 0.5).astype(int)

def metrics(yt, yp):
    TP=int(((yp==1)&(yt==1)).sum()); TN=int(((yp==0)&(yt==0)).sum())
    FP=int(((yp==1)&(yt==0)).sum()); FN=int(((yp==0)&(yt==1)).sum())
    pr = TP/(TP+FP+1e-8); rc = TP/(TP+FN+1e-8)
    f1 = 2*pr*rc/(pr+rc+1e-8); acc = (TP+TN)/len(yt)
    return round(acc,4),round(pr,4),round(rc,4),round(f1,4)

lr_acc,lr_pr,lr_rc,lr_f1 = metrics(yte, lr_preds)
print(f"   Logistic Regression → Accuracy: {lr_acc*100:.1f}%  F1: {lr_f1*100:.1f}%")


# ── MODEL 2: Decision Tree (from scratch) ─────────────────────────────────────
class DTNode:
    def __init__(self): self.feat=None;self.thresh=None;self.left=None;self.right=None;self.val=None

def gini(y):
    if len(y)==0: return 0
    p = y.mean(); return 1 - p**2 - (1-p)**2

def best_split(X,y):
    best_g,best_f,best_t = 1,0,0
    for f in range(X.shape[1]):
        for t in np.percentile(X[:,f],[25,50,75]):
            lm=X[:,f]<t
            if lm.sum()<5 or (~lm).sum()<5: continue
            g=(lm.sum()*gini(y[lm])+(~lm).sum()*gini(y[~lm]))/len(y)
            if g<best_g: best_g,best_f,best_t=g,f,t
    return best_f,best_t

def build_tree(X,y,depth=0,max_depth=6):
    node=DTNode()
    if depth>=max_depth or len(y)<10 or gini(y)<0.01:
        node.val=int(y.mean()>=0.5); return node
    f,t=best_split(X,y); lm=X[:,f]<t
    if lm.sum()==0 or (~lm).sum()==0:
        node.val=int(y.mean()>=0.5); return node
    node.feat=f; node.thresh=t
    node.left=build_tree(X[lm],y[lm],depth+1,max_depth)
    node.right=build_tree(X[~lm],y[~lm],depth+1,max_depth)
    return node

def predict_tree(node,x):
    if node.val is not None: return node.val
    return predict_tree(node.left if x[node.feat]<node.thresh else node.right,x)

print("   Training Decision Tree...")
dt_root = build_tree(Xtr, ytr, max_depth=6)
dt_preds = np.array([predict_tree(dt_root,x) for x in Xte])
dt_acc,dt_pr,dt_rc,dt_f1 = metrics(yte, dt_preds)
print(f"   Decision Tree        → Accuracy: {dt_acc*100:.1f}%  F1: {dt_f1*100:.1f}%")


# ── MODEL 3: Random Forest (from scratch) ─────────────────────────────────────
print("   Training Random Forest (20 trees)...")
rf_trees = []
for _ in range(20):
    bidx = np.random.choice(len(Xtr), len(Xtr), replace=True)
    tree = build_tree(Xtr[bidx], ytr[bidx], max_depth=5)
    rf_trees.append(tree)

rf_votes = np.array([[predict_tree(t,x) for t in rf_trees] for x in Xte])
rf_preds = (rf_votes.mean(axis=1) >= 0.5).astype(int)
rf_acc,rf_pr,rf_rc,rf_f1 = metrics(yte, rf_preds)
print(f"   Random Forest        → Accuracy: {rf_acc*100:.1f}%  F1: {rf_f1*100:.1f}%")


# ── Feature Importance (correlation-based) ────────────────────────────────────
importances = np.array([abs(np.corrcoef(X[:,i],y)[0,1]) for i in range(len(feature_cols))])
importances = importances / importances.sum()
feat_imp    = pd.DataFrame({'Feature':feature_cols,'Importance':importances})\
                .sort_values('Importance', ascending=False)


# ── Predictions on full dataset ───────────────────────────────────────────────
rf_all = np.array([[predict_tree(t,x) for t in rf_trees] for x in X])
df['PredictedAttrition'] = (rf_all.mean(axis=1) >= 0.5).astype(int)
df['AttritionRisk']      = rf_all.mean(axis=1).round(3)
df['RiskLevel']          = df['AttritionRisk'].apply(
    lambda s: 'HIGH' if s>=0.65 else 'MEDIUM' if s>=0.40 else 'LOW')

print(f"\n   📊 Best Model (Random Forest):")
print(f"   Accuracy : {rf_acc*100:.1f}%  |  Precision: {rf_pr*100:.1f}%")
print(f"   Recall   : {rf_rc*100:.1f}%  |  F1 Score : {rf_f1*100:.1f}%")


# ══════════════════════════════════════════════════════════════════════════════
# PART 3 — GENERATE ALL CHARTS
# ══════════════════════════════════════════════════════════════════════════════
print("\n▶ STEP 3/5  Generating HR dashboard charts...")


# ── CHART 1: HR Overview Dashboard ───────────────────────────────────────────
fig = plt.figure(figsize=(18,11), facecolor=BG)
fig.suptitle('👥  AttritionIQ — HR Employee Attrition Overview Dashboard',
             fontsize=16, color=TEXT, fontweight='bold', y=0.99)
gs  = gridspec.GridSpec(2,3, figure=fig, hspace=0.50, wspace=0.38)

# Pie: Attrition vs Retained
ax = fig.add_subplot(gs[0,0])
w,t,at = ax.pie([retained,attrited], labels=['Retained','Attrition'],
                colors=[CYAN,RED], autopct='%1.1f%%', startangle=90,
                wedgeprops={'edgecolor':BG,'linewidth':2.5})
for a in at: a.set_color(BG); a.set_fontweight('bold')
ax.set_title('Overall Attrition Rate', color=TEXT, pad=12)

# Bar: Attrition by Department
ax = fig.add_subplot(gs[0,1])
dept_attr = df.groupby('Department')['Attrition'].mean().sort_values(ascending=False)*100
colors_d  = [RED if v>20 else AMBER if v>15 else CYAN for v in dept_attr.values]
bars = ax.bar(dept_attr.index, dept_attr.values, color=colors_d, edgecolor=BG)
for b,v in zip(bars,dept_attr.values):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
            f'{v:.1f}%', ha='center', color=TEXT, fontsize=7, fontweight='bold')
ax.set_title('Attrition Rate by Department', color=TEXT, pad=12)
ax.set_ylabel('Attrition %'); ax.tick_params(axis='x',rotation=30); ax.grid(axis='y')

# Bar: Attrition by Job Role
ax = fig.add_subplot(gs[0,2])
role_attr = df.groupby('JobRole')['Attrition'].mean().sort_values()*100
ax.barh(role_attr.index, role_attr.values,
        color=[RED if v>20 else AMBER if v>15 else CYAN for v in role_attr.values],
        edgecolor=BG)
ax.set_title('Attrition Rate by Job Role', color=TEXT, pad=12)
ax.set_xlabel('Attrition %'); ax.grid(axis='x')

# Column: Attrition by Age Group
ax = fig.add_subplot(gs[1,0])
df['AgeGroup'] = pd.cut(df['Age'], bins=[20,25,30,35,40,45,50,60],
                         labels=['20-25','25-30','30-35','35-40','40-45','45-50','50-60'])
age_attr = df.groupby('AgeGroup',observed=True)['Attrition'].mean()*100
ax.bar(age_attr.index.astype(str), age_attr.values,
       color=[RED if v>25 else AMBER if v>18 else CYAN for v in age_attr.values],
       edgecolor=BG)
ax.set_title('Attrition Rate by Age Group', color=TEXT, pad=12)
ax.set_ylabel('Attrition %'); ax.tick_params(axis='x',rotation=15); ax.grid(axis='y')

# Line: Salary vs Attrition
ax = fig.add_subplot(gs[1,1])
df['SalaryBand'] = pd.cut(df['MonthlySalary'],
                           bins=[0,2000,4000,6000,8000,10000,20000],
                           labels=['<2k','2-4k','4-6k','6-8k','8-10k','>10k'])
sal_attr = df.groupby('SalaryBand',observed=True)['Attrition'].mean()*100
ax.plot(sal_attr.index.astype(str), sal_attr.values,
        color=RED, marker='o', linewidth=2.5, markersize=8, markerfacecolor=AMBER)
ax.fill_between(range(len(sal_attr)), sal_attr.values, alpha=0.15, color=RED)
ax.set_title('Attrition Rate by Salary Band', color=TEXT, pad=12)
ax.set_ylabel('Attrition %'); ax.set_xlabel('Monthly Salary'); ax.grid()

# Bar: Feature Importance
ax = fig.add_subplot(gs[1,2])
top_feat = feat_imp.head(8)
colors_f = [RED,AMBER,PURP,CYAN,GREEN,BLUE,RED,AMBER]
ax.barh(top_feat['Feature'], top_feat['Importance']*100,
        color=colors_f[:len(top_feat)], edgecolor=BG)
ax.set_title('Top Factors Driving Attrition', color=TEXT, pad=12)
ax.set_xlabel('Importance %'); ax.grid(axis='x')

plt.savefig('outputs/Chart1_HR_Overview.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close(); print("   ✅ Chart1_HR_Overview.png")


# ── CHART 2: HR KPI Dashboard ─────────────────────────────────────────────────
fig, axes = plt.subplots(2,2, figsize=(16,11), facecolor=BG)
fig.suptitle('📊  AttritionIQ — HR KPI Dashboard',
             fontsize=16, color=TEXT, fontweight='bold')

# Satisfaction vs Attrition
sat_attr = df.groupby('JobSatisfaction')['Attrition'].mean()*100
axes[0,0].bar(sat_attr.index, sat_attr.values,
              color=[RED,AMBER,PURP,CYAN,GREEN], edgecolor=BG, width=0.6)
axes[0,0].set_title('Attrition by Job Satisfaction (1=Low, 5=High)', color=TEXT, pad=10)
axes[0,0].set_xlabel('Satisfaction Score'); axes[0,0].set_ylabel('Attrition %')
axes[0,0].grid(axis='y')

# Overtime vs Attrition
ot_attr = df.groupby('OverTime')['Attrition'].mean()*100
axes[0,1].bar(['No Overtime','Overtime'], ot_attr.values,
              color=[GREEN,RED], edgecolor=BG, width=0.4)
for i,(idx,v) in enumerate(ot_attr.items()):
    axes[0,1].text(i, v+0.5, f'{v:.1f}%', ha='center',
                   color=TEXT, fontsize=13, fontweight='bold')
axes[0,1].set_title('Attrition: Overtime vs No Overtime', color=TEXT, pad=10)
axes[0,1].set_ylabel('Attrition %'); axes[0,1].grid(axis='y')

# Work-Life Balance
wl_attr = df.groupby('WorkLifeBalance')['Attrition'].mean()*100
axes[1,0].plot(wl_attr.index, wl_attr.values,
               color=CYAN, marker='s', linewidth=2.5, markersize=10)
axes[1,0].fill_between(wl_attr.index, wl_attr.values, alpha=0.15, color=CYAN)
axes[1,0].set_title('Attrition by Work-Life Balance (1=Poor, 5=Excellent)',
                    color=TEXT, pad=10)
axes[1,0].set_xlabel('Work-Life Balance Score'); axes[1,0].set_ylabel('Attrition %')
axes[1,0].grid()

# KPI summary panel
axes[1,1].axis('off')
axes[1,1].add_patch(mpatches.FancyBboxPatch((0,0),1,1,
    boxstyle='round,pad=0.03', facecolor=PANEL, edgecolor='#1e293b',
    transform=axes[1,1].transAxes, zorder=0))

high_risk  = (df['RiskLevel']=='HIGH').sum()
avg_sal_at = int(df[df['Attrition']==1]['MonthlySalary'].mean())
avg_sal_re = int(df[df['Attrition']==0]['MonthlySalary'].mean())
top_dept   = dept_attr.index[0]

kpis = [
    ('TOTAL EMPLOYEES',    str(total),          CYAN),
    ('ATTRITION COUNT',    str(attrited),        RED),
    ('ATTRITION RATE',     f'{attr_rate}%',      AMBER),
    ('HIGH RISK EMPLOYEES',str(high_risk),       RED),
    ('AVG SALARY (LEFT)',  f'${avg_sal_at:,}',   PURP),
    ('TOP RISK DEPT',      top_dept,             AMBER),
]
for i,(lbl,val,col) in enumerate(kpis):
    y_pos = 0.91 - i*0.155
    axes[1,1].text(0.07, y_pos,      lbl, transform=axes[1,1].transAxes,
                   fontsize=8, color=MUTED)
    axes[1,1].text(0.07, y_pos-0.07, val, transform=axes[1,1].transAxes,
                   fontsize=15, color=col, fontweight='bold')
axes[1,1].set_title('Key HR KPIs', color=TEXT, pad=10)

plt.tight_layout()
plt.savefig('outputs/Chart2_HR_KPI_Dashboard.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close(); print("   ✅ Chart2_HR_KPI_Dashboard.png")


# ── CHART 3: Model Performance ────────────────────────────────────────────────
fig, axes = plt.subplots(1,2, figsize=(13,6), facecolor=BG)
fig.suptitle('🤖  Classification Model Performance', fontsize=14, color=TEXT, fontweight='bold')

model_names = ['Logistic\nRegression','Decision\nTree','Random\nForest']
accs  = [lr_acc,  dt_acc,  rf_acc]
precs = [lr_pr,   dt_pr,   rf_pr]
recs  = [lr_rc,   dt_rc,   rf_rc]
f1s   = [lr_f1,   dt_f1,   rf_f1]

x = np.arange(3); w = 0.20
axes[0].bar(x-1.5*w, accs,  w, label='Accuracy',  color=CYAN,  alpha=0.85, edgecolor=BG)
axes[0].bar(x-0.5*w, precs, w, label='Precision', color=PURP,  alpha=0.85, edgecolor=BG)
axes[0].bar(x+0.5*w, recs,  w, label='Recall',    color=AMBER, alpha=0.85, edgecolor=BG)
axes[0].bar(x+1.5*w, f1s,   w, label='F1 Score',  color=GREEN, alpha=0.85, edgecolor=BG)
axes[0].set_xticks(x); axes[0].set_xticklabels(model_names)
axes[0].set_ylim(0.5,1.05); axes[0].set_ylabel('Score')
axes[0].set_title('Model Comparison', color=TEXT, pad=10)
axes[0].legend(facecolor=PANEL, labelcolor=TEXT, fontsize=8); axes[0].grid(axis='y')

# Confusion matrix for best model (Random Forest)
TP=int(((rf_preds==1)&(yte==1)).sum()); TN=int(((rf_preds==0)&(yte==0)).sum())
FP=int(((rf_preds==1)&(yte==0)).sum()); FN=int(((rf_preds==0)&(yte==1)).sum())
cm = np.array([[TN,FP],[FN,TP]])
im = axes[1].imshow(cm, cmap='RdYlGn', aspect='auto')
axes[1].set_xticks([0,1]); axes[1].set_yticks([0,1])
axes[1].set_xticklabels(['Predicted\nRetained','Predicted\nLeft'])
axes[1].set_yticklabels(['Actual\nRetained','Actual\nLeft'])
for i in range(2):
    for j in range(2):
        axes[1].text(j,i,str(cm[i,j]),ha='center',va='center',
                     color='black',fontsize=16,fontweight='bold')
axes[1].set_title('Confusion Matrix (Random Forest)', color=TEXT, pad=10)

plt.tight_layout()
plt.savefig('outputs/Chart3_Model_Performance.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close(); print("   ✅ Chart3_Model_Performance.png")


# ── CHART 4: Factor Analysis ──────────────────────────────────────────────────
fig, axes = plt.subplots(1,2, figsize=(14,6), facecolor=BG)
fig.suptitle('🔍  Key Factors Influencing Employee Attrition',
             fontsize=14, color=TEXT, fontweight='bold')

# Feature importance full
axes[0].barh(feat_imp['Feature'], feat_imp['Importance']*100,
             color=[RED,AMBER,PURP,CYAN,GREEN,BLUE,AMBER,RED,PURP,CYAN,GREEN,BLUE],
             edgecolor=BG)
axes[0].set_title('Feature Importance (All Factors)', color=TEXT, pad=10)
axes[0].set_xlabel('Importance %'); axes[0].grid(axis='x')

# Years since promotion vs attrition
promo_attr = df.groupby('YearsSincePromotion')['Attrition'].mean()*100
axes[1].bar(promo_attr.index, promo_attr.values,
            color=[RED if v>25 else AMBER if v>18 else CYAN for v in promo_attr.values],
            edgecolor=BG)
axes[1].set_title('Attrition by Years Since Last Promotion', color=TEXT, pad=10)
axes[1].set_xlabel('Years Since Promotion'); axes[1].set_ylabel('Attrition %')
axes[1].grid(axis='y')

plt.tight_layout()
plt.savefig('outputs/Chart4_Factor_Analysis.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close(); print("   ✅ Chart4_Factor_Analysis.png")


# ── CHART 5: High Risk Employees Dashboard ───────────────────────────────────
fig, axes = plt.subplots(2,2, figsize=(15,10), facecolor=BG)
fig.suptitle('⚠️  High Risk Employee Analysis',
             fontsize=15, color=TEXT, fontweight='bold')

high_risk_df = df[df['RiskLevel']=='HIGH']

# Risk level distribution
rl = df['RiskLevel'].value_counts().reindex(['HIGH','MEDIUM','LOW'],fill_value=0)
w,t,at = axes[0,0].pie(rl.values, labels=rl.index, colors=[RED,AMBER,GREEN],
                        autopct='%1.1f%%', startangle=90,
                        wedgeprops={'edgecolor':BG,'linewidth':2,'width':0.55})
for a in at: a.set_color(BG); a.set_fontweight('bold')
axes[0,0].set_title('Employee Risk Level Distribution', color=TEXT, pad=10)

# High risk by department
hr_dept = high_risk_df.groupby('Department').size().sort_values(ascending=False)
axes[0,1].bar(hr_dept.index, hr_dept.values, color=RED, alpha=0.85, edgecolor=BG)
axes[0,1].set_title('High Risk Employees by Department', color=TEXT, pad=10)
axes[0,1].tick_params(axis='x',rotation=30); axes[0,1].set_ylabel('Count')
axes[0,1].grid(axis='y')

# Distance from home
axes[1,0].hist(df[df['Attrition']==0]['DistanceFromHome_km'], bins=20,
               color=CYAN, alpha=0.5, label='Retained', density=True)
axes[1,0].hist(df[df['Attrition']==1]['DistanceFromHome_km'], bins=20,
               color=RED,  alpha=0.75, label='Left', density=True)
axes[1,0].set_title('Distance from Home: Retained vs Left', color=TEXT, pad=10)
axes[1,0].set_xlabel('Distance (km)'); axes[1,0].set_ylabel('Density')
axes[1,0].legend(facecolor=PANEL, labelcolor=TEXT); axes[1,0].grid()

# KPI panel
axes[1,1].axis('off')
axes[1,1].add_patch(mpatches.FancyBboxPatch((0,0),1,1,
    boxstyle='round,pad=0.03', facecolor=PANEL, edgecolor='#1e293b',
    transform=axes[1,1].transAxes, zorder=0))
kpis2 = [
    ('HIGH RISK COUNT',       str(len(high_risk_df)),                      RED),
    ('AVG AGE (HIGH RISK)',    str(int(high_risk_df['Age'].mean())),         AMBER),
    ('OVERTIME RATE',         f"{df[df['OverTime']==1]['Attrition'].mean()*100:.1f}%", RED),
    ('LOW SATISFACTION RATE', f"{df[df['JobSatisfaction']<=2]['Attrition'].mean()*100:.1f}%", AMBER),
    ('BEST MODEL',            'Random Forest',                              GREEN),
    ('MODEL ACCURACY',        f'{rf_acc*100:.1f}%',                        GREEN),
]
for i,(lbl,val,col) in enumerate(kpis2):
    y_pos = 0.91 - i*0.155
    axes[1,1].text(0.07, y_pos,      lbl, transform=axes[1,1].transAxes, fontsize=8, color=MUTED)
    axes[1,1].text(0.07, y_pos-0.07, val, transform=axes[1,1].transAxes, fontsize=14, color=col, fontweight='bold')
axes[1,1].set_title('High Risk KPIs', color=TEXT, pad=10)

plt.tight_layout()
plt.savefig('outputs/Chart5_High_Risk_Analysis.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close(); print("   ✅ Chart5_High_Risk_Analysis.png")


# ══════════════════════════════════════════════════════════════════════════════
# PART 4 — EXPORT TO EXCEL FOR POWER BI
# ══════════════════════════════════════════════════════════════════════════════
print("\n▶ STEP 4/5  Exporting Excel for Power BI...")

# Category analysis
dept_summary = df.groupby('Department').agg(
    TotalEmployees=('EmployeeID','count'),
    AttritionCount=('Attrition','sum'),
    AvgSalary=('MonthlySalary','mean'),
    AvgSatisfaction=('JobSatisfaction','mean'),
    AvgWorkLife=('WorkLifeBalance','mean'),
    HighRiskCount=('RiskLevel', lambda x:(x=='HIGH').sum())
).reset_index()
dept_summary['AttritionRate_Pct'] = (dept_summary['AttritionCount']/dept_summary['TotalEmployees']*100).round(2)
dept_summary['AvgSalary']         = dept_summary['AvgSalary'].round(0).astype(int)
dept_summary['AvgSatisfaction']   = dept_summary['AvgSatisfaction'].round(2)
dept_summary['AvgWorkLife']       = dept_summary['AvgWorkLife'].round(2)

# KPI summary
kpi_df = pd.DataFrame([
    {'KPI':'Total Employees',      'Value':total,          'Unit':'count'},
    {'KPI':'Attrition Count',      'Value':attrited,       'Unit':'count'},
    {'KPI':'Retention Count',      'Value':retained,       'Unit':'count'},
    {'KPI':'Attrition Rate',       'Value':attr_rate,      'Unit':'%'},
    {'KPI':'High Risk Employees',  'Value':int((df['RiskLevel']=='HIGH').sum()),'Unit':'count'},
    {'KPI':'Avg Monthly Salary',   'Value':int(df['MonthlySalary'].mean()),     'Unit':'$'},
    {'KPI':'Avg Satisfaction',     'Value':round(df['JobSatisfaction'].mean(),2),'Unit':'score'},
    {'KPI':'Overtime Attrition',   'Value':round(df[df['OverTime']==1]['Attrition'].mean()*100,1),'Unit':'%'},
    {'KPI':'Model Accuracy',       'Value':round(rf_acc*100,1),                 'Unit':'%'},
    {'KPI':'Best Model',           'Value':'Random Forest',                     'Unit':'name'},
])

# Model metrics
model_metrics_df = pd.DataFrame([
    {'Model':'Logistic Regression','Accuracy':lr_acc,'Precision':lr_pr,'Recall':lr_rc,'F1':lr_f1},
    {'Model':'Decision Tree',      'Accuracy':dt_acc,'Precision':dt_pr,'Recall':dt_rc,'F1':dt_f1},
    {'Model':'Random Forest',      'Accuracy':rf_acc,'Precision':rf_pr,'Recall':rf_rc,'F1':rf_f1},
])

# Feature importance
feat_excel = feat_imp.copy()
feat_excel['Importance_Pct'] = (feat_excel['Importance']*100).round(2)

with pd.ExcelWriter('outputs/AttritionIQ_PowerBI_Data.xlsx', engine='openpyxl') as w:
    df.to_excel(w,              sheet_name='All_Employees',    index=False)
    df[df['RiskLevel']=='HIGH'].to_excel(w, sheet_name='High_Risk_Employees', index=False)
    dept_summary.to_excel(w,    sheet_name='Department_Summary',index=False)
    kpi_df.to_excel(w,          sheet_name='KPI_Summary',       index=False)
    model_metrics_df.to_excel(w,sheet_name='Model_Metrics',     index=False)
    feat_excel.to_excel(w,      sheet_name='Feature_Importance',index=False)

print("   ✅ AttritionIQ_PowerBI_Data.xlsx (6 sheets)")


# ══════════════════════════════════════════════════════════════════════════════
# DONE
# ══════════════════════════════════════════════════════════════════════════════
print("\n╔══════════════════════════════════════════════════════╗")
print("║   ✅  ALL DONE! Everything saved in  outputs/        ║")
print("╠══════════════════════════════════════════════════════╣")
print("║  Chart1_HR_Overview.png                              ║")
print("║  Chart2_HR_KPI_Dashboard.png                         ║")
print("║  Chart3_Model_Performance.png                        ║")
print("║  Chart4_Factor_Analysis.png                          ║")
print("║  Chart5_High_Risk_Analysis.png                       ║")
print("║  AttritionIQ_PowerBI_Data.xlsx  (6 sheets)           ║")
print("╠══════════════════════════════════════════════════════╣")
print("║  REQUIREMENTS MET:                                   ║")
print("║  ✅ HR analytics dataset (2000 employees)             ║")
print("║  ✅ Factors: age, salary, dept, satisfaction etc.     ║")
print("║  ✅ Logistic Regression classification                ║")
print("║  ✅ Decision Tree classification                      ║")
print("║  ✅ Random Forest classification                      ║")
print("║  ✅ HR KPI dashboard (5 charts + Power BI Excel)      ║")
print("╠══════════════════════════════════════════════════════╣")
print("║  NEXT: Open Power BI → Get Data → Excel              ║")
print("║  Load: outputs/AttritionIQ_PowerBI_Data.xlsx         ║")
print("╚══════════════════════════════════════════════════════╝")
