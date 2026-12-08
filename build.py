"""Sample survey regression report. The data is SIMULATED and the page says so."""
import numpy as np, pandas as pd, statsmodels.api as sm, html
from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
from statsmodels.stats.diagnostic import het_breuschpagan
rng=np.random.default_rng(42); n=240
base=rng.normal(0,.55,n)
lik=lambda m,s:np.clip(np.rint(m+base+rng.normal(0,s,n)),1,5).astype(int)
df=pd.DataFrame({"staff":lik(3.9,.75),"quality":lik(3.7,.8),"delivery":lik(3.2,.95),"price":lik(2.9,.85)})
df["satisfaction"]=np.clip(np.rint(.6+.75*df.staff+.62*df.quality+.45*df.delivery+.08*df.price+rng.normal(0,1.05,n)),1,10).astype(int)
df.insert(0,"respondent",range(1,n+1)); df.to_csv("survey-simulated.csv",index=False)
names={"staff":"Helpful staff","quality":"Product quality","delivery":"Delivery speed","price":"Fair price"}; xs=list(names)
X=sm.add_constant(df[xs]); m=sm.OLS(df.satisfaction,X).fit(); rob=sm.OLS(df.satisfaction,X).fit(cov_type="HC3"); ci=m.conf_int()
v={x:vif(X.values,i+1) for i,x in enumerate(xs)}; bp=het_breuschpagan(m.resid,X)[1]
beta={x:m.params[x]*df[x].std()/df.satisfaction.std() for x in xs}
pf=lambda p:"&lt; .001" if p<.001 else f"{p:.3f}".replace("0.",".",1)
print(m.summary().tables[1]); print("R2",m.rsquared,"adj",m.rsquared_adj,"F",m.fvalue,m.f_pvalue,"VIF",v,"BP",bp); print("robust p",rob.pvalues.round(4).to_dict()); print("beta",beta); print(df.describe().round(2))
B="#2a78d6"; W=640
def bars():
    rows=sorted(xs,key=lambda x:-df[x].mean()); o=[]; x0=200; sc=(W-x0-60)/4
    for t in range(1,6): o.append(f'<line x1="{x0+(t-1)*sc}" x2="{x0+(t-1)*sc}" y1="10" y2="190" stroke="#e1e0d9"/><text x="{x0+(t-1)*sc}" y="212" text-anchor="middle" class="t">{t}</text>')
    for i,x in enumerate(rows):
        y=22+i*44; w=(df[x].mean()-1)*sc
        o.append(f'<g><title>{names[x]}: mean {df[x].mean():.2f}, SD {df[x].std():.2f}</title><rect x="0" y="{y-8}" width="{W}" height="40" fill="transparent"/><text x="{x0-14}" y="{y+17}" text-anchor="end" class="l">{names[x]}</text><path d="M{x0} {y}h{w-4:.1f}a4 4 0 0 1 4 4v16a4 4 0 0 1-4 4h-{w-4:.1f}z" fill="{B}"/><text x="{x0+w+8:.1f}" y="{y+17}" class="v">{df[x].mean():.2f}</text></g>')
    return f'<svg viewBox="0 0 {W} 222" role="img" aria-label="Average rating per question, 1 to 5. Values are in table 1.">{"".join(o)}</svg>'
def coef():
    lo=min(0,ci.loc[xs,0].min())-.1; hi=ci.loc[xs,1].max()+.1; x0=200; sc=(W-x0-60)/(hi-lo); P=lambda z:x0+(z-lo)*sc; o=[]
    for t in np.arange(np.ceil(lo/.25)*.25,hi,.25): z=abs(t)<1e-9; o.append(f'<line x1="{P(t):.1f}" x2="{P(t):.1f}" y1="10" y2="190" stroke="{"#52514e" if z else "#e1e0d9"}"/><text x="{P(t):.1f}" y="212" text-anchor="middle" class="t">{0 if z else round(float(t),2)}</text>')
    for i,x in enumerate(sorted(xs,key=lambda x:-m.params[x])):
        y=34+i*44; a,b,c=ci.loc[x,0],m.params[x],ci.loc[x,1]
        o.append(f'<g><title>{names[x]}: {b:.2f} (95% CI {a:.2f} to {c:.2f})</title><rect x="0" y="{y-20}" width="{W}" height="40" fill="transparent"/><text x="{x0-14}" y="{y+5}" text-anchor="end" class="l">{names[x]}</text><line x1="{P(a):.1f}" x2="{P(c):.1f}" y1="{y}" y2="{y}" stroke="{B}" stroke-width="2"/><circle cx="{P(b):.1f}" cy="{y}" r="6" fill="{B}" stroke="#fff" stroke-width="2"/><text x="{P(c)+8:.1f}" y="{y+5}" class="v">{b:.2f}</text></g>')
    return f'<svg viewBox="0 0 {W} 222" role="img" aria-label="Effect of each rating on satisfaction with 95% confidence intervals. Values are in table 2.">{"".join(o)}</svg>'
t1="".join(f"<tr><th scope=row>{names.get(x,'Overall satisfaction (1-10)')}</th><td>{df[x].mean():.2f}</td><td>{df[x].std():.2f}</td><td>{(df[x]>=(8 if x=='satisfaction' else 4)).sum()}</td><td>{100*(df[x]>=(8 if x=='satisfaction' else 4)).mean():.0f}%</td></tr>" for x in xs+["satisfaction"])
t2="".join(f"<tr><th scope=row>{names[x]}</th><td>{m.params[x]:.2f}</td><td>{ci.loc[x,0]:.2f} to {ci.loc[x,1]:.2f}</td><td>{beta[x]:.2f}</td><td>{pf(m.pvalues[x])}</td><td>{v[x]:.2f}</td></tr>" for x in sorted(xs,key=lambda x:-m.params[x]))
top=max(xs,key=lambda x:m.params[x]); ns=[x for x in xs if m.pvalues[x]>=.05]
assert ns==["price"] and top in ("staff","quality"), (ns,top)
same=all((m.pvalues[x]<.05)==(rob.pvalues[x]<.05) for x in xs); assert same
CSS="""*{box-sizing:border-box}body{margin:0;background:#fff;color:#0b0b0b;font:17px/1.6 "Avenir Next","Segoe UI",Roboto,Arial,sans-serif}main{max-width:760px;margin:0 auto;padding:40px 20px 64px}h1{font-size:clamp(1.9rem,6vw,2.7rem);line-height:1.12;letter-spacing:-.02em;margin:0 0 14px;text-wrap:balance}h2{font-size:1.4rem;line-height:1.3;margin:44px 0 10px}p,ul{margin:0 0 14px}.note{background:#fff4d6;border-radius:10px;padding:14px 18px;margin:0 0 26px}.ans{font-size:1.2rem}figure{margin:20px 0}figcaption{font-weight:600;margin-bottom:8px}figcaption span{display:block;font-weight:400;color:#52514e;font-size:.95rem}svg{width:100%;height:auto;display:block}.l{font-size:17px;fill:#0b0b0b}.v{font-size:17px;font-weight:600;fill:#0b0b0b}.t{font-size:15px;fill:#52514e}@media(max-width:560px){.l,.v{font-size:24px}.t{font-size:22px}}.w{overflow-x:auto;margin-bottom:14px}table{border-collapse:collapse;width:100%;font-size:1rem;font-variant-numeric:tabular-nums}caption{text-align:left;font-weight:600;padding-bottom:8px}th,td{padding:9px 12px 9px 0;border-bottom:1px solid #e1e0d9;text-align:right;white-space:nowrap}th:first-child{text-align:left;font-weight:500}thead th{font-weight:600;color:#52514e}a{color:#1c5cab}:focus-visible{outline:3px solid #eda100;outline-offset:2px}"""
open("index.html","w").write(f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Sample report: what drives customer satisfaction?</title><meta name="description" content="Sample survey regression report with simulated data."><style>{CSS}</style></head><body><main>
<p class="note"><strong>Sample report.</strong> The {n} survey answers are simulated to show the format. They do not come from real customers.</p>
<h1>What drives customer satisfaction?</h1>
<p class="ans">{names[top]} matters most. One extra point on that rating goes with {m.params[top]:.2f} more points of overall satisfaction (on a 10-point scale), when the other ratings stay the same.</p>
<p>{n} people rated four things from 1 to 5 and gave an overall satisfaction score from 1 to 10. Together the four ratings explain {100*m.rsquared:.0f}% of the differences in satisfaction.</p>
<h2>How people rated each item</h2>
<figure><figcaption>Average rating, 1 (poor) to 5 (very good)<span>Simulated data, {n} answers</span></figcaption>{bars()}</figure>
<div class="w" tabindex="0" role="region" aria-label="Table 1"><table><caption>Table 1. Averages, counts and percentages</caption><thead><tr><th scope=col>Question</th><th scope=col>Mean</th><th scope=col>SD</th><th scope=col>High scores*</th><th scope=col>Share</th></tr></thead><tbody>{t1}</tbody></table></div>
<p>* 4 or 5 for the ratings, 8 or more for overall satisfaction.</p>
<h2>What predicts satisfaction</h2>
<figure><figcaption>Change in satisfaction for one extra rating point<span>Dot: estimate. Line: 95% confidence interval. A line that crosses 0 means no clear effect. Simulated data.</span></figcaption>{coef()}</figure>
<div class="w" tabindex="0" role="region" aria-label="Table 2"><table><caption>Table 2. Multiple linear regression</caption><thead><tr><th scope=col>Predictor</th><th scope=col>B</th><th scope=col>95% CI</th><th scope=col>Beta</th><th scope=col>p</th><th scope=col>VIF</th></tr></thead><tbody>{t2}</tbody></table></div>
<p>R² = {m.rsquared:.2f}, adjusted R² = {m.rsquared_adj:.2f}, F({int(m.df_model)}, {int(m.df_resid)}) = {m.fvalue:.1f}, p {pf(m.f_pvalue)}.</p>
<h2>What this means</h2>
<ul><li>Staff, quality and delivery each have a clear link with satisfaction, even after the others are taken into account.</li><li>Price has the lowest rating, but there is no clear evidence that it predicts satisfaction here (p = {pf(m.pvalues['price'])}). A low score alone does not make it the first thing to fix.</li><li>Delivery has both a clear effect and room to improve, with an average of {df.delivery.mean():.1f} out of 5. It is a sensible first target.</li></ul>
<h2>Checks and limits</h2>
<ul><li>The predictors do not overlap too much (highest VIF {max(v.values()):.2f}; above 5 would be a warning).</li><li>Breusch-Pagan test for uneven error spread: p = {pf(bp)}. With robust standard errors (HC3), the same predictors are significant.</li><li>A survey like this shows links, not causes.</li></ul>
<p>Analysis: Python (statsmodels). <a href="survey-simulated.csv">Download the simulated data</a> to check the numbers in SPSS or any other tool.</p>
</main></body></html>""")
