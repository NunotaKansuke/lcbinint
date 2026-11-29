from pathlib import Path
p=Path(__file__).resolve().parents[1]/"gradient_optimization_20261018/stress.py"
s=p.read_text().replace("ROOT/'build-route-unified'", "ROOT/'evidence/easy_gradient_20261018/before-package'")
exec(compile(s,str(p),"exec"),{"__file__":str(p),"__name__":"__main__"})
