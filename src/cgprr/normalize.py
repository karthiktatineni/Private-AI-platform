from __future__ import annotations
import re
from dataclasses import dataclass
LEXICON={"kitna":"fee","koto":"fee","fees":"fee","fee":"fee","fi":"fee","hostal":"hostel","hostel":"hostel","bhond":"bond","bond":"bond","ki":"what","ache":"is","er":"of","ka":"of","hai":"is"}
@dataclass
class Query:
    original:str; normalized:str; session:str|None; college:str|None; state:str|None; quota:str|None; intent:str; lang:str
def normalize_query(text:str,docs:list)->Query:
    low=text.lower(); norm=" ".join(LEXICON.get(w,w) for w in re.findall(r"[\w-]+",low))
    session=next((x for x in re.findall(r"20\d{2}-\d{2}|20\d{2}",low) if x.startswith("20")),None)
    if session and len(session)==4: session=session+"-"+str((int(session)+1)%100).zfill(2)
    colleges=sorted({d.college for d in docs if d.college},key=len,reverse=True)
    college=next((c for c in colleges if c.lower() in low),None)
    if college is None:
        m=re.search(r"([\w -]+medical college)",text,re.I)
        college=m.group(1).strip() if m else None
    state=next((d.state for d in docs if d.state and d.state.lower() in low),None)
    quota="private" if "private quota" in low else "state" if "state quota" in low else "all-india" if "all india" in low or "aiq" in low else None
    intent="derived" if "rise" in low or "increase" in low else "bond" if "bond" in norm else "hostel" if "hostel" in norm else "cutoff" if "cut-off" in low or "cutoff" in low else "opinion" if "best" in low else "fee"
    lang="bn" if any(w in low.split() for w in ("koto","er","ache")) else "hi" if any(w in low.split() for w in ("kitna","hai","ka")) else "en"
    return Query(text,norm,session,college,state,quota,intent,lang)
