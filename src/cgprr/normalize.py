from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Literal

LEXICON={"kitna":"fee","koto":"fee","fees":"fee","fee":"fee","fi":"fee","hostal":"hostel","hostel":"hostel","bhond":"bond","bond":"bond","ki":"what","ache":"is","er":"of","ka":"of","hai":"is"}

# Canonical names plus common written aliases. State recognition is deliberately
# independent of whichever states happen to be represented in the demo corpus.
_STATE_ALIASES={
 "Andhra Pradesh":"andhra pradesh", "Arunachal Pradesh":"arunachal pradesh", "Assam":"assam", "Bihar":"bihar",
 "Chhattisgarh":"chhattisgarh", "Goa":"goa", "Gujarat":"gujarat", "Haryana":"haryana",
 "Himachal Pradesh":"himachal pradesh", "Jharkhand":"jharkhand", "Karnataka":"karnataka", "Kerala":"kerala",
 "Madhya Pradesh":"madhya pradesh", "Maharashtra":"maharashtra", "Manipur":"manipur", "Meghalaya":"meghalaya",
 "Mizoram":"mizoram", "Nagaland":"nagaland", "Odisha":"odisha|orissa", "Punjab":"punjab", "Rajasthan":"rajasthan",
 "Sikkim":"sikkim", "Tamil Nadu":"tamil nadu", "Telangana":"telangana", "Tripura":"tripura",
 "Uttar Pradesh":"uttar pradesh", "Uttarakhand":"uttarakhand|uttaranchal", "West Bengal":"west bengal|bengal",
 "Andaman and Nicobar Islands":"andaman and nicobar islands|andaman nicobar islands",
 "Chandigarh":"chandigarh", "Dadra and Nagar Haveli and Daman and Diu":"dadra and nagar haveli and daman and diu|dadra nagar haveli and daman diu",
 "Delhi":"nct of delhi|national capital territory of delhi|nct delhi|delhi|new delhi",
 "Jammu and Kashmir":"jammu and kashmir|jammu & kashmir|j&k", "Ladakh":"ladakh", "Lakshadweep":"lakshadweep",
 "Puducherry":"puducherry|pondicherry"
}
_ALIAS_TO_STATE={}
for _canonical,_aliases in _STATE_ALIASES.items():
    for _alias in _aliases.split("|"):
        _ALIAS_TO_STATE[" ".join(_alias.lower().replace("&","and").split())]=_canonical
_STATE_PATTERN=re.compile(r"(?<![\w])("+"|".join(sorted((re.escape(x) for x in _ALIAS_TO_STATE),key=len,reverse=True))+r")(?![\w])",re.I)
_STATE_INTRO=re.compile(r"\b(?:in|from|state(?:\s+of)?)\s+([a-z][a-z.&'-]*(?:\s+[a-z][a-z.&'-]*){0,3})",re.I)
_HINDI_STATE_INTRO=re.compile(r"\b([a-z][a-z.&'-]*)\s+(?:mein|me)\b",re.I)
_NON_STATE_AFTER_IN={"the","a","an","2026","2027","india","fees","fee","bond","hostel","source","corpus","available","all","state","quota","private","college","rule","rules","january","february","march","april","may","june","july","august","september","october","november","december","window","choice"}

def _state_resolution(text:str)->tuple[str|None,Literal["not_mentioned","known","unsupported"],str|None]:
    low=" ".join(text.lower().replace("&","and").split())
    matches=list(_STATE_PATTERN.finditer(low))
    if matches:
        hit=max(matches,key=lambda m:len(m.group(0)))
        alias=" ".join(hit.group(0).split())
        return _ALIAS_TO_STATE[alias],"known",None
    intro=_STATE_INTRO.search(low)
    if intro:
        candidate=intro.group(1).strip().split()[0]
        candidate=re.sub(r"[^a-z'-]","",candidate)
        if candidate and candidate not in _NON_STATE_AFTER_IN:
            return None,"unsupported",candidate
    else:
        hindi_intro=_HINDI_STATE_INTRO.search(low)
        if hindi_intro:
            candidate=re.sub(r"[^a-z'-]","",hindi_intro.group(1))
            if candidate and candidate not in _NON_STATE_AFTER_IN:
                return None,"unsupported",candidate
    return None,"not_mentioned",None

@dataclass
class Query:
    original:str
    normalized:str
    session:str|None
    college:str|None
    state:str|None
    state_status:Literal["not_mentioned","known","unsupported"]
    unsupported_state:str|None
    quota:str|None
    intent:str
    lang:str

def normalize_query(text:str,docs:list)->Query:
    low=text.lower(); norm=" ".join(LEXICON.get(w,w) for w in re.findall(r"[\w-]+",low))
    session=next((x for x in re.findall(r"20\d{2}-\d{2}|20\d{2}",low) if x.startswith("20")),None)
    if session and len(session)==4: session=session+"-"+str((int(session)+1)%100).zfill(2)
    colleges=sorted({d.college for d in docs if d.college},key=len,reverse=True)
    college=next((c for c in colleges if c.lower() in low),None)
    if college is None:
        m=re.search(r"([\w -]+medical college)",text,re.I)
        college=m.group(1).strip() if m else None
    state,status,unsupported=_state_resolution(text)
    quota="private" if "private quota" in low else "state" if "state quota" in low else "all-india" if "all india" in low or "aiq" in low else None
    intent=("derived" if any(word in low.split() for word in ("rise","increase","badha","barha","barh")) else
            "bond" if "bond" in norm else
            "hostel" if "hostel" in norm else
            "cutoff" if "cut-off" in low or "cutoff" in low else
            "opinion" if "best" in low else
            "prediction" if "rank" in low and "seat" in low else
            "fee" if any(term in norm for term in ("fee","fees","tuition","shulk")) else
            "info")
    lang="bn" if any(w in low.split() for w in ("koto","er","ache")) else "hi" if any(w in low.split() for w in ("kitna","hai","ka")) else "en"
    return Query(text,norm,session,college,state,status,unsupported,quota,intent,lang)
