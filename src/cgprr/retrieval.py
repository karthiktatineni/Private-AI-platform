from __future__ import annotations
import math,re
from collections import Counter
from typing import Protocol
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from .corpus import Doc
from .normalize import Query

class Embedder(Protocol):
    def fit(self,texts:list[str])->None: ...
    def scores(self,query:str)->np.ndarray: ...
class LocalCharEmbedder:
    """Offline char n-gram TF-IDF + SVD stand-in; no pretrained semantic model."""
    def fit(self,texts:list[str])->None:
        self.v=TfidfVectorizer(analyzer="char",ngram_range=(2,5),min_df=1); self.x=self.v.fit_transform(texts)
        if self.x.shape[0]>2 and self.x.shape[1]>2:
            self.svd=TruncatedSVD(n_components=min(32,self.x.shape[1]-1,self.x.shape[0]-1),random_state=7); self.z=self.svd.fit_transform(self.x)
        else:
            self.svd=None; self.z=self.x.toarray()
    def scores(self,query:str)->np.ndarray:
        q=self.v.transform([query]); z=self.svd.transform(q)[0] if self.svd is not None else q.toarray()[0]; den=np.linalg.norm(self.z,axis=1)*np.linalg.norm(z)
        return (self.z@z)/np.maximum(den,1e-9)
def tokens(s:str)->list[str]: return re.findall(r"\w+",s.lower())
def bm25(query:str,docs:list[Doc])->np.ndarray:
    terms=tokens(query); texts=[tokens(d.title+" "+d.text) for d in docs]; n=len(texts); avg=sum(map(len,texts))/max(n,1)
    # Correct document frequency, explicit for readability.
    df=Counter(term for row in texts for term in set(row)); scores=[]
    for row in texts:
        tf=Counter(row); score=0.
        for term in terms:
            if term not in tf: continue
            idf=math.log(1+(n-df[term]+.5)/(df[term]+.5)); score+=idf*tf[term]*2.2/(tf[term]+1.2*(.25+.75*len(row)/max(avg,1)))
        scores.append(score)
    return np.array(scores)
class Retriever:
    def __init__(self,docs:list[Doc]):
        self.docs=[d for d in docs if d.status=="active"]; self.embedder=LocalCharEmbedder(); self.embedder.fit([d.title+" "+d.text for d in self.docs])
    def search(self,q:Query,k:int=5)->list[Doc]:
        if q.state_status=="unsupported":return []
        cand=[(i,d) for i,d in enumerate(self.docs) if (not q.session or d.session==q.session) and (not q.state or d.state==q.state) and (not q.college or d.college.lower()==q.college.lower()) and (not q.quota or d.quota==q.quota) and (q.intent not in ("fee","bond","hostel","cutoff") or d.doc_type in (q.intent,"fee" if q.intent=="hostel" else q.intent)) and (q.intent!="info" or d.doc_type=="noise")]
        if not cand:return []
        ix=[i for i,_ in cand]; docs=[d for _,d in cand]
        # Keep the vector space fixed across queries. Fit once on the complete
        # active corpus in __init__, score it, then apply the metadata filter.
        # Refitting on each filtered subset would make scores incomparable.
        b=bm25(q.normalized,docs); dense=self.embedder.scores(q.normalized)[ix]
        br=np.argsort(np.argsort(-b))+1; dr=np.argsort(np.argsort(-dense))+1
        fused=[]
        for j,d in enumerate(docs):
            boost=(.1 if q.state and d.state==q.state else 0)+(.1 if q.college and d.college.lower()==q.college.lower() else 0)+(.05 if d.doc_type==q.intent else 0)
            fused.append((1/(60+int(br[j]))+1/(60+int(dr[j]))+boost,d))
        return [d for _,d in sorted(fused,key=lambda x:x[0],reverse=True)[:k]]
