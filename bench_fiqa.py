"""Offline sparse retrieval ablation on BEIR FiQA. No generative model calls."""
import json,sys,hashlib,time,zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from rag import fuse

def run(path):
    with open(path,'rb') as f:
        if hashlib.file_digest(f,'md5').hexdigest()!='17918ed23cd04fb15047f73e6c3bd9d9':
            raise ValueError('Unexpected FiQA release')
    qrels=defaultdict(set)
    with zipfile.ZipFile(path) as z:
        for line in z.read('fiqa/qrels/test.tsv').decode().splitlines()[1:]:
            q,d,score=line.split()
            if int(score)>0:
                qrels[q].add(d)
        def read(name):
            for raw in z.open('fiqa/'+name+'.jsonl'):
                row=json.loads(raw)
                yield row['_id'], row['text']
        corpus=dict(read('corpus'))
        questions=dict(read('queries'))
    docs=list(corpus)
    tf=TfidfVectorizer(dtype=np.float32,stop_words='english',min_df=2,use_idf=False,norm=None)
    counts=tf.fit_transform(corpus.values())
    from sklearn.feature_extraction.text import TfidfTransformer
    transform=TfidfTransformer(sublinear_tf=True)
    cosine=transform.fit_transform(counts).T.tocsr()
    df=np.bincount(counts.indices,minlength=counts.shape[1])
    idf=np.log((len(docs)+1)/(df+.5))
    length=np.ravel(counts.sum(axis=1))
    norm=1.2*(.25+.75*length/length.mean())
    counts.data= (2.2*counts.data/(counts.data+np.repeat(norm,np.diff(counts.indptr)))*idf[counts.indices]).astype(np.float32)
    bm=counts.T.tocsr()
    del counts,corpus
    def ranking(scores,ids=None):
        if ids is None:
            ids=np.flatnonzero(scores>0)
        best=ids[np.argsort(-scores[ids],kind='stable')[:32]]
        return [{'id':docs[i]} for i in best if scores[i]>0]
    samples=[]
    for q,labels in sorted(qrels.items()):
        start=time.perf_counter()
        query=tf.transform([questions[q]])
        v=(transform.transform(query)@cosine).toarray()[0]
        query.data[:]=1
        lex=(query@bm).toarray()[0]
        vec=ranking(v)
        keywords=ranking(lex)
        ranks=dict(cosine=vec,bm25=keywords,rerank=ranking(lex,np.flatnonzero(v>0)[np.argsort(-v[v>0],kind='stable')[:32]]),
                   fusion=fuse(vec,keywords,5))
        item={'qid':q,'all_arms_ms':round((time.perf_counter()-start)*1000,3)}
        for method,ranked in ranks.items():
            hits=[i for i,row in enumerate(ranked[:5],1) if row['id'] in labels]
            item[method]=[len(hits)/len(labels),1/hits[0] if hits else 0]
        samples.append(item)
    result={m:dict(recall5=float(np.mean([s[m][0] for s in samples])),
                mrr5=float(np.mean([s[m][1] for s in samples])),
                hits5=sum(s[m][0]>0 for s in samples)) for m in ranks}
    assert len(samples)==648 and len(docs)==57638
    return dict(documents=len(docs),test_queries=len(samples),methods=result,
                p95_all_arms_ms=float(np.percentile([s['all_arms_ms'] for s in samples],95)),cases=samples)

if __name__=='__main__':
    print(json.dumps(run(sys.argv[1])))
