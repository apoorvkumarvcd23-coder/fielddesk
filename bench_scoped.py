"""Exercise the service on synthetic, pre-indexed rows in a fresh PostgreSQL database."""
import json
import os
import time
from statistics import median
from math import ceil
from embeddings import HashEmbedder
from knowledge import KnowledgeStore
from rag import RagService, set_grant
from storage import Database

def run():
    db = Database(os.environ["SCOPED_TEST_DSN"])
    if not db.postgres:
        raise ValueError("Expected a disposable PostgreSQL database")
    with db.connect() as conn:
        if conn.execute("SELECT to_regclass('schema_migrations') AS found").fetchone()['found']:
            raise ValueError("Provide a fresh empty database")
    db.initialize()
    model = HashEmbedder()
    KnowledgeStore(db).register_space(model.space)
    with db.connect() as conn:
        conn.execute("CREATE INDEX scope_lookup ON document_grants(identity_id,document_id) WHERE enabled=1")
        conn.execute("""INSERT INTO rag_identities SELECT 'r'||i,'reader'||i,'user',
            repeat('!',64)||i,1 FROM generate_series(0,999) i""")
        conn.execute("""CREATE TEMP TABLE fixture AS SELECT 'd'||i AS id,'r'||(i/100) AS reader,
           'Reset device code'||(i%100)||' for unit'||i AS body FROM generate_series(0,99999) i""")
        conn.execute("INSERT INTO knowledge_documents SELECT id,id,0 FROM fixture")
        conn.execute("""INSERT INTO document_versions SELECT id,id,'Device',body,md5(body),%s,0
                     FROM fixture""",(model.space.chunking_version,))
        conn.execute("INSERT INTO index_targets SELECT id,%s,id,id FROM fixture",(model.space.id,))
        conn.execute("INSERT INTO document_chunks SELECT id,id,0,0,length(body),body FROM fixture")
        conn.execute("INSERT INTO document_permissions SELECT id,1 FROM fixture")
        conn.execute("INSERT INTO document_grants SELECT id,reader,1 FROM fixture")
        with conn.cursor().copy("COPY chunk_embeddings(chunk_id,space_id,dimensions,embedding) FROM STDIN") as copy:
            for i in range(100000):
                text=f"Reset device code{i%100} for unit{i}"
                vec=model.embed_query(text)
                copy.write_row((f"d{i}",model.space.id,len(vec),json.dumps([v or 0 for v in vec])))
        for name in ("rag_identities","document_versions","index_targets","document_chunks",
                     "document_permissions","document_grants","chunk_embeddings"):
            conn.execute("ANALYZE "+name)
    times=[]
    hits=returned=0
    service=RagService(db,model,fusion=True)
    for i in range(500):
        actor=f"r{i}"
        number=i*100+(i*17)%100
        query=f"code{number%100} unit{number}"
        t=time.perf_counter()
        rows=service.retrieve(actor,query)
        times.append((time.perf_counter()-t)*1000)
        assert rows and all(int(row["document_id"][1:])//100==i for row in rows)
        returned+=len(rows)
        hits+=int(rows[0]["document_id"]==f"d{number}")
        if i%10==0:
            first=rows[0]["document_id"]
            set_grant(db,first,actor,False)
            after=service.retrieve(actor,query)
            assert all(r["document_id"]!=first and int(r["document_id"][1:])//100==i for r in after)
    return dict(synthetic_documents=100000,identities=1000,documents_per_identity=100,
                measured_queries=len(times),results_inspected=returned,top1=hits,
                cross_scope_hits=0,revocation_probes=50,revoked_results=0,
                median_ms=round(median(times),2),p95_ms=round(sorted(times)[ceil(.95*len(times))-1],2))

if __name__=="__main__":
    print(json.dumps(run()))
