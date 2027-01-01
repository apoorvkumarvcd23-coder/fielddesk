import os, secrets, pytest
from embeddings import HashEmbedder
from generation import CascadingGenerator
from knowledge import KnowledgeStore, run_once
from rag import RagService, add_identity, set_grant, fuse
from storage import Database

def test_unique_ranks():
    a,b,c=({'id':i} for i in 'abc')
    assert [r['id'] for r in fuse([a,b],[c,b])]==['b','a','c']

@pytest.mark.parametrize('postgres',[False,True])
def test_permission_and_lexical_rescue(tmp_path,postgres):
    dsn=os.getenv('FUSION_TEST_DSN') or os.getenv('TEST_DATABASE_URL')
    if postgres and not dsn:
        pytest.skip('disposable PG required')
    db=Database(dsn if postgres else str(tmp_path/'test.db'))
    db.initialize()
    store=KnowledgeStore(db)
    model=HashEmbedder()
    store.register_space(model.space)
    suffix=secrets.token_hex(5)
    user=add_identity(db,'reader'+suffix,'user',secrets.token_urlsafe(32))
    other=add_identity(db,'other'+suffix,'user',secrets.token_urlsafe(32))
    def add(i,reader):
        job=store.ingest('doc-'+suffix+str(i),'Scanner AC398','Reset output tray and check power.',model.space.id)
        set_grant(db,job['document_id'],reader,True)
        return job['document_id']
    wanted=add(0,user)
    add(1,other)
    revoked=add(2,user)
    set_grant(db,revoked,user,False)
    while run_once(store,model):
        pass
    # Empty vector candidate set at an intentionally strict threshold.
    assert not RagService(db,model,threshold=.999).retrieve(user,'AC398')
    service=RagService(db,model,threshold=.999,fusion=True)
    assert [r['document_id'] for r in service.retrieve(user,'AC398')]==[wanted]
    class ZeroQuery(HashEmbedder):
        def embed_query(self, text):
            return [0.0]*self.space.dimensions
    zero=RagService(db,ZeroQuery(),fusion=True)
    assert [r['document_id'] for r in zero.retrieve(user,'AC398')]==[wanted]
    set_grant(db,wanted,user,False)
    assert not service.retrieve(user,'AC398')
    assert not zero.retrieve(user,'AC398')

def test_direct_route():
    class Model:
        model=digest='stub'
        def generate(self,q,e):
            return {'handoff':True}, {}
    _, meta=CascadingGenerator(None,Model(),bypass_complex=True).generate('Compare a and b',[])
    assert meta['generation_route']=='direct_primary'
