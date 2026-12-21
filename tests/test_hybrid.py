import pytest
torch=pytest.importorskip("torch")
from akasha_model.hybrid import Hybrid,links
from akasha_model.hybrid_bench import batch,dossier,tiny
from akasha_model.decision import decision_logits

def test_links():
    assert links([(["a","b","c"],[["a","b"]]),(["a"],[])],2).tolist()==[[0,2],[1,3],[0,2],[1,3],[4,-1],[5,-1],[6,-1],[7,-1]]
    for ids,g in [(["a","a"],[]),(["a"],[["b"]]),(["a"],[["a","a"]]),([""],[])]:
        with pytest.raises(ValueError):
            links([(ids,g)])

def test_link_scope_and_order():
    torch.manual_seed(7)
    model=Hybrid(tiny()).eval()
    b=batch([dossier(3),dossier(7)],"cpu",1)
    original=model(b)
    isolated=decision_logits(model.base,b)
    torch.testing.assert_close(original[[4,9]],isolated[[4,9]])
    b["input_ids"][0,2:9]=80
    b["target"].fill_(float("nan"))
    updated=model(b)
    assert not torch.allclose(updated[1],original[1])
    torch.testing.assert_close(updated[4:],original[4:])
    idx=torch.tensor([1,0,3,2,4,5,6,7,8,9])
    shuffled={k:v[idx] if k!="group_size" else v for k,v in b.items()}
    shuffled["links"]=b["links"]
    torch.testing.assert_close(model(shuffled),updated[idx])
    b["links"]=torch.arange(10)[:,None]
    torch.testing.assert_close(model(b),decision_logits(model.base,b))

