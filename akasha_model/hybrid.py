"""Experimental linked MASK decisions. Link scopes are explicit and request-local."""
import torch
from torch import nn
from .hybrid_routes import Routes

def links(requests,views=1):
    """Build padded neighbourhoods in request/question/permutation order."""
    rows=[]
    if views<1:
        raise ValueError("invalid view count")
    for names,groups in requests:
        if not names or any(not isinstance(n,str) or not n.strip() for n in names) or len(set(names))!=len(names):
            raise ValueError("invalid question ids")
        offset=len(rows)
        positions={n:offset+i*views for i,n in enumerate(names)}
        members={}
        for group in groups:
            if not group:
                raise ValueError("empty group")
            for n in group:
                if n not in positions or n in members:
                    raise ValueError("unknown or duplicate group member")
                members[n]=group
        for n in names:
            for v in range(views):
                rows.append([positions[j]+v for j in members.get(n,[n])])
    width=max(map(len,rows))
    return torch.tensor([r+[-1]*(width-len(r)) for r in rows])

class Hybrid(nn.Module):
    def __init__(self,base,variant="v1",depth=1,paths=None):
        super().__init__()
        if depth not in (1,2,4) or (depth!=1 and variant not in ("v2","untied")):
            raise ValueError("unsupported refinement budget")
        self.depth=depth
        self.base=base
        self.variant=variant
        width=base.encoder.config.hidden_size
        self.mix=nn.MultiheadAttention(width,1,batch_first=True)

        if variant=="v3":
            self.routes=Routes(width,paths or {})
        self.extra=nn.ModuleList(nn.MultiheadAttention(width,1,batch_first=True) for _ in range(depth-1) if variant=="untied")

    def set_temperature(self,t):
        self.base.set_temperature(t)

    def encode(self,b):
        return self.base.option_features(b["input_ids"],b["attention_mask"],b["marker_pos"],b["marker_mask"],b["qtype"],b["option_ends"])

    def exchange(self,x,b,step=0):
        ids=b["links"]
        if ids.size(1)==1:
            return x
        mask=b["marker_mask"].unsqueeze(-1)
        pool=(x*mask).sum(1)/mask.sum(1)
        neighbours=pool[ids.clamp_min(0)]
        block=self.extra[step-1] if self.extra and step else self.mix
        message=block(x,neighbours,neighbours,key_padding_mask=ids<0,need_weights=False)[0]
        return x+message*(ids.ge(0).sum(1)>1)[:,None,None]

    def trace(self,b,aux=None):
        x=self.encode(b)
        outputs=[]
        for step in range(self.depth):
            x=self.exchange(x,b,step)
            outputs.append(self.base.score_features(x,b["marker_mask"],b["qtype"]))
        if self.variant=="v3":
            bias,levels=self.routes(x,b)
            outputs[-1]=outputs[-1]+bias
            if aux is not None:
                aux["levels"]=levels
        if not torch.isfinite(torch.stack(outputs)).all():
            raise FloatingPointError("nonfinite decision")
        return outputs

    def forward(self,b):
        return self.trace(b)[-1]

def unstable(outputs):
    """Flag A-B-A winner cycles without treating steady answers as oscillations."""
    winners=torch.stack(outputs).argmax(-1)
    return ((winners[2:]==winners[:-2]) & (winners[1:-1]!=winners[2:])).any(0)
