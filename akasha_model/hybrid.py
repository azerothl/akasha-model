"""Experimental linked MASK decisions. Link scopes are explicit and request-local."""
import torch
from torch import nn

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
    def __init__(self,base,variant="v1"):
        super().__init__()
        self.base=base
        self.variant=variant
        width=base.encoder.config.hidden_size
        self.mix=nn.MultiheadAttention(width,1,batch_first=True)

    def set_temperature(self,t):
        self.base.set_temperature(t)

    def encode(self,b):
        return self.base.option_features(b["input_ids"],b["attention_mask"],b["marker_pos"],b["marker_mask"],b["qtype"],b["option_ends"])

    def exchange(self,x,b):
        ids=b["links"]
        if ids.size(1)==1:
            return x
        mask=b["marker_mask"].unsqueeze(-1)
        pool=(x*mask).sum(1)/mask.sum(1)
        neighbours=pool[ids.clamp_min(0)]
        message=self.mix(x,neighbours,neighbours,key_padding_mask=ids<0,need_weights=False)[0]
        return x+message*(ids.ge(0).sum(1)>1)[:,None,None]

    def forward(self,b):
        x=self.exchange(self.encode(b),b)
        return self.base.score_features(x,b["marker_mask"],b["qtype"])
