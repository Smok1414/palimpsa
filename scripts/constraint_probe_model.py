"""Small CPU-only readers and a frozen, causal Base prefix encoder."""
import torch
from torch import nn
from torch.nn import functional as F

from palimpsa.model import BatchContext, rope_cache

ARMS = ("query", "trim", "huber", "source")


class Encoder:
    def __init__(self, model, tokenizer):
        self.model = model.requires_grad_(False).eval()
        self.tok = tokenizer

    @torch.no_grad()
    def features(self, sequences):
        length = max(map(len, sequences))
        ids = torch.zeros(len(sequences), length, dtype=torch.long)
        for i, seq in enumerate(sequences):
            ids[i, :len(seq)] = torch.tensor(seq)
        cfg = self.model.cfg
        ctx = BatchContext(rope_cache(length, cfg.head_dim, cfg.rope_base, "cpu"), None)
        x = self.model.blocks[0](self.model.embed(ids), ctx)
        return F.rms_norm(x, (cfg.d_model,), eps=1e-6).half()


class Examples:
    def __init__(self, encoder, rows):
        self.rows = rows
        self.ids, self.spans, ys = [], [], []
        for row in rows:
            enc = encoder.tok.encode(row["text"], add_special_tokens=False)
            ids = [0] + enc.ids
            self.ids.append(ids)
            lo,hi = row["source_span"]
            span = [j+1 for j,(a,b) in enumerate(enc.offsets) if a<hi and b>lo]
            self.spans.append((min(span),max(span)))
            target = encoder.tok.encode(row["answer"], add_special_tokens=False).ids
            assert len(target)==1
            ys.append(target[0])
        self.y = torch.tensor(ys)
        self.lengths = torch.tensor(list(map(len,self.ids)))
        width = int(self.lengths.max())+1
        self.x = torch.zeros(len(rows),width,encoder.model.cfg.d_model,dtype=torch.float16)
        order = self.lengths.argsort().tolist()
        for start in range(0,len(order),32):
            batch = order[start:start+32]
            seq = [self.ids[i]+[ys[i]] for i in batch]
            x = encoder.features(seq)
            self.x[batch,:x.shape[1],:] = x

    def batch(self, index, suffix):
        lengths = self.lengths[index]+suffix
        return self.x[index,:int(lengths.max())].float(), lengths


def closest(q, lo, hi):
    return torch.minimum(torch.maximum(q,lo),hi)


class Reader(nn.Module):
    def __init__(self, arm, d=384):
        super().__init__()
        self.arm = arm
        self.writer = nn.Linear(d,24,bias=False)
        self.out = nn.Linear(8,d,bias=False)

    def forward(self,x,lengths,override=None):
        indexes = torch.arange(len(x))
        mask = torch.arange(x.shape[1])[None,:] < lengths[:,None]
        center, width, query = self.writer(x).chunk(3,-1)
        q = query[indexes,lengths-1].tanh() if override is None else override
        center = center.tanh()
        radius = F.softplus(width)
        lower = (center-radius).clamp(min=-1)
        upper = (center+radius).clamp(max=1)
        default = torch.full_like(lengths,-1)
        if self.arm == "query":
            # Same writer parameter count, restricted to the current token.
            h = closest(q,lower[indexes,lengths-1],upper[indexes,lengths-1])
            return h,q,default,default
        if self.arm == "huber":
            h=q
            for _ in range(3):
                weights=(radius.clamp(min=0.05)/(center-h[:,None]).abs().clamp(min=1e-5)).clamp(max=1)
                weights=weights*mask[:,:,None]
                h=(q+(center*weights).sum(1))/(1+weights.sum(1))
            return h,q,default,default
        low,a=lower.masked_fill(~mask[:,:,None],-1).max(1)
        high,b=upper.masked_fill(~mask[:,:,None],1).min(1)
        conflict=low>high
        if self.arm == "trim":
            pos=torch.arange(x.shape[1])[None,:,None]
            low2=lower.masked_fill(~mask[:,:,None] | (pos==a[:,None]),-1).amax(1)
            high2=upper.masked_fill(~mask[:,:,None] | (pos==b[:,None]),1).amin(1)
            h1,h2=closest(q,low2,high),closest(q,low,high2)
            d1=(h1-q).abs().masked_fill(low2>high,torch.inf)
            d2=(h2-q).abs().masked_fill(low>high2,torch.inf)
            best=torch.where(d1<=d2,h1,h2)
            h=torch.where(conflict,torch.where((d1.minimum(d2)).isfinite(),best,q),closest(q,low,high))
            return h,q,default,default
        # In a conflicting coordinate the highest lower end and lowest upper end
        # certify the only two source IDs that can repair this whole window.
        j=conflict.long().argmax(1)
        first=a[indexes,j].minimum(b[indexes,j])
        second=a[indexes,j].maximum(b[indexes,j])
        proposals=[]
        distances=[]
        pos=torch.arange(x.shape[1])[None,:]
        for culprit in (first,second):
            keep=mask & (pos!=culprit[:,None])
            l=lower.masked_fill(~keep[:,:,None],-1).amax(1)
            u=upper.masked_fill(~keep[:,:,None],1).amin(1)
            candidate=closest(q,l,u)
            proposals.append(candidate)
            distances.append((candidate-q).square().sum(-1).masked_fill((l>u).any(-1),torch.inf))
        choose=distances[0]<=distances[1]
        possible=torch.minimum(*distances).isfinite()
        any_conflict=conflict.any(-1)
        repair=any_conflict & possible
        h=torch.where(choose[:,None],proposals[0],proposals[1])
        h=torch.where(any_conflict[:,None],torch.where(possible[:,None],h,q),closest(q,low,high))
        source=torch.where(repair,torch.where(choose,first,second),default)
        status=torch.where(any_conflict,torch.where(possible,1,2),0)
        return h,q,source,status

    def logits(self,h,vocab,head=None):
        # Algebraically identical to projecting through out, RMS scaling, then
        # applying the frozen tied vocabulary matrix. Only eight latent channels.
        if head is None:
            head=vocab @ self.out.weight
        scale=self.out(h).square().mean(-1,keepdim=True).add(1e-6).rsqrt()
        return (h @ head.T)*scale
