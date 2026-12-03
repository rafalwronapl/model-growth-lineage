"""Verify applied float32 control vectors using the frozen norm/direct tolerances."""
import torch


def geometry_controls(delta,q,layer,source,source_null=False):
    import run_p4 as p4
    if delta.shape!=q.shape or delta.ndim!=2 or delta.dtype!=torch.float32 or q.dtype!=torch.float32:
        raise ValueError("Expected paired two-dimensional FP32 snapshots")
    if not torch.isfinite(delta).all() or not torch.isfinite(q).all(): raise ValueError("Nonfinite geometry")
    exact=delta.double(); q64=q.double()
    r=torch.linalg.vector_norm(exact,dim=1); qnorm=torch.linalg.vector_norm(q64,dim=1)
    direct=(q64*exact).sum(1)
    if ((qnorm<=1e-12)&(r>0)).any(): raise ValueError("Degenerate nonzero write")
    key=f"P4_SOURCE_NULL_V1|{layer}" if source_null else f"P4_STRONG_V1|{source}|{layer}"
    generated=p4.nm_module().make_norm_a_matched_deltas((delta*q).sum(1),delta.norm(dim=1),q,key,n_draws=5)
    audits=[]
    for arm in generated:
        applied=arm.double()
        err_norm=(applied.norm(dim=1)-r).abs()
        err_direct=((applied*q64).sum(1)-direct).abs()
        if (not torch.isfinite(applied).all() or ((r==0)&applied.ne(0).any(dim=1)).any()
            or (err_norm>1e-7+1e-5*r).any() or (err_direct>1e-7+1e-5*qnorm*r).any()):
            raise ValueError("Applied control fails frozen norm/direct geometry")
        audits.append(dict(norm_error=err_norm.tolist(),direct_error=err_direct.tolist()))
    return generated,audits
