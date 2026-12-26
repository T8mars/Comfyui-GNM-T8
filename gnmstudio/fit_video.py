"""Reduced evaluation of the pinned v4 video fitting objective.

Losses still use all original observations, lips, eyelids, teeth and tongue
tests. Their vertex indices are translated to a smaller world-space mesh.
The two temporal residuals include the entire expression basis. The order
of floating-point operations differs, hence this solver is opt-in.
"""
from copy import copy
from dataclasses import replace

import numpy as np


def temporal_factor(head):
    """Return the 383×384 factor for the full-mesh mean squared displacement.

    Bind pose is template + identity + E B, B shaped [383, 3 V]. Identity
    is shared across a video shot. Both first and second time differences
    cancel the first two terms. With F F' = B B' * 384 / (3 V), the means
    of (diff(E) F)^2 and (diff(E) B)^2 match, also for masked frames. Keep
    the 3-coordinate axis for the stock temporal losses. Never use this
    representation for spatial losses, changing identity or actual meshes.
    """
    n=head.num_vertices
    if n!=17821 or head.expression_basis.shape!=(383,n,3):
        raise ValueError('视频精修加速需要已核验的 v4 头部模型')
    basis=head.expression_basis.reshape(383,3*n)
    gram=np.zeros((383,383),np.float64)
    for start in range(0,basis.shape[1],2048):
        block=np.asarray(basis[:,start:start+2048],dtype=np.float64,order='C')
        gram+=block@block.T
    lam,Q=np.linalg.eigh(gram)
    if not np.isfinite(lam).all() or lam.min() < -1e-12:
        raise ValueError('表情基底无法分解，请使用完整精修并校验模型')
    factor=Q*np.sqrt(np.maximum(0.,lam)*128/n)
    return np.pad(factor,((0,0),(0,1))).astype(np.float32)


def _translate(term,convert):
    """Enumerate spatial indices in exactly the same way when collecting and remapping."""
    def fields(obj,names):
        return {k:convert(getattr(obj,k)) for k in names.split()}
    if term.name=='sticky_lips':
        return replace(term,**fields(term,'triangles upper_lip_indices lower_lip_indices'))
    if hasattr(term,'eyeball_surface_data'):
        data=tuple(replace(e,**fields(e,'sclera_side_indices corneal_apex_index limbus_point_index check_indices'))
                   for e in term.eyeball_surface_data)
        return replace(term,eyeball_surface_data=data)
    if hasattr(term,'intersection_tests'):
        data=tuple(replace(c,**fields(c,'hull_triangles hull_vertex_indices'),
                           correspondences=replace(c.correspondences,**fields(c.correspondences,'indices')))
                   for c in term.intersection_tests)
        return replace(term,intersection_tests=data)
    if hasattr(term,'vertices') and (term.name not in ('temporal_vertex_velocity','temporal_vertex_acceleration')
                                    or term.reduction!='mean'):
        raise ValueError('精修约束已变更，请使用完整精修')
    return term


def prepare(head,indices):
    """Build one immutable reduced evaluator for this model and landmark layout."""
    from ._google.prediction.fitter.losses import face_losses
    from ._google.prediction.fitter import forward
    from ._google.shape import gnm_jax
    from jax import numpy as jnp

    terms=face_losses.build_face_loss(head)
    used=list(indices)
    def collect(v):
        used.extend(np.asarray(v).reshape(-1).tolist())
        return v
    for loss in terms:
        _translate(loss,collect)
    kept=np.unique(used).astype(np.int32)
    if kept.min()<0 or kept.max()>=head.num_vertices:
        raise ValueError('精修顶点索引无效')
    table=np.full(head.num_vertices,-1,np.int32)
    table[kept]=np.arange(len(kept))
    mini=copy(head)
    mini.prune_vertices(kept)
    model=gnm_jax.GNM.from_gnm(mini)
    terms=tuple(_translate(loss,lambda v:jnp.asarray(table[np.asarray(v)])) for loss in terms)
    index_map=jnp.asarray(table)
    factor=jnp.asarray(temporal_factor(head))

    def project(parameters,collection):
        # PnP and residual checks work in the original layout. Translate
        # correspondences only inside the optimizer's forward pass.
        loc=collection.landmarks
        corr=loc.correspondences
        corr=replace(corr,indices=index_map[corr.indices])
        sample=replace(collection,landmarks=replace(loc,correspondences=corr))
        output=forward.landmark_fitting_forward(parameters,sample,gnm_jnp=model)
        # The optimizer passes parameters already broadcast to the sample.
        coords=parameters.gnm.expression.value@factor
        path=coords.reshape((*coords.shape[:-1],128,3))
        return replace(output,gnm_output=replace(output.gnm_output,just_expression_vertices=path))

    return project,terms,len(kept)
