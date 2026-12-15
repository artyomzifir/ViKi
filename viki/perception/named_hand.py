"""Read fitted human joint coordinates without guessing their array order."""
import json
import numpy as np
from viki.contracts import Episode,FittedHandJointTrack


def load_fitted_hand_joints(ep: Episode) -> FittedHandJointTrack:
    with np.load(ep.cln_npz,allow_pickle=False) as a:
        q=np.asarray(a['hand_fit_joint_angles'],float)
        times=np.asarray(a['timestamps'],np.int64)
        if 'hand_fit_joint_names_json' in a and 'hand_fit_joint_q_indices' in a:
            names=json.loads(str(a['hand_fit_joint_names_json']))
            indices=np.asarray(a['hand_fit_joint_q_indices'])
            source='explicit_named_scalar_coordinates'
        else:
            # V4 geometry artifacts already retain exact rest-model parameters.
            # Rebuild that model and query Pinocchio's NAMED indices. Old CLN is
            # read only; its protected arrays and downstream plan hashes survive.
            key=next((k for k in ('geometry_hand_params_json','hand_fit_model_params_json') if k in a),None)
            if key is None:raise ValueError('fitted hand has no named joint layout or rest-model parameters; rerun preparation')
            from . import hand_model as hm
            hand=hm.build(hm.HandParams.from_dict(json.loads(str(a[key]))))
            if q.ndim!=2 or q.shape[1]!=hand.model.nq:raise ValueError('fitted hand/model coordinate counts differ')
            names,indices=hm.scalar_joint_layout(hand)
            indices=np.asarray(indices)
            source='legacy_named_model_reconstructed_from_stored_geometry'
        if (q.ndim!=2 or len(q)!=len(times) or not np.isfinite(q).all() or
            not isinstance(names,list) or any(not isinstance(n,str) for n in names) or len(set(names))!=len(names) or
            indices.shape!=(len(names),) or not np.issubdtype(indices.dtype,np.integer) or
            len(set(indices.tolist()))!=len(indices) or (indices<0).any() or (indices>=q.shape[1]).any()):
            raise ValueError('invalid fitted hand joint layout')
        return FittedHandJointTrack(times,tuple(names),q[:,indices].copy(),
            {'layout_source':source,'scalar_q_indices':indices.tolist(),'model_nq':q.shape[1]})
