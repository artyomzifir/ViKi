"""Offline UR10 + articulated Shadow right-hand experiment.

All 24 hand/wrist URDF coordinates are archived as explicit commands. This is
kinematic retargeting: grasp forces, contact stability and hardware control are
not inferred from following the human wrist.
"""
from dataclasses import replace,asdict
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import os
import shutil
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from viki.contracts import Episode, PLAN_KEYS
from viki.runs import recording,manifest_path,file_hash,artifact
from .plans import register_plan, plan_episode
from .archive import load_archive, write_hdf5_archive
from .frames import calibration_to_robot, calibration_rotation_to_robot, robot_to_calibration, base_transform
from .robots import normalize_robot
from .solver import PinocchioKinematics, BatchWeights, BatchOptions, solve_trajectory, trajectory_constraint_margins, FLOOR_TOLERANCE_M, COLLISION_TOLERANCE_M, NUMERIC_TOLERANCE


def shadow_commands(human_q, model, *, source_joint_names):
    """Map NAMED human coordinates to Shadow axes and record limit clipping."""
    q=np.asarray(human_q,float)
    if q.ndim!=2 or q.shape[1]!=len(source_joint_names) or not np.isfinite(q).all():
        raise ValueError('Shadow mapping needs a finite named fitted hand trajectory')
    if len(set(source_joint_names))!=len(source_joint_names):raise ValueError('duplicate human joint names')
    values={n:q[:,i] for i,n in enumerate(source_joint_names)}
    required={f'{finger}_{angle}' for finger in ('index','middle','ring','pinky') for angle in ('abd','mcp','pip','dip')}
    required|={'thumb_abd','thumb_cmc','thumb_mcp','thumb_ip'}
    if not required.issubset(values):raise ValueError('missing named human finger coordinates')
    commands={}
    for finger,code in [('index','FF'),('middle','MF'),('ring','RF'),('pinky','LF')]:
        for joint,angle in zip((4,3,2,1),('abd','mcp','pip','dip')):commands[f'rh_{code}J{joint}']=values[f'{finger}_{angle}']
    for joint,angle in zip((5,4,2,1),('abd','cmc','mcp','ip')):commands[f'rh_THJ{joint}']=values[f'thumb_{angle}']
    commands.update(rh_THJ3=np.zeros(len(q)),rh_LFJ5=np.zeros(len(q)))
    names=[str(n) for n in model.names if str(n).startswith('rh_')]
    for wrist in ('rh_WRJ1','rh_WRJ2'):
        if wrist in names:commands[wrist]=np.zeros(len(q))
    if set(names)!=set(commands):raise ValueError('Shadow URDF does not match the finger/wrist mapping')
    clipped={}
    for name in names:
        index=model.idx_qs[model.getJointId(name)]
        lo,hi=model.lowerPositionLimit[index],model.upperPositionLimit[index]
        clipped[name]=int(np.count_nonzero((commands[name]<lo)|(commands[name]>hi)))
        commands[name]=np.clip(commands[name],lo,hi)
    return commands,names,clipped


def velocity_feasible_initial(reference,lower,upper,velocity_limit,dt):
    """A feasible warm start only; the measured joint prior stays unchanged."""
    clipped=np.clip(reference,lower,upper)
    forward=clipped.copy();backward=clipped.copy();step=np.asarray(velocity_limit)*dt
    for i in range(1,len(clipped)):
        forward[i]=np.clip(forward[i],np.maximum(lower,forward[i-1]-step),np.minimum(upper,forward[i-1]+step))
    for i in range(len(clipped)-2,-1,-1):
        backward[i]=np.clip(backward[i],np.maximum(lower,backward[i+1]-step),np.minimum(upper,backward[i+1]+step))
    return .5*(forward+backward)


def _fixed_link_transform(tree, parent, child):
    """Resolve a fixed URDF chain; frame names alone do not define its axes."""
    if child == parent:
        return np.eye(4)
    joints = {j.find('child').get('link'): j for j in tree.findall('joint')}
    visited = set()
    result = np.eye(4)
    while child != parent:
        if child in visited or child not in joints:
            raise ValueError(f'no fixed chain from {parent} to {child}')
        visited.add(child)
        joint = joints[child]
        if joint.get('type') != 'fixed':
            raise ValueError('mount reference crosses a moving joint')
        origin = joint.find('origin')
        transform = np.eye(4)
        if origin is not None:
            transform[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
            transform[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
        result = transform @ result
        child = joint.find('parent').get('link')
    return result


def _attach_vendor_shadow(arm, shadow, reference):
    """Transfer Shadow's documented UR10 wrist attachment across flange axes."""
    wrist_to_tool = _fixed_link_transform(arm, 'wrist_3_link', 'tool0')
    wrist_to_forearm = _fixed_link_transform(reference, 'ra_wrist_3_link', 'rh_forearm')
    tool_to_forearm = np.linalg.inv(wrist_to_tool) @ wrist_to_forearm
    for node in list(shadow):
        if ((node.tag == 'link' and node.get('name') == 'world') or
            (node.tag == 'joint' and node.get('name') == 'rh_world_joint') or
            node.tag in {'gazebo', 'transmission'}):
            shadow.remove(node)
    # Keep both wrist joints, limits and geometry. Their motion must not be
    # silently removed just because the human fit has no forearm coordinates.
    for node in shadow:
        if node.tag in {'link', 'joint', 'material'}:
            arm.append(node)
    joint = ET.SubElement(arm, 'joint', name='viki_tool_to_shadow_forearm', type='fixed')
    ET.SubElement(joint, 'parent', link='tool0')
    ET.SubElement(joint, 'child', link='rh_forearm')
    ET.SubElement(joint, 'origin',
        xyz=' '.join(f'{v:.15g}' for v in tool_to_forearm[:3, 3]),
        rpy=' '.join(f'{v:.15g}' for v in Rotation.from_matrix(tool_to_forearm[:3, :3]).as_euler('xyz')))
    return tool_to_forearm


def _assembly():
    """Assemble supplied vendor assets in the existing safe mesh-serving root."""
    from viki import config
    from .run import _load_robot_description
    import trimesh
    root=Path(config.MODELS_DIR)
    _load_robot_description('ur10_official_description')
    source=root/'shadow_hand'/'shadow_hand_right.urdf'
    reference_path=root/'shadow_hand/sr_common/sr_description/mujoco_models/urdfs/ur10_hand.urdf'
    license_path=root/'shadow_hand'/'sr_common'/'LICENSE'
    text=source.read_text()
    shadow=ET.fromstring(text)
    arm_path=sorted((root/'robot_descriptions'/'xacrodoc'/'ur10_official_description').glob('*.urdf'))[0]
    arm=ET.parse(arm_path).getroot()
    # This checked-in vendor export places its XML declaration after a licence
    # comment. Parse its robot element; retain/hash the complete source file.
    reference_text=reference_path.read_text()
    _attach_vendor_shadow(arm, shadow, ET.fromstring(reference_text[reference_text.index('<robot '):]))
    def mesh_source(mesh):
        name=mesh.get('filename','').replace('file://','')
        if name.startswith('package://sr_description/'):
            return root/'shadow_hand'/'sr_common'/'sr_description'/name.removeprefix('package://sr_description/')
        return Path(name)
    signature=hashlib.sha256(ET.tostring(arm))
    for mesh in arm.findall('.//mesh'):
        signature.update(hashlib.sha256(mesh_source(mesh).read_bytes()).digest())
    output=root/'robot_descriptions'/'shadow_hand'/signature.hexdigest()[:20]
    output.mkdir(parents=True,exist_ok=True)
    shutil.copy2(license_path,output/'LICENSE')
    inputs=[source,license_path,arm_path,reference_path]
    for mesh in arm.findall('.//mesh'):
        name=mesh.get('filename','').replace('file://','')
        if name.startswith('package://sr_description/'):
            src=root/'shadow_hand'/'sr_common'/'sr_description'/name.removeprefix('package://sr_description/')
        else: src=Path(name)
        if not src.is_file(): raise FileNotFoundError(src)
        inputs.append(src)
        token=hashlib.sha256(src.read_bytes()).hexdigest()[:16]
        folder=output/token;folder.mkdir(exist_ok=True)
        dest=folder/'model.obj'
        if not dest.exists(): trimesh.load(src,force='mesh').export(dest)
        mesh.set('filename',str(dest.resolve()))
        inputs.append(dest)
    urdf=output/'ur10_shadow.urdf'
    assembled=ET.tostring(arm,encoding='unicode')
    if urdf.exists() and urdf.read_text()!=assembled:raise ValueError('content-addressed Shadow assembly changed')
    if not urdf.exists():urdf.write_text(assembled)
    return urdf,inputs+[p for p in output.rglob('*') if p.is_file()]


def _select_warm_start(kinematics,initial,proposal,dt,energy,*,workers=8):
    """Accept a keyframe proposal only by full-trajectory evidence."""
    original=np.asarray(initial);selected=original.copy();best=energy(original);candidates=[]
    for blend in (1.,.75,.5,.25,.125):
        candidate=original+blend*(proposal-original)
        check=trajectory_constraint_margins(kinematics,candidate,dt,workers=workers)
        feasible=all(v>=-NUMERIC_TOLERANCE for v in check.values())
        value=energy(candidate) if feasible else None
        candidates.append({'fraction':blend,'feasible_all_frames':feasible,'objective':value,
            'margins':{k:float(v) if np.isfinite(v) else None for k,v in check.items()}})
        if value is not None and value<best:selected=candidate;best=value
    return selected,best,candidates


def retarget_shadow_episode(ep: Episode, *, seed_plan='ur10-shadow-seed', plan_id='ur10-shadow',
                            report=None,resume_run_id=None,coarse_stride=1,fingers_from_plan=None,start_from_home=False):
    """Retarget the entire fitted hand; the seed supplies arm angles only."""
    import pinocchio as pin
    if isinstance(coarse_stride,bool) or not isinstance(coarse_stride,int) or coarse_stride<1:
        raise ValueError('coarse_stride must be a positive integer')
    seed_ep=plan_episode(ep,seed_plan,require_current=True)
    with load_archive(seed_ep.plan_h5) as a: template={key:a[key] for key in a.files}
    finger_ep=plan_episode(ep,fingers_from_plan,require_current=True) if fingers_from_plan else None
    finger_prior=None
    if finger_ep:
        with load_archive(finger_ep.plan_h5) as a:
            if str(a['gripper_model'])!='shadow_hand_right' or not np.array_equal(a['timestamps'],template['timestamps']):
                raise ValueError('finger source must be a Shadow plan with identical timestamps')
            finger_prior=(json.loads(str(a['gripper_command_names_json'])),np.asarray(a['gripper_command'],float))
    with np.load(ep.cln_npz,allow_pickle=False) as a:
        if str(a['coordinate_frame'])!='hocap_tag_1': raise ValueError('this experiment expects the HO-Cap world')
        p=np.asarray(a['hand_fit_positions'],float);r=np.asarray(a['hand_fit_rotations'],float)
        timestamps=np.asarray(a['timestamps']);valid=np.asarray(a['valid'],bool)
    if not np.array_equal(timestamps,template['timestamps']): raise ValueError('seed times do not match')
    from viki.perception import load_fitted_hand_joints
    hand_track=load_fitted_hand_joints(ep)
    if not np.array_equal(hand_track.timestamps_us,timestamps):raise ValueError('named hand joint timestamps differ')
    urdf,inputs=_assembly()
    assembly=ET.parse(urdf).getroot()
    origin=assembly.find("joint[@name='viki_tool_to_shadow_forearm']/origin")
    mount_xyz=np.fromstring(origin.get('xyz'),sep=' ')
    mount_rpy=np.rad2deg(np.fromstring(origin.get('rpy'),sep=' '))
    options=BatchOptions(max_iterations=60,collision_enabled=True,qp_tolerance=1e-7,
        collision_buffer_m=.001,floor_buffer_m=.001)
    with recording(ep,'retarget',config={'robot':'ur10','tool':'shadow_hand_right','seed_plan':seed_plan,
        'hand_source':'seven-camera fitted hand','adapter_translation_m':mount_xyz.tolist(),
        'adapter_rpy_deg':mount_rpy.tolist(),'mount_source':'Shadow vendor UR10 assembly, transferred through wrist_3_link',
        'wrist_policy':'vendor WRJ1/WRJ2 actuated with a soft neutral prior and URDF limits',
        'assembly_profile':'shadow_vendor_ur10_full_wrist_v1',
        'fingers_from_plan':fingers_from_plan,
        'initialization':'checked_home' if start_from_home else 'checked_seed_blends',
        'weights':asdict(BatchWeights(posture=.001)),'solver':asdict(options),'warm_start_run_id':resume_run_id,'coarse_stride':coarse_stride,
        'collision_min_distance_m':.005,'collision_sweep_workers':8,
        'finger_mapping':'archived finger commands held fixed' if finger_ep else 'capsule 20 angles as soft joint prior; THJ3 and LFJ5 neutral; all moving joints constrained'},
        inputs=[ep.cln_npz,seed_ep.plan_h5,*([finger_ep.plan_h5] if finger_ep else []),*inputs]) as run:
        run.ep=replace(ep,plan_run_dir=run.directory)
        run.value['plan_id']=plan_id;run.add_dependency('retarget',seed_ep.plan_run_dir.name)
        model=pin.buildModelFromUrdf(str(urdf))
        robot=SimpleNamespace(model=model,collision_model=pin.buildGeomFromUrdf(model,str(urdf),pin.GeometryType.COLLISION),
                              visual_model=pin.buildGeomFromUrdf(model,str(urdf),pin.GeometryType.VISUAL))
        commands,names,clipped=shadow_commands(hand_track.joint_angles,model,source_joint_names=hand_track.joint_names)
        if finger_prior:
            order,values=finger_prior
            if set(order)!=set(names) or values.shape!=(len(template['timestamps']),len(names)) or not np.isfinite(values).all():
                raise ValueError('invalid archived Shadow finger commands')
            commands={n:values[:,order.index(n)].copy() for n in names}
            run.add_dependency('retarget',finger_ep.plan_run_dir.name)
        run.value["hand_joint_layout"]={**hand_track.provenance,"joint_names":list(hand_track.joint_names)}
        run.save()
        rc=normalize_robot('ur10')
        neutral_names={'rh_THJ3','rh_LFJ5'}
        finger_names=[] if finger_ep else [n for n in names if n not in neutral_names]
        active_names=tuple(rc.joint_names)+tuple(finger_names)
        limits=list(rc.position_limits)
        for n in finger_names:
            index=model.idx_qs[model.getJointId(n)]
            limits.append((float(model.lowerPositionLimit[index]),float(model.upperPositionLimit[index])))
        reference=np.column_stack([np.asarray(template['q']),*[commands[n] for n in finger_names]])
        home=np.r_[np.asarray(rc.home_q),np.zeros(len(finger_names))]
        passive_names=set(names) if finger_ep else neutral_names
        kin=PinocchioKinematics(robot,'rh_palm',actuated_joint_names=active_names,actuated_position_limits=limits,
            reference_q=home,passive_joint_positions={n:commands[n] for n in passive_names},gripper_prefix='rh_',
            floor_normal=(0,0,1),floor_offset_m=0.,collision_pairs=8,collision_min_distance_m=.005)
        from .parallel import ParallelCollisionKinematics
        kin=ParallelCollisionKinematics(kin,workers=8)
        base=np.asarray(template['base_position_calibration']);rpy=np.asarray(template['base_rpy_deg_calibration'])
        target_r=r@np.array([[0,0,1],[-1,0,0],[0,-1,0]],float)
        target_p=calibration_to_robot(p,base,rpy);rr=calibration_rotation_to_robot(target_r,rpy)
        confidence=np.asarray(template['omega'])*valid
        confidence=np.where(confidence>0,np.maximum(confidence,options.confidence_floor),0.)
        dt=float(np.median(np.diff(timestamps)))/1e6
        initial=velocity_feasible_initial(reference,kin.q_min,kin.q_max,kin.velocity_limit,dt)
        velocity_projection_adjustment=float(np.max(np.abs(initial-reference)))
        if resume_run_id:
            previous_path=manifest_path(ep,'retarget',resume_run_id)
            previous=json.loads(previous_path.read_text())
            if previous['state'] not in {'done','error','interrupted'}:raise ValueError('warm start requires a completed, failed or interrupted calculation')
            if any(artifact(ep,entry)!=entry for entry in previous['inputs']):raise ValueError('recovery inputs changed')
            state_path=previous_path.parent/'solver_state.npz'
            with np.load(state_path,allow_pickle=False) as saved:
                initial=np.asarray(saved['q'],float)
                if (initial.shape!=reference.shape or not np.isfinite(initial).all() or
                    not np.array_equal(saved['timestamps'],timestamps) or json.loads(str(saved['joint_names_json']))!=list(active_names)):
                    raise ValueError('recovery coordinate layout/times differ')
            run.add_inputs([state_path,previous_path]);run.save()
        initial_checks=[]
        # An arm seed belongs to another tool. Start from the closest tested
        # blend with the complete assembly's safe home, never by relaxing a
        # collision/floor/velocity constraint or changing the human prior.
        fractions=(0.,) if start_from_home and not resume_run_id else ((1.,.999,.99,.95,.9,.75,.5,.25,.125,0.) if resume_run_id else (1.,.75,.5,.25,.125,0.))
        for fraction in fractions:
            candidate=home[None]+fraction*(initial-home[None])
            check=trajectory_constraint_margins(kin.base,candidate,dt,workers=8)
            initial_checks.append({'fraction':fraction,'margins':{k:float(v) if np.isfinite(v) else None for k,v in check.items()}})
            if report:report(stage='shadow_initial_feasibility',fraction=fraction,margins=initial_checks[-1]['margins'])
            if all(v>=-NUMERIC_TOLERANCE for v in check.values()):
                initial=candidate;break
        else:raise RuntimeError('Shadow home/seed initialization is infeasible: '+json.dumps(initial_checks))
        coarse_outputs=[]
        if coarse_stride>1 and len(initial)>2:
            # This is a warm-start proposal only. Every original frame remains
            # in the final solve and its exact physical check. Use the shortest
            # keyframe interval for conservative coarse velocity bounds.
            indices=np.unique(np.r_[np.arange(0,len(initial),coarse_stride),len(initial)-1])
            class Keyframes:
                def __getattr__(self,name):return getattr(kin.base,name)
                def set_frame(self,index):kin.base.set_frame(int(indices[index]))
            coarse_options=replace(options,max_iterations=60)
            coarse_kin=ParallelCollisionKinematics(Keyframes(),workers=8)
            coarse=solve_trajectory(coarse_kin,target_p[indices],rr[indices],
                confidence[indices],
                float(np.min(np.diff(timestamps[indices])))/1e6,BatchWeights(posture=.001),coarse_options,
                initial_q=initial[indices],reference_trajectory=reference[indices],
                report=(lambda **v:report(**{**v,'stage':'shadow_coarse_'+v['stage']})) if report else None)
            proposal=np.column_stack([np.interp(np.arange(len(initial)),indices,coarse.q[:,j]) for j in range(kin.nq)])
            proposal=velocity_feasible_initial(proposal,kin.q_min,kin.q_max,kin.velocity_limit,dt)
            from .solver import _objective_terms
            from .cost import joint_difference_matrix
            d1=joint_difference_matrix(len(initial),kin.nq,1,dt);d2=joint_difference_matrix(len(initial),kin.nq,2,dt)
            def energy(values):return _objective_terms(kin,values,target_p,rr,confidence,
                BatchWeights(posture=.001),options,d1,d2,reference.reshape(-1))['total']
            original=initial.copy()
            initial,best,candidates=_select_warm_start(kin.base,initial,proposal,dt,energy)
            coarse_path=run.directory/'coarse_initialization.npz'
            np.savez_compressed(coarse_path,indices=indices,q=coarse.q,proposal=proposal,selected_initial=initial)
            from viki.runs import atomic_json
            coarse_info=run.directory/'coarse_initialization.json'
            atomic_json(coarse_info,{'purpose':'warm start only; final solve/check uses all original frames',
                'coarse_frames':len(indices),'iterations':coarse.iterations,'solver_status':coarse.termination_reason,
                'position_rmse_mm':float(np.sqrt(np.mean(coarse.position_error_m**2))*1000),
                'full_objective_before':energy(original),'full_objective_after':best,'candidates':candidates})
            coarse_outputs=[coarse_path,coarse_info]
        np.savez_compressed(run.directory/'initial.npz',initial_q=initial,joint_prior=reference,timestamps=timestamps,
            target_position=p,target_rotation=target_r)
        def checkpoint(values,iteration,objective):
            temporary=run.directory/'.solver-state.tmp'
            with temporary.open('wb') as stream:
                np.savez_compressed(stream,q=values,timestamps=timestamps,joint_names_json=json.dumps(active_names),
                    iteration=iteration,objective=objective)
            os.replace(temporary,run.directory/'solver_state.npz')
        checkpoint(initial,0,0.)
        result=solve_trajectory(kin,target_p,rr,confidence,dt,BatchWeights(posture=.001),
            options,initial_q=initial,reference_trajectory=reference,report=report,checkpoint_callback=checkpoint)
        for j,n in enumerate(finger_names): commands[n]=result.q[:,6+j]
        arm_q=result.q[:,:6]
        margins=trajectory_constraint_margins(kin.base,result.q,dt,workers=1)
        metrics={'position_rmse_mm':float(np.sqrt(np.mean(result.position_error_m[valid]**2))*1000),
                 'position_p95_mm':float(np.percentile(result.position_error_m[valid],95)*1000),
                 'constraint_margins':{k:float(v) if np.isfinite(v) else None for k,v in margins.items()},
                 'initial_feasibility_checks':initial_checks,'initial_blend_fraction':fraction,
                 'warm_start_adjustment_max_rad':float(np.max(np.abs(initial-reference))),
                 'velocity_projection_adjustment_max_rad':velocity_projection_adjustment,
                 'finger_joint_tracking_rmse_rad':0. if finger_ep else float(np.sqrt(np.mean((result.q[:,6:]-reference[:,6:])**2))),
                 'finger_policy':'preserved archived commands; full geometry checked during arm solve' if finger_ep else 'joint-angle prior plus joint/velocity/floor/self-collision constrained solve; THJ3/LFJ5 neutral',
                 'fingers_from_plan':finger_ep.plan_run_dir.name if finger_ep else None,
                 'finger_clipped_samples':clipped,'collision_sweep_workers':8,'self_collision_policy':'nonadjacent URDF pairs excluding nominal contacts; no physical finger-contact certificate','finger_commands':len([n for n in names if not n.startswith('rh_WRJ')]),'hand_commands':len(names),'frames':len(timestamps),
                 'grasp_success':'unverified','hardware_ready':False,'object_collision_checked':False,
                 'adapter':'vendor UR10 forearm mount; full articulated wrist; no rig-specific calibration',
                 'neutral_coordinates':['rh_THJ3','rh_LFJ5']}
        placements=[];points=[]
        for i,q in enumerate(result.q):
            kin.set_frame(i);placements.append(kin.joint_placements(q));points.append(robot_to_calibration(kin.joint_points(q),base,rpy))
        placements=np.einsum('ij,tnjk->tnik',base_transform(base,rpy),np.stack(placements))
        achieved_r=np.stack([pin.rpy.rpyToMatrix(np.zeros(3)) for _ in timestamps])
        for i,q in enumerate(result.q):
            kin.set_frame(i);_,rotation=kin.pose(q)
            achieved_r[i]=base_transform(base,rpy)[:3,:3]@rotation
        plan={**template,'gripper_model':'shadow_hand_right','gripper_description':str(urdf),
            'ee_frame':'rh_palm','gripper_tcp_frame':'rh_palm','gripper_drive_joint':'',
            'gripper_command_names_json':json.dumps(names),'gripper_command':np.stack([commands[n] for n in names],axis=1).astype(np.float32),
            'adapter_translation_m':mount_xyz,'adapter_radius_m':0.,'adapter_rpy_deg':mount_rpy,'adapter_kind':'vendor_fixed','q':arm_q.astype(np.float32),'q_approach':np.empty((0,6),np.float32),
            'joint_velocity':np.gradient(arm_q,dt,axis=0).astype(np.float32),
            'joint_acceleration':np.gradient(np.gradient(arm_q,dt,axis=0),dt,axis=0).astype(np.float32),
            'target_position_calibration':p.astype(np.float32),'target_rotation_calibration':target_r.astype(np.float32),
            'target_position_robot':target_p.astype(np.float32),'achieved_position_calibration':robot_to_calibration(result.achieved_position,base,rpy).astype(np.float32),
            'achieved_rotation_calibration':achieved_r.astype(np.float32),'position_error_m':result.position_error_m.astype(np.float32),
            'orientation_error_rad':result.orientation_error_rad.astype(np.float32),'link_positions_calibration':np.stack(points).astype(np.float32),
            'robot_joint_placements_calibration':placements.astype(np.float32),'robot_visuals_json':json.dumps(kin.visual_geometries()),
            'link_edges':kin.link_edges,'link_groups_json':json.dumps(kin.link_groups),'point_groups_json':json.dumps(kin.point_groups),
            'gripper_joint_position':np.full(len(timestamps),np.nan,np.float32),'gripper_opening_m':np.full(len(timestamps),np.nan,np.float32),
            'metrics_json':json.dumps(metrics),'config_json':json.dumps(run.value['config']),
            'solver_status':result.termination_reason or ('converged' if result.converged else 'max_iterations')}
        assert set(plan)==set(PLAN_KEYS)
        tolerances={'floor':FLOOR_TOLERANCE_M,'collision':COLLISION_TOLERANCE_M}
        if any(v < -tolerances.get(k,NUMERIC_TOLERANCE) for k,v in margins.items()):
            raise RuntimeError('Shadow trajectory fails feasibility checks: '+json.dumps(metrics))
        selected=replace(ep,plan_run_dir=run.directory)
        write_hdf5_archive(selected.plan_h5,plan,schema='viki_plan_hdf5_v9')
        run.complete([selected.plan_h5,run.directory/"initial.npz",run.directory/"solver_state.npz",*coarse_outputs],metrics=metrics)
    register_plan(ep,plan_id,run.run_id)
    return str(selected.plan_h5)
