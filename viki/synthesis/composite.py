"""Fixed-camera composition of real textured object meshes and robot CAD."""
import json
from contextlib import suppress
from pathlib import Path
import subprocess
import cv2
import numpy as np
from viki.perception import RecordedSceneReader
from viki.render import composite_mesh_layers
from viki.runs import recording,atomic_json,freshness,manifest_path,raw_inputs,file_hash


def _open_encoder(path,width,height,fps):
    import imageio_ffmpeg
    error=path.with_suffix('.log').open('wb')
    process=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error',
        '-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}','-r',str(fps),'-i','pipe:0',
        '-an','-c:v','libx264','-threads','2','-preset','fast','-crf','20','-pix_fmt','yuv420p',
        '-movflags','+faststart',str(path)],stdin=subprocess.PIPE,stderr=error,stdout=subprocess.DEVNULL)
    return process,error


def _cache(ep,run_id,metadata_name,layers):
    if freshness(ep,'synthesis',run_id)['state']!='current':
        raise ValueError(f'{metadata_name} render is stale or incomplete')
    directory=manifest_path(ep,'synthesis',run_id).parent
    meta=json.loads((directory/metadata_name).read_text())
    if (meta['frames']!=list(range(layers['frames'])) or
        meta['timestamps_us']!=layers['timestamps_us'] or
        meta['camera']!=layers['camera_calibration'] or
        meta['coordinate_frame']!=layers['coordinate_frame']):
        raise ValueError('mesh layers must share every frame, timestamp, camera and world')
    return directory,meta


def _read_layer(path):
    with np.load(path,allow_pickle=False) as a:
        return {k:a[k] for k in a.files}


def compose_camera_video(ep,layers_dir,robot_run_id,backgrounds,*,object_run_id,report=None):
    layers_dir=Path(layers_dir)
    source=layers_dir/'layers.json'
    layers=json.loads(source.read_text())
    robot_dir,robot=_cache(ep,robot_run_id,'robot.json',layers)
    object_dir,objects=_cache(ep,object_run_id,'objects.json',layers)
    if objects['object_representation']!='textured triangle meshes with supplied SE(3)':
        raise ValueError('composition requires complete object meshes, not image cutouts')
    images={}
    inputs=[source,robot_dir/'robot.json',robot_dir/'robot',robot_dir/'commands.npz',
        object_dir/'objects.json',object_dir/'objects',*raw_inputs(ep)]
    for name,run_id in backgrounds.items():
        if freshness(ep,'scene_background',run_id)['state']!='current':
            raise ValueError(f'background {name} is stale or incomplete')
        directory=manifest_path(ep,'scene_background',run_id).parent
        meta=json.loads((directory/'background.json').read_text())
        if meta['camera']!=robot['camera'] or file_hash(Path(meta['source_layers']))!=file_hash(source):
            raise ValueError('background calibration or source layers differ')
        images[name]=cv2.cvtColor(cv2.imread(str(directory/'background.png')),cv2.COLOR_BGR2RGB)
        inputs += [directory/'background.png',directory/'background.json']
    if not images:
        raise ValueError('composition needs at least one selected background')
    # One view is valid with a single selected background; a 2x2 LaMa/MI-GAN/
    # FLUX comparison is a benchmark report, not a prerequisite here.
    order=[name for name in ('lama','migan','flux_klein') if name in images]
    order+=[name for name in images if name not in order]
    images={name:images[name] for name in order}
    width,height=robot['camera']['width'],robot['camera']['height']
    fps=robot['fps']
    emit=report or (lambda **_:None)
    with recording(ep,'synthesis',config={'kind':'fixed_camera_mesh_comparison',
        'robot_run_id':robot_run_id,'object_run_id':object_run_id,'background_runs':backgrounds,
        'depth_order_tolerance_m':.002},inputs=inputs) as run:
        for run_id in [robot_run_id,object_run_id]:run.add_dependency('synthesis',run_id)
        for run_id in backgrounds.values():run.add_dependency('scene_background',run_id)
        videos=run.directory/'videos'
        videos.mkdir()
        encoders={name:_open_encoder(videos/f'{name}.mp4',width,height,fps) for name in images}
        encoders['mesh_objects']=_open_encoder(videos/'mesh_objects.mp4',width,height,fps)
        comparison_rows=(len(images)+2)//2
        encoders['comparison']=_open_encoder(videos/'comparison.mp4',width*2,
                                             height*comparison_rows,fps)
        encoders['object_check']=_open_encoder(videos/'object_check.mp4',width*2,height*2,fps)
        first=next(iter(images))
        # diagnostics compare panels[1] against panel[0]; with a single background
        # fall back to the same selected panel instead of indexing past the list.
        second=next((name for name in images if name!=first),first)
        # panels[0] is the original RGB, so a background's panel index is 1 + its order.
        second_panel=1+list(images).index(second)
        successful=False
        try:
            with RecordedSceneReader(ep,(layers['camera'],)) as reader:
                for i,stamp in enumerate(layers['timestamps_us']):
                    frame=reader.read(layers['camera'],i,max_width=width)
                    if frame.timestamp_us!=stamp:raise ValueError('source image timestamp differs')
                    cached=_read_layer(robot_dir/f'robot/{i:06d}.npz')
                    props=_read_layer(object_dir/f'objects/{i:06d}.npz')
                    panels=[frame.rgb.copy()]
                    cv2.putText(panels[0],f'Original RGB | frame {i}',(10,23),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,0,0),1)
                    for name,background in images.items():
                        image=composite_mesh_layers(background,cached,props)
                        cv2.putText(image,f'{name} | textured meshes + UR10/Shadow',(10,23),cv2.FONT_HERSHEY_SIMPLEX,.45,(245,245,245),1)
                        rms=robot['tracking_metrics']['position_rmse_mm']
                        cv2.putText(image,f'Palm tracking RMS {rms:.0f} mm | supplied object poses',
                            (10,height-12),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,210,80),1)
                        encoders[name][0].stdin.write(np.ascontiguousarray(image).tobytes())
                        panels.append(image)
                    blank=np.zeros((height,width,3),np.uint8)
                    padded=list(panels)+[blank]*(comparison_rows*2-len(panels))
                    grid=np.concatenate([np.concatenate(padded[r*2:r*2+2],1)
                                         for r in range(comparison_rows)],0)
                    encoders['comparison'][0].stdin.write(np.ascontiguousarray(grid).tobytes())
                    empty_layer={k:np.zeros_like(v) for k,v in props.items()}
                    empty_layer['depth_m'][:]=np.inf
                    object_image=composite_mesh_layers(images[first],empty_layer,props)
                    cv2.putText(object_image,'Textured 3D meshes | supplied HO-Cap poses',(10,23),cv2.FONT_HERSHEY_SIMPLEX,.45,(245,245,245),1)
                    encoders['mesh_objects'][0].stdin.write(np.ascontiguousarray(object_image).tobytes())
                    empty=images[first].copy()
                    cv2.putText(empty,'Person + four tabletop props removed',(10,23),cv2.FONT_HERSHEY_SIMPLEX,.5,(245,245,245),1)
                    object_grid=np.concatenate((np.concatenate((panels[0],empty),1),np.concatenate((object_image,panels[min(second_panel,len(panels)-1)]),1)),0)
                    encoders['object_check'][0].stdin.write(np.ascontiguousarray(object_grid).tobytes())
                    if i in (0,layers['frames']//2,layers['frames']-1):
                        for name,value in [('comparison',grid),('objects',object_grid)]:
                            cv2.imwrite(str(run.directory/f'{name}-{i:06d}.jpg'),cv2.cvtColor(value,cv2.COLOR_RGB2BGR))
                    if i%30==0:emit(stage='compose_mesh_camera',frame=i,total=layers['frames'],run_id=run.run_id)
            successful=True
        finally:
            codes=[]
            for process,error in encoders.values():
                if process.stdin:
                    with suppress(BrokenPipeError):process.stdin.close()
                if not successful and process.poll() is None:process.terminate()
                try:codes.append(process.wait(timeout=60))
                except subprocess.TimeoutExpired:
                    process.kill();codes.append(process.wait())
                error.close()
            if successful and any(codes):raise RuntimeError(f'encoder failed: {codes}')
        for name in encoders:
            cap=cv2.VideoCapture(str(videos/f'{name}.mp4'))
            count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));cap.release()
            if count!=layers['frames']:raise RuntimeError(f'incomplete video {name}: {count}')
        metadata={'frames':layers['frames'],'fps':fps,'timestamps_us':layers['timestamps_us'],
            'camera':robot['camera'],'coordinate_frame':layers['coordinate_frame'],
            'robot_run_id':robot_run_id,'plan_run_id':robot['plan_run_id'],
            'tracking_metrics':robot['tracking_metrics'],'background_runs':backgrounds,
            'object_run_id':object_run_id,'object_representation':objects['object_representation'],
            'object_pose_provenance':objects['assets']['pose_provenance'],
            'grasp_success':'unverified','synthesis_ready':False}
        atomic_json(run.directory/'composition.json',metadata)
        run.complete([videos,run.directory/'composition.json',*run.directory.glob('*.jpg')],
            metrics={'frames':layers['frames'],'variants':list(images),'synthesis_ready':False})
        return {'run_id':run.run_id,'path':str(run.directory)}
