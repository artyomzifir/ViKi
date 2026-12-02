// URDF visuals driven by archived world joint placements. No browser IK.
import * as THREE from 'three';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';
import { ColladaLoader } from 'three/addons/loaders/ColladaLoader.js';

const matrix = rows => new THREE.Matrix4().fromArray(rows.flat()).transpose();

function disposeNode(node) {
  const materials = new Set(), geometries = new Set(), textures = new Set();
  node.traverse(o => {
    if (o.geometry) geometries.add(o.geometry);
    for (const m of (Array.isArray(o.material) ? o.material : [o.material])) {
      if (!m) continue;
      materials.add(m);
      for (const value of Object.values(m)) if (value?.isTexture) textures.add(value);
    }
  });
  textures.forEach(t => t.dispose());
  materials.forEach(m => m.dispose());
  geometries.forEach(g => g.dispose());
}

async function visualNode(visual) {
  if (visual.mesh_path) {
    const url = '/api/pipeline/retarget/mesh/' + visual.mesh_path.split('/').map(encodeURIComponent).join('/');
    const extension = visual.mesh_path.split('.').pop().toLowerCase();
    if (extension === 'stl') return new THREE.Mesh(await new STLLoader().loadAsync(url));
    if (extension === 'obj') return new OBJLoader().loadAsync(url);
    if (extension === 'dae') return (await new ColladaLoader().loadAsync(url)).scene;
    throw new Error(`Unsupported robot mesh: ${visual.mesh_path}`);
  }
  const p = visual.primitive;
  let geometry;
  if (p?.type === 'box') geometry = new THREE.BoxGeometry(...p.size);
  else if (p?.type === 'sphere') geometry = new THREE.SphereGeometry(p.radius, 24, 16);
  else if (p?.type === 'cylinder') {
    geometry = new THREE.CylinderGeometry(p.radius, p.radius, p.length, 24);
    geometry.rotateX(Math.PI/2);
  } else throw new Error(`Unsupported robot primitive: ${visual.name}`);
  return new THREE.Mesh(geometry);
}

export function createStudioRobot(scene) {
  const group = new THREE.Group();
  scene.add(group);
  let motion = null, token = 0, disposed = false;

  function clear() {
    token++;
    motion = null;
    for (const node of [...group.children]) { group.remove(node); disposeNode(node); }
  }

  function setFrame(index) {
    if (!motion) return;
    const poses = motion.robot_joint_placements[Math.max(0, Math.min(index|0, motion.q.length-1))];
    for (const node of group.children) {
      node.matrix.copy(matrix(poses[node.userData.parentJoint])).multiply(node.userData.local);
      node.matrixWorldNeedsUpdate = true;
    }
  }

  async function load(data) {
    clear();
    if (!data) return;
    const current = token;
    const results = await Promise.allSettled(data.robot_visuals.map(async visual => {
      const node = await visualNode(visual);
      const local = matrix(visual.placement);
      local.multiply(new THREE.Matrix4().makeScale(...(visual.scale || [1,1,1])));
      const dae = /\.dae$/i.test(visual.mesh_path || '');
      if (dae) {
        // Collada's Y-up conversion is undone in our URDF-native Z-up world.
        const unit = node.scale.x;
        node.rotation.set(0,0,0);
        node.scale.setScalar(1);
        local.multiply(new THREE.Matrix4().makeScale(unit,unit,unit));
      } else {
        const c = visual.color?.[3] ? visual.color : [.73,.77,.82,1];
        const material = new THREE.MeshStandardMaterial({color:new THREE.Color(...c.slice(0,3)),
          roughness:.6,metalness:.05,opacity:c[3],transparent:c[3]<1});
        const replaced = new Set();
        node.traverse(o => {
          if (!o.isMesh) return;
          for (const m of (Array.isArray(o.material) ? o.material : [o.material])) if (m) replaced.add(m);
          o.material = material;
        });
        replaced.forEach(m => m.dispose());
      }
      node.matrixAutoUpdate = false;
      node.userData = {parentJoint:visual.parent_joint,local};
      return node;
    }));
    const nodes = results.filter(r => r.status === 'fulfilled').map(r => r.value);
    const failure = results.find(r => r.status === 'rejected');
    if (disposed || current !== token || failure) {
      nodes.forEach(disposeNode);
      if (failure && !disposed && current === token) throw failure.reason;
      return;
    }
    motion = data;
    group.add(...nodes);
    setFrame(0);
  }

  return { load, setFrame, clear, dispose() { disposed = true; clear(); scene.remove(group); } };
}
