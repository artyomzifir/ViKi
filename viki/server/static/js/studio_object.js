// Observed RGB-D surface, animated by exact recorded object timestamps.
import * as THREE from 'three';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';

export function createStudioObject(scene) {
  let mesh = null, motion = null, lookup = null, token = 0, disposed = false;
  function clear() {
    token++; motion = null; lookup = null;
    if (mesh) { scene.remove(mesh); mesh.geometry.dispose(); mesh.material.dispose(); mesh = null; }
  }
  function setTimestamp(stamp) {
    if (!mesh || !motion) return false;
    const i = lookup.get(stamp);
    mesh.visible = i !== undefined && motion.valid[i];
    if (!mesh.visible) return false;
    mesh.matrix.fromArray(motion.T_world_object[i].flat()).transpose();
    mesh.matrixWorldNeedsUpdate = true;
    return true;
  }
  async function load(url, data) {
    clear();
    if (!url) return;
    const current = token;
    const geometry = await new PLYLoader().loadAsync(url);
    if (disposed || current !== token) { geometry.dispose(); return; }
    motion = data; lookup = new Map(data.timestamps_us.map((t,i) => [t,i]));
    // Colours are observed appearance, with no recovered BRDF/relighting claim.
    mesh = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({vertexColors:true,side:THREE.DoubleSide}));
    mesh.matrixAutoUpdate = false;
    scene.add(mesh);
    setTimestamp(data.timestamps_us[0]);
  }
  return {load,clear,setTimestamp,dispose() {disposed = true;clear();}};
}
