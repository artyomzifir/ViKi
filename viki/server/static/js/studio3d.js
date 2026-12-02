// Metric reconstruction viewport: initialized Gaussians and editable cameras.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';
import { createStudioRobot } from './studio_robot.js';
import { createStudioObject } from './studio_object.js';

export function createStudioViewport(container) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#111820');
  const camera = new THREE.PerspectiveCamera(55, 1, .01, 1000);
  camera.up.set(0, 0, 1);
  camera.position.set(1, -1, 1);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  container.append(renderer.domElement);
  renderer.domElement.style.margin = 'auto';
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  const axes = new THREE.AxesHelper(.25);
  scene.add(axes);
  const helpers = new THREE.Group();
  scene.add(helpers);
  const robot = createStudioRobot(scene);
  const object = createStudioObject(scene);
  // Neutral preview illumination. Scene relighting/contact shadows are not
  // inferred by this light rig and remain a separate preparation step.
  scene.add(new THREE.HemisphereLight(0xffffff, 0x303040, 2));
  const keyLight = new THREE.DirectionalLight(0xffffff, 2);
  keyLight.position.set(2,-2,3);
  scene.add(keyLight);
  let asset = null, spark = null, disposed = false, loadToken = 0, calibratedView = null;

  function resize() {
    if (disposed) return;
    let w = Math.max(container.clientWidth, 1), h = Math.max(container.clientHeight, 1);
    if (calibratedView) {
      const aspect = calibratedView.width/calibratedView.height;
      if (w/h > aspect) w = h*aspect; else h = w/aspect;
    }
    renderer.setSize(w, h);
    camera.aspect = w/h;
    if (!calibratedView) camera.updateProjectionMatrix();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(container);
  renderer.setAnimationLoop(() => {
    if (controls.enabled) controls.update();
    renderer.render(scene, camera);
  });

  function clearAsset() {
    if (!asset) return;
    scene.remove(asset);
    asset.geometry?.dispose();
    asset.material?.dispose();
    if (!asset.isPoints) asset.dispose?.();
    asset = null;
  }

  function focus(bounds) {
    orbitView();
    const low = new THREE.Vector3(...bounds.min), high = new THREE.Vector3(...bounds.max);
    const centre = low.clone().add(high).multiplyScalar(.5);
    const radius = Math.max(high.distanceTo(low)*.5, .1);
    controls.target.copy(centre);
    camera.position.copy(centre).add(new THREE.Vector3(radius, -radius, radius*.7));
    controls.update();
  }

  function intrinsicProjection(c, near, far) {
    const K = c.K, w = c.width, h = c.height;
    // OpenCV pixel centres and x-right/y-down/z-forward to OpenGL clip space.
    return new THREE.Matrix4().set(
      2*K[0][0]/w, -2*K[0][1]/w, 1-2*(K[0][2]+.5)/w, 0,
      0, 2*K[1][1]/h, 2*(K[1][2]+.5)/h-1, 0,
      0, 0, -(far+near)/(far-near), -2*far*near/(far-near),
      0, 0, -1, 0);
  }

  function viewCamera(c) {
    calibratedView = structuredClone(c);
    controls.enabled = false;
    const pose = new THREE.Matrix4().fromArray(c.T_world_camera.flat()).transpose()
      .multiply(new THREE.Matrix4().makeScale(1,-1,-1));
    pose.decompose(camera.position,camera.quaternion,camera.scale);
    camera.updateMatrixWorld(true);
    camera.projectionMatrix.copy(intrinsicProjection(c,camera.near,camera.far));
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    helpers.visible = false; axes.visible = false;
    resize();
  }

  function orbitView() {
    if (calibratedView) {
      const direction = new THREE.Vector3(); camera.getWorldDirection(direction);
      controls.target.copy(camera.position).addScaledVector(direction,1);
    }
    calibratedView = null;
    controls.enabled = true;
    helpers.visible = true; axes.visible = true;
    resize();
    controls.update();
  }

  async function load(url, bounds, { gaussian = false } = {}) {
    const token = ++loadToken;
    clearAsset();
    let next;
    if (gaussian) {
      const { SparkRenderer, SplatMesh } = await import('@sparkjsdev/spark');
      if (disposed || token !== loadToken) return;
      if (!spark) { spark = new SparkRenderer({ renderer }); scene.add(spark); }
      next = new SplatMesh({ url });
      await next.initialized;
    } else {
      const geometry = await new PLYLoader().loadAsync(url);
      next = new THREE.Points(geometry, new THREE.PointsMaterial({ size: .006, vertexColors: true }));
    }
    if (disposed || token !== loadToken) {
      next.geometry?.dispose(); next.material?.dispose(); next.dispose?.();
      return;
    }
    asset = next;
    scene.add(asset);
    if (!calibratedView) focus(bounds);
  }

  function showCameras(cameras) {
    for (const helper of [...helpers.children]) {
      helpers.remove(helper);
      helper.dispose();
    }
    for (const c of cameras) {
      const cam = new THREE.PerspectiveCamera(2*Math.atan(c.height/(2*c.K[1][1]))*180/Math.PI, c.width/c.height, .03, .2);
      cam.projectionMatrix.copy(intrinsicProjection(c,.03,.2));
      cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
      cam.matrixAutoUpdate = false;
      cam.matrix.fromArray(c.T_world_camera.flat()).transpose();
      cam.matrix.multiply(new THREE.Matrix4().makeScale(1, -1, -1));
      cam.updateMatrixWorld(true);
      const helper = new THREE.CameraHelper(cam);
      helpers.add(helper);
    }
  }

  function captureCamera(id) {
    if (calibratedView) return { ...structuredClone(calibratedView), id };
    camera.updateMatrixWorld(true);
    const width = 960, height = Math.max(16, Math.round(width/camera.aspect));
    const f = height/(2*Math.tan(camera.fov*Math.PI/360));
    const pose = camera.matrixWorld.clone().multiply(new THREE.Matrix4().makeScale(1, -1, -1)).transpose();
    const flat = pose.toArray();
    return { id, width, height, K: [[f, 0, (width-1)/2], [0, f, (height-1)/2], [0, 0, 1]],
      T_world_camera: Array.from({ length: 4 }, (_, i) => flat.slice(i*4, i*4+4)) };
  }

  function dispose() {
    disposed = true;
    loadToken++;
    observer.disconnect();
    renderer.setAnimationLoop(null);
    controls.dispose();
    robot.dispose();
    object.dispose();
    clearAsset();
    showCameras([]);
    axes.geometry.dispose();
    axes.material.dispose();
    spark?.dispose?.();
    renderer.dispose();
    renderer.forceContextLoss();
    renderer.domElement.remove();
  }
  return { load, showCameras, captureCamera, viewCamera, orbitView, dispose,
    loadRobot: data => robot.load(data), setRobotFrame: index => robot.setFrame(index),
    loadObject: (url,data) => object.load(url,data), setObjectTimestamp: stamp => object.setTimestamp(stamp),
    setExposure(ev) { renderer.toneMappingExposure = 2**ev; } };
}
