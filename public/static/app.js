import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js';
import { detectFace, loadModel } from './detector.js';

const faceOrder=['U','R','F','D','L','B'];
const faceNames={U:'white',R:'red',F:'green',D:'yellow',L:'orange',B:'blue'};
const colorHex={white:'#f5f4ed',red:'#f2463e',green:'#78bd75',yellow:'#f3d466',orange:'#ffb057',blue:'#70b7e3'};
const colorCycle=[null,'white','yellow','green','blue','orange','red'];
const $=id=>document.getElementById(id);
let faces=Object.fromEntries(faceOrder.map(f=>[f,Array(9).fill(null)]));
let stream=null,moves=[],position=0,playing=false,playTimer=null,renderer,scene,camera,cubies=[],root;
const directions={U:[0,1,0],R:[1,0,0],F:[0,0,1],D:[0,-1,0],L:[-1,0,0],B:[0,0,-1]};

// Solver runs in a worker so building its lookup tables doesn't freeze the page.
const solver=new Worker('/static/solver-worker.js?v=2');
const solveRequests=new Map();let solveId=0;
solver.onmessage=({data})=>{if(data.cmd!=='solve')return;const req=solveRequests.get(data.id);solveRequests.delete(data.id);if(!req)return;data.error?req.reject(Error(data.error)):req.resolve(data)};
solver.onerror=e=>{for(const r of solveRequests.values())r.reject(Error('The solver crashed. Reload the page and try again.'));solveRequests.clear();console.error(e)};
solver.postMessage({cmd:'init'});
function solveState(state){return new Promise((resolve,reject)=>{const id=++solveId;solveRequests.set(id,{resolve,reject});solver.postMessage({cmd:'solve',id,state})})}

function buildInputs(){const holder=$('faceInputs');holder.innerHTML='';faceOrder.forEach(face=>{const row=document.createElement('div');row.className='face-row';const label=document.createElement('span');label.className='face-letter';label.textContent=face;row.append(label);for(let i=0;i<9;i++){const el=document.createElement('button');el.className='sticker'+(i===4?' center':'');el.title=face+' sticker '+(i+1);el.addEventListener('click',()=>{faces[face][i]=colorCycle[(colorCycle.indexOf(faces[face][i])+1)%colorCycle.length];resetSolution();renderInputs()});row.append(el)}const clear=document.createElement('button');clear.className='face-clear';clear.textContent='×';clear.title=`Clear ${face} face`;clear.setAttribute('aria-label',`Clear ${face} face`);clear.addEventListener('click',()=>clearFace(face));row.append(clear);holder.append(row)});renderInputs()}
function clearFace(face){faces[face]=Array(9).fill(null);resetSolution();renderInputs();$('scanError').textContent='';$('orientationText').textContent=`Cleared ${face}. Your next scan fills the ${face} face.`}
function renderInputs(){[...$('faceInputs').querySelectorAll('.face-row')].forEach((row,fi)=>{const face=faceOrder[fi];[...row.querySelectorAll('.sticker')].forEach((el,i)=>{const color=faces[face][i]||faceNames[face];el.style.background=colorHex[color];el.style.opacity=faces[face][i]?1:.43});row.querySelector('.face-clear').disabled=!faces[face].some(Boolean)});$('stepCount').innerHTML=`${faceOrder.filter(f=>faces[f].every(Boolean)).length} <span>/ 6</span>`;$('faceProgress').innerHTML=faceOrder.map((f,i)=>{const done=faces[f].every(Boolean);const center=faces[f][4]||faceNames[f];return `<div class="progress-cell ${done?'done':''} ${!done&&faceOrder.find(x=>!faces[x].every(Boolean))===f?'active':''}" style="${done?`background:${colorHex[center]};color:${center==='white'?'#4c4d47':'white'}`:''}">${f}</div>`}).join('');paintCubeFromFaceColors()}
const colorToFace={white:'U',red:'R',green:'F',yellow:'D',orange:'L',blue:'B'};
function getState(){for(const face of faceOrder){const center=faces[face][4];if(center&&center!==faceNames[face])throw Error(`The center of ${face} is ${center}, but this solver expects the standard scheme: white U, red R, green F, yellow D, orange L, blue B. Hold the cube that way and rescan ${face}.`)}return faceOrder.map(face=>faces[face].map(color=>colorToFace[color||faceNames[face]]).join('')).join('')}
function setFace(face,value){faces[face]=Array.isArray(value)?value:value.split('');resetSolution();renderInputs()}
function resetSolution(){if(!moves.length)return;pause();moves=[];position=0;updatePlayer()}

async function startCamera(){try{stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment'},audio:false});$('video').srcObject=stream;$('cameraWrap').classList.add('active');$('cameraPlaceholder').style.display='none';$('cameraButton').textContent='Stop camera';$('captureButton').disabled=false;$('cameraHint').textContent='CENTER ONE FACE IN THE FRAME';$('orientationText').textContent='Keep the cube steady and square to the camera.'}catch(e){$('scanError').textContent='Camera access was blocked. Allow camera access, or tap stickers below to enter colors.'}}
function stopCamera(){if(stream){stream.getTracks().forEach(t=>t.stop());stream=null}$('video').srcObject=null;$('cameraWrap').classList.remove('active');$('cameraPlaceholder').style.display='flex';$('cameraButton').textContent='Start camera';$('captureButton').disabled=true}
async function detectImage(blob){const face=faceOrder.find(f=>!faces[f].every(Boolean));if(!face)throw Error('All faces are captured. Clear all faces before scanning again.');$('scanError').textContent=`Detecting ${face} face…`;let colors;try{colors=await detectFace(blob)}catch(e){if(/fetch|load|network|session/i.test(e.message))throw Error('The scanner model could not be loaded. Check your connection and try again.');throw e}setFace(face,colors);$('scanError').textContent='';const next=faceOrder.find(f=>!faces[f].every(Boolean));$('orientationText').textContent=next?`Captured ${face}. Keep its reference edge on top; next face is ${next}.`:'All six faces captured. Check the stickers, then find your solution.'}
async function capture(){const video=$('video');if(!video.videoWidth){$('scanError').textContent='Wait for the camera preview to load, then capture again.';return}const canvas=$('captureCanvas');canvas.width=video.videoWidth;canvas.height=video.videoHeight;canvas.getContext('2d').drawImage(video,0,0);$('captureButton').disabled=true;try{const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/jpeg',.9));await detectImage(blob)}catch(e){$('scanError').textContent=e.message}finally{$('captureButton').disabled=false}}
async function uploadPhotos(files){if(!files?.length)return;for(const file of files){try{await detectImage(file)}catch(e){$('scanError').textContent=e.message;break}}$('photoInput').value=''}

function initCube(){const canvasHost=$('cubeCanvas');renderer=new THREE.WebGLRenderer({antialias:true,alpha:true});renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setSize(canvasHost.clientWidth,canvasHost.clientHeight);renderer.setClearColor(0,0);renderer.outputColorSpace=THREE.SRGBColorSpace;canvasHost.append(renderer.domElement);scene=new THREE.Scene();camera=new THREE.PerspectiveCamera(34,canvasHost.clientWidth/canvasHost.clientHeight,.1,100);camera.position.set(3.6,2.8,8.2);camera.lookAt(0,0,0);scene.add(new THREE.HemisphereLight(0xffffff,0x777766,2));const light=new THREE.DirectionalLight(0xffffff,2.2);light.position.set(4,7,5);scene.add(light);root=new THREE.Group();scene.add(root);const geom=new THREE.BoxGeometry(.97,.97,.97);const dark=new THREE.MeshStandardMaterial({color:0x0a0a0a,roughness:.6});for(let x=-1;x<=1;x++)for(let y=-1;y<=1;y++)for(let z=-1;z<=1;z++){const cube=new THREE.Mesh(geom,dark);cube.position.set(x,y,z);cube.userData.home=new THREE.Vector3(x,y,z);root.add(cube);cubies.push(cube);for(const [face,n] of Object.entries(directions)){if(cube.position.dot(new THREE.Vector3(...n))<.5)continue;const mat=new THREE.MeshStandardMaterial({color:0x252820,roughness:.55});const sticker=new THREE.Mesh(new THREE.PlaneGeometry(.76,.76),mat);sticker.position.set(...n.map(v=>v*.491));sticker.quaternion.setFromUnitVectors(new THREE.Vector3(0,0,1),new THREE.Vector3(...n));cube.add(sticker);sticker.userData={face,index:faceIndex(face,x,y,z),mat}}}animate();new ResizeObserver(()=>{const w=canvasHost.clientWidth,h=canvasHost.clientHeight;renderer.setSize(w,h);camera.aspect=w/h;camera.updateProjectionMatrix()}).observe(canvasHost)}
function faceIndex(face,x,y,z){let row,col;switch(face){case'U':row=z+1;col=x+1;break;case'R':row=1-y;col=1-z;break;case'F':row=1-y;col=x+1;break;case'D':row=1-z;col=x+1;break;case'L':row=1-y;col=z+1;break;case'B':row=1-y;col=1-x;break}return row*3+col}
function resetCubies(){for(const cube of cubies){cube.position.copy(cube.userData.home);cube.quaternion.identity()}}
function paintCubeFromFaceColors(){if(!cubies.length)return;resetCubies();for(const cube of cubies)cube.children.forEach(sticker=>{if(sticker.userData.face){let index=sticker.userData.index;const color=faces[sticker.userData.face][index]||faceNames[sticker.userData.face];sticker.material.color.set(colorHex[color]||'#252820')}})}
function turnStickerLayer(sticker, axis) {
  const layer = Math.round(sticker.parent.position.dot(axis));
  const next = Object.fromEntries(faceOrder.map(face => [face, Array(9)]));
  for (const cube of cubies) {
    const selected = Math.round(cube.position.dot(axis)) === layer;
    // Keep the solver's centers fixed when a middle slice turns.
    const angle = ((selected ? 1 : 0) - (layer === 0 ? 1 : 0)) * Math.PI / 2;
    const position = cube.position.clone().applyAxisAngle(axis, angle).round();
    for (const tile of cube.children) {
      const {face, index} = tile.userData;
      const normal = new THREE.Vector3(...directions[face]).applyQuaternion(cube.quaternion)
        .applyAxisAngle(axis, angle).round();
      const dest = faceOrder.find(f => normal.dot(new THREE.Vector3(...directions[f])) === 1);
      next[dest][faceIndex(dest, position.x, position.y, position.z)] = faces[face][index] || faceNames[face];
    }
  }
  if (layer === 0) root.rotateOnAxis(axis, Math.PI / 2);
  faces = next;
  resetSolution();
  renderInputs();
  $('emptyOverlay').style.display = 'none';
  $('scanError').textContent = '';
}

function enableCubeDrag() {
  const surface = $('cubeCanvas');
  const ray = new THREE.Raycaster();
  let drag;
  surface.style.touchAction = 'none';
  surface.addEventListener('pointerdown', e => {
    if (drag || e.button !== 0) return;
    const rect = surface.getBoundingClientRect();
    ray.setFromCamera(new THREE.Vector2(2*(e.clientX-rect.left)/rect.width-1,
      1-2*(e.clientY-rect.top)/rect.height), camera);
    const hit = ray.intersectObjects(cubies, true)[0];
    drag = {id:e.pointerId, x:e.clientX, y:e.clientY, hit:hit?.object.userData.face && hit};
    surface.setPointerCapture(e.pointerId);
  });
  surface.addEventListener('pointermove', e => {
    if (!drag || drag.id !== e.pointerId || drag.done) return;
    const dx = e.clientX-drag.x, dy = e.clientY-drag.y;
    if (drag.hit) {
      if (Math.hypot(dx,dy) < 10) return;
      drag.done = true;
      if (turnInProgress || $('solveButton').disabled || $('cubeStage').classList.contains('celebrating')) return;
      pause();
      const {object,point} = drag.hit;
      const normal = new THREE.Vector3(...directions[object.userData.face]).applyQuaternion(object.parent.quaternion).round();
      const origin = point.clone().project(camera);
      let best = -1, axis;
      for (const name of ['R','U','F']) {
        const tangent = new THREE.Vector3(...directions[name]);
        if (normal.dot(tangent)) continue;
        const end = point.clone().add(tangent.clone().applyQuaternion(root.quaternion)).project(camera).sub(origin);
        const screen = new THREE.Vector2(end.x*surface.clientWidth,-end.y*surface.clientHeight).normalize();
        const score = screen.x*dx + screen.y*dy;
        if (Math.abs(score) > best) {
          best = Math.abs(score);
          axis = normal.clone().cross(tangent).multiplyScalar(Math.sign(score));
        }
      }
      turnStickerLayer(object,axis);
    } else {
      const spherical = new THREE.Spherical().setFromVector3(camera.position);
      spherical.theta -= dx*.009;
      spherical.phi = THREE.MathUtils.clamp(spherical.phi+dy*.009,.15,Math.PI-.15);
      camera.position.setFromSpherical(spherical);
      camera.lookAt(0,0,0);
      drag.x=e.clientX;
      drag.y=e.clientY;
    }
  });
  surface.addEventListener('lostpointercapture', e => { if (drag?.id === e.pointerId) drag = null; });
}
function animate(){requestAnimationFrame(animate);renderer.render(scene,camera)}
let turnInProgress=false;
function applyMove(move){turnInProgress=true;const face=move[0],axis=new THREE.Vector3(...directions[face]),slice=cubies.filter(c=>c.position.dot(axis)>.5);const angle=(move.endsWith("'")?1:-1)*(move.endsWith('2')?Math.PI:Math.PI/2);return new Promise(resolve=>{let elapsed=0;const duration=360,start=performance.now();const tick=now=>{elapsed=Math.min((now-start)/duration,1);const current=angle*elapsed;const delta=current-(tick.prev||0);tick.prev=current;slice.forEach(c=>{c.position.applyAxisAngle(axis,delta);c.quaternion.premultiply(new THREE.Quaternion().setFromAxisAngle(axis,delta))});if(elapsed<1)requestAnimationFrame(tick);else{slice.forEach(c=>{c.position.set(Math.round(c.position.x),Math.round(c.position.y),Math.round(c.position.z));const m=new THREE.Matrix4().makeRotationFromQuaternion(c.quaternion);m.elements=m.elements.map(Math.round);c.quaternion.setFromRotationMatrix(m)});turnInProgress=false;resolve()}};requestAnimationFrame(tick)})}
function updatePlayer(){const solved=!!moves.length;$('moveTotal').innerHTML=solved?`${moves.length} <span>MOVES</span>`:'— <span>MOVES</span>';$('moveCounter').textContent=solved?`MOVE ${position} OF ${moves.length}`:'READY WHEN YOU ARE';$('currentMove').textContent=position?moves[position-1]:'—';$('prevButton').disabled=!solved||position===0;$('nextButton').disabled=!solved||position===moves.length;$('moveSlider').disabled=!solved;$('moveSlider').max=moves.length;$('moveSlider').value=position;$('playButton').disabled=!solved;$('playIcon').textContent=playing?'Ⅱ':'▶';$('playText').textContent=playing?'Pause solution':'Play solution';$('movesList').innerHTML=solved?moves.map((m,i)=>`<button class="move-chip ${i===position-1?'current':''}" data-i="${i+1}">${m}</button>`).join(''):'<span class="muted">Solve your cube to see the move sequence.</span>';$('movesList').querySelectorAll('.move-chip').forEach(b=>b.onclick=()=>goTo(Number(b.dataset.i)));$('copyButton').disabled=!solved;$('endLabel').textContent=solved?`MOVE ${moves.length}`:'FINISH'}
function inverse(move){return move.endsWith('2')?move:move.endsWith("'")?move[0]:move+"'"}
let turnQueue=Promise.resolve();
function goTo(target){pause();turnQueue=turnQueue.then(()=>runTo(target)).catch(console.error);return turnQueue}
async function runTo(target){target=Math.max(0,Math.min(target,moves.length));if(target===position)return;if(target<position){for(let i=position-1;i>=target;i--){await applyMove(inverse(moves[i]));position=i;updatePlayer()}return}for(let i=position;i<target;i++){await applyMove(moves[i]);position=i+1;updatePlayer()} }
function pause(){playing=false;clearTimeout(playTimer);updatePlayer()}
function play(){if(playing){pause();return}if(position>=moves.length)goTo(0);playing=true;updatePlayer();const step=()=>{turnQueue=turnQueue.then(async()=>{if(!playing)return;if(position>=moves.length){pause();return}await applyMove(moves[position]);position++;updatePlayer();playTimer=setTimeout(step,440)}).catch(console.error)};playTimer=setTimeout(step,250)}
async function solve(){let state;try{state=getState()}catch(e){$('scanError').textContent=e.message;return}$('scanError').textContent='Finding a solution…';$('solveButton').disabled=true;try{const result=await solveState(state);moves=result.moves;position=0;$('emptyOverlay').style.display='none';paintCubeFromFaceColors();updatePlayer();$('scanError').textContent=moves.length?'':'Your cube is already solved!'}catch(e){$('scanError').textContent=e.message}finally{$('solveButton').disabled=false}}

function applyTheme(t){document.documentElement.dataset.theme=t;localStorage.setItem('theme',t);$('themeToggle').innerHTML=t==='light'?'☾ DARK':'☀ LIGHT'}

$('cameraButton').onclick=()=>stream?stopCamera():startCamera();$('captureButton').onclick=capture;$('uploadButton').onclick=()=>$('photoInput').click();$('photoInput').onchange=e=>uploadPhotos(e.target.files);$('solveButton').onclick=solve;$('clearButton').onclick=()=>{faces=Object.fromEntries(faceOrder.map(f=>[f,Array(9).fill(null)]));renderInputs();$('scanError').textContent='';moves=[];position=0;updatePlayer();$('emptyOverlay').style.display='none'};$('prevButton').onclick=()=>goTo(position-1);$('nextButton').onclick=()=>goTo(position+1);$('moveSlider').oninput=e=>goTo(Number(e.target.value));$('playButton').onclick=play;$('viewReset').onclick=()=>{camera.position.set(3.6,2.8,8.2);camera.lookAt(0,0,0)};$('copyButton').onclick=()=>navigator.clipboard.writeText(moves.join(' '));document.addEventListener('keydown',e=>{if(e.key==='ArrowRight')goTo(Math.min(position+1,moves.length));if(e.key==='ArrowLeft')goTo(Math.max(position-1,0))});
$('themeToggle').onclick=()=>applyTheme(document.documentElement.dataset.theme==='light'?'dark':'light');
applyTheme(document.documentElement.dataset.theme||'dark');
buildInputs();updatePlayer();initCube();enableCubeDrag();paintCubeFromFaceColors();$('orientationText').textContent='Order U R F D L B; keep these adjacent edges at top: U→B, R→U, F→U, D→F, L→U, B→U.';
// Start downloading the scanner model in the background so the first scan is fast.
(window.requestIdleCallback||setTimeout)(()=>loadModel().catch(e=>console.warn('Model preload failed',e)));
let loadingSeconds=3;
const loadingTimer=setInterval(()=>{loadingSeconds--;if(loadingSeconds<=0){clearInterval(loadingTimer);$('loadingModal').classList.add('finished')}else $('loadingCountdown').textContent=loadingSeconds},1000);
